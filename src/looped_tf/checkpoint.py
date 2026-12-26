"""Resumable training checkpoints via PyTorch DCP (FSDP/DDP) with single-device fallback and retention."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
import pickletools
import random
import shutil
import signal
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed._shard.sharded_tensor import (
    Shard,
    ShardedTensor,
    ShardedTensorMetadata,
    ShardMetadata,
)
from torch.distributed._shard.sharded_tensor.metadata import TensorProperties
from torch.distributed.checkpoint.state_dict import (
    get_model_state_dict,
    get_state_dict,
    set_model_state_dict,
    set_state_dict,
)
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, StateDictType
import torch.nn as nn

_LATEST_FILE = "latest.txt"
_STEP_PREFIX = "step_"
_OPTIM_FORMAT_V2 = "v2_sharded"
_WRAPPER_PATH_TOKENS = frozenset({"_fsdp_wrapped_module", "_orig_mod", "module"})


class NonFiniteCheckpointError(ValueError):
    """Raised when saving a checkpoint would persist NaN/Inf model or optimizer tensors."""


@dataclass(frozen=True)
class _ParamShardSpec:
    fqn: str
    is_sharded: bool
    in_shard: bool
    orig_numel: int
    start_idx: int
    numel_in_shard: int


def _clean_fqn(name: str) -> str:
    """Strip FSDP / DDP / torch.compile wrapper tokens from a parameter FQN."""
    return ".".join(part for part in name.split(".") if part and part not in _WRAPPER_PATH_TOKENS)


def _dtype_to_name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


def _name_to_dtype(name: str) -> torch.dtype:
    dtype = getattr(torch, name, None)
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"Unsupported torch dtype name in checkpoint schema: {name!r}")
    return dtype


def _collect_param_shard_info(model: nn.Module) -> dict[nn.Parameter, _ParamShardSpec]:
    """Map every model parameter to its canonical FQN and FSDP1 shard slice metadata."""
    specs: dict[nn.Parameter, _ParamShardSpec] = {}
    for mod_name, mod in model.named_modules():
        if not isinstance(mod, FSDP):
            continue
        handle = getattr(mod, "_handle", None)
        flat_param = getattr(handle, "flat_param", None) if handle is not None else None
        if flat_param is None:
            continue
        params = getattr(flat_param, "_params", None)
        fqns = getattr(flat_param, "_fqns", None)
        numels = getattr(flat_param, "_numels", None)
        shard_infos = getattr(flat_param, "_shard_param_infos", None)
        if not params or fqns is None or numels is None or shard_infos is None:
            continue
        clean_mod = _clean_fqn(mod_name)
        for p, rel_fqn, orig_numel, sinfo in zip(params, fqns, numels, shard_infos):
            clean_rel = _clean_fqn(rel_fqn)
            full_fqn = f"{clean_mod}.{clean_rel}" if clean_mod else clean_rel
            numel_in_shard = int(sinfo.numel_in_shard or 0) if sinfo.in_shard else 0
            in_shard = bool(sinfo.in_shard) and numel_in_shard > 0
            start_idx = int(sinfo.intra_param_start_idx) if in_shard else 0
            specs[p] = _ParamShardSpec(
                fqn=full_fqn,
                is_sharded=True,
                in_shard=in_shard,
                orig_numel=int(orig_numel),
                start_idx=start_idx,
                numel_in_shard=numel_in_shard,
            )

    for raw_name, p in model.named_parameters():
        if p in specs:
            continue
        numel = int(p.numel())
        specs[p] = _ParamShardSpec(
            fqn=_clean_fqn(raw_name),
            is_sharded=False,
            in_shard=numel > 0,
            orig_numel=numel,
            start_idx=0,
            numel_in_shard=numel,
        )
    return specs


def _make_sharded_tensor_for_param(
    *,
    local_tensor: torch.Tensor | None,
    rank: int,
    orig_numel: int,
    dtype: torch.dtype,
    active_shards: list[tuple[int, int, int, str]],
) -> ShardedTensor:
    """Wrap a 1D local optimizer-state shard (or empty list) into a DCP-reshardable ShardedTensor."""
    shards_md: list[ShardMetadata] = []
    my_md: ShardMetadata | None = None
    for r, r_start, r_numel, r_dev in active_shards:
        md = ShardMetadata(
            shard_offsets=[r_start],
            shard_sizes=[r_numel],
            placement=f"rank:{r}/{r_dev}",
        )
        shards_md.append(md)
        if r == rank:
            my_md = md

    st_md = ShardedTensorMetadata(
        shards_metadata=shards_md,
        size=torch.Size([orig_numel]),
        tensor_properties=TensorProperties(
            dtype=dtype,
            layout=torch.strided,
            requires_grad=False,
            memory_format=torch.contiguous_format,
            pin_memory=False,
        ),
    )
    if my_md is not None:
        assert local_tensor is not None
        local_shards = [Shard(local_tensor, my_md)]
    else:
        local_shards = []
    return ShardedTensor._init_from_local_shards_and_global_metadata(local_shards, st_md)


def _serialize_optim_param_groups(
    optimizer: torch.optim.Optimizer,
    param_specs: dict[nn.Parameter, _ParamShardSpec],
) -> list[dict[str, Any]]:
    """Extract weights_only-safe hyperparameters from optimizer.param_groups."""
    groups_out: list[dict[str, Any]] = []
    for group in optimizer.param_groups:
        entry: dict[str, Any] = {}
        for k, v in group.items():
            if k in ("params", "orig_shapes"):
                continue
            if torch.is_tensor(v):
                entry[k] = v.detach().cpu()
            else:
                entry[k] = v
        entry["param_fqns"] = [
            param_specs[p].fqn for p in group["params"] if p in param_specs
        ]
        groups_out.append(entry)
    return groups_out


def _restore_optim_param_groups(
    optimizer: torch.optim.Optimizer,
    saved_groups: Any,
) -> None:
    """Restore saved hyperparameters into optimizer.param_groups without disturbing param refs."""
    if not isinstance(saved_groups, list) or len(saved_groups) != len(optimizer.param_groups):
        return
    for dst_group, src_group in zip(optimizer.param_groups, saved_groups):
        if not isinstance(src_group, dict):
            continue
        for k, v in src_group.items():
            if k in ("params", "orig_shapes", "param_fqns"):
                continue
            dst_group[k] = v


def _build_dcp_optim_save_state(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    rank: int,
    world_size: int,
) -> tuple[dict[str, Any], dict[str, dict[str, dict[str, Any]]], list[dict[str, Any]]]:
    """Build rank-aware DCP optimizer tensors and weights_only-safe schema for FSDP/DDP.

    Avoids FSDP1's ``FSDP.optim_state_dict`` flat-param key-homogeneity bug (which crashes
    when Muon and AdamW parameters share an FSDP unit) and stores every per-element state as
    a 1D ``ShardedTensor`` (or 1D ``Tensor`` under DDP) so DCP natively reshards across
    arbitrary world sizes on load.
    """
    param_specs = _collect_param_shard_info(model)
    opt_params = [p for g in optimizer.param_groups for p in g["params"] if p in param_specs]
    fqn_to_param = {param_specs[p].fqn: p for p in opt_params}

    local_layout: dict[str, tuple[bool, int, bool, int, int, str]] = {}
    local_state_meta: dict[str, dict[str, dict[str, Any]]] = {}

    for p in opt_params:
        spec = param_specs[p]
        local_layout[spec.fqn] = (
            spec.is_sharded,
            spec.orig_numel,
            spec.in_shard,
            spec.start_idx,
            spec.numel_in_shard,
            str(p.device),
        )
        p_state = optimizer.state.get(p)
        if not p_state:
            continue
        meta_for_param: dict[str, dict[str, Any]] = {}
        for sk, val in p_state.items():
            if torch.is_tensor(val):
                dtype_name = _dtype_to_name(val.dtype)
                if val.ndim == 0:
                    meta_for_param[sk] = {
                        "kind": "scalar_tensor",
                        "dtype": dtype_name,
                        "on_param_device": val.device == p.device,
                        "value": val.detach().cpu().item(),
                    }
                elif spec.in_shard and int(val.numel()) == spec.numel_in_shard:
                    meta_for_param[sk] = {
                        "kind": "sharded_tensor",
                        "dtype": dtype_name,
                    }
                else:
                    meta_for_param[sk] = {
                        "kind": "tensor",
                        "dtype": dtype_name,
                        "shape": list(val.shape),
                    }
            else:
                meta_for_param[sk] = {"kind": "python", "value": val}
        if meta_for_param:
            local_state_meta[spec.fqn] = meta_for_param

    all_rank_info: list[Any] = [None] * world_size
    dist.all_gather_object(all_rank_info, (local_layout, local_state_meta))

    # Merge state schemas deterministically across all ranks (lowest rank with state wins).
    optim_schema: dict[str, dict[str, dict[str, Any]]] = {}
    for _, rank_meta in all_rank_info:
        for fqn, sk_map in rank_meta.items():
            dst = optim_schema.setdefault(fqn, {})
            for sk, entry in sk_map.items():
                if sk not in dst:
                    dst[sk] = entry

    dcp_optim_tensors: dict[str, Any] = {}
    for fqn in sorted(optim_schema.keys()):
        p = fqn_to_param[fqn]
        spec = param_specs[p]
        p_state = optimizer.state.get(p, {})
        active_shards: list[tuple[int, int, int, str]] = []
        if spec.is_sharded:
            for r in range(world_size):
                _, _, r_in, r_start, r_numel, r_dev = all_rank_info[r][0][fqn]
                if r_in and r_numel > 0:
                    active_shards.append((r, r_start, r_numel, r_dev))

        for sk in sorted(optim_schema[fqn].keys()):
            entry = optim_schema[fqn][sk]
            kind = entry["kind"]
            dcp_key = f"{fqn}.{sk}"
            if kind == "sharded_tensor":
                dtype = _name_to_dtype(entry["dtype"])
                if spec.is_sharded:
                    if spec.in_shard:
                        val = p_state.get(sk)
                        if torch.is_tensor(val) and int(val.numel()) == spec.numel_in_shard:
                            local_1d = val.detach().reshape(-1).to(dtype=dtype).contiguous()
                        else:
                            local_1d = torch.zeros(
                                (spec.numel_in_shard,), dtype=dtype, device=p.device
                            )
                    else:
                        local_1d = None
                    dcp_optim_tensors[dcp_key] = _make_sharded_tensor_for_param(
                        local_tensor=local_1d,
                        rank=rank,
                        orig_numel=spec.orig_numel,
                        dtype=dtype,
                        active_shards=active_shards,
                    )
                else:
                    val = p_state.get(sk)
                    if torch.is_tensor(val) and int(val.numel()) == spec.orig_numel:
                        dcp_optim_tensors[dcp_key] = (
                            val.detach().reshape(-1).to(dtype=dtype).contiguous()
                        )
                    else:
                        dcp_optim_tensors[dcp_key] = torch.zeros(
                            (spec.orig_numel,), dtype=dtype, device=p.device
                        )
            elif kind == "tensor":
                dtype = _name_to_dtype(entry["dtype"])
                shape = tuple(int(d) for d in entry["shape"])
                val = p_state.get(sk)
                if torch.is_tensor(val) and tuple(val.shape) == shape:
                    dcp_optim_tensors[dcp_key] = val.detach().to(dtype=dtype).contiguous()
                else:
                    dcp_optim_tensors[dcp_key] = torch.zeros(shape, dtype=dtype, device=p.device)

    param_groups = _serialize_optim_param_groups(optimizer, param_specs)
    return dcp_optim_tensors, optim_schema, param_groups


def _load_dcp_v2(
    ckpt_dir: Path,
    trainer_state: dict[str, Any],
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    is_dist: bool,
    rank: int,
    world_size: int,
) -> None:
    """Load a v2 DCP checkpoint with full resharding across arbitrary world sizes."""
    param_specs = _collect_param_shard_info(model)
    opt_params = [p for g in optimizer.param_groups for p in g["params"] if p in param_specs]
    fqn_to_param = {param_specs[p].fqn: p for p in opt_params}

    optim_schema: dict[str, dict[str, dict[str, Any]]] = trainer_state.get("optim_schema") or {}

    if is_dist:
        local_layout = {
            param_specs[p].fqn: (
                param_specs[p].is_sharded,
                param_specs[p].orig_numel,
                param_specs[p].in_shard,
                param_specs[p].start_idx,
                param_specs[p].numel_in_shard,
                str(p.device),
            )
            for p in opt_params
        }
        all_layouts: list[Any] = [None] * world_size
        dist.all_gather_object(all_layouts, local_layout)
        msd = get_model_state_dict(model)
    else:
        all_layouts = [
            {
                param_specs[p].fqn: (
                    False,
                    param_specs[p].orig_numel,
                    param_specs[p].in_shard,
                    0,
                    param_specs[p].orig_numel,
                    str(p.device),
                )
                for p in opt_params
            }
        ]
        # Map clean FQNs to raw state_dict entries for non-distributed DCP load.
        raw_msd = model.state_dict()
        clean_to_raw = {_clean_fqn(k): k for k in raw_msd}
        msd = {clean_k: raw_msd[raw_k].clone() for clean_k, raw_k in clean_to_raw.items()}

    dcp_optim_tensors: dict[str, Any] = {}
    local_targets: list[tuple[nn.Parameter, str, torch.Tensor, str]] = []

    for fqn in sorted(optim_schema.keys()):
        if fqn not in fqn_to_param:
            continue
        p = fqn_to_param[fqn]
        spec = param_specs[p]
        active_shards: list[tuple[int, int, int, str]] = []
        if is_dist and spec.is_sharded:
            for r in range(world_size):
                _, _, r_in, r_start, r_numel, r_dev = all_layouts[r][fqn]
                if r_in and r_numel > 0:
                    active_shards.append((r, r_start, r_numel, r_dev))

        for sk in sorted(optim_schema[fqn].keys()):
            entry = optim_schema[fqn][sk]
            kind = entry["kind"]
            dcp_key = f"{fqn}.{sk}"
            if kind == "sharded_tensor":
                dtype = _name_to_dtype(entry["dtype"])
                if is_dist and spec.is_sharded:
                    if spec.in_shard:
                        buf = torch.empty((spec.numel_in_shard,), dtype=dtype, device=p.device)
                        local_targets.append((p, sk, buf, kind))
                    else:
                        buf = None
                    dcp_optim_tensors[dcp_key] = _make_sharded_tensor_for_param(
                        local_tensor=buf,
                        rank=rank,
                        orig_numel=spec.orig_numel,
                        dtype=dtype,
                        active_shards=active_shards,
                    )
                else:
                    buf = torch.empty((spec.orig_numel,), dtype=dtype, device=p.device)
                    dcp_optim_tensors[dcp_key] = buf
                    local_targets.append((p, sk, buf, kind))
            elif kind == "tensor":
                dtype = _name_to_dtype(entry["dtype"])
                shape = tuple(int(d) for d in entry["shape"])
                buf = torch.empty(shape, dtype=dtype, device=p.device)
                dcp_optim_tensors[dcp_key] = buf
                local_targets.append((p, sk, buf, kind))

    dcp_payload: dict[str, Any] = {"model": msd}
    if dcp_optim_tensors:
        dcp_payload["optimizer"] = dcp_optim_tensors

    dcp.load(dcp_payload, checkpoint_id=str(ckpt_dir / "dcp"), no_dist=not is_dist)

    if is_dist:
        set_model_state_dict(model, msd)
    else:
        restored_raw = {clean_to_raw[clean_k]: v for clean_k, v in msd.items()}
        model.load_state_dict(restored_raw, strict=True)

    optimizer.state.clear()
    for p, sk, buf, kind in local_targets:
        if kind == "sharded_tensor":
            optimizer.state[p][sk] = buf.view_as(p)
        else:
            optimizer.state[p][sk] = buf

    for fqn, sk_map in optim_schema.items():
        if fqn not in fqn_to_param:
            continue
        p = fqn_to_param[fqn]
        spec = param_specs[p]
        if not spec.in_shard:
            continue
        for sk, entry in sk_map.items():
            kind = entry["kind"]
            if kind == "scalar_tensor":
                dtype = _name_to_dtype(entry["dtype"])
                target_dev = p.device if entry.get("on_param_device", True) else torch.device("cpu")
                optimizer.state[p][sk] = torch.tensor(entry["value"], dtype=dtype, device=target_dev)
            elif kind == "python":
                optimizer.state[p][sk] = entry["value"]

    _restore_optim_param_groups(optimizer, trainer_state.get("optim_param_groups"))
    shard_cache = getattr(optimizer, "_shard_lens_cache", None)
    if isinstance(shard_cache, dict):
        shard_cache.clear()


def _fsync_dir(dir_path: Path) -> None:
    """Best-effort POSIX directory fsync so renames/unlinks survive sudden power loss."""
    fd: int | None = None
    try:
        fd = os.open(str(dir_path), os.O_RDONLY)
        os.fsync(fd)
    except OSError:
        # Some filesystems (e.g., certain network mounts) reject fsync on directory fds.
        pass
    finally:
        if fd is not None:
            os.close(fd)


def _atomic_torch_save(payload: Any, dest_path: Path) -> None:
    """Write a PyTorch checkpoint file with flush+fsync; remove partial file on error."""
    try:
        with dest_path.open("wb") as f:
            torch.save(payload, f)
            f.flush()
            os.fsync(f.fileno())
    except BaseException:
        try:
            dest_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _write_text_fsynced(dest_path: Path, text: str) -> None:
    """Write UTF-8 text with flush+fsync; remove partial file on error."""
    try:
        with dest_path.open("w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
    except BaseException:
        try:
            dest_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def check_checkpoint_finite(
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    *,
    is_dist: bool = False,
    device: torch.device | str | None = None,
    max_reported: int = 10,
) -> tuple[bool, list[str]]:
    """Verify model parameters and floating-point optimizer states contain no NaN/Inf.

    Safe on single-device, DDP, and FSDP (``use_orig_params=True``) without triggering
    any all-gather; checks local shards and all-reduces a single int flag when distributed.
    """
    bad: list[str] = []
    infer_dev: torch.device | None = torch.device(device) if device is not None else None

    for name, p in model.named_parameters():
        if p.is_meta or p.numel() == 0:
            continue
        if infer_dev is None:
            infer_dev = p.device
        if not (p.is_floating_point() or p.is_complex()):
            continue
        if not bool(torch.isfinite(p.detach()).all()):
            if len(bad) < max_reported:
                bad.append(f"param:{name}")

    if optimizer is not None:
        for state_idx, state in enumerate(optimizer.state.values()):
            if not isinstance(state, dict):
                continue
            for key, val in state.items():
                if not torch.is_tensor(val) or val.is_meta or val.numel() == 0:
                    continue
                if not (val.is_floating_point() or val.is_complex()):
                    continue
                if not bool(torch.isfinite(val.detach()).all()):
                    if len(bad) < max_reported:
                        bad.append(f"optim:{state_idx}.{key}")

    local_bad = 1 if bad else 0
    if is_dist and dist.is_available() and dist.is_initialized():
        comm_dev = (
            torch.device("cpu")
            if dist.get_backend() == "gloo"
            else (infer_dev if infer_dev is not None else torch.device("cpu"))
        )
        flag_t = torch.tensor([local_bad], dtype=torch.int32, device=comm_dev)
        dist.all_reduce(flag_t, op=dist.ReduceOp.MAX)
        is_finite = int(flag_t.item()) == 0
    else:
        is_finite = local_bad == 0
    return is_finite, bad


def _serialize_numpy_rng(np_state: Any) -> Any:
    """Convert `np.random.get_state()` tuple into weights_only=True safe Python primitives."""
    if (
        isinstance(np_state, tuple)
        and len(np_state) == 5
        and isinstance(np_state[1], np.ndarray)
    ):
        algo, keys, pos, has_gauss, cached_gauss = np_state
        return {
            "__numpy_rng__": True,
            "algo": str(algo),
            "keys": keys.tolist(),
            "dtype": str(keys.dtype),
            "pos": int(pos),
            "has_gauss": int(has_gauss),
            "cached_gauss": float(cached_gauss),
        }
    return np_state


def _deserialize_numpy_rng(np_state: Any) -> Any:
    """Restore a serialized numpy RNG dict back into the tuple expected by `np.random.set_state`."""
    if isinstance(np_state, dict) and np_state.get("__numpy_rng__"):
        return (
            str(np_state["algo"]),
            np.array(np_state["keys"], dtype=np.dtype(str(np_state["dtype"]))),
            int(np_state["pos"]),
            int(np_state["has_gauss"]),
            float(np_state["cached_gauss"]),
        )
    return np_state


def _serialize_rng_state(state: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of an RNG state dict containing only tensors and Python primitives."""
    out = dict(state)
    if out.get("numpy_rng") is not None:
        out["numpy_rng"] = _serialize_numpy_rng(out["numpy_rng"])
    return out


def capture_rng_state(
    extra_generators: dict[str, torch.Generator] | None = None,
) -> dict[str, Any]:
    """Capture Python, NumPy, PyTorch CPU/CUDA, and named `torch.Generator` RNG states."""
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    gen_states: dict[str, torch.Tensor] = {}
    if extra_generators:
        for name, gen in extra_generators.items():
            gen_states[name] = gen.get_state().clone()
    return {
        "python_rng": random.getstate(),
        "numpy_rng": np.random.get_state(),
        "torch_cpu_rng": torch.get_rng_state().clone(),
        "torch_cuda_rng": [s.clone() for s in cuda_rng] if cuda_rng is not None else None,
        "extra_generators": gen_states,
    }


def restore_rng_state(
    state: dict[str, Any],
    extra_generators: dict[str, torch.Generator] | None = None,
) -> None:
    """Restore Python, NumPy, PyTorch CPU/CUDA, and named `torch.Generator` RNG states."""
    if state.get("python_rng") is not None:
        random.setstate(state["python_rng"])
    if state.get("numpy_rng") is not None:
        np.random.set_state(_deserialize_numpy_rng(state["numpy_rng"]))
    if state.get("torch_cpu_rng") is not None:
        torch.set_rng_state(state["torch_cpu_rng"])
    cuda_rng = state.get("torch_cuda_rng")
    if cuda_rng is not None and torch.cuda.is_available():
        if len(cuda_rng) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(cuda_rng)
        elif len(cuda_rng) > 0:
            torch.cuda.set_rng_state(cuda_rng[0])
    saved_gens = state.get("extra_generators") or {}
    if extra_generators:
        for name, gen in extra_generators.items():
            if name in saved_gens:
                gen.set_state(saved_gens[name].to(device="cpu", dtype=torch.uint8))


def _dist_info() -> tuple[bool, int, int]:
    if dist.is_available() and dist.is_initialized():
        return True, dist.get_rank(), dist.get_world_size()
    return False, 0, 1


def _step_num(path: Path) -> int:
    return int(path.name[len(_STEP_PREFIX) :])


def _list_step_dirs(checkpoint_root: Path) -> list[Path]:
    if not checkpoint_root.is_dir():
        return []
    dirs = [
        p
        for p in checkpoint_root.iterdir()
        if p.is_dir() and p.name.startswith(_STEP_PREFIX) and p.name[len(_STEP_PREFIX) :].isdigit()
    ]
    return sorted(dirs, key=_step_num)


def _read_save_seq(ckpt_dir: Path) -> int:
    meta_path = ckpt_dir / "meta.json"
    if not meta_path.is_file():
        return 0
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        return int(data.get("save_seq", 0))
    except (OSError, ValueError, TypeError):
        return 0


def _next_save_seq(checkpoint_root: Path) -> int:
    existing = [
        _read_save_seq(p)
        for p in _list_step_dirs(checkpoint_root)
        if _is_valid_checkpoint_dir(p)
    ]
    return max(existing, default=0) + 1


def _is_valid_checkpoint_dir(path: Path) -> bool:
    if not path.is_dir():
        return False
    trainer_state = path / "trainer_state.pt"
    try:
        if not trainer_state.is_file() or trainer_state.stat().st_size <= 0:
            return False
        if not zipfile.is_zipfile(trainer_state):
            return False
        ts = torch.load(trainer_state, map_location="cpu", weights_only=True)
        if not isinstance(ts, dict) or "step" not in ts or "backend" not in ts:
            return False
        raw_step = ts["step"]
        if isinstance(raw_step, bool) or not isinstance(raw_step, int) or raw_step < 0:
            return False
        for rank_state in sorted(path.glob("rank_*_state.pt")):
            suffix = rank_state.name[len("rank_") : -len("_state.pt")]
            if not (suffix.isascii() and suffix.isdigit()):
                continue
            if not rank_state.is_file() or rank_state.stat().st_size <= 0:
                return False
            if not zipfile.is_zipfile(rank_state):
                return False
            rank_payload = torch.load(rank_state, map_location="cpu", weights_only=True)
            if not isinstance(rank_payload, dict):
                return False
        backend = str(ts["backend"])
        if backend == "dcp":
            dcp_dir = path / "dcp"
            dcp_meta = dcp_dir / ".metadata"
            if not dcp_dir.is_dir() or not dcp_meta.is_file() or dcp_meta.stat().st_size <= 0:
                return False
            meta = dcp.FileSystemReader(str(dcp_dir)).read_metadata()
            storage_data = getattr(meta, "storage_data", None)
            if isinstance(storage_data, dict) and storage_data:
                req_sizes: dict[str, int] = {}
                for info in storage_data.values():
                    rel = getattr(info, "relative_path", None)
                    if not isinstance(rel, str) or not rel:
                        return False
                    end_off = int(getattr(info, "offset", 0)) + int(getattr(info, "length", 0))
                    if end_off > req_sizes.get(rel, 0):
                        req_sizes[rel] = end_off
                for rel, min_size in req_sizes.items():
                    shard_path = dcp_dir / rel
                    if not shard_path.is_file():
                        return False
                    st_size = shard_path.stat().st_size
                    if st_size <= 0 or st_size < min_size:
                        return False
                return True
            distcp_files = [
                p for p in dcp_dir.glob("*.distcp") if p.is_file() and p.stat().st_size > 0
            ]
            return bool(distcp_files)
        if backend == "torch":
            model_optim = path / "model_optim.pt"
            if not model_optim.is_file() or model_optim.stat().st_size <= 0:
                return False
            if not zipfile.is_zipfile(model_optim):
                return False
            with zipfile.ZipFile(model_optim, "r") as zf:
                names = zf.namelist()
                data_pkls = [n for n in names if n == "data.pkl" or n.endswith("/data.pkl")]
                versions = [n for n in names if n == "version" or n.endswith("/version")]
                if not data_pkls or not versions:
                    return False
                if zf.testzip() is not None:
                    return False
                for _ in pickletools.genops(zf.read(data_pkls[0])):
                    pass
            return True
        return False
    except Exception:
        return False


def find_latest_checkpoint(checkpoint_root: str | Path) -> Path | None:
    """Resolve the newest valid `step_XXXXXXXX` checkpoint directory under `checkpoint_root`."""
    root = Path(checkpoint_root)
    if not root.is_dir():
        return None
    latest_file = root / _LATEST_FILE
    if latest_file.is_file():
        try:
            rel = latest_file.read_text(encoding="utf-8").strip()
        except (OSError, UnicodeDecodeError):
            rel = ""
        if rel and rel.startswith(_STEP_PREFIX) and rel[len(_STEP_PREFIX) :].isdigit():
            candidate = root / rel
            if _is_valid_checkpoint_dir(candidate):
                return candidate
    valid_dirs = [p for p in _list_step_dirs(root) if _is_valid_checkpoint_dir(p)]
    if not valid_dirs:
        return None
    # Prefer highest monotonic save_seq (handles rollbacks if latest.txt is corrupt),
    # breaking ties by step number for legacy checkpoints without save_seq.
    return max(valid_dirs, key=lambda p: (_read_save_seq(p), _step_num(p)))


def _resolve_checkpoint_dir(checkpoint_path: str | Path) -> Path:
    path = Path(checkpoint_path)
    if _is_valid_checkpoint_dir(path):
        return path
    latest = find_latest_checkpoint(path)
    if latest is not None:
        return latest
    raise FileNotFoundError(f"No valid training checkpoint found at {checkpoint_path}")


def _prune_old_checkpoints(
    checkpoint_root: Path,
    keep_last_n: int,
    protect_dir: Path | None = None,
) -> None:
    if keep_last_n < 1:
        return
    # Count only valid checkpoints so corrupt/partial dirs cannot evict the last known good one.
    valid_dirs = [p for p in _list_step_dirs(checkpoint_root) if _is_valid_checkpoint_dir(p)]
    excess = len(valid_dirs) - keep_last_n
    if excess <= 0:
        _fsync_dir(checkpoint_root)
        return

    protect_resolved = protect_dir.resolve() if protect_dir is not None else None
    protect_step = (
        _step_num(protect_dir)
        if protect_dir is not None
        and protect_dir.name.startswith(_STEP_PREFIX)
        and protect_dir.name[len(_STEP_PREFIX) :].isdigit()
        else None
    )

    candidates = [
        p
        for p in valid_dirs
        if protect_resolved is None or p.resolve() != protect_resolved
    ]

    if protect_step is not None:
        # After a rollback (e.g. rolling back from step 300 to 100 and saving 125),
        # evict superseded future-step checkpoints (> protect_step, highest first)
        # before evicting active-run ancestors (< protect_step, lowest first).
        superseded_future = sorted(
            (p for p in candidates if _step_num(p) > protect_step),
            key=_step_num,
            reverse=True,
        )
        older_ancestors = sorted(
            (p for p in candidates if _step_num(p) < protect_step),
            key=_step_num,
        )
        eviction_order = superseded_future + older_ancestors
    else:
        eviction_order = sorted(candidates, key=_step_num)

    for victim in eviction_order[:excess]:
        shutil.rmtree(victim, ignore_errors=True)
    _fsync_dir(checkpoint_root)


def save_training_checkpoint(
    checkpoint_root: str | Path,
    step: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any | None = None,
    dataloader: Any | None = None,
    extra_generators: dict[str, torch.Generator] | None = None,
    keep_last_n: int = 3,
    check_finite: bool = True,
) -> Path:
    """Save a full resumable training checkpoint (DCP when distributed, torch.save otherwise).

    Persists model weights, optimizer state, LR scheduler state, step counter, dataloader cursor,
    and per-rank Python/NumPy/PyTorch/CUDA RNG states (including named generators like `depth_gen`).

    Hardened for HPC reliability:
    - Rejects NaN/Inf model or optimizer tensors before touching disk when ``check_finite=True``.
    - Flushes & fsyncs checkpoint files and parent directories before atomic replacement.
    - Swaps existing ``step_XXXXXXXX`` via a backup dir so a failed replace never destroys it.
    - Removes temporary staging directories/files on ``OSError`` / ``ENOSPC`` or any write error.
    - Prunes only valid checkpoints so corrupt dirs can never evict the last known good checkpoint,
      and evicts superseded future-step checkpoints first after a rollback.
    - All `.pt` files are written exclusively with tensors and Python primitives so every
      ``torch.load`` uses ``weights_only=True``.
    """
    is_dist, rank, world_size = _dist_info()

    if check_finite:
        is_finite, bad_tensors = check_checkpoint_finite(
            model, optimizer=optimizer, is_dist=is_dist
        )
        if not is_finite:
            detail = ", ".join(bad_tensors) if bad_tensors else "detected on peer rank"
            raise NonFiniteCheckpointError(
                f"Refusing to save checkpoint at step {int(step)}: non-finite tensors ({detail})"
            )

    root = Path(checkpoint_root)
    step_name = f"{_STEP_PREFIX}{int(step):08d}"
    ckpt_dir = root / step_name
    tmp_dir = root / f".tmp_{step_name}"
    backup_dir = root / f".old_{step_name}"
    tmp_latest = root / f".{_LATEST_FILE}.tmp"
    rank_state_path = tmp_dir / f"rank_{rank}_state.pt"

    if rank == 0:
        root.mkdir(parents=True, exist_ok=True)
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        tmp_dir.mkdir(parents=True, exist_ok=True)
    if is_dist:
        dist.barrier()

    replaced_backup = False
    try:
        optim_format: str | None = None
        optim_schema: dict[str, dict[str, dict[str, Any]]] | None = None
        optim_param_groups: list[dict[str, Any]] | None = None

        if is_dist:
            msd = get_model_state_dict(model)
            dcp_optim_tensors, optim_schema, optim_param_groups = _build_dcp_optim_save_state(
                model, optimizer, rank=rank, world_size=world_size
            )
            dcp_payload: dict[str, Any] = {"model": msd}
            if dcp_optim_tensors:
                dcp_payload["optimizer"] = dcp_optim_tensors
            dcp.save(dcp_payload, checkpoint_id=str(tmp_dir / "dcp"))
            backend = "dcp"
            optim_format = _OPTIM_FORMAT_V2
        else:
            _atomic_torch_save(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                },
                tmp_dir / "model_optim.pt",
            )
            optim_param_groups = _serialize_optim_param_groups(
                optimizer, _collect_param_shard_info(model)
            )
            backend = "torch"

        # Per-rank RNG & dataloader cursor state so depth/data streams resume deterministically.
        rank_payload = {
            "rank": rank,
            "rng": _serialize_rng_state(capture_rng_state(extra_generators=extra_generators)),
            "dataloader": dataloader.state_dict() if dataloader is not None else None,
        }
        _atomic_torch_save(rank_payload, rank_state_path)

        if rank == 0:
            save_seq = _next_save_seq(root)
            trainer_state: dict[str, Any] = {
                "step": int(step),
                "save_seq": save_seq,
                "backend": backend,
                "world_size": world_size,
                "scheduler": scheduler.state_dict() if scheduler is not None else None,
            }
            if optim_format is not None:
                trainer_state["optim_format"] = optim_format
                trainer_state["optim_schema"] = optim_schema
                trainer_state["optim_param_groups"] = optim_param_groups
            elif optim_param_groups is not None:
                trainer_state["optim_param_groups"] = optim_param_groups
            _atomic_torch_save(trainer_state, tmp_dir / "trainer_state.pt")
            _write_text_fsynced(
                tmp_dir / "meta.json",
                json.dumps(
                    {
                        "step": int(step),
                        "save_seq": save_seq,
                        "backend": backend,
                        "world_size": world_size,
                    },
                    indent=2,
                ),
            )
            _fsync_dir(tmp_dir)

        if is_dist:
            dist.barrier()

        if rank == 0:
            if backup_dir.exists():
                shutil.rmtree(backup_dir, ignore_errors=True)
            if ckpt_dir.exists():
                os.replace(ckpt_dir, backup_dir)
                replaced_backup = True
            os.replace(tmp_dir, ckpt_dir)
            replaced_backup = False
            _fsync_dir(root)
            if backup_dir.exists():
                shutil.rmtree(backup_dir, ignore_errors=True)

            _write_text_fsynced(tmp_latest, ckpt_dir.name + "\n")
            os.replace(tmp_latest, root / _LATEST_FILE)
            _fsync_dir(root)
            _prune_old_checkpoints(root, keep_last_n=keep_last_n, protect_dir=ckpt_dir)
    except BaseException:
        if rank == 0:
            if replaced_backup and backup_dir.exists() and not ckpt_dir.exists():
                try:
                    os.replace(backup_dir, ckpt_dir)
                except OSError:
                    pass
            try:
                tmp_latest.unlink(missing_ok=True)
            except OSError:
                pass
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir, ignore_errors=True)
            _fsync_dir(root)
        else:
            try:
                rank_state_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise

    if is_dist:
        dist.barrier()

    return ckpt_dir


def _load_torch_checkpoint(
    payload: dict[str, Any],
    trainer_state: dict[str, Any],
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
) -> None:
    """Load a single-device ``backend='torch'`` checkpoint into single-device, DDP, or FSDP."""
    src_msd = {_clean_fqn(k): v for k, v in payload["model"].items()}
    has_fsdp = isinstance(model, FSDP) or any(isinstance(m, FSDP) for m in model.modules())
    if has_fsdp:
        with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT):
            model.load_state_dict(src_msd, strict=True)
    else:
        clean_to_raw = {_clean_fqn(k): k for k in model.state_dict()}
        remapped = {clean_to_raw.get(k, k): v for k, v in src_msd.items()}
        model.load_state_dict(remapped, strict=True)

    src_osd = payload["optimizer"]
    param_specs = _collect_param_shard_info(model)
    has_sharded = any(s.is_sharded for s in param_specs.values())
    if not has_sharded:
        optimizer.load_state_dict(src_osd)
        shard_cache = getattr(optimizer, "_shard_lens_cache", None)
        if isinstance(shard_cache, dict):
            shard_cache.clear()
        return

    src_groups = src_osd.get("param_groups", [])
    src_state = src_osd.get("state", {})
    if len(src_groups) != len(optimizer.param_groups):
        raise ValueError(
            f"Optimizer param_groups mismatch: checkpoint has {len(src_groups)}, "
            f"model has {len(optimizer.param_groups)}"
        )

    fqn_to_src_pid: dict[str, int] = {}
    saved_meta_groups = trainer_state.get("optim_param_groups")
    if isinstance(saved_meta_groups, list) and len(saved_meta_groups) == len(src_groups):
        for mg, sg in zip(saved_meta_groups, src_groups):
            fqns = mg.get("param_fqns") if isinstance(mg, dict) else None
            pids = sg.get("params", []) if isinstance(sg, dict) else []
            if isinstance(fqns, list) and len(fqns) == len(pids):
                for fqn, pid in zip(fqns, pids):
                    fqn_to_src_pid[str(fqn)] = pid

    sharded_state: dict[int, dict[str, Any]] = {}
    sharded_groups: list[dict[str, Any]] = []
    next_pid = 0
    for dst_group, src_group in zip(optimizer.param_groups, src_groups):
        dst_params = dst_group["params"]
        src_pids = src_group.get("params", [])
        if len(src_pids) != len(dst_params):
            raise ValueError(
                f"Optimizer param group size mismatch: checkpoint has {len(src_pids)}, "
                f"model has {len(dst_params)}"
            )
        new_group = {k: v for k, v in src_group.items() if k != "params"}
        if "orig_shapes" in dst_group:
            new_group["orig_shapes"] = list(dst_group["orig_shapes"])
        new_pids: list[int] = []
        for idx, p in enumerate(dst_params):
            new_pid = next_pid
            next_pid += 1
            new_pids.append(new_pid)
            spec = param_specs.get(p)
            if spec is not None and spec.fqn in fqn_to_src_pid:
                src_pid = fqn_to_src_pid[spec.fqn]
            else:
                src_pid = src_pids[idx]
            p_src_state = src_state.get(src_pid)
            if not p_src_state:
                continue
            if spec is not None and spec.is_sharded and not spec.in_shard:
                continue
            new_p_state: dict[str, Any] = {}
            for sk, val in p_src_state.items():
                if torch.is_tensor(val):
                    if val.ndim == 0:
                        new_p_state[sk] = val.clone()
                    elif spec is not None and spec.is_sharded and int(val.numel()) == spec.orig_numel:
                        shard_1d = val.detach().reshape(-1)[
                            spec.start_idx : spec.start_idx + spec.numel_in_shard
                        ]
                        new_p_state[sk] = shard_1d.clone().view_as(p)
                    else:
                        new_p_state[sk] = val.clone()
                else:
                    new_p_state[sk] = val
            sharded_state[new_pid] = new_p_state
        new_group["params"] = new_pids
        sharded_groups.append(new_group)

    optimizer.load_state_dict({"state": sharded_state, "param_groups": sharded_groups})
    shard_cache = getattr(optimizer, "_shard_lens_cache", None)
    if isinstance(shard_cache, dict):
        shard_cache.clear()


def _sync_scheduler_lr(optimizer: torch.optim.Optimizer, scheduler: Any) -> None:
    """Recompute current param-group LRs from a loaded scheduler at ``last_epoch``."""
    recomputed_lrs: list[float] | None = None
    if isinstance(scheduler, torch.optim.lr_scheduler.LambdaLR):
        prev_flag = getattr(scheduler, "_get_lr_called_within_step", None)
        try:
            if prev_flag is not None:
                scheduler._get_lr_called_within_step = True
            recomputed_lrs = [float(lr) for lr in scheduler.get_lr()]
        finally:
            if prev_flag is not None:
                scheduler._get_lr_called_within_step = prev_flag
    elif hasattr(scheduler, "_get_closed_form_lr"):
        recomputed_lrs = [float(lr) for lr in scheduler._get_closed_form_lr()]
    if recomputed_lrs is None or len(recomputed_lrs) != len(optimizer.param_groups):
        return
    for group, lr in zip(optimizer.param_groups, recomputed_lrs):
        group["lr"] = lr
    if hasattr(scheduler, "_last_lr"):
        scheduler._last_lr = list(recomputed_lrs)


def load_training_checkpoint(
    checkpoint_path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any | None = None,
    dataloader: Any | None = None,
    extra_generators: dict[str, torch.Generator] | None = None,
) -> int:
    """Restore model, optimizer, scheduler, dataloader, and per-rank RNG state from checkpoint.

    Returns the saved integer `step` counter. RNG states are restored last so no loader call
    perturbs randomness before the next training iteration.
    """
    is_dist, rank, world_size = _dist_info()
    ckpt_dir = _resolve_checkpoint_dir(checkpoint_path)

    trainer_state = torch.load(ckpt_dir / "trainer_state.pt", map_location="cpu", weights_only=True)
    step = int(trainer_state["step"])
    backend = str(trainer_state["backend"])

    if backend == "dcp":
        if trainer_state.get("optim_format") == _OPTIM_FORMAT_V2:
            _load_dcp_v2(
                ckpt_dir,
                trainer_state,
                model,
                optimizer,
                is_dist=is_dist,
                rank=rank,
                world_size=world_size,
            )
        elif is_dist:
            msd, osd = get_state_dict(model, optimizer)
            dcp.load({"model": msd, "optimizer": osd}, checkpoint_id=str(ckpt_dir / "dcp"))
            set_state_dict(model, optimizer, model_state_dict=msd, optim_state_dict=osd)
        else:
            raise RuntimeError(
                f"Legacy checkpoint backend {backend!r} is incompatible with current distributed state (is_dist={is_dist})"
            )
    elif backend == "torch":
        payload = torch.load(ckpt_dir / "model_optim.pt", map_location="cpu", weights_only=True)
        _load_torch_checkpoint(payload, trainer_state, model, optimizer)
    else:
        raise RuntimeError(
            f"Checkpoint backend {backend!r} is incompatible with current distributed state (is_dist={is_dist})"
        )

    if scheduler is not None and trainer_state.get("scheduler") is not None:
        scheduler.load_state_dict(trainer_state["scheduler"])
        _sync_scheduler_lr(optimizer, scheduler)

    rank_file = ckpt_dir / f"rank_{rank}_state.pt"
    if not rank_file.is_file():
        rank_file = ckpt_dir / "rank_0_state.pt"
    if rank_file.is_file():
        rank_payload = torch.load(rank_file, map_location="cpu", weights_only=True)
        if dataloader is not None and rank_payload.get("dataloader") is not None:
            dataloader.load_state_dict(rank_payload["dataloader"])
        if rank_payload.get("rng") is not None:
            restore_rng_state(rank_payload["rng"], extra_generators=extra_generators)

    if is_dist:
        dist.barrier()

    return step


class PreemptionSignalHandler:
    """Signal-safe handler for graceful SIGTERM / SIGUSR1 preemption with distributed sync."""

    def __init__(self) -> None:
        self.preempted: bool = False
        self.received_signal: int | None = None
        self._prev_handlers: dict[int, Any] = {}

    def _handle_signal(self, signum: int, _frame: Any) -> None:
        self.preempted = True
        self.received_signal = int(signum)

    def __enter__(self) -> PreemptionSignalHandler:
        sigs: list[int] = [signal.SIGTERM]
        if hasattr(signal, "SIGUSR1"):
            sigs.append(signal.SIGUSR1)
        for sig in sigs:
            prev = signal.getsignal(sig)
            if prev == signal.SIG_IGN:
                continue
            self._prev_handlers[sig] = prev
            signal.signal(sig, self._handle_signal)
        return self

    def __exit__(self, *args: object) -> None:
        for sig, prev in self._prev_handlers.items():
            signal.signal(sig, prev)
        self._prev_handlers.clear()

    def check_preempted(self, is_dist: bool = False, device: torch.device | str = "cpu") -> bool:
        """Return True across all ranks if any rank received a preemption signal."""
        if not self.preempted:
            preempt_file = os.environ.get("LOOPED_TF_PREEMPT_FILE")
            if preempt_file and os.path.exists(preempt_file):
                self.preempted = True
                if self.received_signal is None and hasattr(signal, "SIGUSR1"):
                    self.received_signal = int(signal.SIGUSR1)
        local_flag = 1 if self.preempted else 0
        if is_dist and dist.is_available() and dist.is_initialized():
            comm_dev = torch.device("cpu") if dist.get_backend() == "gloo" else torch.device(device)
            flag_t = torch.tensor([local_flag], dtype=torch.int32, device=comm_dev)
            dist.all_reduce(flag_t, op=dist.ReduceOp.MAX)
            if int(flag_t.item()) > 0:
                self.preempted = True
                return True
            return False
        return bool(local_flag)
