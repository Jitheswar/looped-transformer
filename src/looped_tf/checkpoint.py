"""Resumable training checkpoints via PyTorch DCP (FSDP/DDP) with single-device fallback and retention."""

from __future__ import annotations

import json
import os
import random
import shutil
import signal
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.nn as nn
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict

_LATEST_FILE = "latest.txt"
_STEP_PREFIX = "step_"


class NonFiniteCheckpointError(ValueError):
    """Raised when saving a checkpoint would persist NaN/Inf model or optimizer tensors."""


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
        np.random.set_state(state["numpy_rng"])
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


def _list_step_dirs(checkpoint_root: Path) -> list[Path]:
    if not checkpoint_root.is_dir():
        return []
    dirs = [
        p
        for p in checkpoint_root.iterdir()
        if p.is_dir() and p.name.startswith(_STEP_PREFIX) and p.name[len(_STEP_PREFIX) :].isdigit()
    ]
    return sorted(dirs, key=lambda p: int(p.name[len(_STEP_PREFIX) :]))


def _is_valid_checkpoint_dir(path: Path) -> bool:
    if not path.is_dir():
        return False
    trainer_state = path / "trainer_state.pt"
    try:
        if not trainer_state.is_file() or trainer_state.stat().st_size <= 0:
            return False
        dcp_meta = path / "dcp" / ".metadata"
        if (path / "dcp").is_dir() and dcp_meta.is_file() and dcp_meta.stat().st_size > 0:
            return True
        model_optim = path / "model_optim.pt"
        return model_optim.is_file() and model_optim.stat().st_size > 0
    except OSError:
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
    for candidate in reversed(_list_step_dirs(root)):
        if _is_valid_checkpoint_dir(candidate):
            return candidate
    return None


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
    protect_resolved = protect_dir.resolve() if protect_dir is not None else None
    while len(valid_dirs) > keep_last_n:
        oldest = valid_dirs.pop(0)
        if protect_resolved is not None and oldest.resolve() == protect_resolved:
            continue
        shutil.rmtree(oldest, ignore_errors=True)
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
    - Prunes only valid checkpoints so corrupt dirs can never evict the last known good checkpoint.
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
        if is_dist:
            msd, osd = get_state_dict(model, optimizer)
            dcp.save({"model": msd, "optimizer": osd}, checkpoint_id=str(tmp_dir / "dcp"))
            backend = "dcp"
        else:
            _atomic_torch_save(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                },
                tmp_dir / "model_optim.pt",
            )
            backend = "torch"

        # Per-rank RNG & dataloader cursor state so depth/data streams resume deterministically.
        rank_payload = {
            "rank": rank,
            "rng": capture_rng_state(extra_generators=extra_generators),
            "dataloader": dataloader.state_dict() if dataloader is not None else None,
        }
        _atomic_torch_save(rank_payload, rank_state_path)

        if rank == 0:
            trainer_state = {
                "step": int(step),
                "backend": backend,
                "world_size": world_size,
                "scheduler": scheduler.state_dict() if scheduler is not None else None,
            }
            _atomic_torch_save(trainer_state, tmp_dir / "trainer_state.pt")
            _write_text_fsynced(
                tmp_dir / "meta.json",
                json.dumps({"step": int(step), "backend": backend, "world_size": world_size}, indent=2),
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
    is_dist, rank, _ = _dist_info()
    ckpt_dir = _resolve_checkpoint_dir(checkpoint_path)

    trainer_state = torch.load(ckpt_dir / "trainer_state.pt", map_location="cpu", weights_only=False)
    step = int(trainer_state["step"])
    backend = str(trainer_state["backend"])

    if backend == "dcp" and is_dist:
        msd, osd = get_state_dict(model, optimizer)
        dcp.load({"model": msd, "optimizer": osd}, checkpoint_id=str(ckpt_dir / "dcp"))
        set_state_dict(model, optimizer, model_state_dict=msd, optim_state_dict=osd)
    elif backend == "torch":
        payload = torch.load(ckpt_dir / "model_optim.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(payload["model"], strict=True)
        optimizer.load_state_dict(payload["optimizer"])
    else:
        raise RuntimeError(
            f"Checkpoint backend {backend!r} is incompatible with current distributed state (is_dist={is_dist})"
        )

    if scheduler is not None and trainer_state.get("scheduler") is not None:
        scheduler.load_state_dict(trainer_state["scheduler"])

    rank_file = ckpt_dir / f"rank_{rank}_state.pt"
    if not rank_file.is_file():
        rank_file = ckpt_dir / "rank_0_state.pt"
    if rank_file.is_file():
        rank_payload = torch.load(rank_file, map_location="cpu", weights_only=False)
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
            self._prev_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, self._handle_signal)
        return self

    def __exit__(self, *args: object) -> None:
        for sig, prev in self._prev_handlers.items():
            signal.signal(sig, prev)
        self._prev_handlers.clear()

    def check_preempted(self, is_dist: bool = False, device: torch.device | str = "cpu") -> bool:
        """Return True across all ranks if any rank received a preemption signal."""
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
