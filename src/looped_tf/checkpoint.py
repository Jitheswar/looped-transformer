"""Resumable training checkpoints via PyTorch DCP (FSDP/DDP) with single-device fallback and retention."""

from __future__ import annotations

import json
import random
import shutil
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


def find_latest_checkpoint(checkpoint_root: str | Path) -> Path | None:
    """Resolve the newest valid `step_XXXXXXXX` checkpoint directory under `checkpoint_root`."""
    root = Path(checkpoint_root)
    if not root.is_dir():
        return None
    latest_file = root / _LATEST_FILE
    if latest_file.is_file():
        rel = latest_file.read_text(encoding="utf-8").strip()
        if rel:
            candidate = root / rel
            if candidate.is_dir():
                return candidate
    step_dirs = _list_step_dirs(root)
    return step_dirs[-1] if step_dirs else None


def _resolve_checkpoint_dir(checkpoint_path: str | Path) -> Path:
    path = Path(checkpoint_path)
    if (path / "trainer_state.pt").is_file():
        return path
    latest = find_latest_checkpoint(path)
    if latest is not None and (latest / "trainer_state.pt").is_file():
        return latest
    raise FileNotFoundError(f"No valid training checkpoint found at {checkpoint_path}")


def _prune_old_checkpoints(checkpoint_root: Path, keep_last_n: int) -> None:
    if keep_last_n < 1:
        return
    step_dirs = _list_step_dirs(checkpoint_root)
    while len(step_dirs) > keep_last_n:
        oldest = step_dirs.pop(0)
        shutil.rmtree(oldest, ignore_errors=True)


def save_training_checkpoint(
    checkpoint_root: str | Path,
    step: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any | None = None,
    dataloader: Any | None = None,
    extra_generators: dict[str, torch.Generator] | None = None,
    keep_last_n: int = 3,
) -> Path:
    """Save a full resumable training checkpoint (DCP when distributed, torch.save otherwise).

    Persists model weights, optimizer state, LR scheduler state, step counter, dataloader cursor,
    and per-rank Python/NumPy/PyTorch/CUDA RNG states (including named generators like `depth_gen`).
    """
    is_dist, rank, world_size = _dist_info()
    root = Path(checkpoint_root)
    ckpt_dir = root / f"{_STEP_PREFIX}{int(step):08d}"

    if rank == 0:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
    if is_dist:
        dist.barrier()

    if is_dist:
        msd, osd = get_state_dict(model, optimizer)
        dcp.save({"model": msd, "optimizer": osd}, checkpoint_id=str(ckpt_dir / "dcp"))
        backend = "dcp"
    else:
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
            },
            ckpt_dir / "model_optim.pt",
        )
        backend = "torch"

    # Per-rank RNG & dataloader cursor state so depth/data streams resume deterministically.
    rank_payload = {
        "rank": rank,
        "rng": capture_rng_state(extra_generators=extra_generators),
        "dataloader": dataloader.state_dict() if dataloader is not None else None,
    }
    torch.save(rank_payload, ckpt_dir / f"rank_{rank}_state.pt")

    if rank == 0:
        trainer_state = {
            "step": int(step),
            "backend": backend,
            "world_size": world_size,
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
        }
        torch.save(trainer_state, ckpt_dir / "trainer_state.pt")
        (ckpt_dir / "meta.json").write_text(
            json.dumps({"step": int(step), "backend": backend, "world_size": world_size}, indent=2),
            encoding="utf-8",
        )

    if is_dist:
        dist.barrier()

    if rank == 0:
        (root / _LATEST_FILE).write_text(ckpt_dir.name + "\n", encoding="utf-8")
        _prune_old_checkpoints(root, keep_last_n=keep_last_n)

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
