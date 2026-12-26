"""Log-Normal Poisson depth sampling with DDP/FSDP rank-0 broadcast."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.distributed as dist

from .config import LoopedTransformerConfig


def sample_lognormal_poisson(
    r_mean: float,
    r_sigma: float,
    r_min: int,
    r_max: int,
    generator: torch.Generator | None = None,
) -> int:
    """Sample integer recurrence depth `r` from a Log-Normal Poisson distribution.

    Draws ``z ~ N(0, 1)``, computes ``tau = exp(log(r_mean) - 0.5*sigma^2 + sigma*z)``,
    samples ``r ~ Poisson(tau)``, and clamps to ``[r_min, r_max]``.
    """
    if r_mean <= 0.0:
        raise ValueError(f"r_mean must be > 0, got {r_mean}")
    if r_sigma < 0.0:
        raise ValueError(f"r_sigma must be >= 0, got {r_sigma}")
    if r_min < 1 or r_max < r_min:
        raise ValueError(f"Invalid depth bounds: r_min={r_min}, r_max={r_max}")

    gen_device = generator.device if generator is not None else torch.device("cpu")
    mu = math.log(r_mean) - 0.5 * (r_sigma**2)
    z = torch.randn((), generator=generator, device=gen_device, dtype=torch.float64)
    tau = torch.exp(mu + r_sigma * z).clamp(min=1.0e-6)
    r_val = int(torch.poisson(tau, generator=generator).item())
    return max(r_min, min(r_max, r_val))


def _resolve_broadcast_device(
    device: torch.device | str | None,
    process_group: Any,
) -> torch.device:
    backend = dist.get_backend(process_group)
    if backend == "nccl":
        if device is not None:
            resolved = torch.device(device)
            if resolved.type == "cuda":
                return resolved
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


def _sample_one_on_rank0(
    config: LoopedTransformerConfig,
    generator: torch.Generator | None,
) -> tuple[int, int]:
    """Draw one `(r, aux_idx)` pair from the (CPU) generator; `aux_idx = -1` means no aux loss."""
    r = sample_lognormal_poisson(
        r_mean=config.r_mean,
        r_sigma=config.r_sigma,
        r_min=config.r_min,
        r_max=config.r_max,
        generator=generator,
    )
    aux_idx = -1
    if config.aux_depth_loss_weight > 0.0 and r > 1:
        low = max(0, r - config.k_bptt)
        high = r - 1
        if high > low:
            gen_device = generator.device if generator is not None else torch.device("cpu")
            aux_idx = int(torch.randint(low, high, (), generator=generator, device=gen_device).item())
    return r, aux_idx


def sample_depths_distributed(
    config: LoopedTransformerConfig,
    count: int,
    generator: torch.Generator | None = None,
    device: torch.device | str | None = None,
    process_group: Any = None,
) -> list[tuple[int, int | None]]:
    """Sample `count` `(r, aux_step_idx)` pairs on rank 0 and broadcast them in ONE collective.

    Uses a single `dist.broadcast` and a single device->host transfer (`tolist()`) for all
    `count` draws, so a training step with `grad_accum` micro-batches pays one host sync
    instead of two per micro-batch. The draws consume `generator` in exactly the same order as
    `count` sequential calls to `sample_depth_distributed`, so resume determinism is unchanged.
    """
    if count < 1:
        raise ValueError(f"count must be >= 1, got {count}")
    is_dist = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank(process_group) if is_dist else 0

    pairs: list[tuple[int, int]] = [(0, -1)] * count
    if rank == 0:
        pairs = [_sample_one_on_rank0(config, generator) for _ in range(count)]

    if is_dist:
        bcast_device = _resolve_broadcast_device(device, process_group)
        payload = torch.tensor(pairs, dtype=torch.int64, device=bcast_device)
        src_rank = dist.get_global_rank(process_group, 0) if process_group is not None else 0
        dist.broadcast(payload, src=src_rank, group=process_group)
        pairs = [(int(r), int(a)) for r, a in payload.tolist()]  # single host sync

    return [(r, (None if a < 0 else a)) for r, a in pairs]


def sample_depth_distributed(
    config: LoopedTransformerConfig,
    generator: torch.Generator | None = None,
    device: torch.device | str | None = None,
    process_group: Any = None,
) -> tuple[int, int | None]:
    """Sample `(r, aux_step_idx)` on rank 0 and broadcast to all distributed ranks.

    Guarantees every rank executes the exact same loop depth `r` (preventing NCCL deadlocks).
    """
    return sample_depths_distributed(
        config, 1, generator=generator, device=device, process_group=process_group
    )[0]


def sample_depth(
    config: LoopedTransformerConfig,
    generator: torch.Generator | None = None,
    device: torch.device | str | None = None,
    process_group: Any = None,
) -> int:
    """Convenience wrapper returning only the synchronized recurrence depth `r`."""
    r, _ = sample_depth_distributed(
        config=config,
        generator=generator,
        device=device,
        process_group=process_group,
    )
    return r
