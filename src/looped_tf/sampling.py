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
            return torch.device(device)
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


def sample_depth_distributed(
    config: LoopedTransformerConfig,
    generator: torch.Generator | None = None,
    device: torch.device | str | None = None,
    process_group: Any = None,
) -> tuple[int, int | None]:
    """Sample `(r, aux_step_idx)` on rank 0 and broadcast to all distributed ranks.

    Guarantees every rank executes the exact same loop depth `r` (preventing NCCL deadlocks).
    """
    is_dist = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank(process_group) if is_dist else 0

    r = 0
    aux_idx = -1
    if rank == 0:
        r = sample_lognormal_poisson(
            r_mean=config.r_mean,
            r_sigma=config.r_sigma,
            r_min=config.r_min,
            r_max=config.r_max,
            generator=generator,
        )
        if config.aux_depth_loss_weight > 0.0 and r > 1:
            low = max(0, r - config.k_bptt)
            high = r - 1
            if high > low:
                gen_device = generator.device if generator is not None else torch.device("cpu")
                aux_idx = int(
                    torch.randint(
                        low, high, (), generator=generator, device=gen_device
                    ).item()
                )
            else:
                aux_idx = low

    if is_dist:
        bcast_device = _resolve_broadcast_device(device, process_group)
        payload = torch.tensor([r, aux_idx], dtype=torch.int64, device=bcast_device)
        dist.broadcast(payload, src=0, group=process_group)
        r = int(payload[0].item())
        aux_idx = int(payload[1].item())

    return r, (None if aux_idx < 0 else aux_idx)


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
