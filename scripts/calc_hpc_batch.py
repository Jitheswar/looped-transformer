#!/usr/bin/env python3
"""Analytical VRAM and throughput calculator for 3x NVIDIA A100-80GB FSDP FULL_SHARD training.

Models exact parameter counts on the ``meta`` device (zero memory allocation) for
``PreludeCoreCodaLM`` under:
  - FSDP1 ``FULL_SHARD`` with ``ModuleWrapPolicy({TransformerBlock})``
  - BF16 mixed precision with FP32 master weights, grads, and optimizer states
  - Hybrid Muon + AdamW (or AdamW) optimizer states
  - Triton in-place chunked ``lm_head`` + cross-entropy (``chunk_size=1024``)
  - Core activation checkpointing and truncated BPTT (``k_bptt``)
  - Optional MTP head (``use_mtp``) and auxiliary depth loss (``aux_depth_loss_weight``)
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from looped_tf.config import LoopedTransformerConfig, TrainConfig, load_yaml_config
from looped_tf.model import PreludeCoreCodaLM
from looped_tf.optim import _clean_param_name, _is_muon_param
from looped_tf.telemetry import estimate_tbptt_step_flops

_GIB = float(1024**3)
DEFAULT_TOTAL_DATASET_TOKENS = 2_980_000_271
DEFAULT_A100_BF16_TFLOPS = 312.0


@dataclass
class VRAMBreakdown:
    """Per-GPU peak VRAM breakdown (in GiB) under FSDP FULL_SHARD."""

    params_gb: float
    grads_gb: float
    optim_gb: float
    fsdp_buffers_gb: float
    activations_gb: float
    ce_workspace_gb: float
    runtime_overhead_gb: float
    peak_vram_gb: float
    headroom_gb: float
    total_params: int
    muon_params: int
    adamw_params: int


@dataclass
class BatchSolution:
    """Resolved batch sizing and throughput summary for a model config."""

    config_path: str
    model_params: int
    world_size: int
    micro_batch_size: int
    grad_accum: int
    seq_len: int
    global_batch_tokens: int
    total_steps_3b: int
    vram: VRAMBreakdown
    est_step_tflops: float
    est_step_sec_at_35pct_mfu: float
    est_3b_hours_at_35pct_mfu: float


def _inspect_param_counts(model_cfg: LoopedTransformerConfig) -> tuple[int, int, int, int, int, int]:
    """Return exact `(total, muon, adamw, block, root, largest_2d)` param counts on meta device."""
    with torch.device("meta"):
        model = PreludeCoreCodaLM(model_cfg)
    total_params = model.num_parameters(unique_only=False)
    muon_params = 0
    adamw_params = 0
    largest_2d = 0
    for name, p in model.named_parameters():
        clean_name = _clean_param_name(name)
        shape = tuple(p.shape)
        if _is_muon_param(clean_name, shape):
            muon_params += p.numel()
            largest_2d = max(largest_2d, p.numel())
        else:
            adamw_params += p.numel()
    block_params = sum(p.numel() for p in model.core[0].parameters())
    wrapped_block_params = (
        sum(p.numel() for p in model.prelude.parameters())
        + sum(p.numel() for p in model.core.parameters())
        + sum(p.numel() for p in model.coda.parameters())
        + (
            sum(p.numel() for p in model.mtp_head.block.parameters())
            if model.mtp_head is not None
            else 0
        )
    )
    root_params = total_params - wrapped_block_params
    return total_params, muon_params, adamw_params, block_params, root_params, largest_2d


def estimate_peak_vram(
    model_cfg: LoopedTransformerConfig,
    train_cfg: TrainConfig,
    *,
    micro_batch_size: int | None = None,
    seq_len: int | None = None,
    grad_accum: int | None = None,
    world_size: int = 3,
    gpu_vram_gb: float = 80.0,
    ce_chunk_size: int = 1024,
    no_sync: bool = True,
) -> VRAMBreakdown:
    """Estimate per-GPU peak VRAM in GiB under FSDP FULL_SHARD + BF16 + chunked Triton CE."""
    mb = int(train_cfg.batch_size if micro_batch_size is None else micro_batch_size)
    sl = int(train_cfg.seq_len if seq_len is None else seq_len)
    ga = int(train_cfg.grad_accum if grad_accum is None else grad_accum)
    if world_size < 1:
        raise ValueError(f"world_size must be >= 1, got {world_size}")
    if mb < 1 or sl < 1 or ga < 1:
        raise ValueError(f"micro_batch_size ({mb}), seq_len ({sl}), grad_accum ({ga}) must be >= 1")

    total_p, muon_p, adamw_p, block_p, root_p, largest_2d = _inspect_param_counts(model_cfg)

    # 1. Persistent sharded FP32 master weights, grads, and optimizer states.
    params_b = 4.0 * total_p / world_size
    grads_b = 4.0 * total_p / world_size
    if no_sync and ga > 1 and world_size > 1:
        # FSDP no_sync() retains unsharded BF16 gradient accumulation buffer until sync step.
        grads_b += 2.0 * total_p

    if train_cfg.optimizer == "muon":
        # Muon stores 1x momentum_buffer (4 B/param); AdamW stores exp_avg + exp_avg_sq (8 B/param).
        optim_b = (4.0 * muon_p + 8.0 * adamw_p) / world_size
    else:
        optim_b = 8.0 * total_p / world_size

    # 2. FSDP transient all-gather/reduce-scatter buffers + Muon 2D orthogonalization temp buffer.
    fsdp_buffers_b = (
        2.0 * root_p
        + 4.0 * block_p
        + 2.0 * (root_p + block_p)
        + 4.0 * largest_2d
    )

    # 3. Activations calibrated to PreludeCoreCodaLM CUDA measurements under autocast(bf16).
    d = model_cfg.d_model
    d_kv = model_cfg.n_kv_heads * model_cfg.head_dim
    m = model_cfg.mlp_hidden_dim
    h = model_cfg.n_heads
    bt = mb * sl

    block_bpt = (
        (36.0 if model_cfg.use_qk_norm else 28.0) * d
        + (18.0 if model_cfg.use_qk_norm else 10.0) * d_kv
        + 8.0 * m
        + (8.0 if model_cfg.use_gated_attn else 4.0) * h
    )
    core_block_bpt = block_bpt + 12.0 * d  # SandwichNorm post-RMSNorms in fp32

    has_aux = model_cfg.aux_depth_loss_weight > 0.0
    n_coda_calls = 2 if has_aux else 1
    n_mtp_blocks = 1 if model_cfg.use_mtp else 0
    n_full_blocks = model_cfg.prelude_layers + n_coda_calls * model_cfg.coda_layers + n_mtp_blocks

    k = model_cfg.k_bptt
    if train_cfg.activation_checkpointing:
        core_act_bpt = k * (4.0 * d + model_cfg.core_layers * 2.0 * d) + core_block_bpt
    else:
        core_act_bpt = k * (4.0 * d + model_cfg.core_layers * core_block_bpt)

    n_ce_heads = 1 + int(has_aux) + int(model_cfg.use_mtp)
    misc_act_bpt = 4.0 * d + n_ce_heads * 8.0 * d + (16.0 * d if model_cfg.use_mtp else 0.0)

    # 1.15 factor captures peak live backward gradient tensors alongside saved activations.
    activations_b = bt * (n_full_blocks * block_bpt + core_act_bpt + misc_act_bpt) * 1.15

    # 4. Triton in-place chunked lm_head + CE workspace.
    eff_chunk = min(bt, ce_chunk_size)
    ce_workspace_b = eff_chunk * model_cfg.vocab_size * 2.0 + n_ce_heads * model_cfg.vocab_size * d * 2.0

    # 5. CUDA context, cuBLAS/NCCL/torch.compile buffers, and allocator fragmentation headroom.
    subtotal_b = params_b + grads_b + optim_b + fsdp_buffers_b + activations_b + ce_workspace_b
    runtime_overhead_b = 2.5 * _GIB + 0.12 * subtotal_b
    peak_b = subtotal_b + runtime_overhead_b

    peak_gb = peak_b / _GIB
    return VRAMBreakdown(
        params_gb=params_b / _GIB,
        grads_gb=grads_b / _GIB,
        optim_gb=optim_b / _GIB,
        fsdp_buffers_gb=fsdp_buffers_b / _GIB,
        activations_gb=activations_b / _GIB,
        ce_workspace_gb=ce_workspace_b / _GIB,
        runtime_overhead_gb=runtime_overhead_b / _GIB,
        peak_vram_gb=peak_gb,
        headroom_gb=gpu_vram_gb - peak_gb,
        total_params=total_p,
        muon_params=muon_p,
        adamw_params=adamw_p,
    )


def _estimate_mtp_step_flops(
    model_cfg: LoopedTransformerConfig,
    batch_size: int,
    seq_len: int,
) -> int:
    """Analytical forward + backward FLOPs (3x forward) of MTPHead + lm_head on ``seq_len - 1`` tokens."""
    if not model_cfg.use_mtp or seq_len <= 1:
        return 0
    b, t, d = batch_size, seq_len - 1, model_cfg.d_model
    h_dim = model_cfg.head_dim
    kv_dim = model_cfg.n_kv_heads * h_dim
    proj_flops = 2 * b * t * (2 * d) * d
    block_flops = (
        2 * b * t * d * (d + 2 * kv_dim)
        + 2 * b * t * d * d
        + 4 * b * model_cfg.n_heads * t * t * h_dim
        + (2 * b * t * d * model_cfg.n_heads if model_cfg.use_gated_attn else 0)
        + 6 * b * t * d * model_cfg.mlp_hidden_dim
    )
    lm_head_flops = 2 * b * t * d * model_cfg.vocab_size
    return int(3 * (proj_flops + block_flops + lm_head_flops))


def _estimate_step_tflops(
    model_cfg: LoopedTransformerConfig,
    *,
    micro_batch_size: int,
    grad_accum: int,
    seq_len: int,
    world_size: int,
) -> float:
    """Analytical global step TFLOPs at mean recurrence depth ``r_mean``."""
    with torch.device("meta"):
        model = PreludeCoreCodaLM(model_cfg)
    r = max(1, int(round(model_cfg.r_mean)))
    has_aux = model_cfg.aux_depth_loss_weight > 0.0 and r > 1
    micro_flops = estimate_tbptt_step_flops(
        model=model,
        batch_size=micro_batch_size,
        seq_len=seq_len,
        num_steps=r,
        k_bptt=model_cfg.k_bptt,
        has_aux=has_aux,
    )
    mtp_flops = _estimate_mtp_step_flops(
        model_cfg,
        batch_size=micro_batch_size,
        seq_len=seq_len,
    )
    total_flops = (micro_flops + mtp_flops) * grad_accum * world_size
    return float(total_flops) / 1.0e12


def solve_optimal_batch(
    config_path: str | Path,
    model_cfg: LoopedTransformerConfig,
    train_cfg: TrainConfig,
    *,
    world_size: int = 3,
    gpu_vram_gb: float = 80.0,
    target_vram_gb: float = 65.0,
    target_tokens_per_step: int = 524_288,
    seq_len: int | None = None,
    total_dataset_tokens: int = DEFAULT_TOTAL_DATASET_TOKENS,
    assumed_mfu: float = 0.35,
    peak_tflops_per_gpu: float = DEFAULT_A100_BF16_TFLOPS,
) -> BatchSolution:
    """Find largest power-of-2 micro_batch_size fitting under ``target_vram_gb`` and closest grad_accum."""
    eff_seq_len = int(train_cfg.seq_len if seq_len is None else seq_len)
    best_mb = 1
    for exp in range(0, 10):
        candidate_mb = 1 << exp
        # Probe grad_accum=2 if needed so no_sync buffer is included conservatively.
        probe_ga = max(1, round(target_tokens_per_step / (world_size * candidate_mb * eff_seq_len)))
        est = estimate_peak_vram(
            model_cfg,
            train_cfg,
            micro_batch_size=candidate_mb,
            seq_len=eff_seq_len,
            grad_accum=probe_ga,
            world_size=world_size,
            gpu_vram_gb=gpu_vram_gb,
        )
        if est.peak_vram_gb <= target_vram_gb:
            best_mb = candidate_mb
        else:
            break

    ga = max(1, round(target_tokens_per_step / (world_size * best_mb * eff_seq_len)))
    vram = estimate_peak_vram(
        model_cfg,
        train_cfg,
        micro_batch_size=best_mb,
        seq_len=eff_seq_len,
        grad_accum=ga,
        world_size=world_size,
        gpu_vram_gb=gpu_vram_gb,
    )
    # If adding the no_sync buffer pushed VRAM over target_vram_gb, step down one power of 2.
    while vram.peak_vram_gb > target_vram_gb and best_mb > 1:
        best_mb //= 2
        ga = max(1, round(target_tokens_per_step / (world_size * best_mb * eff_seq_len)))
        vram = estimate_peak_vram(
            model_cfg,
            train_cfg,
            micro_batch_size=best_mb,
            seq_len=eff_seq_len,
            grad_accum=ga,
            world_size=world_size,
            gpu_vram_gb=gpu_vram_gb,
        )

    gbt = world_size * best_mb * ga * eff_seq_len
    total_steps_3b = math.ceil(total_dataset_tokens / gbt)
    step_tflops = _estimate_step_tflops(
        model_cfg,
        micro_batch_size=best_mb,
        grad_accum=ga,
        seq_len=eff_seq_len,
        world_size=world_size,
    )
    achieved_tflops = peak_tflops_per_gpu * world_size * assumed_mfu
    step_sec = step_tflops / max(1.0e-6, achieved_tflops)
    hours_3b = (step_sec * total_steps_3b) / 3600.0

    return BatchSolution(
        config_path=str(config_path),
        model_params=vram.total_params,
        world_size=world_size,
        micro_batch_size=best_mb,
        grad_accum=ga,
        seq_len=eff_seq_len,
        global_batch_tokens=gbt,
        total_steps_3b=total_steps_3b,
        vram=vram,
        est_step_tflops=step_tflops,
        est_step_sec_at_35pct_mfu=step_sec,
        est_3b_hours_at_35pct_mfu=hours_3b,
    )


def analyze_config(
    config_path: str | Path,
    *,
    world_size: int = 3,
    gpu_vram_gb: float = 80.0,
    total_dataset_tokens: int = DEFAULT_TOTAL_DATASET_TOKENS,
    assumed_mfu: float = 0.35,
    peak_tflops_per_gpu: float = DEFAULT_A100_BF16_TFLOPS,
) -> BatchSolution:
    """Evaluate the *configured* batch/seq settings in ``config_path`` on ``world_size`` GPUs."""
    path = Path(config_path)
    model_cfg, train_cfg = load_yaml_config(path)
    vram = estimate_peak_vram(
        model_cfg,
        train_cfg,
        world_size=world_size,
        gpu_vram_gb=gpu_vram_gb,
    )
    mb = train_cfg.micro_batch_size
    ga = train_cfg.grad_accum
    sl = train_cfg.seq_len
    gbt = world_size * mb * ga * sl
    total_steps_3b = math.ceil(total_dataset_tokens / gbt)
    step_tflops = _estimate_step_tflops(
        model_cfg,
        micro_batch_size=mb,
        grad_accum=ga,
        seq_len=sl,
        world_size=world_size,
    )
    achieved_tflops = peak_tflops_per_gpu * world_size * assumed_mfu
    step_sec = step_tflops / max(1.0e-6, achieved_tflops)
    hours_3b = (step_sec * total_steps_3b) / 3600.0
    return BatchSolution(
        config_path=str(config_path),
        model_params=vram.total_params,
        world_size=world_size,
        micro_batch_size=mb,
        grad_accum=ga,
        seq_len=sl,
        global_batch_tokens=gbt,
        total_steps_3b=total_steps_3b,
        vram=vram,
        est_step_tflops=step_tflops,
        est_step_sec_at_35pct_mfu=step_sec,
        est_3b_hours_at_35pct_mfu=hours_3b,
    )


def _format_table(solutions: list[BatchSolution]) -> str:
    headers = [
        "Config",
        "Params",
        "mb",
        "ga",
        "seq",
        "Global Tok/Step",
        "Steps (3B)",
        "Peak VRAM",
        "Headroom",
        "~Hrs (35% MFU)",
    ]
    rows = [
        [
            Path(s.config_path).name,
            f"{s.model_params / 1e6:.1f}M",
            str(s.micro_batch_size),
            str(s.grad_accum),
            str(s.seq_len),
            f"{s.global_batch_tokens:,}",
            f"{s.total_steps_3b:,}",
            f"{s.vram.peak_vram_gb:.2f} GB",
            f"{s.vram.headroom_gb:.2f} GB",
            f"{s.est_3b_hours_at_35pct_mfu:.1f}h",
        ]
        for s in solutions
    ]
    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]
    sep = " | "
    line = sep.join(h.ljust(widths[i]) for i, h in enumerate(headers))
    divider = "-+-".join("-" * w for w in widths)
    body = [sep.join(r[i].ljust(widths[i]) for i in range(len(headers))) for r in rows]
    parts = [line, divider, *body, ""]
    for s in solutions:
        v = s.vram
        parts.append(
            f"[{Path(s.config_path).name}] params={v.params_gb:.2f}G grads={v.grads_gb:.2f}G "
            f"optim={v.optim_gb:.2f}G fsdp_buf={v.fsdp_buffers_gb:.2f}G act={v.activations_gb:.2f}G "
            f"ce={v.ce_workspace_gb:.2f}G overhead={v.runtime_overhead_gb:.2f}G "
            f"=> peak={v.peak_vram_gb:.2f}G (free={v.headroom_gb:.2f}G)"
        )
    return "\n".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analytical VRAM & batch sizing calculator for 3x A100-80GB."
    )
    parser.add_argument(
        "--config",
        type=str,
        action="append",
        default=None,
        help="YAML config path(s) to analyze (defaults to pilot_150m.yaml and prod_1b.yaml).",
    )
    parser.add_argument("--world-size", type=int, default=3)
    parser.add_argument("--gpu-vram-gb", type=float, default=80.0)
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    configs = args.config or [
        str(repo_root / "configs" / "pilot_150m.yaml"),
        str(repo_root / "configs" / "prod_1b.yaml"),
    ]
    solutions = [
        analyze_config(c, world_size=args.world_size, gpu_vram_gb=args.gpu_vram_gb)
        for c in configs
    ]
    if args.json:
        payload: list[dict[str, Any]] = [asdict(s) for s in solutions]
        print(json.dumps(payload, indent=2))
    else:
        print(_format_table(solutions))


if __name__ == "__main__":
    main()
