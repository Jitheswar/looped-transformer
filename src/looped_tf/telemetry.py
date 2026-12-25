"""Training metrics, MFU estimation, multi-depth validation, and contraction health diagnostics."""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
from pathlib import Path
from typing import Any, Callable, Sequence

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.nn.parallel import DistributedDataParallel as DDP

from .halting import compute_step_kl
from .model import PreludeCoreCodaLM

logger = logging.getLogger("looped_tf.telemetry")

# Approximate dense BF16/FP16 Tensor Core peak TFLOPs for common GPUs.
_GPU_PEAK_TFLOPS: tuple[tuple[str, float], ...] = (
    ("B200", 2250.0),
    ("H200", 989.0),
    ("H100", 989.0),
    ("L40S", 362.0),
    ("L40", 181.0),
    ("A100", 312.0),
    ("RTX 5090", 419.0),
    ("RTX 4090", 330.0),
    ("RTX 3090", 142.0),
    ("RTX 3080", 119.0),
    ("RTX 3050", 24.0),
    ("A10G", 125.0),
    ("A10", 125.0),
    ("L4", 121.0),
    ("T4", 65.0),
)


def estimate_peak_tflops(device: torch.device, override_tflops: float | None = None) -> float:
    """Return theoretical BF16 peak TFLOPs for MFU calculation (0.0 on CPU)."""
    if override_tflops is not None:
        return float(override_tflops)
    if device.type != "cuda" or not torch.cuda.is_available():
        return 0.0
    name = torch.cuda.get_device_name(device).upper()
    for token, tflops in _GPU_PEAK_TFLOPS:
        if token.upper() in name:
            return tflops
    return 100.0


def estimate_tbptt_step_flops(
    model: PreludeCoreCodaLM,
    batch_size: int,
    seq_len: int,
    num_steps: int,
    k_bptt: int,
    has_aux: bool = False,
) -> int:
    """Analytical forward + truncated-BPTT backward FLOPs for one micro-batch."""
    fwd_flops = model.estimate_flops(batch_size=batch_size, seq_len=seq_len, num_steps=num_steps)
    bwd_steps = min(num_steps, k_bptt)
    # Backward pass is ~2x the forward FLOPs of the retained autograd graph.
    bwd_flops = 2 * model.estimate_flops(batch_size=batch_size, seq_len=seq_len, num_steps=bwd_steps)
    aux_flops = 0
    if has_aux:
        aux_flops = 3 * model.estimate_flops(batch_size=batch_size, seq_len=seq_len, num_steps=1)
    return int(fwd_flops + bwd_flops + aux_flops)


def check_contraction_health(
    contraction_norms: Sequence[float],
    collapse_threshold: float = 1.0e-4,
    collapse_step: int = 3,
    divergence_start_step: int = 16,
) -> list[str]:
    """Check recurrent state deltas `||s_k - s_{k-1}||_2` for collapse or divergence.

    - Emits `CONTRACTION_COLLAPSE` if any step `k <= collapse_step` has delta `< collapse_threshold`.
    - Emits `CONTRACTION_DIVERGENCE` if steps past `divergence_start_step` grow monotonically.
    - Emits `CONTRACTION_NONFINITE` if any norm is NaN or Inf.
    """
    warnings: list[str] = []
    if not contraction_norms:
        return warnings

    for idx, val in enumerate(contraction_norms, start=1):
        if not math.isfinite(val):
            msg = f"CONTRACTION_NONFINITE: ||s_{idx} - s_{idx-1}||_2 is {val}"
            logger.warning(msg)
            warnings.append(msg)
            return warnings

    early = contraction_norms[:collapse_step]
    if len(contraction_norms) >= collapse_step and min(early) < collapse_threshold:
        min_idx = early.index(min(early)) + 1
        msg = (
            f"CONTRACTION_COLLAPSE: ||s_{min_idx} - s_{min_idx - 1}||_2 = {min(early):.3e} "
            f"< {collapse_threshold:.1e} by step {collapse_step} (early identity-map degeneration)"
        )
        logger.warning(msg)
        warnings.append(msg)

    # Tail starting at 1-indexed `divergence_start_step` (e.g., steps 16..32).
    if len(contraction_norms) > divergence_start_step:
        tail = contraction_norms[divergence_start_step - 1 :]
        if len(tail) >= 2 and all(tail[i + 1] > tail[i] for i in range(len(tail) - 1)):
            msg = (
                f"CONTRACTION_DIVERGENCE: ||s_k - s_{{k-1}}||_2 grew monotonically "
                f"from step {divergence_start_step} ({tail[0]:.4e}) to step {len(contraction_norms)} "
                f"({tail[-1]:.4e})"
            )
            logger.warning(msg)
            warnings.append(msg)

    return warnings


def _unwrap_model(model: nn.Module) -> PreludeCoreCodaLM:
    if isinstance(model, DDP):
        assert isinstance(model.module, PreludeCoreCodaLM)
        return model.module
    if isinstance(model, FSDP):
        assert isinstance(model._fsdp_wrapped_module, PreludeCoreCodaLM)
        return model._fsdp_wrapped_module
    assert isinstance(model, PreludeCoreCodaLM)
    return model


@torch.no_grad()
def evaluate_contraction_and_depths(
    model: nn.Module,
    val_batches: Sequence[tuple[Tensor, Tensor]],
    depths: Sequence[int] = (4, 8, 16, 32),
    device: torch.device | str = "cpu",
    amp_dtype: torch.dtype = torch.float32,
    use_amp: bool = False,
    seed: int = 1234,
    world_size: int = 1,
    max_diag_steps: int = 32,
    collapse_threshold: float = 1.0e-4,
) -> dict[str, Any]:
    """Run lightweight multi-depth validation and contraction diagnostics across steps `1..max_r`.

    Safe for single-GPU/CPU, DDP, and FSDP-wrapped models.
    """
    if not val_batches:
        raise ValueError("val_batches must be non-empty")

    dev = torch.device(device)
    base_model = _unwrap_model(model)
    sorted_depths = sorted(set(int(d) for d in depths))
    max_r = max(max(sorted_depths), int(max_diag_steps))
    depth_set = set(sorted_depths)
    vocab_size = base_model.config.vocab_size

    was_training = model.training
    model.eval()

    loss_sums = {r: 0.0 for r in sorted_depths}
    delta_sums = [0.0 for _ in range(max_r)]
    kl_sums = [0.0 for _ in range(max_r)]
    num_batches = len(val_batches)

    state_gen = torch.Generator(device=dev).manual_seed(seed)

    try:
        with contextlib.ExitStack() as stack:
            if isinstance(model, FSDP):
                # Unshard root-level params (tok_emb, adapter, final_norm, lm_head) only;
                # TransformerBlock child FSDP units execute their own sharded forwards.
                stack.enter_context(FSDP.summon_full_params(model, writeback=False, recurse=False))

            for input_ids, labels in val_batches:
                x = input_ids.to(device=dev, dtype=torch.long, non_blocking=(dev.type == "cuda"))
                y = labels.to(device=dev, dtype=torch.long, non_blocking=(dev.type == "cuda"))

                with torch.amp.autocast(dev.type, dtype=amp_dtype, enabled=use_amp):
                    e = base_model.run_prelude(x)
                    s_prev = base_model.init_recurrent_state(e, generator=state_gen)
                    loop_state = base_model.init_loop_state(e)
                    prev_logits = base_model.run_coda(s_prev)

                    for step_idx in range(max_r):
                        r = step_idx + 1
                        s_curr, loop_state = base_model.core_step_stateful(
                            s_prev, e, loop_state=loop_state, step_idx=step_idx
                        )
                        delta = float((s_curr.float() - s_prev.float()).norm(dim=-1).mean().item())
                        delta_sums[step_idx] += delta

                        logits_curr = base_model.run_coda(s_curr)
                        kl = float(compute_step_kl(logits_curr, prev_logits).mean().item())
                        kl_sums[step_idx] += kl

                        if r in depth_set:
                            loss_r = float(
                                F.cross_entropy(
                                    logits_curr.float().reshape(-1, vocab_size),
                                    y.reshape(-1),
                                    ignore_index=-100,
                                ).item()
                            )
                            loss_sums[r] += loss_r

                        s_prev = s_curr
                        prev_logits = logits_curr
    finally:
        model.train(was_training)

    is_dist = dist.is_available() and dist.is_initialized() and world_size > 1
    if is_dist:
        payload = torch.tensor(
            [loss_sums[r] for r in sorted_depths] + delta_sums + kl_sums,
            dtype=torch.float64,
            device=torch.device("cpu") if dist.get_backend() == "gloo" else dev,
        )
        dist.all_reduce(payload, op=dist.ReduceOp.SUM)
        payload.div_(float(world_size))
        n_d = len(sorted_depths)
        for i, r in enumerate(sorted_depths):
            loss_sums[r] = float(payload[i].item())
        delta_sums = [float(v) for v in payload[n_d : n_d + max_r].tolist()]
        kl_sums = [float(v) for v in payload[n_d + max_r :].tolist()]

    contraction_norms = [d / num_batches for d in delta_sums]
    adj_kl = [k / num_batches for k in kl_sums]
    warnings = check_contraction_health(
        contraction_norms,
        collapse_threshold=collapse_threshold,
    )

    metrics: dict[str, Any] = {}
    for r in sorted_depths:
        val_loss = loss_sums[r] / num_batches
        val_ppl = math.exp(min(20.0, val_loss))
        metrics[f"val_loss_r{r}"] = val_loss
        metrics[f"val_ppl_r{r}"] = val_ppl

    metrics["contraction_norms"] = contraction_norms
    metrics["adj_kl"] = adj_kl
    metrics["warnings"] = warnings
    return metrics


class TelemetryLogger:
    """JSONL metrics writer with optional console output and WandB-compatible dict hooks."""

    def __init__(
        self,
        output_dir: str | Path,
        is_main: bool = True,
        hooks: Sequence[Callable[[dict[str, Any]], None]] | None = None,
        console: bool = True,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.is_main = is_main
        self.hooks: list[Callable[[dict[str, Any]], None]] = list(hooks or [])
        self.console = console
        self.metrics_path = self.output_dir / "metrics.jsonl"
        self._fp = None
        if self.is_main:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            self._fp = self.metrics_path.open("a", encoding="utf-8")

    def _emit(self, record: dict[str, Any]) -> None:
        if not self.is_main:
            return
        if self._fp is not None:
            self._fp.write(json.dumps(record) + "\n")
            self._fp.flush()
        for hook in self.hooks:
            hook(record)

    def log_train_step(
        self,
        step: int,
        loss: float,
        loss_main: float,
        loss_aux: float | None,
        r: int,
        lr: float,
        grad_norm: float,
        tokens_per_sec: float,
        mfu: float,
        max_steps: int | None = None,
    ) -> dict[str, Any]:
        record: dict[str, Any] = {
            "type": "train",
            "step": int(step),
            "r": int(r),
            "loss": float(loss),
            "loss_main": float(loss_main),
            "loss_aux": float(loss_aux) if loss_aux is not None else None,
            "lr": float(lr),
            "grad_norm": float(grad_norm),
            "tokens_per_sec": float(tokens_per_sec),
            "mfu": float(mfu),
        }
        self._emit(record)
        if self.console and self.is_main:
            step_str = f"{step:4d}/{max_steps}" if max_steps is not None else f"{step:4d}"
            aux_str = f"{loss_aux:.4f}" if loss_aux is not None else "n/a"
            print(
                f"step {step_str} | r={r:2d} | "
                f"loss={loss:.4f} (main={loss_main:.4f}, aux={aux_str}) | "
                f"gnorm={grad_norm:.3f} | lr={lr:.2e} | "
                f"{tokens_per_sec:,.0f} tok/s | MFU={mfu * 100:.1f}%"
            )
        return record

    def log_eval(self, step: int, eval_metrics: dict[str, Any]) -> dict[str, Any]:
        record: dict[str, Any] = {"type": "eval", "step": int(step), **eval_metrics}
        self._emit(record)
        if self.console and self.is_main:
            ppl_parts = [
                f"r{k[8:]}={v:.2f}"
                for k, v in eval_metrics.items()
                if k.startswith("val_ppl_r")
            ]
            norms = eval_metrics.get("contraction_norms", [])
            norm_summary = ""
            if norms:
                mid = min(15, len(norms) - 1)
                norm_summary = f" | ||ds|| k1={norms[0]:.3e}, k{mid+1}={norms[mid]:.3e}, k{len(norms)}={norms[-1]:.3e}"
            print(f"[eval step {step:4d}] ppl: {', '.join(ppl_parts)}{norm_summary}")
            for w in eval_metrics.get("warnings", []):
                print(f"[WARN step {step:4d}] {w}")
        return record

    def flush(self) -> None:
        if self._fp is not None:
            self._fp.flush()
            os.fsync(self._fp.fileno())

    def close(self) -> None:
        if self._fp is not None:
            self.flush()
            self._fp.close()
            self._fp = None

    def __enter__(self) -> TelemetryLogger:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
