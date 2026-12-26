"""Training metrics, MFU estimation, multi-depth validation, and contraction health diagnostics."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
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
        # The auxiliary loss only adds one extra Coda + lm_head pass (fwd + 2x bwd) on an
        # intermediate Core state. Prelude and Core steps are already counted above; charging
        # a whole extra model pass here over-counted MFU by several percent.
        aux_flops = 3 * _coda_head_flops(model, batch_size=batch_size, seq_len=seq_len)
    return int(fwd_flops + bwd_flops + aux_flops)


def _coda_head_flops(model: PreludeCoreCodaLM, batch_size: int, seq_len: int) -> int:
    """Forward FLOPs of the Coda stack plus `lm_head` (mirrors `PreludeCoreCodaLM.estimate_flops`)."""
    cfg = model.config
    # est(num_steps=0) = (prelude + coda) block FLOPs + lm_head; est(1)-est(0) is one Core step.
    # Isolate the per-block FLOPs from a depth-only difference so this stays consistent with
    # `estimate_flops` without duplicating its per-layer formula.
    total_layers = cfg.prelude_layers + cfg.coda_layers
    f0 = model.estimate_flops(batch_size=batch_size, seq_len=seq_len, num_steps=0)
    lm_head = 2 * batch_size * seq_len * cfg.d_model * cfg.vocab_size
    if total_layers == 0:
        return int(lm_head)
    block = (f0 - lm_head) / total_layers
    return int(cfg.coda_layers * block + lm_head)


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


def sanitize_json_value(value: Any) -> Any:
    """Recursively convert non-finite floats to strings so JSONL stays strict RFC 8259 JSON."""
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        if math.isnan(value):
            return "nan"
        return "inf" if value > 0 else "-inf"
    if isinstance(value, dict):
        return {k: sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_json_value(v) for v in value]
    return value


@dataclass
class StepHealth:
    """Decision returned by ``NonFiniteTracker.check_step``."""

    skip: bool = False
    fatal: bool = False
    alerts: list[dict[str, Any]] = field(default_factory=list)


class NonFiniteTracker:
    """Guard training loops against NaN/Inf loss, non-finite gradients, and grad-norm spikes.

    Designed for zero extra GPU sync when callers pass Python floats already materialized
    (e.g., ``grad_norm`` returned by ``clip_grad_norm_``). Pass ``is_dist=True`` only when
    checking a local per-rank value such as an unreduced loss so all ranks agree to skip.
    """

    def __init__(
        self,
        max_consecutive_nonfinite: int = 5,
        grad_norm_spike_threshold: float | None = 100.0,
        spike_ema_factor: float = 10.0,
        spike_ema_decay: float = 0.98,
        spike_min_warmup_steps: int = 20,
    ) -> None:
        if max_consecutive_nonfinite < 1:
            raise ValueError("max_consecutive_nonfinite must be >= 1")
        self.max_consecutive_nonfinite = int(max_consecutive_nonfinite)
        self.grad_norm_spike_threshold = grad_norm_spike_threshold
        self.spike_ema_factor = float(spike_ema_factor)
        self.spike_ema_decay = float(spike_ema_decay)
        self.spike_min_warmup_steps = int(spike_min_warmup_steps)

        self.consecutive_nonfinite: int = 0
        self.total_skipped_steps: int = 0
        self.total_grad_spikes: int = 0
        self._gnorm_ema: float | None = None
        self._finite_gnorm_count: int = 0

    def check_step(
        self,
        *,
        step: int,
        loss: float | None = None,
        grad_norm: float | None = None,
        is_dist: bool = False,
        device: torch.device | str = "cpu",
    ) -> StepHealth:
        alerts: list[dict[str, Any]] = []
        local_nonfinite = False

        if loss is not None and not math.isfinite(loss):
            local_nonfinite = True
            msg = f"NONFINITE_LOSS: step={step} loss={loss}"
            logger.warning(msg)
            alerts.append(
                {
                    "kind": "NONFINITE_LOSS",
                    "step": int(step),
                    "message": msg,
                    "value": sanitize_json_value(float(loss)),
                }
            )

        if grad_norm is not None and not math.isfinite(grad_norm):
            local_nonfinite = True
            msg = f"NONFINITE_GRAD_NORM: step={step} grad_norm={grad_norm}"
            logger.warning(msg)
            alerts.append(
                {
                    "kind": "NONFINITE_GRAD_NORM",
                    "step": int(step),
                    "message": msg,
                    "value": sanitize_json_value(float(grad_norm)),
                }
            )

        skip = local_nonfinite
        if is_dist and dist.is_available() and dist.is_initialized():
            comm_dev = torch.device("cpu") if dist.get_backend() == "gloo" else torch.device(device)
            flag_t = torch.tensor([1 if local_nonfinite else 0], dtype=torch.int32, device=comm_dev)
            dist.all_reduce(flag_t, op=dist.ReduceOp.MAX)
            skip = int(flag_t.item()) > 0
            if skip and not local_nonfinite:
                msg = f"NONFINITE_PEER_RANK: step={step} skipped due to non-finite value on peer rank"
                logger.warning(msg)
                alerts.append(
                    {
                        "kind": "NONFINITE_PEER_RANK",
                        "step": int(step),
                        "message": msg,
                    }
                )

        if skip:
            self.consecutive_nonfinite += 1
            self.total_skipped_steps += 1
            fatal = self.consecutive_nonfinite >= self.max_consecutive_nonfinite
            if fatal:
                msg = (
                    f"NONFINITE_ABORT: {self.consecutive_nonfinite} consecutive non-finite steps "
                    f"(limit={self.max_consecutive_nonfinite}) at step {step}"
                )
                logger.error(msg)
                alerts.append(
                    {
                        "kind": "NONFINITE_ABORT",
                        "step": int(step),
                        "message": msg,
                        "consecutive_nonfinite": self.consecutive_nonfinite,
                    }
                )
            return StepHealth(skip=True, fatal=fatal, alerts=alerts)

        self.consecutive_nonfinite = 0

        if grad_norm is not None:
            gn = float(grad_norm)
            abs_spike = (
                self.grad_norm_spike_threshold is not None
                and gn > self.grad_norm_spike_threshold
            )
            rel_spike = (
                self._gnorm_ema is not None
                and self._finite_gnorm_count >= self.spike_min_warmup_steps
                and self._gnorm_ema > 0.0
                and gn > self.spike_ema_factor * self._gnorm_ema
            )
            if abs_spike or rel_spike:
                self.total_grad_spikes += 1
                ema_val = self._gnorm_ema
                msg = (
                    f"GRAD_NORM_SPIKE: step={step} grad_norm={gn:.4g}"
                    + (f" (ema={ema_val:.4g})" if ema_val is not None else "")
                )
                logger.warning(msg)
                alerts.append(
                    {
                        "kind": "GRAD_NORM_SPIKE",
                        "step": int(step),
                        "message": msg,
                        "grad_norm": gn,
                        "grad_norm_ema": ema_val,
                    }
                )
            if self._gnorm_ema is None:
                self._gnorm_ema = gn
            else:
                # Cap extreme spike influence so a single burst does not mask the next spike.
                capped = min(gn, self.spike_ema_factor * self._gnorm_ema) if self._gnorm_ema > 0 else gn
                self._gnorm_ema = self.spike_ema_decay * self._gnorm_ema + (1.0 - self.spike_ema_decay) * capped
            self._finite_gnorm_count += 1

        return StepHealth(skip=False, fatal=False, alerts=alerts)


def _unwrap_model(model: nn.Module) -> PreludeCoreCodaLM:
    if isinstance(model, DDP):
        assert isinstance(model.module, PreludeCoreCodaLM)
        return model.module
    if isinstance(model, FSDP):
        assert isinstance(model._fsdp_wrapped_module, PreludeCoreCodaLM)
        return model._fsdp_wrapped_module
    assert isinstance(model, PreludeCoreCodaLM)
    return model


@torch.compiler.disable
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
    eval_chunk_size: int = 512,
) -> dict[str, Any]:
    """Run lightweight multi-depth validation and contraction diagnostics across steps `1..max_r`.

    Safe for single-GPU/CPU, DDP, and FSDP-wrapped models (including compiled FSDP + bf16).
    Uses chunked `lm_head` projection so full `[B, T, V]` float32 logits are never materialized.
    """
    if not val_batches:
        raise ValueError("val_batches must be non-empty")

    dev = torch.device(device)
    base_model = _unwrap_model(model)
    sorted_depths = sorted(set(int(d) for d in depths))
    max_r = max(max(sorted_depths), int(max_diag_steps))
    depth_set = set(sorted_depths)
    chunk_size = max(1, int(eval_chunk_size))

    was_training = model.training
    model.eval()

    loss_sums = {r: 0.0 for r in sorted_depths}
    delta_sums = [0.0 for _ in range(max_r)]
    kl_sums = [0.0 for _ in range(max_r)]
    num_batches = len(val_batches)

    state_gen = torch.Generator(device=dev).manual_seed(seed)

    try:
        with contextlib.ExitStack() as stack:
            if hasattr(torch, "compiler") and hasattr(torch.compiler, "set_stance"):
                stack.enter_context(torch.compiler.set_stance("force_eager"))
            if isinstance(model, FSDP):
                # Unshard root-level params (tok_emb, adapter, final_norm, lm_head) only;
                # TransformerBlock child FSDP units execute their own sharded forwards.
                stack.enter_context(FSDP.summon_full_params(model, writeback=False, recurse=False))

            for input_ids, labels in val_batches:
                x = input_ids.to(device=dev, dtype=torch.long, non_blocking=(dev.type == "cuda"))
                y = labels.to(device=dev, dtype=torch.long, non_blocking=(dev.type == "cuda"))
                y_1d = y.reshape(-1)
                valid_tokens = int((y_1d != -100).sum().item())

                with torch.amp.autocast(dev.type, dtype=amp_dtype, enabled=use_amp):
                    e = base_model.run_prelude(x)
                    s_prev = base_model.init_recurrent_state(e, generator=state_gen)
                    loop_state = base_model.init_loop_state(e)
                    h_prev = base_model.final_norm(base_model.run_coda_hidden(s_prev))

                    for step_idx in range(max_r):
                        r = step_idx + 1
                        s_curr, loop_state = base_model.core_step_stateful(
                            s_prev, e, loop_state=loop_state, step_idx=step_idx
                        )
                        delta = float((s_curr.float() - s_prev.float()).norm(dim=-1).mean().item())
                        delta_sums[step_idx] += delta

                        h_curr = base_model.final_norm(base_model.run_coda_hidden(s_curr))
                        h_curr_2d = h_curr.reshape(-1, h_curr.shape[-1])
                        h_prev_2d = h_prev.reshape(-1, h_prev.shape[-1])
                        n_tokens = int(h_curr_2d.shape[0])

                        need_loss = r in depth_set
                        kl_sum_t = torch.zeros((), device=dev, dtype=torch.float64)
                        ce_sum_t = (
                            torch.zeros((), device=dev, dtype=torch.float64) if need_loss else None
                        )
                        for start in range(0, n_tokens, chunk_size):
                            end = min(start + chunk_size, n_tokens)
                            logits_c = base_model.lm_head(h_curr_2d[start:end])
                            logits_p = base_model.lm_head(h_prev_2d[start:end])
                            kl_sum_t += compute_step_kl(logits_c, logits_p).to(torch.float64).sum()
                            del logits_p
                            if need_loss and ce_sum_t is not None:
                                ce_sum_t += F.cross_entropy(
                                    logits_c.float(),
                                    y_1d[start:end],
                                    ignore_index=-100,
                                    reduction="sum",
                                ).to(torch.float64)
                            del logits_c

                        kl_sums[step_idx] += float(kl_sum_t.item()) / max(1, n_tokens)
                        if need_loss and ce_sum_t is not None:
                            loss_r = (
                                float(ce_sum_t.item()) / valid_tokens
                                if valid_tokens > 0
                                else float("nan")
                            )
                            loss_sums[r] += loss_r

                        s_prev = s_curr
                        h_prev = h_curr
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
        val_ppl = (
            float("nan")
            if math.isnan(val_loss)
            else (
                float("inf")
                if math.isinf(val_loss) and val_loss > 0
                else math.exp(min(20.0, val_loss))
            )
        )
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
        try:
            line = json.dumps(record, allow_nan=False)
        except ValueError:
            line = json.dumps(sanitize_json_value(record), allow_nan=False)
        if self._fp is not None:
            try:
                self._fp.write(line + "\n")
                self._fp.flush()
            except OSError as exc:
                logger.error("Failed writing telemetry to %s: %s", self.metrics_path, exc)
        for hook in self.hooks:
            hook(record)

    def log_alert(
        self,
        step: int,
        kind: str,
        message: str,
        **details: Any,
    ) -> dict[str, Any]:
        """Emit a strict-JSON alert record and fsync immediately for crash post-mortems."""
        record: dict[str, Any] = {
            "type": "alert",
            "step": int(step),
            "kind": str(kind),
            "message": str(message),
            **sanitize_json_value(details),
        }
        self._emit(record)
        self.flush()
        if self.console and self.is_main:
            print(f"[ALERT step {step:4d}] {kind}: {message}")
        return record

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
                f"r{k.removeprefix('val_ppl_r')}={v:.2f}"
                for k, v in eval_metrics.items()
                if k.startswith("val_ppl_r")
            ]
            norms = eval_metrics.get("contraction_norms", [])
            norm_summary = ""
            if norms:
                n_norms = len(norms)
                if n_norms == 1:
                    norm_summary = f" | ||ds|| k1={norms[0]:.3e}"
                else:
                    mid = min(15, n_norms - 1)
                    if mid == n_norms - 1:
                        norm_summary = f" | ||ds|| k1={norms[0]:.3e}, k{n_norms}={norms[-1]:.3e}"
                    else:
                        norm_summary = (
                            f" | ||ds|| k1={norms[0]:.3e}, "
                            f"k{mid + 1}={norms[mid]:.3e}, k{n_norms}={norms[-1]:.3e}"
                        )
            print(f"[eval step {step:4d}] ppl: {', '.join(ppl_parts)}{norm_summary}")
            for w in eval_metrics.get("warnings", []):
                print(f"[WARN step {step:4d}] {w}")
        return record

    def flush(self) -> None:
        if self._fp is not None:
            try:
                self._fp.flush()
                os.fsync(self._fp.fileno())
            except OSError as exc:
                logger.error("Failed flushing telemetry to %s: %s", self.metrics_path, exc)

    def close(self) -> None:
        if self._fp is not None:
            try:
                self.flush()
            finally:
                self._fp.close()
                self._fp = None

    def __enter__(self) -> TelemetryLogger:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
