#!/usr/bin/env python3
"""DDP / FSDP / single-device training loop with TBPTT, module compile, memmap data, and telemetry."""

from __future__ import annotations

import argparse
import contextlib
import math
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any, Callable

_EARLY_PREEMPT_SIGNAL: int | None = None
_EARLY_PREV_HANDLERS: dict[int, Any] = {}


def _early_preempt_handler(signum: int, _frame: Any) -> None:
    global _EARLY_PREEMPT_SIGNAL
    _EARLY_PREEMPT_SIGNAL = int(signum)


if __name__ == "__main__":
    for _sig in (signal.SIGTERM, getattr(signal, "SIGUSR1", None)):
        if _sig is not None:
            _EARLY_PREV_HANDLERS[_sig] = signal.getsignal(_sig)
            signal.signal(_sig, _early_preempt_handler)

import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullStateDictConfig, MixedPrecision, StateDictType
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp.wrap import ModuleWrapPolicy
from torch.nn.parallel import DistributedDataParallel as DDP

from looped_tf import (
    LoopedTransformerConfig,
    MemmapShardDataset,
    PreemptionSignalHandler,
    PreludeCoreCodaLM,
    TelemetryLogger,
    TrainConfig,
    TransformerBlock,
    estimate_peak_tflops,
    estimate_tbptt_step_flops,
    evaluate_contraction_and_depths,
    find_latest_checkpoint,
    has_split,
    load_training_checkpoint,
    load_yaml_config,
    save_training_checkpoint,
)
from looped_tf.checkpoint import NonFiniteCheckpointError
from looped_tf.optim import build_optimizer, make_adamw_optimizer
from looped_tf.sampling import sample_depths_distributed
from looped_tf.telemetry import NonFiniteTracker
from looped_tf.train_step import tbptt_forward_and_loss


def _get_dtype(name: str, device: torch.device) -> torch.dtype:
    if name == "float16":
        raise ValueError(
            "dtype 'float16' is not supported for training (no GradScaler / loss scaling is wired); "
            "use 'bfloat16' or 'float32'."
        )
    mapping = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported training dtype: {name!r}")
    return mapping[name]


def _make_lr_lambda(warmup_steps: int, max_steps: int, min_lr_ratio: float) -> Callable[[int], float]:
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        if max_steps <= warmup_steps:
            return 1.0
        progress = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
        progress = min(1.0, max(0.0, progress))
        return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * progress))

    return lr_lambda


def build_adamw_optimizer(
    model: torch.nn.Module,
    train_cfg: TrainConfig,
) -> torch.optim.AdamW:
    """Build AdamW with decoupled weight decay (no decay on 1D norm/bias params)."""
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2:
            decay_params.append(p)
        else:
            no_decay_params.append(p)
    groups = [
        {"params": decay_params, "weight_decay": train_cfg.weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return make_adamw_optimizer(
        groups,
        lr=train_cfg.lr,
        betas=(train_cfg.beta1, train_cfg.beta2),
    )


def _init_distributed(strategy: str) -> tuple[bool, int, int, int, torch.device]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if strategy == "single" or world_size <= 1:
        device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
        return False, 0, 1, 0, device

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        backend = "nccl"
    else:
        device = torch.device("cpu")
        backend = "gloo"

    if not dist.is_initialized():
        dist.init_process_group(backend=backend, init_method="env://")
    return True, rank, world_size, local_rank, device


def _make_synthetic_batch(
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    device: torch.device,
    generator: torch.Generator,
    data_tokens: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if data_tokens is not None and data_tokens.numel() >= seq_len + 1:
        max_start = data_tokens.numel() - (seq_len + 1)
        starts = torch.randint(0, max_start + 1, (batch_size,), generator=generator)
        chunks = [data_tokens[int(s) : int(s) + seq_len + 1] for s in starts]
        buf = torch.stack(chunks, dim=0).to(device=device, dtype=torch.long)
    else:
        # Structured synthetic pattern stream so training loss smoothly decreases.
        half = max(1, seq_len // 2)
        prefix = torch.randint(0, vocab_size, (batch_size, half), generator=generator)
        repeat_tail = (prefix + 1) % vocab_size
        buf = torch.cat([prefix, repeat_tail, prefix[:, :1]], dim=1)
        if buf.shape[1] < seq_len + 1:
            pad = torch.randint(
                0, vocab_size, (batch_size, seq_len + 1 - buf.shape[1]), generator=generator
            )
            buf = torch.cat([buf, pad], dim=1)
        buf = buf[:, : seq_len + 1].to(device=device, dtype=torch.long)
    return buf[:, :-1], buf[:, 1:]


def _load_val_batches(
    data_dir: str | None,
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    num_batches: int,
    rank: int,
    world_size: int,
    seed: int,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    if data_dir and has_split(data_dir, "val"):
        val_loader = MemmapShardDataset(
            data_dir=data_dir,
            split="val",
            batch_size=batch_size,
            seq_len=seq_len,
            rank=rank,
            world_size=world_size,
            pin_memory=True,
        )
        return [val_loader.next_batch(device=None) for _ in range(num_batches)]

    val_gen = torch.Generator().manual_seed(seed + 9999 + rank)
    return [
        _make_synthetic_batch(
            batch_size=batch_size,
            seq_len=seq_len,
            vocab_size=vocab_size,
            device=torch.device("cpu"),
            generator=val_gen,
        )
        for _ in range(num_batches)
    ]


def run_training(
    model_cfg: LoopedTransformerConfig,
    train_cfg: TrainConfig,
    output_dir: str | Path,
    data_path: str | None = None,
    resume_from: str | None = None,
    telemetry_hooks: list[Callable[[dict[str, Any]], None]] | None = None,
) -> Path:
    """Execute training loop and return `output_dir`."""
    global _EARLY_PREEMPT_SIGNAL
    if train_cfg.seq_len > model_cfg.max_seq_len:
        raise ValueError(
            f"train_cfg.seq_len ({train_cfg.seq_len}) exceeds model_cfg.max_seq_len "
            f"({model_cfg.max_seq_len})"
        )

    out_dir = Path(output_dir)
    preempt_flag_env = os.environ.get("LOOPED_TF_PREEMPT_FILE")
    preempt_flag_path = Path(preempt_flag_env) if preempt_flag_env else None
    preempt_done_env = os.environ.get("LOOPED_TF_PREEMPT_DONE_FILE")
    preempt_done_path = Path(preempt_done_env) if preempt_done_env else None

    is_dist = False
    try:
      with PreemptionSignalHandler() as preemption:
        if _EARLY_PREEMPT_SIGNAL is not None:
            preemption.preempted = True
            preemption.received_signal = _EARLY_PREEMPT_SIGNAL
            _EARLY_PREEMPT_SIGNAL = None

        def _poll_preempt_flag() -> None:
            if preempt_flag_path is not None and not preemption.preempted:
                if preempt_flag_path.exists():
                    preemption.preempted = True
                    if preemption.received_signal is None:
                        preemption.received_signal = signal.SIGUSR1

        is_dist, rank, world_size, local_rank, device = _init_distributed(
            train_cfg.distributed_strategy
        )
        is_main = rank == 0

        _poll_preempt_flag()
        if preemption.check_preempted(is_dist=is_dist, device=device):
            if is_main:
                print(
                    f"[preemption] Received signal {preemption.received_signal} during startup; "
                    f"exiting cleanly."
                )
            if is_dist:
                dist.barrier()
            if is_main and preempt_done_path is not None:
                preempt_done_path.write_text("ok\n", encoding="utf-8")
            return out_dir

        amp_dtype = _get_dtype(train_cfg.dtype, device)
        use_amp = device.type == "cuda" and amp_dtype in (torch.bfloat16, torch.float16)

        torch.manual_seed(train_cfg.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(train_cfg.seed)

        base_model = PreludeCoreCodaLM(model_cfg).to(device=device)
        orig_shapes = {n: tuple(p.shape) for n, p in base_model.named_parameters()}
        if train_cfg.activation_checkpointing:
            base_model.set_activation_checkpointing(True)
        if train_cfg.compile_model:
            base_model.compile_modules(mode=train_cfg.compile_mode)

        model: torch.nn.Module = base_model
        strategy = train_cfg.distributed_strategy if is_dist else "single"

        if strategy == "ddp":
            ddp_kwargs = {"device_ids": [local_rank]} if device.type == "cuda" else {}
            model = DDP(base_model, **ddp_kwargs)
        elif strategy == "fsdp":
            wrap_policy = ModuleWrapPolicy({TransformerBlock})
            # Keep registered buffers (notably RoPE inv_freq/cos/sin) in fp32 so FSDP does not
            # round frequencies to bf16 and drift rotary angles at long positions.
            mp_policy = MixedPrecision(
                param_dtype=amp_dtype,
                reduce_dtype=amp_dtype,
                buffer_dtype=torch.float32,
            )
            model = FSDP(
                base_model,
                auto_wrap_policy=wrap_policy,
                mixed_precision=mp_policy if use_amp else None,
                device_id=device if device.type == "cuda" else None,
                use_orig_params=True,
            )

        optimizer = build_optimizer(model, train_cfg, orig_shapes=orig_shapes)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=_make_lr_lambda(
                warmup_steps=train_cfg.warmup_steps,
                max_steps=train_cfg.max_steps,
                min_lr_ratio=train_cfg.min_lr_ratio,
            ),
        )

        train_loader: MemmapShardDataset | None = None
        data_tokens: torch.Tensor | None = None
        if train_cfg.data_dir and has_split(train_cfg.data_dir, "train"):
            train_loader = MemmapShardDataset(
                data_dir=train_cfg.data_dir,
                split="train",
                batch_size=train_cfg.batch_size,
                seq_len=train_cfg.seq_len,
                rank=rank,
                world_size=world_size,
                pin_memory=True,
            )
        elif data_path:
            data_tokens = torch.load(data_path, map_location="cpu", weights_only=True).long()

        val_batches: list[tuple[torch.Tensor, torch.Tensor]] = []
        if train_cfg.eval_interval > 0:
            val_batches = _load_val_batches(
                data_dir=train_cfg.data_dir,
                batch_size=train_cfg.batch_size,
                seq_len=train_cfg.seq_len,
                vocab_size=model_cfg.vocab_size,
                num_batches=train_cfg.eval_batches,
                rank=rank,
                world_size=world_size,
                seed=train_cfg.seed,
            )

        data_gen = torch.Generator().manual_seed(train_cfg.seed + rank * 1000)
        # Depth RNG is used only on rank 0 and broadcast before every forward pass.
        depth_gen = torch.Generator().manual_seed(train_cfg.seed + 777)

        peak_tflops = estimate_peak_tflops(device, override_tflops=train_cfg.peak_tflops)
        ckpt_root = out_dir / "checkpoints"
        extra_gens = {"depth_gen": depth_gen, "data_gen": data_gen}

        start_step = 0
        if resume_from:
            resume_target: Path | None = None
            if resume_from in ("auto", "latest"):
                found_str = ""
                if is_main:
                    found = find_latest_checkpoint(ckpt_root)
                    found_str = str(found) if found is not None else ""
                if is_dist:
                    holder = [found_str]
                    dist.broadcast_object_list(holder, src=0)
                    found_str = holder[0]
                if found_str:
                    resume_target = Path(found_str)
                elif resume_from == "latest":
                    raise FileNotFoundError(f"No resumable checkpoint found under {ckpt_root}")
                elif is_main:
                    print(f"No valid checkpoint under {ckpt_root}; starting fresh from step 0.")
            else:
                resume_target = Path(resume_from)

            if resume_target is not None:
                start_step = load_training_checkpoint(
                    checkpoint_path=resume_target,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    dataloader=train_loader,
                    extra_generators=extra_gens,
                )
                if is_main:
                    print(f"Resumed training from {resume_target} at step {start_step}")

        grad_accum = max(1, int(train_cfg.grad_accum))
        if is_main:
            print(
                f"Training PreludeCoreCodaLM ({model_cfg.prelude_layers}-{model_cfg.core_layers}-"
                f"{model_cfg.coda_layers}, D={model_cfg.d_model}, params={base_model.num_parameters():,}) "
                f"| strategy={strategy} | world_size={world_size} | device={device} | dtype={amp_dtype} "
                f"| mb={train_cfg.batch_size} ga={grad_accum} seq={train_cfg.seq_len} "
                f"| k_bptt={model_cfg.k_bptt} | aux_w={model_cfg.aux_depth_loss_weight} "
                f"| compile={train_cfg.compile_model} | start_step={start_step}"
            )

        preempted_stop = False
        preempt_saved = False
        preempt_save_error = ""
        nonfinite_final_save = False
        nan_abort = False
        nan_abort_message = ""
        nan_tracker = NonFiniteTracker(max_consecutive_nonfinite=5, grad_norm_spike_threshold=100.0)
        with TelemetryLogger(out_dir, is_main=is_main, hooks=telemetry_hooks, console=True) as telemetry:
            model.train()
            t_log = time.perf_counter()
            tokens_since_log = 0
            flops_since_log = 0
            last_saved_step: int | None = None
            final_step = start_step

            _poll_preempt_flag()
            if start_step < train_cfg.max_steps and preemption.check_preempted(is_dist=is_dist, device=device):
                if is_main:
                    print(
                        f"[preemption] Received signal {preemption.received_signal} before step {start_step + 1}; "
                        f"stopping cleanly."
                    )
                preempted_stop = True

            for step in range(start_step, train_cfg.max_steps):
                if preempted_stop:
                    break
                current_lr = float(optimizer.param_groups[0]["lr"])
                optimizer.zero_grad(set_to_none=True)

                loss_val_acc: torch.Tensor | None = None
                loss_main_acc: torch.Tensor | None = None
                loss_aux_acc: torch.Tensor | None = None
                last_r = 0

                # Sample all (r, aux_j) pairs for this optimizer step in a single rank-0 broadcast
                # (1 host sync per step instead of 2 per micro-step).
                step_depths = sample_depths_distributed(
                    config=model_cfg,
                    count=grad_accum,
                    generator=depth_gen,
                    device=device,
                )

                for micro_idx in range(grad_accum):
                    if train_loader is not None:
                        input_ids, labels = train_loader.next_batch(device=device)
                    else:
                        input_ids, labels = _make_synthetic_batch(
                            batch_size=train_cfg.batch_size,
                            seq_len=train_cfg.seq_len,
                            vocab_size=model_cfg.vocab_size,
                            device=device,
                            generator=data_gen,
                            data_tokens=data_tokens,
                        )

                    r, aux_j = step_depths[micro_idx]
                    last_r = r

                    use_no_sync = strategy in ("ddp", "fsdp") and micro_idx < grad_accum - 1
                    sync_ctx = model.no_sync() if use_no_sync else contextlib.nullcontext()
                    with sync_ctx:
                        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                            step_out = tbptt_forward_and_loss(
                                model=model,  # type: ignore[arg-type]
                                input_ids=input_ids,
                                labels=labels,
                                config=model_cfg,
                                num_steps=r,
                                aux_step_idx=aux_j,
                                k_bptt=model_cfg.k_bptt,
                            )
                        bwd_loss = step_out.loss if grad_accum == 1 else (step_out.loss / grad_accum)
                        bwd_loss.backward()

                    d_loss = step_out.loss.detach()
                    d_main = step_out.loss_main.detach()
                    loss_val_acc = d_loss if loss_val_acc is None else (loss_val_acc + d_loss)
                    loss_main_acc = d_main if loss_main_acc is None else (loss_main_acc + d_main)
                    if step_out.loss_aux is not None:
                        d_aux = step_out.loss_aux.detach()
                        loss_aux_acc = d_aux if loss_aux_acc is None else (loss_aux_acc + d_aux)

                    tokens_since_log += train_cfg.batch_size * train_cfg.seq_len * world_size
                    flops_since_log += estimate_tbptt_step_flops(
                        model=base_model,
                        batch_size=train_cfg.batch_size,
                        seq_len=train_cfg.seq_len,
                        num_steps=r,
                        k_bptt=model_cfg.k_bptt,
                        has_aux=step_out.loss_aux is not None,
                    ) * world_size

                if strategy == "fsdp":
                    assert isinstance(model, FSDP)
                    grad_norm_t = model.clip_grad_norm_(train_cfg.grad_clip)
                else:
                    grad_norm_t = torch.nn.utils.clip_grad_norm_(
                        base_model.parameters(), train_cfg.grad_clip
                    )
                grad_norm = float(grad_norm_t.item()) if torch.is_tensor(grad_norm_t) else float(grad_norm_t)

                next_step = step + 1
                health = nan_tracker.check_step(step=next_step, grad_norm=grad_norm)
                for alert in health.alerts:
                    if is_main:
                        telemetry.log_alert(
                            step=alert["step"],
                            kind=alert["kind"],
                            message=alert["message"],
                            **{k: v for k, v in alert.items() if k not in ("step", "kind", "message")},
                        )
                if health.skip:
                    optimizer.zero_grad(set_to_none=True)
                    if health.fatal:
                        nan_abort = True
                        nan_abort_message = next(
                            (a["message"] for a in health.alerts if a.get("kind") == "NONFINITE_ABORT"),
                            f"NONFINITE_ABORT at step {next_step}",
                        )
                        break
                else:
                    optimizer.step()
                    scheduler.step()

                # Advance final_step on non-fatal skips as well so checkpoint labels match consumed
                # dataloader batches and boundary eval/checkpoint/preemption checks still fire.
                final_step = next_step
                should_log = (
                    next_step % train_cfg.log_interval == 0
                    or step == 0
                    or next_step == train_cfg.max_steps
                )
                _poll_preempt_flag()
                preempted_now = preemption.check_preempted(is_dist=is_dist, device=device)

                if should_log or preempted_now:
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    avg_loss = float(loss_val_acc.item()) / grad_accum if loss_val_acc is not None else 0.0
                    avg_loss_main = (
                        float(loss_main_acc.item()) / grad_accum if loss_main_acc is not None else 0.0
                    )
                    avg_loss_aux = (
                        float(loss_aux_acc.item()) / grad_accum if loss_aux_acc is not None else None
                    )
                    elapsed = max(1e-6, time.perf_counter() - t_log)
                    tok_s = tokens_since_log / elapsed
                    achieved_tflops = (flops_since_log / elapsed) / 1.0e12
                    mfu = (achieved_tflops / (peak_tflops * world_size)) if peak_tflops > 0 else 0.0
                    if is_main:
                        telemetry.log_train_step(
                            step=next_step,
                            loss=avg_loss,
                            loss_main=avg_loss_main,
                            loss_aux=avg_loss_aux,
                            r=last_r,
                            lr=current_lr,
                            grad_norm=grad_norm,
                            tokens_per_sec=tok_s,
                            mfu=mfu,
                            max_steps=train_cfg.max_steps,
                        )
                    t_log = time.perf_counter()
                    tokens_since_log = 0
                    flops_since_log = 0

                if preempted_now:
                    if is_main:
                        telemetry.flush()
                        print(
                            f"[preemption] Received signal {preemption.received_signal}; "
                            f"stopping cleanly after step {next_step}."
                        )
                    preempted_stop = True
                    break

                if train_cfg.eval_interval > 0 and next_step % train_cfg.eval_interval == 0:
                    eval_metrics = evaluate_contraction_and_depths(
                        model=model,
                        val_batches=val_batches,
                        depths=train_cfg.eval_depths,
                        device=device,
                        amp_dtype=amp_dtype,
                        use_amp=use_amp,
                        seed=train_cfg.seed + 5000,
                        world_size=world_size,
                    )
                    if is_main:
                        telemetry.log_eval(step=next_step, eval_metrics=eval_metrics)
                    t_log = time.perf_counter()
                    _poll_preempt_flag()
                    if preemption.check_preempted(is_dist=is_dist, device=device):
                        if is_main:
                            telemetry.flush()
                            print(
                                f"[preemption] Received signal {preemption.received_signal} during eval; "
                                f"stopping cleanly after step {next_step}."
                            )
                        preempted_stop = True
                        break

                if train_cfg.checkpoint_interval > 0 and next_step % train_cfg.checkpoint_interval == 0:
                    try:
                        saved_ckpt = save_training_checkpoint(
                            checkpoint_root=ckpt_root,
                            step=next_step,
                            model=model,
                            optimizer=optimizer,
                            scheduler=scheduler,
                            dataloader=train_loader,
                            extra_generators=extra_gens,
                            keep_last_n=train_cfg.keep_last_n,
                        )
                        if is_main:
                            print(f"Saved resumable checkpoint to {saved_ckpt}")
                        last_saved_step = next_step
                    except NonFiniteCheckpointError as exc:
                        if is_main:
                            telemetry.log_alert(
                                step=next_step,
                                kind="NONFINITE_CHECKPOINT_SKIPPED",
                                message=str(exc),
                            )
                    t_log = time.perf_counter()
                    _poll_preempt_flag()
                    if preemption.check_preempted(is_dist=is_dist, device=device):
                        if is_main:
                            telemetry.flush()
                            print(
                                f"[preemption] Received signal {preemption.received_signal} during checkpoint save; "
                                f"stopping cleanly after step {next_step}."
                            )
                        preempted_stop = True
                        break

            # Always persist a final resumable checkpoint on clean exit/preemption (never overwrite on NaN abort).
            if not nan_abort and final_step > start_step and last_saved_step != final_step:
                try:
                    saved_ckpt = save_training_checkpoint(
                        checkpoint_root=ckpt_root,
                        step=final_step,
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        dataloader=train_loader,
                        extra_generators=extra_gens,
                        keep_last_n=train_cfg.keep_last_n,
                    )
                    if is_main:
                        label = "preemption" if preempted_stop else "final"
                        print(f"Saved {label} resumable checkpoint to {saved_ckpt}")
                    preempt_saved = True
                except NonFiniteCheckpointError as exc:
                    preempt_save_error = str(exc)
                    nonfinite_final_save = True
                    if is_main:
                        telemetry.log_alert(
                            step=final_step,
                            kind="NONFINITE_CHECKPOINT_SKIPPED",
                            message=preempt_save_error,
                        )
            elif not nan_abort:
                preempt_saved = True

        if nan_abort:
            if is_main:
                print(f"[FATAL] {nan_abort_message}; aborting with non-zero exit.", file=sys.stderr, flush=True)
            raise RuntimeError(nan_abort_message)

        if (preempted_stop and not preempt_saved) or nonfinite_final_save:
            if is_dist:
                dist.barrier()
            err_msg = preempt_save_error or (
                f"Preemption checkpoint could not be saved at step {final_step}."
                if preempted_stop
                else f"Final checkpoint could not be saved due to non-finite tensors at step {final_step}."
            )
            if is_main:
                print(f"[FATAL] {err_msg}; exiting non-zero.", file=sys.stderr, flush=True)
            raise RuntimeError(err_msg)

        # Re-check preemption before slow full-state-dict offload / save_pretrained.
        if not preempted_stop:
            _poll_preempt_flag()
            if preemption.check_preempted(is_dist=is_dist, device=device):
                preempted_stop = True
                if is_main:
                    print(
                        f"[preemption] Received signal {preemption.received_signal} before final export; "
                        f"skipping save_pretrained."
                    )

        # Save inference checkpoint only on normal completion (skip slow full offload on preemption or NaN abort).
        if not preempted_stop:
            if strategy == "fsdp":
                assert isinstance(model, FSDP)
                full_cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
                with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, full_cfg):
                    full_sd = model.state_dict()
                if is_main:
                    base_model.save_pretrained(out_dir, state_dict=full_sd)
                    print(f"Saved FSDP checkpoint to {out_dir}")
            elif is_main:
                target = model.module if isinstance(model, DDP) else model
                assert isinstance(target, PreludeCoreCodaLM)
                target.save_pretrained(out_dir)
                print(f"Saved checkpoint to {out_dir}")

        if is_dist:
            dist.barrier()

        if ((preempted_stop and preempt_saved) or preemption.preempted) and is_main and preempt_done_path is not None:
            preempt_done_path.write_text("ok\n", encoding="utf-8")
    finally:
        if is_dist and dist.is_initialized():
            dist.destroy_process_group()

    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Prelude-Core-Coda Looped Transformer.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file.")
    parser.add_argument("--output-dir", type=str, default="checkpoints/run")
    parser.add_argument("--max-steps", "--total-steps", dest="max_steps", type=int, default=None)
    parser.add_argument("--batch-size", "--micro-batch-size", dest="batch_size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument(
        "--strategy",
        type=str,
        default=None,
        choices=["single", "ddp", "fsdp"],
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--aux-weight", type=float, default=None)
    parser.add_argument("--log-interval", type=int, default=None)
    parser.add_argument("--eval-interval", type=int, default=None)
    parser.add_argument("--eval-batches", type=int, default=None)
    parser.add_argument("--data-dir", type=str, default=None, help="Directory with memmap shards & meta.json.")
    parser.add_argument("--data-path", type=str, default=None, help="Optional 1D int64 .pt token file.")
    parser.add_argument("--compile", action="store_true", help="Enable module-level torch.compile.")
    parser.add_argument("--compile-mode", type=str, default=None)
    parser.add_argument("--activation-checkpointing", action="store_true")
    parser.add_argument("--checkpoint-interval", type=int, default=None)
    parser.add_argument("--keep-last-n", type=int, default=None)
    parser.add_argument("--optimizer", type=str, default=None, choices=["adamw", "muon"])
    parser.add_argument("--muon-lr", type=float, default=None)
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to resumable checkpoint dir, 'latest', or 'auto' (resume if present else start fresh).",
    )
    args = parser.parse_args()

    model_cfg, train_cfg = load_yaml_config(args.config)
    if args.max_steps is not None:
        train_cfg.max_steps = args.max_steps
    if args.batch_size is not None:
        train_cfg.batch_size = args.batch_size
    if args.grad_accum is not None:
        train_cfg.grad_accum = args.grad_accum
    if args.seq_len is not None:
        train_cfg.seq_len = args.seq_len
    if args.strategy is not None:
        train_cfg.distributed_strategy = args.strategy
    if args.seed is not None:
        train_cfg.seed = args.seed
    if args.aux_weight is not None:
        model_cfg.aux_depth_loss_weight = args.aux_weight
    if args.log_interval is not None:
        train_cfg.log_interval = args.log_interval
    if args.eval_interval is not None:
        train_cfg.eval_interval = args.eval_interval
    if args.eval_batches is not None:
        train_cfg.eval_batches = args.eval_batches
    if args.data_dir is not None:
        train_cfg.data_dir = args.data_dir
    if args.compile:
        train_cfg.compile_model = True
    if args.compile_mode is not None:
        train_cfg.compile_mode = args.compile_mode
    if args.activation_checkpointing:
        train_cfg.activation_checkpointing = True
    if args.checkpoint_interval is not None:
        train_cfg.checkpoint_interval = args.checkpoint_interval
    if args.keep_last_n is not None:
        train_cfg.keep_last_n = args.keep_last_n
    if args.optimizer is not None:
        train_cfg.optimizer = args.optimizer
    if args.muon_lr is not None:
        train_cfg.muon_lr = args.muon_lr

    # Re-validate after CLI overrides (e.g. --log-interval 0, --batch-size 0, or --seq-len > max_seq_len).
    model_cfg.__post_init__()
    train_cfg.__post_init__()
    if train_cfg.seq_len > model_cfg.max_seq_len:
        raise ValueError(
            f"train_cfg.seq_len ({train_cfg.seq_len}) exceeds model_cfg.max_seq_len "
            f"({model_cfg.max_seq_len})"
        )

    try:
        run_training(
            model_cfg=model_cfg,
            train_cfg=train_cfg,
            output_dir=args.output_dir,
            data_path=args.data_path,
            resume_from=args.resume,
        )
    finally:
        for _sig, _prev in _EARLY_PREV_HANDLERS.items():
            signal.signal(_sig, _prev)
        _EARLY_PREV_HANDLERS.clear()


if __name__ == "__main__":
    main()
