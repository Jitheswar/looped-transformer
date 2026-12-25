#!/usr/bin/env python3
"""General-purpose Supervised Fine-Tuning (SFT) trainer for Prelude-Core-Coda Looped Transformer.

Reuses the Triton chunked lm_head + cross-entropy kernel (ignore_index=-100),
HybridMuonAdamW + AdamW optimizer, cosine LR decay, randomized Core depth with TBPTT,
FSDP FULL_SHARD support, and DCP / safetensors checkpointing.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Callable

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from safetensors.torch import load_file
from torch.distributed.checkpoint import FileSystemReader
from torch.distributed.fsdp import FullStateDictConfig, MixedPrecision, StateDictType
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp.wrap import ModuleWrapPolicy
from torch.nn.parallel import DistributedDataParallel as DDP

from looped_tf.chat_template import IGNORE_INDEX
from looped_tf.checkpoint import (
    NonFiniteCheckpointError,
    PreemptionSignalHandler,
    find_latest_checkpoint,
    load_training_checkpoint,
    save_training_checkpoint,
)
from looped_tf.config import LoopedTransformerConfig, TrainConfig
from looped_tf.model import PreludeCoreCodaLM
from looped_tf.optim import build_optimizer
from looped_tf.sampling import sample_depth_distributed
from looped_tf.sft_data import SFTBatchLoader, SFTConfig, SFTDatasetSpec, load_sft_config
from looped_tf.telemetry import NonFiniteTracker, sanitize_json_value
from looped_tf.tokenizer import LoopedTokenizer
from looped_tf.train_step import tbptt_forward_and_loss
from looped_tf.blocks import TransformerBlock


def _get_dtype(name: str, device: torch.device) -> torch.dtype:
    if device.type == "cpu" and name == "float16":
        return torch.float32
    return {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }[name]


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


def _find_config_json(start: Path) -> Path | None:
    candidates = [start, start.parent, start.parent.parent, start.parent.parent.parent]
    for d in candidates:
        cfg_path = d / "config.json"
        if cfg_path.is_file():
            return cfg_path
    return None


def load_init_model(
    init_from: str | Path,
    model_cfg_override: LoopedTransformerConfig | None = None,
) -> PreludeCoreCodaLM:
    """Load a pretrained ``PreludeCoreCodaLM`` from safetensors, directory, or DCP checkpoint."""
    target = Path(init_from)
    if not target.exists():
        raise FileNotFoundError(f"Initial checkpoint not found: {target}")

    # Case 1: direct model.safetensors file.
    if target.is_file() and target.suffix == ".safetensors":
        cfg_path = _find_config_json(target.parent)
        if model_cfg_override is not None:
            cfg = model_cfg_override
        elif cfg_path is not None:
            cfg = LoopedTransformerConfig.from_json(cfg_path)
        else:
            raise FileNotFoundError(f"Could not locate config.json near {target}")
        model = PreludeCoreCodaLM(cfg)
        sd = load_file(str(target), device="cpu")
        if cfg.tie_word_embeddings and "lm_head.weight" not in sd:
            sd["lm_head.weight"] = sd["tok_emb.weight"]
        model.load_state_dict(sd, strict=True)
        return model

    # Case 2: save_pretrained directory with model.safetensors + config.json.
    if target.is_dir() and (target / "model.safetensors").is_file() and (target / "config.json").is_file():
        return PreludeCoreCodaLM.from_pretrained(target)

    # Case 3: resumable step_XXXXXXXX or checkpoints root containing latest.txt.
    ckpt_dir = target
    if target.is_dir() and not (target / "dcp").is_dir() and not (target / "model_optim.pt").is_file():
        latest = find_latest_checkpoint(target)
        if latest is not None:
            ckpt_dir = latest

    cfg_path = _find_config_json(ckpt_dir)
    if model_cfg_override is not None:
        cfg = model_cfg_override
    elif cfg_path is not None:
        cfg = LoopedTransformerConfig.from_json(cfg_path)
    else:
        raise FileNotFoundError(f"Could not locate config.json for checkpoint {init_from}")

    model = PreludeCoreCodaLM(cfg)
    if (ckpt_dir / "dcp").is_dir():
        state = {"model": model.state_dict()}
        dcp.load(
            state_dict=state,
            storage_reader=FileSystemReader(str(ckpt_dir / "dcp")),
            no_dist=True,
        )
        sd = state["model"]
        if cfg.tie_word_embeddings and "lm_head.weight" not in sd:
            sd["lm_head.weight"] = sd["tok_emb.weight"]
        model.load_state_dict(sd, strict=True)
        return model

    if (ckpt_dir / "model_optim.pt").is_file():
        payload = torch.load(ckpt_dir / "model_optim.pt", map_location="cpu", weights_only=False)
        sd = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
        if cfg.tie_word_embeddings and "lm_head.weight" not in sd:
            sd["lm_head.weight"] = sd["tok_emb.weight"]
        model.load_state_dict(sd, strict=True)
        return model

    raise FileNotFoundError(
        f"Unrecognized checkpoint format at {init_from}; expected model.safetensors, dcp/, or model_optim.pt"
    )


def _peak_vram_mb(device: torch.device) -> float:
    if device.type == "cuda" and torch.cuda.is_available():
        return float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
    return 0.0


def _write_jsonl(fp: Any | None, record: dict[str, Any]) -> None:
    if fp is not None:
        fp.write(json.dumps(sanitize_json_value(record), allow_nan=False) + "\n")
        fp.flush()
        os.fsync(fp.fileno())


@torch.no_grad()
def evaluate_sft_loss(
    model: torch.nn.Module,
    val_batches: list[tuple[torch.Tensor, torch.Tensor]],
    *,
    num_steps: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
    world_size: int = 1,
    seed: int = 1234,
) -> dict[str, float]:
    """Compute FSDP-safe validation loss and assistant token fraction using chunked CE."""
    was_training = model.training
    model.eval()
    total_weighted_loss = 0.0
    total_valid_tokens = 0
    total_tokens = 0
    gen = torch.Generator(device=device).manual_seed(seed)

    try:
        for inp_cpu, lbl_cpu in val_batches:
            x = inp_cpu.to(device=device, dtype=torch.long, non_blocking=(device.type == "cuda"))
            y = lbl_cpu.to(device=device, dtype=torch.long, non_blocking=(device.type == "cuda"))
            n_valid = int((y != IGNORE_INDEX).sum().item())
            total_tokens += int(y.numel())
            if n_valid == 0:
                continue
            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                out = model(x, num_steps=num_steps, labels=y, generator=gen)
            assert out.loss_main is not None
            total_weighted_loss += float(out.loss_main.item()) * n_valid
            total_valid_tokens += n_valid
    finally:
        model.train(was_training)

    is_dist = dist.is_available() and dist.is_initialized() and world_size > 1
    if is_dist:
        comm_dev = torch.device("cpu") if dist.get_backend() == "gloo" else device
        payload = torch.tensor(
            [total_weighted_loss, float(total_valid_tokens), float(total_tokens)],
            dtype=torch.float64,
            device=comm_dev,
        )
        dist.all_reduce(payload, op=dist.ReduceOp.SUM)
        total_weighted_loss = float(payload[0].item())
        total_valid_tokens = int(payload[1].item())
        total_tokens = int(payload[2].item())

    val_loss = (total_weighted_loss / total_valid_tokens) if total_valid_tokens > 0 else 0.0
    asst_frac = (total_valid_tokens / total_tokens) if total_tokens > 0 else 0.0
    return {
        "val_loss": float(val_loss),
        "val_assistant_token_fraction": float(asst_frac),
        "peak_vram_mb": _peak_vram_mb(device),
    }


def _apply_sft_depth_overrides(model_cfg: LoopedTransformerConfig, sft_cfg: SFTConfig) -> None:
    if sft_cfg.r_min is not None:
        model_cfg.r_min = int(sft_cfg.r_min)
    if sft_cfg.r_max is not None:
        model_cfg.r_max = int(sft_cfg.r_max)
    if model_cfg.r_max < model_cfg.r_min:
        model_cfg.r_max = model_cfg.r_min
    if sft_cfg.r_mean is not None:
        model_cfg.r_mean = float(sft_cfg.r_mean)
    if sft_cfg.r_sigma is not None:
        model_cfg.r_sigma = float(sft_cfg.r_sigma)
    if sft_cfg.k_bptt is not None:
        model_cfg.k_bptt = int(sft_cfg.k_bptt)
    if sft_cfg.aux_depth_loss_weight is not None:
        model_cfg.aux_depth_loss_weight = float(sft_cfg.aux_depth_loss_weight)


def run_sft(
    sft_cfg: SFTConfig,
    init_from: str | Path,
    output_dir: str | Path,
    *,
    resume_from: str | None = None,
    tokenizer_override: LoopedTokenizer | None = None,
) -> Path:
    """Execute SFT training and export final ``model.safetensors``, ``config.json``, and ``tokenizer_spec.json``."""
    is_dist, rank, world_size, local_rank, device = _init_distributed(
        sft_cfg.distributed_strategy
    )
    is_main = rank == 0
    amp_dtype = _get_dtype(sft_cfg.dtype, device)
    use_amp = device.type == "cuda" and amp_dtype in (torch.bfloat16, torch.float16)

    torch.manual_seed(sft_cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(sft_cfg.seed)
        if device.type == "cuda":
            torch.cuda.set_device(device)
            torch.cuda.reset_peak_memory_stats(device)

    tokenizer = tokenizer_override or LoopedTokenizer(sft_cfg.tokenizer)

    base_model = load_init_model(init_from)
    model_cfg = base_model.config
    _apply_sft_depth_overrides(model_cfg, sft_cfg)

    if sft_cfg.disable_mtp and base_model.mtp_head is not None:
        model_cfg.mtp_loss_weight = 0.0
        for p in base_model.mtp_head.parameters():
            p.requires_grad_(False)

    base_model = base_model.to(device=device)
    orig_shapes = {n: tuple(p.shape) for n, p in base_model.named_parameters()}
    if sft_cfg.activation_checkpointing:
        base_model.set_activation_checkpointing(True)
    if sft_cfg.compile_model:
        base_model.compile_modules(mode=sft_cfg.compile_mode)

    model: torch.nn.Module = base_model
    strategy = sft_cfg.distributed_strategy if is_dist else "single"
    if strategy == "ddp":
        ddp_kwargs = {"device_ids": [local_rank]} if device.type == "cuda" else {}
        model = DDP(base_model, **ddp_kwargs)
    elif strategy == "fsdp":
        wrap_policy = ModuleWrapPolicy({TransformerBlock})
        mp_policy = MixedPrecision(
            param_dtype=amp_dtype,
            reduce_dtype=amp_dtype,
            buffer_dtype=amp_dtype,
        )
        model = FSDP(
            base_model,
            auto_wrap_policy=wrap_policy,
            mixed_precision=mp_policy if use_amp else None,
            device_id=device if device.type == "cuda" else None,
            use_orig_params=True,
        )

    opt_cfg = TrainConfig(
        batch_size=sft_cfg.batch_size,
        seq_len=sft_cfg.seq_len,
        lr=sft_cfg.lr,
        weight_decay=sft_cfg.weight_decay,
        warmup_steps=sft_cfg.warmup_steps,
        max_steps=sft_cfg.max_steps,
        grad_clip=sft_cfg.grad_clip,
        dtype=sft_cfg.dtype,
        distributed_strategy=strategy,
        seed=sft_cfg.seed,
        log_interval=sft_cfg.log_interval,
        beta1=sft_cfg.beta1,
        beta2=sft_cfg.beta2,
        min_lr_ratio=sft_cfg.min_lr_ratio,
        optimizer=sft_cfg.optimizer,
        muon_lr=sft_cfg.muon_lr,
        muon_momentum=sft_cfg.muon_momentum,
        muon_ns_steps=sft_cfg.muon_ns_steps,
        muon_weight_decay=sft_cfg.muon_weight_decay,
        core_norm_post_lr_mult=sft_cfg.core_norm_post_lr_mult,
    )
    optimizer = build_optimizer(model, opt_cfg, orig_shapes=orig_shapes)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=_make_lr_lambda(
            warmup_steps=sft_cfg.warmup_steps,
            max_steps=sft_cfg.max_steps,
            min_lr_ratio=sft_cfg.min_lr_ratio,
        ),
    )

    if not sft_cfg.datasets:
        raise ValueError("SFTConfig.datasets must be non-empty")

    train_loader = SFTBatchLoader(
        specs=sft_cfg.datasets,
        tokenizer=tokenizer,
        batch_size=sft_cfg.batch_size,
        seq_len=sft_cfg.seq_len,
        packing=sft_cfg.packing,
        seed=sft_cfg.seed,
        rank=rank,
        world_size=world_size,
        repeat=True,
    )

    val_batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    if sft_cfg.eval_interval > 0 and sft_cfg.val_datasets:
        val_loader = SFTBatchLoader(
            specs=sft_cfg.val_datasets,
            tokenizer=tokenizer,
            batch_size=sft_cfg.batch_size,
            seq_len=sft_cfg.seq_len,
            packing=sft_cfg.packing,
            seed=sft_cfg.seed + 9999,
            rank=rank,
            world_size=world_size,
            repeat=True,
        )
        val_batches = [val_loader.next_batch(device=None) for _ in range(sft_cfg.eval_batches)]

    depth_gen = torch.Generator().manual_seed(sft_cfg.seed + 777)
    out_dir = Path(output_dir)
    ckpt_root = out_dir / "checkpoints"
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
    extra_gens = {"depth_gen": depth_gen}

    start_step = 0
    if resume_from:
        resume_target: Path | None = None
        if resume_from == "auto":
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
            elif is_main:
                print(f"No valid SFT checkpoint under {ckpt_root}; starting fresh from step 0.")
        elif resume_from == "latest":
            resume_target = find_latest_checkpoint(ckpt_root)
            if resume_target is None:
                raise FileNotFoundError(f"No resumable checkpoint found under {ckpt_root}")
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
                print(f"Resumed SFT from {resume_target} at step {start_step}")

    if is_main:
        print(
            f"SFT PreludeCoreCodaLM ({model_cfg.prelude_layers}-{model_cfg.core_layers}-"
            f"{model_cfg.coda_layers}, D={model_cfg.d_model}, params={base_model.num_parameters():,}) "
            f"| strategy={strategy} | world_size={world_size} | device={device} | dtype={amp_dtype} "
            f"| opt={sft_cfg.optimizer} | lr={sft_cfg.lr:.2e} | packing={sft_cfg.packing} "
            f"| disable_mtp={sft_cfg.disable_mtp} | r=[{model_cfg.r_min},{model_cfg.r_max}] "
            f"mean={model_cfg.r_mean} k_bptt={model_cfg.k_bptt} | compile={sft_cfg.compile_model}"
        )

    preempted_stop = False
    nan_abort = False
    nan_tracker = NonFiniteTracker(max_consecutive_nonfinite=5, grad_norm_spike_threshold=100.0)
    metrics_fp = (out_dir / "metrics.jsonl").open("a", encoding="utf-8") if is_main else None
    try:
        with PreemptionSignalHandler() as preemption:
            model.train()
            t_log = time.perf_counter()
            tokens_since_log = 0
            last_saved_step: int | None = None
            final_step = start_step
            eval_depth = max(model_cfg.r_min, min(model_cfg.r_max, int(round(model_cfg.r_mean))))

            for step in range(start_step, sft_cfg.max_steps):
                current_lr = float(optimizer.param_groups[0]["lr"])
                input_ids, labels = train_loader.next_batch(device=device)

                r, aux_j = sample_depth_distributed(
                    config=model_cfg,
                    generator=depth_gen,
                    device=device,
                )

                optimizer.zero_grad(set_to_none=True)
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

                step_out.loss.backward()
                if strategy == "fsdp":
                    assert isinstance(model, FSDP)
                    grad_norm_t = model.clip_grad_norm_(sft_cfg.grad_clip)
                else:
                    grad_norm_t = torch.nn.utils.clip_grad_norm_(
                        base_model.parameters(), sft_cfg.grad_clip
                    )
                grad_norm = float(grad_norm_t.item()) if torch.is_tensor(grad_norm_t) else float(grad_norm_t)

                next_step = step + 1
                health = nan_tracker.check_step(step=next_step, grad_norm=grad_norm)
                for alert in health.alerts:
                    if is_main:
                        _write_jsonl(metrics_fp, {"type": "alert", **alert})
                        print(f"[SFT ALERT step {alert['step']:4d}] {alert['kind']}: {alert['message']}")
                if health.skip:
                    optimizer.zero_grad(set_to_none=True)
                    if health.fatal:
                        nan_abort = True
                        break
                    continue

                optimizer.step()
                scheduler.step()

                tokens_since_log += sft_cfg.batch_size * sft_cfg.seq_len * world_size
                final_step = next_step

                should_log = (
                    next_step % sft_cfg.log_interval == 0
                    or step == start_step
                    or next_step == sft_cfg.max_steps
                )
                preempted_now = preemption.check_preempted(is_dist=is_dist, device=device)
                if should_log or preempted_now:
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    asst_frac = float((labels != IGNORE_INDEX).sum().item()) / float(labels.numel())
                    elapsed = max(1e-6, time.perf_counter() - t_log)
                    tok_s = tokens_since_log / elapsed
                    peak_mb = _peak_vram_mb(device)
                    record = {
                        "type": "train",
                        "step": int(next_step),
                        "r": int(r),
                        "train_loss": float(step_out.loss.item()),
                        "loss_main": float(step_out.loss_main.item()),
                        "loss_aux": float(step_out.loss_aux.item()) if step_out.loss_aux is not None else None,
                        "loss_mtp": float(step_out.loss_mtp.item()) if step_out.loss_mtp is not None else None,
                        "assistant_token_fraction": float(asst_frac),
                        "lr": float(current_lr),
                        "grad_norm": float(grad_norm),
                        "tok/s": float(tok_s),
                        "peak_vram_mb": float(peak_mb),
                    }
                    if is_main:
                        _write_jsonl(metrics_fp, record)
                        print(
                            f"sft {next_step:4d}/{sft_cfg.max_steps} | r={r:2d} | "
                            f"loss={record['train_loss']:.4f} (main={record['loss_main']:.4f}) | "
                            f"asst={asst_frac:.3f} | gnorm={grad_norm:.3f} | lr={current_lr:.2e} | "
                            f"{tok_s:,.0f} tok/s | vram={peak_mb:.0f}MB"
                        )
                    t_log = time.perf_counter()
                    tokens_since_log = 0

                if preempted_now:
                    if is_main:
                        print(
                            f"[sft preemption] Received signal {preemption.received_signal}; "
                            f"stopping cleanly after step {next_step}."
                        )
                    preempted_stop = True
                    break

                if sft_cfg.eval_interval > 0 and val_batches and next_step % sft_cfg.eval_interval == 0:
                    eval_metrics = evaluate_sft_loss(
                        model=model,
                        val_batches=val_batches,
                        num_steps=eval_depth,
                        device=device,
                        amp_dtype=amp_dtype,
                        use_amp=use_amp,
                        world_size=world_size,
                        seed=sft_cfg.seed + 5000,
                    )
                    if is_main:
                        _write_jsonl(metrics_fp, {"type": "eval", "step": int(next_step), **eval_metrics})
                        print(
                            f"[sft eval step {next_step:4d}] val_loss={eval_metrics['val_loss']:.4f} | "
                            f"val_asst={eval_metrics['val_assistant_token_fraction']:.3f} | "
                            f"vram={eval_metrics['peak_vram_mb']:.0f}MB"
                        )
                    t_log = time.perf_counter()

                if sft_cfg.checkpoint_interval > 0 and next_step % sft_cfg.checkpoint_interval == 0:
                    try:
                        saved = save_training_checkpoint(
                            checkpoint_root=ckpt_root,
                            step=next_step,
                            model=model,
                            optimizer=optimizer,
                            scheduler=scheduler,
                            dataloader=train_loader,
                            extra_generators=extra_gens,
                            keep_last_n=sft_cfg.keep_last_n,
                        )
                        if is_main:
                            print(f"Saved resumable SFT checkpoint to {saved}")
                        last_saved_step = next_step
                    except NonFiniteCheckpointError as exc:
                        if is_main:
                            _write_jsonl(
                                metrics_fp,
                                {
                                    "type": "alert",
                                    "step": int(next_step),
                                    "kind": "NONFINITE_CHECKPOINT_SKIPPED",
                                    "message": str(exc),
                                },
                            )
                            print(f"[SFT ALERT step {next_step:4d}] NONFINITE_CHECKPOINT_SKIPPED: {exc}")
                    t_log = time.perf_counter()
    finally:
        if metrics_fp is not None:
            metrics_fp.flush()
            os.fsync(metrics_fp.fileno())
            metrics_fp.close()

    if not nan_abort and final_step > start_step and last_saved_step != final_step:
        try:
            saved = save_training_checkpoint(
                checkpoint_root=ckpt_root,
                step=final_step,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                dataloader=train_loader,
                extra_generators=extra_gens,
                keep_last_n=sft_cfg.keep_last_n,
            )
            if is_main:
                label = "preemption" if preempted_stop else "final"
                print(f"Saved {label} resumable SFT checkpoint to {saved}")
        except NonFiniteCheckpointError as exc:
            if is_main:
                print(f"[SFT ALERT step {final_step:4d}] NONFINITE_CHECKPOINT_SKIPPED: {exc}")

    if not preempted_stop and not nan_abort:
        tokenizer_meta = {
            "tokenizer_spec": tokenizer.spec,
            "vocab_size": tokenizer.vocab_size,
            "eos_id": tokenizer.eos_id,
            "pad_id": tokenizer.pad_id,
            "im_end_id": tokenizer.im_end_id,
            "stop_token_ids": list(tokenizer.stop_token_ids),
        }
        if strategy == "fsdp":
            assert isinstance(model, FSDP)
            full_cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
            with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, full_cfg):
                full_sd = model.state_dict()
            if is_main:
                base_model.save_pretrained(out_dir, state_dict=full_sd)
                (out_dir / "tokenizer_spec.json").write_text(
                    json.dumps(tokenizer_meta, indent=2), encoding="utf-8"
                )
                print(f"Saved FSDP SFT checkpoint to {out_dir}")
        elif is_main:
            target = model.module if isinstance(model, DDP) else model
            assert isinstance(target, PreludeCoreCodaLM)
            target.save_pretrained(out_dir)
            (out_dir / "tokenizer_spec.json").write_text(
                json.dumps(tokenizer_meta, indent=2), encoding="utf-8"
            )
            print(f"Saved SFT checkpoint to {out_dir}")

    if is_dist:
        dist.barrier()
        dist.destroy_process_group()

    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="SFT trainer for Prelude-Core-Coda Looped Transformer.")
    parser.add_argument("--config", type=str, required=True, help="Path to SFT YAML config.")
    parser.add_argument("--init-from", type=str, required=True, help="Pretrained model.safetensors, dir, or DCP ckpt.")
    parser.add_argument("--output-dir", type=str, default="runs/sft_general")
    parser.add_argument("--tokenizer", type=str, default=None)
    parser.add_argument("--train-jsonl", type=str, default=None, help="Override train dataset with a local .jsonl file.")
    parser.add_argument("--val-jsonl", type=str, default=None, help="Override val dataset with a local .jsonl file.")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--muon-lr", type=float, default=None)
    parser.add_argument("--optimizer", type=str, default=None, choices=["adamw", "muon"])
    parser.add_argument("--strategy", type=str, default=None, choices=["single", "ddp", "fsdp"])
    parser.add_argument("--dtype", type=str, default=None, choices=["float32", "bfloat16", "float16"])
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--no-packing", action="store_true")
    parser.add_argument("--enable-mtp", action="store_true")
    parser.add_argument("--eval-interval", type=int, default=None)
    parser.add_argument("--log-interval", type=int, default=None)
    parser.add_argument("--checkpoint-interval", type=int, default=None)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    sft_cfg = load_sft_config(args.config)
    if args.tokenizer is not None:
        sft_cfg.tokenizer = args.tokenizer
    if args.train_jsonl is not None:
        sft_cfg.datasets = [SFTDatasetSpec(name="local_train", path=args.train_jsonl, weight=1.0)]
    if args.val_jsonl is not None:
        sft_cfg.val_datasets = [SFTDatasetSpec(name="local_val", path=args.val_jsonl, weight=1.0)]
    if args.max_steps is not None:
        sft_cfg.max_steps = args.max_steps
    if args.batch_size is not None:
        sft_cfg.batch_size = args.batch_size
    if args.seq_len is not None:
        sft_cfg.seq_len = args.seq_len
    if args.lr is not None:
        sft_cfg.lr = args.lr
    if args.muon_lr is not None:
        sft_cfg.muon_lr = args.muon_lr
    if args.optimizer is not None:
        sft_cfg.optimizer = args.optimizer
    if args.strategy is not None:
        sft_cfg.distributed_strategy = args.strategy
    if args.dtype is not None:
        sft_cfg.dtype = args.dtype
    if args.compile:
        sft_cfg.compile_model = True
    if args.no_compile:
        sft_cfg.compile_model = False
    if args.no_packing:
        sft_cfg.packing = False
    if args.enable_mtp:
        sft_cfg.disable_mtp = False
    if args.eval_interval is not None:
        sft_cfg.eval_interval = args.eval_interval
    if args.log_interval is not None:
        sft_cfg.log_interval = args.log_interval
    if args.checkpoint_interval is not None:
        sft_cfg.checkpoint_interval = args.checkpoint_interval
    if args.seed is not None:
        sft_cfg.seed = args.seed

    run_sft(
        sft_cfg=sft_cfg,
        init_from=args.init_from,
        output_dir=args.output_dir,
        resume_from=args.resume,
    )


if __name__ == "__main__":
    main()
