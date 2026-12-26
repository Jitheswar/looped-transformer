#!/usr/bin/env python3
"""Synthetic multi-step reasoning depth extrapolation & multi-hop KV-cache audit.

Benchmarks PreludeCoreCodaLM on:
  1. k-Hop Pointer Chasing (Primary)
  2. Z_16 Bijective State-Tracking / Modular Arithmetic Chain (Secondary)

Measures:
  - Training convergence (ID k <= 12 accuracy, steps, wall time, peak VRAM, recompiles)
  - Depth extrapolation matrix across (k, r) pairs
  - Multi-hop KV-cache accuracy audit (Uncached vs ExactDepth vs Recycled vs CopyOnExit)
  - Adaptive halting (ContinuousDepthBatcher & adaptive_halting_step) on easy vs hard prompts
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch._dynamo
import torch.nn.functional as F

from looped_tf import (
    CDBRequest,
    ContinuousDepthBatcher,
    CopyOnExitCache,
    ExactDepthCache,
    LoopedTransformerConfig,
    PreludeCoreCodaLM,
    RecycledFinalStateCache,
    TrainConfig,
    adaptive_halting_step,
    build_optimizer,
)
from looped_tf.sampling import sample_depth_distributed
from looped_tf.synthetic_tasks import (
    VOCAB_SIZE,
    ModularChainGenerator,
    PointerChasingGenerator,
    SyntheticBatch,
    make_task_generator,
)
from looped_tf.train_step import tbptt_forward_and_loss

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT_DIR = PROJECT_ROOT / "ablation_runs"
DEFAULT_CKPT_DIR = PROJECT_ROOT / "checkpoints" / "reasoning_depth"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "docs" / "REASONING_DEPTH_REPORT.md"

TRAIN_K_MIN = 2
TRAIN_K_MAX = 12
ID_EVAL_KS = (4, 8, 12)
EXTRAP_KS = (4, 8, 12, 16, 24, 32)
EXTRAP_RS = (4, 8, 16, 32, 64)
KV_AUDIT_KS = (8, 16, 24)
KV_AUDIT_RS = (16, 32, 64)
KV_WARN_DROP_THRESHOLD = 0.02

TaskGenerator = PointerChasingGenerator | ModularChainGenerator


def _seed_all(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _make_lr_lambda(warmup_steps: int, max_steps: int, min_lr_ratio: float):
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        if max_steps <= warmup_steps:
            return 1.0
        progress = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
        progress = min(1.0, max(0.0, progress))
        return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * progress))

    return lr_lambda


def build_default_model_config(
    *,
    max_seq_len: int = 256,
    d_model: int = 256,
    n_heads: int = 4,
    n_kv_heads: int = 2,
    mlp_hidden_dim: int = 688,
    prelude_layers: int = 2,
    core_layers: int = 4,
    coda_layers: int = 2,
    core_norm_post_init_scale: float = 0.02,
    r_min: int = 4,
    r_max: int = 24,
    r_mean: float = 12.0,
    r_sigma: float = 0.5,
    k_bptt: int = 8,
    aux_depth_loss_weight: float = 0.1,
) -> LoopedTransformerConfig:
    return LoopedTransformerConfig(
        vocab_size=VOCAB_SIZE,
        d_model=d_model,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        mlp_hidden_dim=mlp_hidden_dim,
        prelude_layers=prelude_layers,
        core_layers=core_layers,
        coda_layers=coda_layers,
        core_norm_post_init_scale=core_norm_post_init_scale,
        max_seq_len=max_seq_len,
        rope_theta=10000.0,
        rms_norm_eps=1.0e-6,
        attn_dropout=0.0,
        tie_word_embeddings=False,
        use_step_embeddings=False,
        use_qk_norm=True,
        use_gated_attn=True,
        use_stateloop=False,
        use_mtp=False,
        init_state_scale=1.0,
        r_min=r_min,
        r_max=r_max,
        r_mean=r_mean,
        r_sigma=r_sigma,
        default_r=int(round(r_mean)),
        k_bptt=k_bptt,
        aux_depth_loss_weight=aux_depth_loss_weight,
        kv_cache_mode="recycled",
        halting_tau=5.0e-4,
    )


def _sync_eval_model(src_model: PreludeCoreCodaLM, eval_model: PreludeCoreCodaLM) -> None:
    """Copy parameters from (possibly compiled) training model into uncompiled eval model."""
    eval_model.load_state_dict(src_model.state_dict())
    eval_model.eval()


@torch.inference_mode()
def evaluate_dataset_accuracy(
    model: PreludeCoreCodaLM,
    dataset: SyntheticBatch,
    num_steps: int,
    device: torch.device,
    eval_batch_size: int = 64,
    seed: int = 1000,
) -> float:
    """Exact-match accuracy strictly at `answer_positions` for fixed depth `num_steps`."""
    n = int(dataset.input_ids.shape[0])
    correct = 0
    for start in range(0, n, eval_batch_size):
        end = min(start + eval_batch_size, n)
        x = dataset.input_ids[start:end].to(device)
        ans_pos = dataset.answer_positions[start:end].to(device)
        ans_tgt = dataset.answer_targets[start:end].to(device)
        gen = torch.Generator(device=device).manual_seed(seed + start)
        out = model(x, num_steps=num_steps, generator=gen)
        b_idx = torch.arange(x.shape[0], device=device)
        preds = out.logits[b_idx, ans_pos].argmax(dim=-1)
        correct += int((preds == ans_tgt).sum().item())
    return float(correct) / float(max(1, n))


@torch.inference_mode()
def measure_contraction_norms(
    model: PreludeCoreCodaLM,
    dataset: SyntheticBatch,
    device: torch.device,
    max_steps: int = 64,
    batch_size: int = 16,
    seed: int = 2000,
) -> dict[str, float]:
    """Compute mean step-to-step state delta norm ||s_t - s_{t-1}|| across loop iterations."""
    b = min(batch_size, int(dataset.input_ids.shape[0]))
    x = dataset.input_ids[:b].to(device)
    gen = torch.Generator(device=device).manual_seed(seed)
    out = model(x, num_steps=max_steps, return_trajectory=True, generator=gen)
    assert out.trajectory is not None
    norms: list[float] = []
    for t in range(1, len(out.trajectory)):
        delta = (out.trajectory[t].float() - out.trajectory[t - 1].float()).norm(dim=-1).mean()
        norms.append(float(delta.item()))
    summary: dict[str, float] = {}
    for step in (2, 4, 8, 12, 16, 24, 32, 48, 64):
        idx = step - 2
        if 0 <= idx < len(norms):
            summary[f"r{step}"] = norms[idx]
    return summary


def train_reasoning_model(
    task: str,
    generator: TaskGenerator,
    model_cfg: LoopedTransformerConfig,
    *,
    max_steps: int = 4000,
    min_steps_before_early_stop: int = 1000,
    early_stop_acc: float = 0.98,
    eval_interval: int = 250,
    id_eval_samples: int = 128,
    id_eval_ks: tuple[int, ...] = ID_EVAL_KS,
    k_train_min: int = TRAIN_K_MIN,
    k_train_max: int = TRAIN_K_MAX,
    batch_size: int = 64,
    lr: float = 1.0e-3,
    muon_lr: float | None = None,
    core_norm_post_lr_mult: float = 1.0,
    weight_decay: float = 0.01,
    warmup_steps: int = 100,
    min_lr_ratio: float = 0.1,
    grad_clip: float = 1.0,
    optimizer_name: str = "muon",
    compile_model: bool = True,
    induction_warmup_steps_per_stage: int = 150,
    use_hop_curriculum: bool = False,
    seed: int = 42,
    device: torch.device | None = None,
    ckpt_dir: Path | None = None,
) -> tuple[PreludeCoreCodaLM, dict[str, Any]]:
    """Train PreludeCoreCodaLM on synthetic reasoning task and return uncompiled eval model."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp else torch.float32
    eval_dtype = torch.bfloat16 if use_amp else torch.float32
    do_compile = bool(compile_model and device.type == "cuda")

    _seed_all(seed)
    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()

    model = PreludeCoreCodaLM(model_cfg).to(device=device, dtype=torch.float32).train()
    eval_model = PreludeCoreCodaLM(model_cfg).to(device=device, dtype=eval_dtype).eval()
    n_params = model.num_parameters(unique_only=True)

    train_cfg = TrainConfig(
        batch_size=batch_size,
        seq_len=generator.sequence_length(k_train_max),
        lr=lr,
        muon_lr=muon_lr if optimizer_name == "muon" else None,
        weight_decay=weight_decay,
        warmup_steps=min(warmup_steps, max_steps),
        max_steps=max_steps,
        grad_clip=grad_clip,
        dtype="bfloat16" if use_amp else "float32",
        distributed_strategy="single",
        use_sdpa=True,
        seed=seed,
        compile_model=do_compile,
        compile_mode="default",
        beta1=0.9,
        beta2=0.95,
        min_lr_ratio=min_lr_ratio,
        optimizer=optimizer_name,
        core_norm_post_lr_mult=core_norm_post_lr_mult,
    )
    warmup_train_cfg = TrainConfig(
        batch_size=min(32, batch_size),
        seq_len=generator.sequence_length(k_train_max),
        lr=1.0e-3,
        muon_lr=None,
        weight_decay=weight_decay,
        warmup_steps=0,
        max_steps=max_steps,
        grad_clip=grad_clip,
        dtype="bfloat16" if use_amp else "float32",
        distributed_strategy="single",
        use_sdpa=True,
        seed=seed,
        compile_model=False,
        compile_mode="default",
        beta1=0.9,
        beta2=0.95,
        min_lr_ratio=min_lr_ratio,
        optimizer=optimizer_name,
        core_norm_post_lr_mult=core_norm_post_lr_mult,
    )
    optimizer = build_optimizer(model, warmup_train_cfg)

    train_rng = random.Random(seed + 101)
    depth_gen = torch.Generator().manual_seed(seed + 777)
    train_max_len = generator.sequence_length(k_train_max)

    # Fixed ID validation datasets for periodic convergence tracking.
    id_val_sets = {
        k: generator.make_eval_dataset(k, num_samples=id_eval_samples, seed=seed + 5000 + k)
        for k in id_eval_ks
    }
    eval_r = model_cfg.default_r

    # Progressive 1-hop associative-recall induction warmup for Pointer Chasing (uncompiled so
    # varying sequence lengths across N=8 -> 16 -> N trigger zero Dynamo recompiles).
    warmup_summary: dict[str, Any] | None = None
    if (
        isinstance(generator, PointerChasingGenerator)
        and generator.num_nodes >= 16
        and max_steps >= 500
        and induction_warmup_steps_per_stage > 0
    ):
        stages = sorted({n for n in (8, 16, generator.num_nodes) if n <= generator.num_nodes})
        warmup_bs = min(32, batch_size)
        warmup_r = min(4, model_cfg.r_max)
        val_k1 = generator.make_eval_dataset(1, num_samples=id_eval_samples, seed=seed + 5999)
        t_w_start = time.perf_counter()
        stage_records: list[dict[str, Any]] = []
        print(
            f"[warmup:{task}] progressive 1-hop induction warmup stages={stages} "
            f"({induction_warmup_steps_per_stage} steps/stage, B={warmup_bs}, r={warmup_r}, max_q=16)"
        )
        for n_act in stages:
            last_w_loss = float("nan")
            for _ in range(induction_warmup_steps_per_stage):
                wx, wy = generator.sample_induction_warmup_batch(
                    batch_size=warmup_bs,
                    n_active_nodes=n_act,
                    rng=train_rng,
                    max_queries=16,
                    device=device,
                )
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                    w_out = tbptt_forward_and_loss(
                        model=model,
                        input_ids=wx,
                        labels=wy,
                        config=model_cfg,
                        num_steps=warmup_r,
                        aux_step_idx=None,
                        k_bptt=warmup_r,
                    )
                w_out.loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
                last_w_loss = float(w_out.loss.detach().item())

            _sync_eval_model(model, eval_model)
            k1_acc = evaluate_dataset_accuracy(
                eval_model,
                val_k1,
                num_steps=warmup_r,
                device=device,
                eval_batch_size=min(64, id_eval_samples),
                seed=seed + 11000 + n_act,
            )
            elapsed_w = time.perf_counter() - t_w_start
            print(
                f"  [warmup N={n_act:2d}] loss={last_w_loss:.4f} "
                f"| N={generator.num_nodes} single-query k=1 acc={k1_acc * 100:5.1f}% | {elapsed_w:.1f}s"
            )
            stage_records.append(
                {
                    "n_active_nodes": n_act,
                    "steps": induction_warmup_steps_per_stage,
                    "final_loss": last_w_loss,
                    "full_n_k1_acc": k1_acc,
                    "elapsed_sec": elapsed_w,
                }
            )
        warmup_summary = {
            "stages": stage_records,
            "steps_per_stage": induction_warmup_steps_per_stage,
            "total_steps": induction_warmup_steps_per_stage * len(stages),
            "batch_size": warmup_bs,
            "max_queries": 16,
            "num_steps_r": warmup_r,
            "wall_time_sec": time.perf_counter() - t_w_start,
        }
        # Fresh optimizer (resetting Stage-1 momentum), preserving caller lr for Stage 2.
        post_adamw_lr = lr
        post_muon_lr = (
            (muon_lr if muon_lr is not None else 5.0e-4)
            if optimizer_name == "muon"
            else None
        )
        train_cfg.lr = post_adamw_lr
        train_cfg.muon_lr = post_muon_lr
        optimizer = build_optimizer(model, train_cfg)
        muon_desc = f", muon_lr={post_muon_lr:.1e}" if post_muon_lr is not None else ""
        print(
            f"  [post-warmup opt] fresh {optimizer_name}: "
            f"adamw_lr={post_adamw_lr:.1e}{muon_desc}"
        )
    else:
        optimizer = build_optimizer(model, train_cfg)

    eff_hop_curriculum = bool(use_hop_curriculum and max_steps >= 500)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=_make_lr_lambda(
            warmup_steps=train_cfg.warmup_steps,
            max_steps=max_steps,
            min_lr_ratio=min_lr_ratio,
        ),
    )

    if do_compile:
        model.compile_modules(mode="default")

    # Compile warmup covering both warmup>0 (r > k_bptt) and warmup==0 (r <= k_bptt).
    if do_compile:
        w_batch = generator.sample_batch(
            batch_size=batch_size,
            k_min=k_train_min,
            k_max=k_train_max,
            rng=random.Random(seed + 999),
            max_len=train_max_len,
            device=device,
        )
        r_hi = min(model_cfg.r_max, max(model_cfg.k_bptt + 4, model_cfg.default_r))
        r_lo = max(model_cfg.r_min, min(model_cfg.k_bptt, 6))
        for w_r in (r_hi, r_lo):
            w_aux = max(0, w_r - 2) if (model_cfg.aux_depth_loss_weight > 0.0 and w_r > 1) else None
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                w_out = tbptt_forward_and_loss(
                    model,
                    w_batch.input_ids,
                    w_batch.labels,
                    model_cfg,
                    num_steps=w_r,
                    aux_step_idx=w_aux,
                    k_bptt=model_cfg.k_bptt,
                )
            w_out.loss.backward()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize(device)
        torch._dynamo.utils.counters.clear()
        torch.cuda.reset_peak_memory_stats(device)

    print(
        f"[train:{task}] params={n_params:,} | loss_mode={generator.loss_mode} "
        f"| k=[{k_train_min},{k_train_max}] curriculum={eff_hop_curriculum} T_train={train_max_len} | B={batch_size} "
        f"| r_mean={model_cfg.r_mean} [{model_cfg.r_min},{model_cfg.r_max}] k_bptt={model_cfg.k_bptt} "
        f"| opt={optimizer_name} lr={train_cfg.lr:.1e}"
        + (f" muon_lr={train_cfg.muon_lr}" if optimizer_name == "muon" else "")
        + f" compile={do_compile} max_steps={max_steps}"
    )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t_start = time.perf_counter()

    history: list[dict[str, Any]] = []
    last_loss = float("nan")
    last_id_accs: dict[str, float] = {}
    last_mean_id_acc = 0.0
    steps_run = 0
    early_stopped = False

    for step in range(1, max_steps + 1):
        steps_run = step
        if eff_hop_curriculum:
            frac = float(step) / float(max_steps)
            if frac <= 0.15:
                cur_k_lo, cur_k_hi = 1, min(2, k_train_max)
            elif frac <= 0.25:
                cur_k_lo, cur_k_hi = 1, min(4, k_train_max)
            elif frac <= 0.40:
                cur_k_lo, cur_k_hi = 1, min(8, k_train_max)
            else:
                cur_k_lo, cur_k_hi = k_train_min, k_train_max
        else:
            cur_k_lo, cur_k_hi = k_train_min, k_train_max

        batch = generator.sample_batch(
            batch_size=batch_size,
            k_min=cur_k_lo,
            k_max=cur_k_hi,
            rng=train_rng,
            max_len=train_max_len,
            device=device,
        )
        r, aux_j = sample_depth_distributed(model_cfg, generator=depth_gen, device=device)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
            out = tbptt_forward_and_loss(
                model=model,
                input_ids=batch.input_ids,
                labels=batch.labels,
                config=model_cfg,
                num_steps=r,
                aux_step_idx=aux_j,
                k_bptt=model_cfg.k_bptt,
            )
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        scheduler.step()
        last_loss = float(out.loss.detach().item())

        should_eval = (eval_interval > 0 and step % eval_interval == 0) or step == max_steps
        if should_eval:
            _sync_eval_model(model, eval_model)
            last_id_accs = {
                str(k): evaluate_dataset_accuracy(
                    eval_model,
                    ds,
                    num_steps=eval_r,
                    device=device,
                    eval_batch_size=min(64, id_eval_samples),
                    seed=seed + 10000 + k,
                )
                for k, ds in id_val_sets.items()
            }
            last_mean_id_acc = sum(last_id_accs.values()) / float(max(1, len(last_id_accs)))
            elapsed = time.perf_counter() - t_start
            np_mean = sum(
                float(b.attn_block.norm_post.weight.detach().abs().mean().item())
                for b in model.core
            ) / float(max(1, len(model.core)))
            acc_str = " ".join(f"k{k}={v * 100:.1f}%" for k, v in last_id_accs.items())
            print(
                f"  step {step:4d}/{max_steps} | k=[{cur_k_lo},{cur_k_hi}] r={r:2d} | loss={last_loss:.4f} "
                f"| norm_post={np_mean:.4f} | ID_acc(r={eval_r})={last_mean_id_acc * 100:5.1f}% [{acc_str}] "
                f"| lr={optimizer.param_groups[0]['lr']:.2e} | {elapsed:.1f}s"
            )
            history.append(
                {
                    "step": step,
                    "loss": last_loss,
                    "mean_id_acc": last_mean_id_acc,
                    "id_accs": dict(last_id_accs),
                    "core_norm_post_mean": np_mean,
                    "k_range": [cur_k_lo, cur_k_hi],
                    "elapsed_sec": elapsed,
                }
            )
            min_es_step = max(
                min_steps_before_early_stop,
                int(math.ceil(0.40 * max_steps)) + 1 if eff_hop_curriculum else 0,
            )
            if step >= min_es_step and last_mean_id_acc >= early_stop_acc:
                early_stopped = True
                print(
                    f"  [early-stop] ID mean accuracy {last_mean_id_acc * 100:.2f}% "
                    f">= {early_stop_acc * 100:.1f}% at step {step}"
                )
                break

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall_time = time.perf_counter() - t_start
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0**2)
        if device.type == "cuda"
        else 0.0
    )
    recompiles = int(sum(torch._dynamo.utils.counters["recompiles"].values()))

    _sync_eval_model(model, eval_model)

    if ckpt_dir is not None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        eval_model.save_pretrained(ckpt_dir)

    core_np_weights = torch.cat(
        [
            t.detach().float().reshape(-1)
            for b in eval_model.core
            for t in (b.attn_block.norm_post.weight, b.mlp_block.norm_post.weight)
        ]
    )
    core_norm_post_rms = float(core_np_weights.pow(2).mean().sqrt().item())
    core_norm_post_mean = sum(
        float(b.attn_block.norm_post.weight.detach().abs().mean().item()) for b in eval_model.core
    ) / float(max(1, len(eval_model.core)))

    summary = {
        "task": task,
        "loss_mode": generator.loss_mode,
        "num_nodes": getattr(generator, "num_nodes", None),
        "arch": f"{model_cfg.prelude_layers}-{model_cfg.core_layers}-{model_cfg.coda_layers}",
        "d_model": int(model_cfg.d_model),
        "n_heads": int(model_cfg.n_heads),
        "n_kv_heads": int(model_cfg.n_kv_heads),
        "mlp_hidden_dim": int(model_cfg.mlp_hidden_dim),
        "vocab_size": int(model_cfg.vocab_size),
        "use_qk_norm": bool(model_cfg.use_qk_norm),
        "use_gated_attn": bool(model_cfg.use_gated_attn),
        "use_mtp": bool(model_cfg.use_mtp),
        "core_norm_post_init_scale": float(model_cfg.core_norm_post_init_scale),
        "core_norm_post_lr_mult": float(core_norm_post_lr_mult),
        "params": int(n_params),
        "steps_run": int(steps_run),
        "max_steps": int(max_steps),
        "early_stopped": early_stopped,
        "wall_time_sec": float(wall_time),
        "peak_vram_mb": float(peak_vram_mb),
        "recompiles": recompiles,
        "final_train_loss": float(last_loss),
        "final_id_mean_acc": float(last_mean_id_acc),
        "final_id_accs": last_id_accs,
        "core_norm_post_mean": float(core_norm_post_mean),
        "core_norm_post_rms": float(core_norm_post_rms),
        "batch_size": int(batch_size),
        "lr": float(train_cfg.lr),
        "muon_lr": (
            float(train_cfg.muon_lr)
            if (optimizer_name == "muon" and train_cfg.muon_lr is not None)
            else None
        ),
        "use_hop_curriculum": eff_hop_curriculum,
        "optimizer": optimizer_name,
        "compile_model": do_compile,
        "dtype": str(eval_dtype).replace("torch.", ""),
        "k_train_range": [k_train_min, k_train_max],
        "r_train_cfg": {
            "r_min": model_cfg.r_min,
            "r_max": model_cfg.r_max,
            "r_mean": model_cfg.r_mean,
            "r_sigma": model_cfg.r_sigma,
            "k_bptt": model_cfg.k_bptt,
            "aux_depth_loss_weight": model_cfg.aux_depth_loss_weight,
        },
        "eval_r_for_id": eval_r,
        "induction_warmup": warmup_summary,
        "num_ops": len(generator.op_ids) if isinstance(generator, ModularChainGenerator) else None,
        "history": history,
    }

    del model, optimizer, scheduler
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return eval_model, summary


@torch.inference_mode()
def evaluate_extrapolation_matrix(
    model: PreludeCoreCodaLM,
    generator: TaskGenerator,
    device: torch.device,
    *,
    eval_ks: tuple[int, ...] = EXTRAP_KS,
    eval_rs: tuple[int, ...] = EXTRAP_RS,
    num_samples: int = 256,
    eval_batch_size: int = 64,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate exact-match accuracy across every `(k, r)` pair + contraction norms."""
    model.eval()
    matrix: dict[str, dict[str, float]] = {}
    contraction: dict[str, dict[str, float]] = {}
    max_r = max(eval_rs)

    for k in eval_ks:
        ds = generator.make_eval_dataset(k, num_samples=num_samples, seed=seed + 20000 + k)
        row: dict[str, float] = {}
        for r in eval_rs:
            acc = evaluate_dataset_accuracy(
                model,
                ds,
                num_steps=r,
                device=device,
                eval_batch_size=eval_batch_size,
                seed=seed + 30000 + k,
            )
            row[str(r)] = acc
        matrix[str(k)] = row
        if k in (eval_ks[0], eval_ks[-2] if len(eval_ks) >= 2 else eval_ks[-1]):
            contraction[str(k)] = measure_contraction_norms(
                model, ds, device=device, max_steps=max_r, seed=seed + 40000 + k
            )
        row_str = " | ".join(f"r={r}:{row[str(r)] * 100:5.1f}%" for r in eval_rs)
        print(f"  [extrap] k={k:2d} (L={generator.sequence_length(k):3d}) -> {row_str}")

    return {
        "eval_ks": list(eval_ks),
        "eval_rs": list(eval_rs),
        "num_samples_per_k": int(num_samples),
        "matrix": matrix,
        "contraction_norms": contraction,
    }


@torch.inference_mode()
def _decode_token_by_token_last_logits(
    model: PreludeCoreCodaLM,
    input_ids: torch.Tensor,
    init_state: torch.Tensor,
    num_steps: int,
    cache: RecycledFinalStateCache | CopyOnExitCache | ExactDepthCache,
) -> torch.Tensor:
    _, seq_len = input_ids.shape
    device = input_ids.device
    last_logits: torch.Tensor | None = None
    for t in range(seq_len):
        pos = torch.tensor([t], device=device, dtype=torch.long)
        out = model(
            input_ids[:, t : t + 1],
            num_steps=num_steps,
            position_ids=pos,
            kv_cache=cache,
            init_state=init_state[:, t : t + 1, :],
        )
        cache.commit_exit(position_ids=pos)
        if t == seq_len - 1:
            last_logits = out.logits[:, 0, :]
    assert last_logits is not None
    return last_logits


@torch.inference_mode()
def evaluate_kv_cache_audit(
    model: PreludeCoreCodaLM,
    generator: TaskGenerator,
    device: torch.device,
    *,
    audit_ks: tuple[int, ...] = KV_AUDIT_KS,
    audit_rs: tuple[int, ...] = KV_AUDIT_RS,
    num_samples: int = 64,
    batch_size: int = 32,
    warn_drop_threshold: float = KV_WARN_DROP_THRESHOLD,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare Uncached vs ExactDepthCache vs RecycledFinalStateCache vs CopyOnExitCache."""
    model.eval()
    dtype = next(model.parameters()).dtype
    cfg = model.config

    rows: list[dict[str, Any]] = []
    warnings: list[str] = []
    degradation_flag = False

    for k in audit_ks:
        ds = generator.make_eval_dataset(k, num_samples=num_samples, seed=seed + 50000 + k)
        seq_len = int(ds.input_ids.shape[1])
        for r in audit_rs:
            correct = {"uncached": 0, "exact_depth": 0, "recycled": 0, "copy_on_exit": 0}
            max_prob_diff_rec_exact = 0.0
            max_prob_diff_coe_exact = 0.0

            for start in range(0, num_samples, batch_size):
                end = min(start + batch_size, num_samples)
                x = ds.input_ids[start:end].to(device)
                tgt = ds.answer_targets[start:end].to(device)
                bsz = int(x.shape[0])

                e_full = model.run_prelude(x)
                gen = torch.Generator(device=device).manual_seed(seed + 60000 + k * 100 + start)
                s0 = model.init_recurrent_state(e_full, generator=gen)

                lg_unc = model(x, num_steps=r, init_state=s0).logits[:, -1, :]
                correct["uncached"] += int((lg_unc.argmax(dim=-1) == tgt).sum().item())

                cache_exact = ExactDepthCache(
                    cfg, batch_size=bsz, num_steps=r, max_seq_len=seq_len, device=device, dtype=dtype
                )
                lg_exact = _decode_token_by_token_last_logits(model, x, s0, r, cache_exact)
                correct["exact_depth"] += int((lg_exact.argmax(dim=-1) == tgt).sum().item())
                del cache_exact

                cache_rec = RecycledFinalStateCache(
                    cfg, batch_size=bsz, max_seq_len=seq_len, device=device, dtype=dtype
                )
                lg_rec = _decode_token_by_token_last_logits(model, x, s0, r, cache_rec)
                correct["recycled"] += int((lg_rec.argmax(dim=-1) == tgt).sum().item())
                del cache_rec

                cache_coe = CopyOnExitCache(
                    cfg,
                    batch_size=bsz,
                    max_seq_len=seq_len,
                    max_scratch_len=1,
                    device=device,
                    dtype=dtype,
                )
                lg_coe = _decode_token_by_token_last_logits(model, x, s0, r, cache_coe)
                correct["copy_on_exit"] += int((lg_coe.argmax(dim=-1) == tgt).sum().item())
                del cache_coe

                p_exact = F.softmax(lg_exact.float(), dim=-1)
                p_rec = F.softmax(lg_rec.float(), dim=-1)
                p_coe = F.softmax(lg_coe.float(), dim=-1)
                max_prob_diff_rec_exact = max(
                    max_prob_diff_rec_exact, float((p_rec - p_exact).abs().max().item())
                )
                max_prob_diff_coe_exact = max(
                    max_prob_diff_coe_exact, float((p_coe - p_exact).abs().max().item())
                )

            if device.type == "cuda":
                torch.cuda.empty_cache()

            denom = float(max(1, num_samples))
            acc_unc = correct["uncached"] / denom
            acc_exact = correct["exact_depth"] / denom
            acc_rec = correct["recycled"] / denom
            acc_coe = correct["copy_on_exit"] / denom
            delta_rec = acc_rec - acc_exact
            delta_coe = acc_coe - acc_exact
            cell_warn = (acc_exact - acc_rec) > warn_drop_threshold
            if cell_warn:
                degradation_flag = True
                msg = (
                    f"KV_CACHE_DEGRADATION_WARNING: k={k}, r={r} — "
                    f"RecycledFinalStateCache ({acc_rec * 100:.2f}%) dropped "
                    f"{(acc_exact - acc_rec) * 100:.2f}% vs ExactDepthCache ({acc_exact * 100:.2f}%)"
                )
                warnings.append(msg)
                print(f"  !!! {msg}")
            else:
                print(
                    f"  [kv_audit] k={k:2d} r={r:2d} | uncached={acc_unc * 100:5.1f}% "
                    f"| exact={acc_exact * 100:5.1f}% | recycled={acc_rec * 100:5.1f}% "
                    f"({delta_rec * 100:+5.1f}%) | coe={acc_coe * 100:5.1f}% "
                    f"| prob_diff={max_prob_diff_rec_exact:.4f}"
                )

            rows.append(
                {
                    "k": k,
                    "r": r,
                    "uncached_acc": acc_unc,
                    "exact_depth_acc": acc_exact,
                    "recycled_acc": acc_rec,
                    "copy_on_exit_acc": acc_coe,
                    "delta_recycled_vs_exact": delta_rec,
                    "delta_coe_vs_exact": delta_coe,
                    "max_prob_diff_recycled_vs_exact": max_prob_diff_rec_exact,
                    "max_prob_diff_coe_vs_exact": max_prob_diff_coe_exact,
                    "warning": cell_warn,
                }
            )

    if degradation_flag:
        print("=" * 72)
        print("KV_CACHE_DEGRADATION_WARNING TRIGGERED (> 2.0% drop vs ExactDepthCache)")
        for w in warnings:
            print(f"  - {w}")
        print("=" * 72)

    return {
        "audit_ks": list(audit_ks),
        "audit_rs": list(audit_rs),
        "num_samples_per_k": int(num_samples),
        "warn_drop_threshold": warn_drop_threshold,
        "kv_cache_degradation_warning": degradation_flag,
        "warnings": warnings,
        "rows": rows,
    }


@torch.inference_mode()
def _run_cdb_bucket(
    model: PreludeCoreCodaLM,
    dataset: SyntheticBatch,
    device: torch.device,
    *,
    tau: float,
    r_min: int,
    r_max: int,
    halting_probe: str,
    prefix_r: int,
    batch_size: int,
    seed: int,
) -> dict[str, Any]:
    dtype = next(model.parameters()).dtype
    cfg = model.config
    n = int(dataset.input_ids.shape[0])
    seq_len = int(dataset.input_ids.shape[1])
    prefix_len = int(dataset.prefix_lengths[0].item())

    correct = 0
    ans_depths_all: list[int] = []
    query_depths_all: list[float] = []
    total_steps_per_prompt: list[int] = []

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        x = dataset.input_ids[start:end].to(device)
        tgt = dataset.answer_targets[start:end].to(device)
        bsz = int(x.shape[0])

        cache = RecycledFinalStateCache(
            cfg, batch_size=bsz, max_seq_len=seq_len, device=device, dtype=dtype
        )
        pos_pre = torch.arange(prefix_len, device=device, dtype=torch.long)
        slots_t = torch.arange(bsz, device=device, dtype=torch.long)
        gen_pre = torch.Generator(device=device).manual_seed(seed + start)
        _ = model(
            x[:, :prefix_len],
            num_steps=prefix_r,
            position_ids=pos_pre,
            kv_cache=cache,
            cache_slot_indices=slots_t,
            generator=gen_pre,
        )

        batcher = ContinuousDepthBatcher(
            model=model,
            max_active_slots=bsz,
            min_stage_batch=min(4, bsz),
            tau=tau,
            r_min=r_min,
            r_max=r_max,
            kv_cache_mode="recycled",
            halting_probe=halting_probe,
            use_kv_cache=True,
            max_seq_len=seq_len,
        )

        per_prompt_steps = torch.zeros((bsz,), dtype=torch.long)
        last_res = None
        for t in range(prefix_len, seq_len):
            toks_col = x[:, t].tolist()
            reqs = [
                CDBRequest(request_id=i, token_id=int(toks_col[i]), position=t, cache_slot=i)
                for i in range(bsz)
            ]
            gen_t = torch.Generator(device=device).manual_seed(seed + 1000 * (t + 1) + start)
            res = batcher.run(
                reqs,
                sync_cuda=(device.type == "cuda"),
                kv_cache=cache,
                generator=gen_t,
            )
            per_prompt_steps += res.exit_depths.cpu()
            last_res = res

        assert last_res is not None
        preds = last_res.logits.argmax(dim=-1)
        correct += int((preds == tgt).sum().item())
        ans_depths_all.extend(last_res.exit_depths.cpu().tolist())
        q_len = max(1, seq_len - prefix_len)
        query_depths_all.extend((per_prompt_steps.float() / float(q_len)).tolist())
        total_steps_per_prompt.extend(per_prompt_steps.tolist())
        del cache

    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "accuracy": float(correct) / float(max(1, n)),
        "ans_mean_depth": sum(ans_depths_all) / float(max(1, len(ans_depths_all))),
        "query_mean_depth": sum(query_depths_all) / float(max(1, len(query_depths_all))),
        "total_core_steps_per_prompt": sum(total_steps_per_prompt)
        / float(max(1, len(total_steps_per_prompt))),
        "num_samples": n,
    }


@torch.inference_mode()
def _run_adaptive_fullseq_bucket(
    model: PreludeCoreCodaLM,
    dataset: SyntheticBatch,
    device: torch.device,
    *,
    tau: float,
    r_min: int,
    r_max: int,
    batch_size: int,
    seed: int,
) -> dict[str, Any]:
    n = int(dataset.input_ids.shape[0])
    correct = 0
    depths: list[int] = []
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        x = dataset.input_ids[start:end].to(device)
        tgt = dataset.answer_targets[start:end].to(device)
        gen = torch.Generator(device=device).manual_seed(seed + start)
        out = adaptive_halting_step(
            model,
            x,
            tau=tau,
            r_min=r_min,
            r_max=r_max,
            use_logit_lens=False,
            generator=gen,
        )
        preds = out.logits[:, -1, :].argmax(dim=-1)
        correct += int((preds == tgt).sum().item())
        depths.extend(out.exit_steps.cpu().tolist())
    return {
        "accuracy": float(correct) / float(max(1, n)),
        "mean_depth": sum(depths) / float(max(1, len(depths))),
        "num_samples": n,
    }


@torch.inference_mode()
def evaluate_cdb_easy_vs_hard(
    model: PreludeCoreCodaLM,
    generator: TaskGenerator,
    device: torch.device,
    *,
    easy_k: int = 4,
    hard_k: int = 24,
    tau: float = 5.0e-4,
    r_min: int = 1,
    r_max: int = 64,
    prefix_r: int = 16,
    num_samples: int = 64,
    batch_size: int = 32,
    seed: int = 42,
) -> dict[str, Any]:
    """Check whether CDB / adaptive halting allocates more loops to hard (k=24) vs easy (k=4)."""
    model.eval()
    ds_easy = generator.make_eval_dataset(easy_k, num_samples=num_samples, seed=seed + 70000 + easy_k)
    ds_hard = generator.make_eval_dataset(hard_k, num_samples=num_samples, seed=seed + 70000 + hard_k)

    cdb_coda_easy = _run_cdb_bucket(
        model,
        ds_easy,
        device,
        tau=tau,
        r_min=r_min,
        r_max=r_max,
        halting_probe="coda",
        prefix_r=prefix_r,
        batch_size=batch_size,
        seed=seed + 80000,
    )
    cdb_coda_hard = _run_cdb_bucket(
        model,
        ds_hard,
        device,
        tau=tau,
        r_min=r_min,
        r_max=r_max,
        halting_probe="coda",
        prefix_r=prefix_r,
        batch_size=batch_size,
        seed=seed + 81000,
    )

    cdb_ll_easy = _run_cdb_bucket(
        model,
        ds_easy,
        device,
        tau=tau,
        r_min=r_min,
        r_max=r_max,
        halting_probe="logit_lens",
        prefix_r=prefix_r,
        batch_size=batch_size,
        seed=seed + 82000,
    )
    cdb_ll_hard = _run_cdb_bucket(
        model,
        ds_hard,
        device,
        tau=tau,
        r_min=r_min,
        r_max=r_max,
        halting_probe="logit_lens",
        prefix_r=prefix_r,
        batch_size=batch_size,
        seed=seed + 83000,
    )

    fullseq_easy = _run_adaptive_fullseq_bucket(
        model, ds_easy, device, tau=tau, r_min=r_min, r_max=r_max, batch_size=batch_size, seed=seed + 84000
    )
    fullseq_hard = _run_adaptive_fullseq_bucket(
        model, ds_hard, device, tau=tau, r_min=r_min, r_max=r_max, batch_size=batch_size, seed=seed + 85000
    )

    print(
        f"  [cdb:coda]       easy(k={easy_k}): mean_depth={cdb_coda_easy['ans_mean_depth']:.2f} "
        f"acc={cdb_coda_easy['accuracy'] * 100:.1f}% | "
        f"hard(k={hard_k}): mean_depth={cdb_coda_hard['ans_mean_depth']:.2f} "
        f"acc={cdb_coda_hard['accuracy'] * 100:.1f}%"
    )
    print(
        f"  [cdb:logit_lens] easy(k={easy_k}): mean_depth={cdb_ll_easy['ans_mean_depth']:.2f} "
        f"acc={cdb_ll_easy['accuracy'] * 100:.1f}% | "
        f"hard(k={hard_k}): mean_depth={cdb_ll_hard['ans_mean_depth']:.2f} "
        f"acc={cdb_ll_hard['accuracy'] * 100:.1f}%"
    )
    print(
        f"  [adaptive_full]  easy(k={easy_k}): mean_depth={fullseq_easy['mean_depth']:.2f} "
        f"acc={fullseq_easy['accuracy'] * 100:.1f}% | "
        f"hard(k={hard_k}): mean_depth={fullseq_hard['mean_depth']:.2f} "
        f"acc={fullseq_hard['accuracy'] * 100:.1f}%"
    )

    return {
        "easy_k": easy_k,
        "hard_k": hard_k,
        "tau": tau,
        "r_min": r_min,
        "r_max": r_max,
        "prefix_r": prefix_r,
        "cdb_coda": {"easy": cdb_coda_easy, "hard": cdb_coda_hard},
        "cdb_logit_lens": {"easy": cdb_ll_easy, "hard": cdb_ll_hard},
        "adaptive_fullseq": {"easy": fullseq_easy, "hard": fullseq_hard},
    }


def _diagnose_task(res: dict[str, Any]) -> list[str]:
    notes: list[str] = []
    train = res["training"]
    extrap = res["extrapolation"]
    kv = res["kv_audit"]
    cdb = res["cdb"]

    if train["final_id_mean_acc"] < 0.90:
        notes.append(
            f"**Training under-converged**: Mean ID accuracy (`k <= 12`) reached only "
            f"`{train['final_id_mean_acc'] * 100:.1f}%` after {train['steps_run']} steps "
            f"(`loss_mode={train['loss_mode']}`). Extrapolation conclusions require ID > 90%."
        )

    matrix = extrap["matrix"]
    ood_ks = [str(k) for k in extrap["eval_ks"] if k > train["k_train_range"][1]]
    eval_rs = extrap["eval_rs"]
    if ood_ks and len(eval_rs) >= 2:
        low_r = [str(r) for r in eval_rs if r <= 8]
        high_r = [str(r) for r in eval_rs if r >= 32]
        if low_r and high_r:
            gains = []
            for k in ood_ks:
                best_lo = max(matrix[k][r] for r in low_r)
                best_hi = max(matrix[k][r] for r in high_r)
                gains.append(best_hi - best_lo)
            avg_gain = sum(gains) / float(len(gains))
            if avg_gain >= 0.05:
                notes.append(
                    f"**GO (Depth Extrapolation Verified)**: On OOD hops ({', '.join('k=' + k for k in ood_ks)}), "
                    f"`r >= 32` outperforms `r <= 8` by an average of **`{avg_gain * 100:+.1f} pp`**."
                )
            else:
                notes.append(
                    f"**INVESTIGATE (Flat OOD Depth Scaling)**: On OOD hops ({', '.join('k=' + k for k in ood_ks)}), "
                    f"`r >= 32` beats `r <= 8` by only `{avg_gain * 100:+.1f} pp`. Possible causes: "
                    f"`k_bptt={train['r_train_cfg']['k_bptt']}` too shallow to propagate multi-hop gradients across long chains, "
                    f"single-token `answer_only` supervision encouraging premature fixed-point collapse, or `r_mean={train['r_train_cfg']['r_mean']}` too low relative to OOD hop count."
                )

    if not kv.get("rows"):
        notes.append("**KV-Cache Integrity Audit**: Skipped (`--skip-kv-cdb`).")
    elif kv["kv_cache_degradation_warning"]:
        notes.append(
            f"**INVESTIGATE (`KV_CACHE_DEGRADATION_WARNING`)**: `RecycledFinalStateCache` dropped accuracy "
            f"> `{kv['warn_drop_threshold'] * 100:.1f}%` vs `ExactDepthCache` on {len(kv['warnings'])} `(k, r)` cell(s). "
            f"Overwriting Core K/V slots in place causes stale/mismatched multi-hop representations when intermediate Core states have not converged to a fixed point."
        )
    else:
        worst_drop = max((r["exact_depth_acc"] - r["recycled_acc"]) for r in kv["rows"])
        notes.append(
            f"**GO (KV-Cache Integrity)**: Worst `RecycledFinalStateCache` accuracy drop vs `ExactDepthCache` is "
            f"`{worst_drop * 100:.2f} pp` (within the `2.0%` gate)."
        )

    if not (cdb.get("cdb_coda") and cdb.get("adaptive_fullseq")):
        notes.append("**Adaptive Halting / CDB Check**: Skipped (`--skip-kv-cdb`).")
    else:
        c_easy = cdb["cdb_coda"]["easy"]["ans_mean_depth"]
        c_hard = cdb["cdb_coda"]["hard"]["ans_mean_depth"]
        f_easy = cdb["adaptive_fullseq"]["easy"]["mean_depth"]
        f_hard = cdb["adaptive_fullseq"]["hard"]["mean_depth"]
        if c_hard > c_easy + 0.5 or f_hard > f_easy + 0.5:
            notes.append(
                f"**Adaptive Halting Scales with Difficulty**: `cdb:coda` `mean_depth` "
                f"`{c_easy:.2f}` (easy) vs `{c_hard:.2f}` (hard); "
                f"`adaptive_fullseq` `{f_easy:.2f}` (easy) vs `{f_hard:.2f}` (hard)."
            )
        else:
            notes.append(
                f"**INVESTIGATE (Flat Adaptive Depth)**: `cdb:coda` allocated `{c_easy:.2f}` vs `{c_hard:.2f}` "
                f"and `adaptive_fullseq` allocated `{f_easy:.2f}` vs `{f_hard:.2f}` loops for easy vs hard prompts "
                f"(check halting `tau={cdb['tau']}` and early-step KL contraction)."
            )

    return notes


def render_markdown_report(results: list[dict[str, Any]]) -> str:
    header_parts: list[str] = []
    if results:
        t0 = results[0].get("training", {})
        if "arch" in t0:
            header_parts.append(f"`{t0['arch']}`")
        for key in (
            "d_model",
            "n_heads",
            "n_kv_heads",
            "mlp_hidden_dim",
            "vocab_size",
            "use_qk_norm",
            "use_gated_attn",
            "use_mtp",
        ):
            if key in t0:
                header_parts.append(f"`{key}={t0[key]}`")
        if "optimizer" in t0:
            header_parts.append(f'`optimizer="{t0["optimizer"]}"`')
        if "dtype" in t0:
            header_parts.append(f"`{t0['dtype']}`")
    model_line = (
        f"Model: `PreludeCoreCodaLM` ({', '.join(header_parts)})."
        if header_parts
        else "Model: `PreludeCoreCodaLM`."
    )
    lines: list[str] = [
        "# Synthetic Multi-Step Reasoning Depth & KV-Cache Integrity Report",
        "",
        model_line,
        "",
    ]

    for res in results:
        task = res["training"]["task"]
        title = (
            "Task 1 (Primary): k-Hop Pointer Chasing"
            if task == "pointer"
            else "Task 2 (Secondary): Z_16 Bijective Modular Arithmetic Chain"
        )
        train = res["training"]
        extrap = res["extrapolation"]
        kv = res["kv_audit"]
        cdb = res["cdb"]

        lines.extend(
            [
                f"## {title}",
                "",
                "### 1. Training Convergence",
                "",
                "| Metric | Value |",
                "|---|---:|",
                f"| Parameters | `{train['params']:,}` |",
                f"| Loss Mode | `{train['loss_mode']}` |",
                f"| Steps Run / Max | `{train['steps_run']} / {train['max_steps']}` (early_stop=`{train['early_stopped']}`) |",
                f"| Batch Size / LR / Opt | `B={train['batch_size']}`, `lr={train['lr']:.1e}`"
                + (
                    f" (`muon_lr={train['muon_lr']:.1e}`)"
                    if (train.get("optimizer") == "muon" and train.get("muon_lr") is not None)
                    else ""
                )
                + f", `{train['optimizer']}` |",
                f"| Wall Time (s) | `{train['wall_time_sec']:.1f}` |",
                f"| Peak VRAM (MB) | `{train['peak_vram_mb']:.1f}` |",
                f"| Dynamo Recompiles | `{train['recompiles']}` |",
                f"| Core `norm_post` Mean | `{train.get('core_norm_post_mean', 0.0):.4f}` |",
                f"| Final Train Loss | `{train['final_train_loss']:.4f}` |",
                f"| Final ID Mean Acc (`r={train['eval_r_for_id']}`) | **`{train['final_id_mean_acc'] * 100:.2f}%`** |",
                f"| Per-`k` ID Acc | "
                + ", ".join(f"`k={k}: {v * 100:.1f}%`" for k, v in train["final_id_accs"].items())
                + " |",
                "",
            ]
        )
        if train.get("induction_warmup"):
            iw = train["induction_warmup"]
            stage_str = ", ".join(
                f"`N={s['n_active_nodes']}: loss={s['final_loss']:.4f}, full_N_k1={s['full_n_k1_acc']*100:.1f}%`"
                for s in iw["stages"]
            )
            lines.extend(
                [
                    f"**Progressive 1-Hop Induction Warmup:** `{iw['total_steps']}` steps "
                    f"(`{iw['steps_per_stage']}`/stage, `B={iw['batch_size']}`, `r={iw['num_steps_r']}`, "
                    f"`{iw['wall_time_sec']:.1f}s`) — {stage_str}.",
                    "",
                ]
            )
        if train.get("num_ops") is not None:
            lines.extend(
                [
                    f"**Z_16 Operation Set:** `{train['num_ops']}` non-commuting bijective ops "
                    f"(`{train['num_ops'] * 16}` state-op transitions).",
                    "",
                ]
            )
        lines.extend(
            [
                "### 2. Depth Extrapolation Matrix (`k × r` Exact-Match Accuracy)",
                "",
            ]
        )

        eval_rs = extrap["eval_rs"]
        header = "| `k` (hops) | " + " | ".join(f"`r={r}`" for r in eval_rs) + " |"
        sep = "|---:|" + "|".join("---:" for _ in eval_rs) + "|"
        lines.extend([header, sep])
        k_train_hi = train["k_train_range"][1]
        for k in extrap["eval_ks"]:
            tag = "ID" if k <= k_train_hi else "OOD"
            vals = " | ".join(f"{extrap['matrix'][str(k)][str(r)] * 100:.1f}%" for r in eval_rs)
            lines.append(f"| `{k}` ({tag}) | {vals} |")

        if extrap.get("contraction_norms"):
            lines.extend(["", "**State Contraction Norms (`||s_t - s_{t-1}||`):**", ""])
            for k_str, norms in extrap["contraction_norms"].items():
                norm_str = ", ".join(f"`{step}={val:.4f}`" for step, val in norms.items())
                lines.append(f"- `k={k_str}`: {norm_str}")

        lines.extend(["", "### 3. Multi-Hop KV-Cache Accuracy Audit", ""])
        if not kv.get("rows"):
            lines.append("_Skipped (`--skip-kv-cdb`)._")
        else:
            lines.extend(
                [
                    "| `k` | `r` | Uncached | ExactDepth | Recycled | Δ (Rec − Exact) | CopyOnExit | Δ (CoE − Exact) | Max Prob Diff (Rec vs Exact) | Flag |",
                    "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
                ]
            )
            for row in kv["rows"]:
                flag = "`KV_CACHE_DEGRADATION_WARNING`" if row["warning"] else "OK"
                lines.append(
                    f"| `{row['k']}` | `{row['r']}` "
                    f"| {row['uncached_acc'] * 100:.1f}% "
                    f"| {row['exact_depth_acc'] * 100:.1f}% "
                    f"| {row['recycled_acc'] * 100:.1f}% "
                    f"| {row['delta_recycled_vs_exact'] * 100:+.1f}% "
                    f"| {row['copy_on_exit_acc'] * 100:.1f}% "
                    f"| {row['delta_coe_vs_exact'] * 100:+.1f}% "
                    f"| `{row['max_prob_diff_recycled_vs_exact']:.4f}` "
                    f"| {flag} |"
                )

            if kv["kv_cache_degradation_warning"]:
                lines.extend(
                    [
                        "",
                        "> [!WARNING]",
                        "> **`KV_CACHE_DEGRADATION_WARNING`**: `RecycledFinalStateCache` degraded multi-hop accuracy by `> 2.0%` relative to `ExactDepthCache`:",
                    ]
                )
                for w in kv["warnings"]:
                    lines.append(f"> - {w}")

        if not (cdb.get("cdb_coda") and cdb.get("cdb_logit_lens") and cdb.get("adaptive_fullseq")):
            lines.extend(
                [
                    "",
                    "### 4. Adaptive Halting / CDB Check",
                    "",
                    "_Skipped (`--skip-kv-cdb`)._",
                    "",
                    "### 5. Diagnosis (Go / Investigate)",
                    "",
                ]
            )
        else:
            lines.extend(
                [
                    "",
                    f"### 4. Adaptive Halting / CDB Check (`tau={cdb['tau']}`, `r_max={cdb['r_max']}`)",
                    "",
                    f"| Mode | Easy (`k={cdb['easy_k']}`) ANS Mean Depth | Easy Core Steps/Prompt | Easy Acc | Hard (`k={cdb['hard_k']}`) ANS Mean Depth | Hard Core Steps/Prompt | Hard Acc |",
                    "|---|---:|---:|---:|---:|---:|---:|",
                    f"| `ContinuousDepthBatcher` (`coda` probe) | `{cdb['cdb_coda']['easy']['ans_mean_depth']:.2f}` | `{cdb['cdb_coda']['easy']['total_core_steps_per_prompt']:.1f}` | {cdb['cdb_coda']['easy']['accuracy'] * 100:.1f}% | `{cdb['cdb_coda']['hard']['ans_mean_depth']:.2f}` | `{cdb['cdb_coda']['hard']['total_core_steps_per_prompt']:.1f}` | {cdb['cdb_coda']['hard']['accuracy'] * 100:.1f}% |",
                    f"| `ContinuousDepthBatcher` (`logit_lens` probe) | `{cdb['cdb_logit_lens']['easy']['ans_mean_depth']:.2f}` | `{cdb['cdb_logit_lens']['easy']['total_core_steps_per_prompt']:.1f}` | {cdb['cdb_logit_lens']['easy']['accuracy'] * 100:.1f}% | `{cdb['cdb_logit_lens']['hard']['ans_mean_depth']:.2f}` | `{cdb['cdb_logit_lens']['hard']['total_core_steps_per_prompt']:.1f}` | {cdb['cdb_logit_lens']['hard']['accuracy'] * 100:.1f}% |",
                    f"| `adaptive_halting_step` (full-seq `coda` probe) | `{cdb['adaptive_fullseq']['easy']['mean_depth']:.2f}` | — | {cdb['adaptive_fullseq']['easy']['accuracy'] * 100:.1f}% | `{cdb['adaptive_fullseq']['hard']['mean_depth']:.2f}` | — | {cdb['adaptive_fullseq']['hard']['accuracy'] * 100:.1f}% |",
                    "",
                    "### 5. Diagnosis (Go / Investigate)",
                    "",
                ]
            )
        for note in _diagnose_task(res):
            lines.append(f"- {note}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def run_task_benchmark(
    task: str,
    *,
    num_nodes: int = 32,
    loss_mode: str = "answer_only",
    max_steps: int = 4000,
    min_steps_before_early_stop: int = 1000,
    early_stop_acc: float = 0.98,
    eval_interval: int = 250,
    id_eval_samples: int = 128,
    batch_size: int = 64,
    lr: float = 1.0e-3,
    muon_lr: float | None = None,
    core_norm_post_lr_mult: float = 1.0,
    optimizer_name: str = "muon",
    compile_model: bool = True,
    induction_warmup_steps_per_stage: int = 150,
    use_hop_curriculum: bool = False,
    eval_samples: int = 256,
    kv_eval_samples: int = 64,
    kv_batch_size: int = 32,
    cdb_samples: int = 64,
    cdb_tau: float = 5.0e-4,
    seed: int = 42,
    out_dir: Path = DEFAULT_OUT_DIR,
    ckpt_dir: Path | None = DEFAULT_CKPT_DIR,
    device: torch.device | None = None,
    model_cfg: LoopedTransformerConfig | None = None,
    eval_ks: tuple[int, ...] = EXTRAP_KS,
    eval_rs: tuple[int, ...] = EXTRAP_RS,
    kv_audit_ks: tuple[int, ...] = KV_AUDIT_KS,
    kv_audit_rs: tuple[int, ...] = KV_AUDIT_RS,
    cdb_easy_k: int = 4,
    cdb_hard_k: int = 24,
    cdb_r_max: int = 64,
    run_tag: str | None = None,
    skip_kv_cdb: bool = False,
) -> dict[str, Any]:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    generator = make_task_generator(task, num_nodes=num_nodes, loss_mode=loss_mode)
    max_needed_len = max(
        generator.sequence_length(max(eval_ks)),
        generator.sequence_length(max(kv_audit_ks)),
        generator.sequence_length(max(cdb_easy_k, cdb_hard_k)),
    )
    if model_cfg is None:
        model_cfg = build_default_model_config(max_seq_len=max(256, max_needed_len))

    task_ckpt = (ckpt_dir / task) if ckpt_dir is not None else None
    print(f"\n{'=' * 72}\nBenchmarking task={task} (loss_mode={loss_mode}, device={device})\n{'=' * 72}")
    eval_model, train_summary = train_reasoning_model(
        task,
        generator,
        model_cfg,
        max_steps=max_steps,
        min_steps_before_early_stop=min_steps_before_early_stop,
        early_stop_acc=early_stop_acc,
        eval_interval=eval_interval,
        id_eval_samples=id_eval_samples,
        id_eval_ks=tuple(k for k in ID_EVAL_KS if k <= max(eval_ks)) or (min(eval_ks),),
        batch_size=batch_size,
        lr=lr,
        muon_lr=muon_lr,
        core_norm_post_lr_mult=core_norm_post_lr_mult,
        optimizer_name=optimizer_name,
        compile_model=compile_model,
        induction_warmup_steps_per_stage=induction_warmup_steps_per_stage,
        use_hop_curriculum=use_hop_curriculum,
        seed=seed,
        device=device,
        ckpt_dir=task_ckpt,
    )

    print(f"\n[extrap:{task}] Running k × r extrapolation sweep...")
    extrap = evaluate_extrapolation_matrix(
        eval_model,
        generator,
        device=device,
        eval_ks=eval_ks,
        eval_rs=eval_rs,
        num_samples=eval_samples,
        eval_batch_size=min(64, eval_samples),
        seed=seed,
    )

    if skip_kv_cdb:
        print(f"\n[kv_audit:{task}] Skipped (--skip-kv-cdb)")
        kv_audit: dict[str, Any] = {}
        print(f"[cdb:{task}] Skipped (--skip-kv-cdb)")
        cdb: dict[str, Any] = {}
    else:
        print(f"\n[kv_audit:{task}] Running multi-hop KV-cache integrity audit...")
        kv_audit = evaluate_kv_cache_audit(
            eval_model,
            generator,
            device=device,
            audit_ks=kv_audit_ks,
            audit_rs=kv_audit_rs,
            num_samples=kv_eval_samples,
            batch_size=min(kv_batch_size, kv_eval_samples),
            seed=seed,
        )

        print(f"\n[cdb:{task}] Running adaptive halting / CDB easy-vs-hard check...")
        cdb = evaluate_cdb_easy_vs_hard(
            eval_model,
            generator,
            device=device,
            easy_k=cdb_easy_k,
            hard_k=cdb_hard_k,
            tau=cdb_tau,
            r_min=1,
            r_max=cdb_r_max,
            prefix_r=min(16, cdb_r_max),
            num_samples=cdb_samples,
            batch_size=min(32, cdb_samples),
            seed=seed,
        )

    result = {
        "training": train_summary,
        "extrapolation": extrap,
        "kv_audit": kv_audit,
        "cdb": cdb,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{run_tag}" if run_tag else ""
    out_json = out_dir / f"reasoning_depth_{task}{suffix}.json"
    out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[saved] {out_json}")

    del eval_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Synthetic multi-step reasoning depth benchmark & KV-cache integrity audit."
    )
    parser.add_argument("--task", type=str, default="both", choices=["pointer", "modular", "both"])
    parser.add_argument("--num-nodes", type=int, default=32)
    parser.add_argument(
        "--loss-mode",
        type=str,
        default="answer_only",
        choices=["answer_only", "trace", "full"],
    )
    parser.add_argument("--max-steps", type=int, default=4000)
    parser.add_argument("--min-steps-early-stop", type=int, default=1000)
    parser.add_argument("--early-stop-acc", type=float, default=0.98)
    parser.add_argument("--eval-interval", type=int, default=250)
    parser.add_argument("--id-eval-samples", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--muon-lr", type=float, default=None)
    parser.add_argument("--induction-warmup-steps", type=int, default=150)
    parser.add_argument("--hop-curriculum", action="store_true")
    parser.add_argument("--render-from-json", nargs="+", default=None)
    parser.add_argument("--optimizer", type=str, default="muon", choices=["adamw", "muon"])
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--eval-samples", type=int, default=256)
    parser.add_argument("--kv-eval-samples", type=int, default=64)
    parser.add_argument("--kv-batch-size", type=int, default=32)
    parser.add_argument("--cdb-samples", type=int, default=64)
    parser.add_argument("--cdb-tau", type=float, default=5.0e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prelude-layers", type=int, default=2)
    parser.add_argument("--core-layers", type=int, default=4)
    parser.add_argument("--coda-layers", type=int, default=2)
    parser.add_argument("--core-norm-post-init", type=float, default=0.02)
    parser.add_argument("--core-norm-post-lr-mult", type=float, default=1.0)
    parser.add_argument("--run-tag", type=str, default=None)
    parser.add_argument("--skip-report", action="store_true")
    parser.add_argument("--skip-kv-cdb", action="store_true")
    parser.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--report-path", type=str, default=str(DEFAULT_REPORT_PATH))
    args = parser.parse_args()

    if args.render_from_json:
        loaded = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.render_from_json]
        report_path = Path(args.report_path)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(render_markdown_report(loaded), encoding="utf-8")
        print(f"[report rendered] {report_path}")
        return

    tasks = ["pointer", "modular"] if args.task == "both" else [args.task]
    results: list[dict[str, Any]] = []
    out_dir = Path(args.out_dir)

    for task in tasks:
        task_bs = args.batch_size if args.batch_size is not None else (32 if task == "pointer" else 64)
        task_lr = args.lr if args.lr is not None else (3.0e-3 if task == "pointer" else 1.5e-3)
        task_muon_lr = (
            args.muon_lr
            if (args.muon_lr is not None and args.optimizer == "muon")
            else (5.0e-4 if (task == "pointer" and args.optimizer == "muon") else None)
        )
        task_curr = args.hop_curriculum or (task == "pointer")
        gen_tmp = make_task_generator(task, num_nodes=args.num_nodes, loss_mode=args.loss_mode)
        max_needed_len = max(
            gen_tmp.sequence_length(max(EXTRAP_KS)),
            gen_tmp.sequence_length(max(KV_AUDIT_KS)),
        )
        m_cfg = build_default_model_config(
            max_seq_len=max(256, max_needed_len),
            prelude_layers=args.prelude_layers,
            core_layers=args.core_layers,
            coda_layers=args.coda_layers,
            core_norm_post_init_scale=args.core_norm_post_init,
        )
        res = run_task_benchmark(
            task=task,
            num_nodes=args.num_nodes,
            loss_mode=args.loss_mode,
            max_steps=args.max_steps,
            min_steps_before_early_stop=args.min_steps_early_stop,
            early_stop_acc=args.early_stop_acc,
            eval_interval=args.eval_interval,
            id_eval_samples=args.id_eval_samples,
            batch_size=task_bs,
            lr=task_lr,
            muon_lr=task_muon_lr,
            core_norm_post_lr_mult=args.core_norm_post_lr_mult,
            optimizer_name=args.optimizer,
            compile_model=not args.no_compile,
            induction_warmup_steps_per_stage=args.induction_warmup_steps,
            use_hop_curriculum=task_curr,
            eval_samples=args.eval_samples,
            kv_eval_samples=args.kv_eval_samples,
            kv_batch_size=args.kv_batch_size,
            cdb_samples=args.cdb_samples,
            cdb_tau=args.cdb_tau,
            seed=args.seed,
            out_dir=out_dir,
            model_cfg=m_cfg,
            run_tag=args.run_tag,
            skip_kv_cdb=args.skip_kv_cdb,
        )
        results.append(res)

    if not args.skip_report:
        report_path = Path(args.report_path)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_md = render_markdown_report(results)
        report_path.write_text(report_md, encoding="utf-8")
        print(f"\n[report written] {report_path}")


if __name__ == "__main__":
    main()
