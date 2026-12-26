#!/usr/bin/env python3
"""Controlled deterministic local ablation harness for looped-transformer upgrades.

Runs a fixed-seed, fixed-token-budget benchmark on a real pre-tokenized shard
(default: data/wikitext103_ablate), evaluates val perplexity at r = 4, 8, 16, 32, 64,
tracks contraction health, steady-state tok/s, peak VRAM, and torch.compile recompiles,
and logs results to both JSON and docs/ABLATION_RESULTS.md.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch._dynamo

from looped_tf import (
    LoopedTransformerConfig,
    MemmapShardDataset,
    PreludeCoreCodaLM,
    TrainConfig,
    evaluate_contraction_and_depths,
    has_split,
)
from looped_tf.sampling import sample_depth_distributed
from looped_tf.train_step import tbptt_forward_and_loss

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "wikitext103_ablate"
DEFAULT_RESULTS_MD = PROJECT_ROOT / "docs" / "ABLATION_RESULTS.md"
DEFAULT_RUNS_DIR = PROJECT_ROOT / "ablation_runs"

EVAL_DEPTHS = (4, 8, 16, 32, 64)


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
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


def _ensure_dataset(data_dir: Path, seed: int) -> None:
    if has_split(data_dir, "train") and has_split(data_dir, "val"):
        return
    print(f"[ablate_local] Dataset missing at {data_dir}; preparing WikiText-103 6M-token shard...")
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "prepare_data.py"),
        "--output-dir",
        str(data_dir),
        "--input",
        "hf:Salesforce/wikitext:wikitext-103-raw-v1@train",
        "--encoding",
        "gpt2",
        "--vocab-size-override",
        "50304",
        "--max-tokens",
        "6000000",
        "--val-ratio",
        "0.05",
        "--seed",
        str(seed),
    ]
    subprocess.run(cmd, check=True)


def _set_if_field(cfg_obj: Any, field_name: str, value: Any) -> None:
    valid = {f.name for f in dataclasses.fields(cfg_obj)}
    if field_name in valid:
        setattr(cfg_obj, field_name, value)
    elif value not in (False, None, "adamw"):
        raise RuntimeError(
            f"Requested flag {field_name}={value!r}, but {type(cfg_obj).__name__} does not define it yet."
        )


def _build_optimizer(model: torch.nn.Module, train_cfg: TrainConfig) -> torch.optim.Optimizer:
    try:
        from looped_tf.optim import build_optimizer  # type: ignore[import-not-found]

        return build_optimizer(model, train_cfg)
    except ImportError:
        pass

    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2:
            decay_params.append(p)
        else:
            no_decay_params.append(p)
    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": train_cfg.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=train_cfg.lr,
        betas=(train_cfg.beta1, train_cfg.beta2),
    )


def _format_md_table(results_md: Path, record: dict[str, Any]) -> None:
    results_md.parent.mkdir(parents=True, exist_ok=True)
    flags = record.get("flags") or {}
    arch = (
        f"{int(flags.get('prelude_layers', 2))}-"
        f"{int(flags.get('core_layers', 4))}-"
        f"{int(flags.get('coda_layers', 2))}"
    )
    header = (
        "# Controlled Local Ablation Results\n\n"
        "Hardware: local GPU (RTX 3050 6GB), deterministic seed & fixed token budget "
        "on `data/wikitext103_ablate` (WikiText-103 raw, GPT-2 BPE, vocab=50304).\n\n"
        f"Model: Prelude-Core-Coda `{arch}`, `d_model=256`, `n_heads=4`, `n_kv_heads=2`, "
        "`mlp_hidden_dim=688`, `tie_word_embeddings=True`, `r_min=2`, `r_max=32`, "
        "`r_mean=12.0`, `k_bptt=8`, `aux_w=0.1`, `bf16` + module-level `torch.compile`.\n\n"
        "| Run | Params | Tokens | ppl r=4 | ppl r=8 | ppl r=16 | ppl r=32 | ppl r=64 | "
        "Gain (r4-r32) | Extrap (r64-r32) | tok/s | Peak VRAM (MB) | Recompiles | Warnings | Decision |\n"
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|\n"
    )
    warns = ", ".join(record["warnings"]) if record["warnings"] else "none"
    row = (
        f"| {record['name']} | {record['params']:,} | {record['total_tokens']:,} "
        f"| {record['val_ppl_r4']:.2f} | {record['val_ppl_r8']:.2f} "
        f"| {record['val_ppl_r16']:.2f} | {record['val_ppl_r32']:.2f} "
        f"| {record['val_ppl_r64']:.2f} | {record['depth_gain']:+.2f} "
        f"| {record['extrap_64_vs_32']:+.2f} | {record['tok_per_sec']:,.0f} "
        f"| {record['peak_vram_mb']:.1f} | {record['recompiles']} | {warns} "
        f"| {record.get('decision', 'PENDING')} |\n"
    )

    if not results_md.is_file():
        results_md.write_text(header + row, encoding="utf-8")
        return

    existing = results_md.read_text(encoding="utf-8")
    # Replace row if same run name exists, else append to table before any notes section.
    lines = existing.splitlines(keepends=True)
    replaced = False
    for idx, line in enumerate(lines):
        if line.startswith(f"| {record['name']} |"):
            lines[idx] = row
            replaced = True
            break
    if not replaced:
        insert_idx = len(lines)
        for idx, line in enumerate(lines):
            if line.startswith("## ") and idx > 3:
                insert_idx = idx
                break
        if insert_idx > 0 and not lines[insert_idx - 1].endswith("\n"):
            lines[insert_idx - 1] += "\n"
        lines.insert(insert_idx, row)
    results_md.write_text("".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Controlled local ablation harness.")
    parser.add_argument("--name", type=str, required=True, help="Run name (e.g. baseline, qk_norm).")
    parser.add_argument("--data-dir", type=str, default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--lr", type=float, default=6.0e-4)
    parser.add_argument("--warmup-steps", type=int, default=50)
    parser.add_argument("--eval-batches", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup-measure-step", type=int, default=20)
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--decision", type=str, default="PENDING")
    parser.add_argument("--results-md", type=str, default=str(DEFAULT_RESULTS_MD))
    parser.add_argument("--out-json", type=str, default=None)

    # Upgrade flags
    parser.add_argument("--qk-norm", action="store_true")
    parser.add_argument("--gated-attn", action="store_true")
    parser.add_argument("--stateloop", action="store_true")
    parser.add_argument("--stateloop-dim-ratio", type=float, default=0.5)
    parser.add_argument("--mtp", action="store_true")
    parser.add_argument("--mtp-weight", type=float, default=0.3)
    parser.add_argument("--optimizer", type=str, default="adamw", choices=["adamw", "muon"])
    parser.add_argument("--muon-lr", type=float, default=None)
    parser.add_argument("--muon-momentum", type=float, default=0.95)
    parser.add_argument("--muon-ns-steps", type=int, default=5)
    parser.add_argument("--muon-weight-decay", type=float, default=None)
    parser.add_argument("--prelude-layers", type=int, default=2)
    parser.add_argument("--core-layers", type=int, default=4)
    parser.add_argument("--coda-layers", type=int, default=2)
    parser.add_argument("--core-norm-post-init", type=float, default=0.02)
    parser.add_argument("--core-norm-post-lr-mult", type=float, default=1.0)

    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    _ensure_dataset(data_dir, seed=args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    use_amp = device.type == "cuda"

    model_cfg = LoopedTransformerConfig(
        vocab_size=50304,
        d_model=256,
        n_heads=4,
        n_kv_heads=2,
        mlp_hidden_dim=688,
        prelude_layers=args.prelude_layers,
        core_layers=args.core_layers,
        coda_layers=args.coda_layers,
        max_seq_len=max(256, args.seq_len),
        rope_theta=10000.0,
        rms_norm_eps=1.0e-6,
        attn_dropout=0.0,
        tie_word_embeddings=True,
        use_step_embeddings=False,
        init_state_scale=1.0,
        r_min=2,
        r_max=32,
        r_mean=12.0,
        r_sigma=0.5,
        default_r=12,
        k_bptt=8,
        aux_depth_loss_weight=0.1,
    )
    _set_if_field(model_cfg, "use_qk_norm", args.qk_norm)
    _set_if_field(model_cfg, "use_gated_attn", args.gated_attn)
    _set_if_field(model_cfg, "use_stateloop", args.stateloop)
    if args.stateloop:
        _set_if_field(model_cfg, "stateloop_dim_ratio", args.stateloop_dim_ratio)
    _set_if_field(model_cfg, "use_mtp", args.mtp)
    if args.mtp:
        _set_if_field(model_cfg, "mtp_loss_weight", args.mtp_weight)
    _set_if_field(model_cfg, "core_norm_post_init_scale", args.core_norm_post_init)

    train_cfg = TrainConfig(
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        seq_len=args.seq_len,
        lr=args.lr,
        weight_decay=0.1,
        warmup_steps=args.warmup_steps,
        max_steps=args.max_steps,
        grad_clip=1.0,
        dtype="bfloat16" if device.type == "cuda" else "float32",
        distributed_strategy="single",
        use_sdpa=True,
        seed=args.seed,
        compile_model=not args.no_compile,
        compile_mode="default",
        data_dir=str(data_dir),
        eval_batches=args.eval_batches,
        eval_depths=list(EVAL_DEPTHS),
        beta1=0.9,
        beta2=0.95,
        min_lr_ratio=0.1,
    )
    _set_if_field(train_cfg, "optimizer", args.optimizer)
    if args.optimizer == "muon":
        _set_if_field(train_cfg, "muon_lr", args.muon_lr)
        _set_if_field(train_cfg, "muon_momentum", args.muon_momentum)
        _set_if_field(train_cfg, "muon_ns_steps", args.muon_ns_steps)
        _set_if_field(train_cfg, "muon_weight_decay", args.muon_weight_decay)
    _set_if_field(train_cfg, "core_norm_post_lr_mult", args.core_norm_post_lr_mult)

    _seed_all(args.seed)
    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()

    model = PreludeCoreCodaLM(model_cfg).to(device=device).train()
    n_params = model.num_parameters(unique_only=True)
    if train_cfg.compile_model:
        model.compile_modules(mode=train_cfg.compile_mode)

    optimizer = _build_optimizer(model, train_cfg)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=_make_lr_lambda(
            warmup_steps=train_cfg.warmup_steps,
            max_steps=train_cfg.max_steps,
            min_lr_ratio=train_cfg.min_lr_ratio,
        ),
    )

    train_loader = MemmapShardDataset(
        data_dir=data_dir,
        split="train",
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        rank=0,
        world_size=1,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = MemmapShardDataset(
        data_dir=data_dir,
        split="val",
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        rank=0,
        world_size=1,
        pin_memory=False,
    )
    val_batches = [val_loader.next_batch(device=None) for _ in range(args.eval_batches)]

    depth_gen = torch.Generator().manual_seed(args.seed + 777)

    # Explicit compile warmup exercising both warmup>0 (r=12>k_bptt=8) and warmup==0 (r=6<=k_bptt=8)
    # without advancing training weights/data/depth RNG.
    if train_cfg.compile_model and device.type == "cuda":
        with torch.random.fork_rng(devices=[device]):
            w_x = torch.randint(0, model_cfg.vocab_size, (args.batch_size, args.seq_len), device=device)
            w_y = torch.randint(0, model_cfg.vocab_size, (args.batch_size, args.seq_len), device=device)
            for w_r, w_aux in ((12, 8), (6, 3)):
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                    w_out = tbptt_forward_and_loss(
                        model, w_x, w_y, model_cfg, num_steps=w_r, aux_step_idx=w_aux, k_bptt=model_cfg.k_bptt
                    )
                w_out.loss.backward()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize(device)
        torch._dynamo.utils.counters.clear()
        torch.cuda.reset_peak_memory_stats(device)

    tokens_per_step = args.batch_size * args.grad_accum * args.seq_len
    total_tokens = args.max_steps * tokens_per_step
    warmup_measure_step = min(args.warmup_measure_step, max(0, args.max_steps - 1))

    print(
        f"[ablate_local] Run={args.name} | params={n_params:,} | steps={args.max_steps} "
        f"| B={args.batch_size}x{args.grad_accum} T={args.seq_len} ({total_tokens:,} tok) "
        f"| opt={args.optimizer} | compile={train_cfg.compile_model}"
    )

    t_steady_start = 0.0
    steady_tokens = 0
    last_loss = float("nan")
    t_all_start = time.perf_counter()

    for step in range(args.max_steps):
        if step == warmup_measure_step:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            t_steady_start = time.perf_counter()
            steady_tokens = 0

        optimizer.zero_grad(set_to_none=True)
        r, aux_j = sample_depth_distributed(model_cfg, generator=depth_gen, device=device)
        step_loss = 0.0
        for _ in range(args.grad_accum):
            input_ids, labels = train_loader.next_batch(device=device)
            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                out = tbptt_forward_and_loss(
                    model=model,
                    input_ids=input_ids,
                    labels=labels,
                    config=model_cfg,
                    num_steps=r,
                    aux_step_idx=aux_j,
                    k_bptt=model_cfg.k_bptt,
                )
                scaled_loss = out.loss / float(args.grad_accum)
            scaled_loss.backward()
            step_loss += float(out.loss.detach().item()) / float(args.grad_accum)

        torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
        optimizer.step()
        scheduler.step()
        last_loss = step_loss

        if step >= warmup_measure_step:
            steady_tokens += tokens_per_step

        if (step + 1) % 100 == 0 or step == 0 or (step + 1) == args.max_steps:
            elapsed = time.perf_counter() - t_all_start
            print(
                f"  step {step + 1:4d}/{args.max_steps} | r={r:2d} | loss={last_loss:.4f} "
                f"| lr={optimizer.param_groups[0]['lr']:.2e} | elapsed={elapsed:.1f}s"
            )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    steady_elapsed = max(1e-6, time.perf_counter() - t_steady_start)
    tok_per_sec = steady_tokens / steady_elapsed
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0**2)
        if device.type == "cuda"
        else 0.0
    )
    recompiles = int(sum(torch._dynamo.utils.counters["recompiles"].values()))
    recompile_details = dict(torch._dynamo.utils.counters["recompiles"])

    # Multi-depth validation & contraction diagnostics (eval does not use compiled training graphs' guards).
    core_np_weights = torch.cat(
        [
            t.detach().float().reshape(-1)
            for b in model.core
            for t in (b.attn_block.norm_post.weight, b.mlp_block.norm_post.weight)
        ]
    )
    core_norm_post_rms = float(core_np_weights.pow(2).mean().sqrt().item())
    core_norm_post_mean = float(core_np_weights.abs().mean().item())

    eval_metrics = evaluate_contraction_and_depths(
        model=model,
        val_batches=val_batches,
        depths=EVAL_DEPTHS,
        device=device,
        amp_dtype=amp_dtype,
        use_amp=use_amp,
        seed=args.seed + 5000,
        world_size=1,
        max_diag_steps=64,
    )

    norms: list[float] = eval_metrics["contraction_norms"]
    depth_gain = float(eval_metrics["val_ppl_r4"] - eval_metrics["val_ppl_r32"])
    extrap_64_vs_32 = float(eval_metrics["val_ppl_r64"] - eval_metrics["val_ppl_r32"])

    norm_summary = {
        f"k{k}": float(norms[k - 1])
        for k in (1, 4, 8, 16, 32, 64)
        if k <= len(norms)
    }

    record: dict[str, Any] = {
        "name": args.name,
        "params": int(n_params),
        "total_tokens": int(total_tokens),
        "max_steps": int(args.max_steps),
        "batch_size": int(args.batch_size),
        "grad_accum": int(args.grad_accum),
        "seq_len": int(args.seq_len),
        "lr": float(args.lr),
        "optimizer": args.optimizer,
        "flags": {
            "use_qk_norm": args.qk_norm,
            "use_gated_attn": args.gated_attn,
            "use_stateloop": args.stateloop,
            "use_mtp": args.mtp,
            "optimizer": args.optimizer,
            "prelude_layers": args.prelude_layers,
            "core_layers": args.core_layers,
            "coda_layers": args.coda_layers,
            "core_norm_post_init_scale": args.core_norm_post_init,
            "core_norm_post_lr_mult": args.core_norm_post_lr_mult,
        },
        "core_norm_post_rms": core_norm_post_rms,
        "core_norm_post_mean": core_norm_post_mean,
        "final_train_loss": float(last_loss),
        "val_ppl_r4": float(eval_metrics["val_ppl_r4"]),
        "val_ppl_r8": float(eval_metrics["val_ppl_r8"]),
        "val_ppl_r16": float(eval_metrics["val_ppl_r16"]),
        "val_ppl_r32": float(eval_metrics["val_ppl_r32"]),
        "val_ppl_r64": float(eval_metrics["val_ppl_r64"]),
        "val_loss_r4": float(eval_metrics["val_loss_r4"]),
        "val_loss_r8": float(eval_metrics["val_loss_r8"]),
        "val_loss_r16": float(eval_metrics["val_loss_r16"]),
        "val_loss_r32": float(eval_metrics["val_loss_r32"]),
        "val_loss_r64": float(eval_metrics["val_loss_r64"]),
        "depth_gain": depth_gain,
        "extrap_64_vs_32": extrap_64_vs_32,
        "tok_per_sec": float(tok_per_sec),
        "peak_vram_mb": float(peak_vram_mb),
        "recompiles": recompiles,
        "recompile_details": recompile_details,
        "contraction_summary": norm_summary,
        "contraction_norms": norms,
        "warnings": list(eval_metrics["warnings"]),
        "decision": args.decision,
    }

    out_json = Path(args.out_json) if args.out_json else DEFAULT_RUNS_DIR / f"{args.name}.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(record, indent=2), encoding="utf-8")

    _format_md_table(Path(args.results_md), record)

    print(
        f"[ablate_local DONE] {args.name} | "
        f"ppl r4={record['val_ppl_r4']:.2f} r8={record['val_ppl_r8']:.2f} "
        f"r16={record['val_ppl_r16']:.2f} r32={record['val_ppl_r32']:.2f} "
        f"r64={record['val_ppl_r64']:.2f} | "
        f"gain={depth_gain:+.2f} extrap={extrap_64_vs_32:+.2f} | "
        f"np_rms={core_norm_post_rms:.4f} | "
        f"{tok_per_sec:,.0f} tok/s | vram={peak_vram_mb:.1f}MB | "
        f"recompiles={recompiles} | warns={record['warnings']}"
    )


if __name__ == "__main__":
    main()
