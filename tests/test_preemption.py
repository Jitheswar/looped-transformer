"""Stage 2 Gate: Automated SIGTERM preemption, atomic checkpointing, and --resume auto drills."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from looped_tf import (
    LoopedTransformerConfig,
    PreludeCoreCodaLM,
    find_latest_checkpoint,
    save_training_checkpoint,
)
from looped_tf.tokenizer import LoopedTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAIN_SCRIPT = REPO_ROOT / "scripts" / "train.py"
SFT_SCRIPT = REPO_ROOT / "scripts" / "sft.py"


def _write_synthetic_shards(data_dir: Path, vocab_size: int = 512, n_tokens: int = 32768) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(12345)
    arr = rng.integers(0, vocab_size, size=n_tokens, dtype=np.uint16)
    arr.tofile(data_dir / "train_0000.bin")
    meta = {
        "dtype": "uint16",
        "vocab_size": vocab_size,
        "eos_id": 0,
        "train_shards": [{"file": "train_0000.bin", "num_tokens": int(arr.size)}],
        "val_shards": [],
        "total_train_tokens": int(arr.size),
        "total_val_tokens": 0,
    }
    (data_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")


def _read_train_records(metrics_path: Path) -> list[dict]:
    if not metrics_path.is_file():
        return []
    out: list[dict] = []
    for line in metrics_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get("type") == "train":
            out.append(rec)
    return out


def _write_drill_config(cfg_path: Path, data_dir: Path, max_steps: int = 6) -> None:
    dtype_name = "bfloat16" if torch.cuda.is_available() else "float32"
    cfg = {
        "model": {
            "vocab_size": 512,
            "d_model": 192,
            "n_heads": 4,
            "n_kv_heads": 2,
            "mlp_hidden_dim": 512,
            "prelude_layers": 1,
            "core_layers": 4,
            "coda_layers": 1,
            "max_seq_len": 128,
            "use_qk_norm": True,
            "use_gated_attn": True,
            "use_mtp": True,
            "mtp_loss_weight": 0.3,
            "r_min": 8,
            "r_max": 12,
            "r_mean": 10.0,
            "r_sigma": 0.25,
            "default_r": 10,
            "k_bptt": 6,
            "aux_depth_loss_weight": 0.1,
            "kv_cache_mode": "recycled",
            "halting_probe": "coda",
        },
        "train": {
            "micro_batch_size": 8,
            "grad_accum": 1,
            "seq_len": 128,
            "lr": 1.0e-3,
            "min_lr_ratio": 0.1,
            "weight_decay": 0.01,
            "beta1": 0.9,
            "beta2": 0.95,
            "optimizer": "muon",
            "warmup_steps": 2,
            "total_steps": max_steps,
            "grad_clip": 1.0,
            "dtype": dtype_name,
            "distributed_strategy": "single",
            "use_sdpa": True,
            "compile_model": False,
            "activation_checkpointing": False,
            "data_dir": str(data_dir),
            "eval_interval": 0,
            "checkpoint_interval": 0,
            "keep_last_n": 3,
            "log_interval": 1,
            "seed": 42,
        },
    }
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")


def test_train_sigterm_preemption_and_auto_resume_drill(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    _write_synthetic_shards(data_dir)
    cfg_path = tmp_path / "drill.yaml"
    _write_drill_config(cfg_path, data_dir, max_steps=6)

    ref_dir = tmp_path / "ref_run"
    preempt_dir = tmp_path / "preempt_run"
    tol = 1.0e-2 if torch.cuda.is_available() else 1.0e-3

    # 1. Uninterrupted 6-step reference run.
    ref_proc = subprocess.run(
        [
            sys.executable,
            str(TRAIN_SCRIPT),
            "--config",
            str(cfg_path),
            "--output-dir",
            str(ref_dir),
            "--max-steps",
            "6",
            "--log-interval",
            "1",
            "--eval-interval",
            "0",
            "--checkpoint-interval",
            "0",
            "--seed",
            "42",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert ref_proc.returncode == 0, f"Reference run failed:\n{ref_proc.stderr}"
    ref_recs = _read_train_records(ref_dir / "metrics.jsonl")
    assert [int(r["step"]) for r in ref_recs] == [1, 2, 3, 4, 5, 6]
    ref_loss_6 = float(ref_recs[-1]["loss"])

    # 2. Preempted run: send SIGTERM as soon as step >= 2 is logged.
    cmd = [
        sys.executable,
        str(TRAIN_SCRIPT),
        "--config",
        str(cfg_path),
        "--output-dir",
        str(preempt_dir),
        "--max-steps",
        "6",
        "--log-interval",
        "1",
        "--eval-interval",
        "0",
        "--checkpoint-interval",
        "0",
        "--seed",
        "42",
        "--resume",
        "auto",
    ]
    proc = subprocess.Popen(
        cmd,
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    metrics_file = preempt_dir / "metrics.jsonl"
    sent_sigterm = False
    deadline = time.monotonic() + 120.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            break
        recs = _read_train_records(metrics_file)
        if recs and int(recs[-1]["step"]) >= 2:
            os.kill(proc.pid, signal.SIGTERM)
            sent_sigterm = True
            break
        time.sleep(0.01)

    assert sent_sigterm, "Subprocess finished before step >= 2 could be preempted"
    stdout, stderr = proc.communicate(timeout=30)
    assert proc.returncode == 0, f"Preempted run did not exit cleanly (rc={proc.returncode}):\n{stderr}\n{stdout}"

    mid_recs = _read_train_records(metrics_file)
    preempted_step = int(mid_recs[-1]["step"])
    assert 2 <= preempted_step < 6, (
        f"Expected mid-run preemption in [2, 5], got step {preempted_step} (steps={[r['step'] for r in mid_recs]})"
    )
    ckpt_root = preempt_dir / "checkpoints"
    latest = find_latest_checkpoint(ckpt_root)
    assert latest is not None, f"No valid checkpoint written under {ckpt_root}"
    assert latest.name == f"step_{preempted_step:08d}", (
        f"Expected latest checkpoint at step_{preempted_step:08d}, got {latest.name}"
    )

    # 3. Auto-resume run to step 6 using the exact same command.
    resume_proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert resume_proc.returncode == 0, f"Resume run failed:\n{resume_proc.stderr}"

    all_recs = _read_train_records(metrics_file)
    steps = [int(r["step"]) for r in all_recs]
    assert steps == [1, 2, 3, 4, 5, 6], f"Expected exact steps 1..6 with no gaps/dups, got {steps}"

    resumed_loss_6 = float(all_recs[-1]["loss"])
    loss_diff = abs(resumed_loss_6 - ref_loss_6)
    assert loss_diff < tol, (
        f"Step-6 loss mismatch: ref={ref_loss_6:.8f}, resumed={resumed_loss_6:.8f}, "
        f"diff={loss_diff:.3e} >= {tol}"
    )
    assert (preempt_dir / "model.safetensors").is_file()
    assert (preempt_dir / "config.json").is_file()


def test_resume_auto_starts_fresh_when_no_checkpoint(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    _write_synthetic_shards(data_dir, vocab_size=256, n_tokens=8192)
    cfg_path = tmp_path / "fresh.yaml"
    cfg = {
        "model": {
            "vocab_size": 256,
            "d_model": 64,
            "n_heads": 4,
            "n_kv_heads": 2,
            "mlp_hidden_dim": 176,
            "prelude_layers": 1,
            "core_layers": 2,
            "coda_layers": 1,
            "max_seq_len": 32,
            "r_min": 2,
            "r_max": 4,
            "r_mean": 3.0,
            "default_r": 3,
            "k_bptt": 2,
            "aux_depth_loss_weight": 0.1,
        },
        "train": {
            "micro_batch_size": 2,
            "seq_len": 16,
            "lr": 1.0e-3,
            "optimizer": "adamw",
            "warmup_steps": 1,
            "total_steps": 2,
            "dtype": "float32",
            "distributed_strategy": "single",
            "compile_model": False,
            "data_dir": str(data_dir),
            "eval_interval": 0,
            "checkpoint_interval": 0,
            "log_interval": 1,
            "seed": 7,
        },
    }
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    out_dir = tmp_path / "empty_out"
    proc = subprocess.run(
        [
            sys.executable,
            str(TRAIN_SCRIPT),
            "--config",
            str(cfg_path),
            "--output-dir",
            str(out_dir),
            "--resume",
            "auto",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"Fresh --resume auto failed:\n{proc.stderr}"
    recs = _read_train_records(out_dir / "metrics.jsonl")
    assert [int(r["step"]) for r in recs] == [1, 2]


def test_atomic_checkpoint_ignores_incomplete_dir(tmp_path: Path) -> None:
    cfg = LoopedTransformerConfig(
        vocab_size=128,
        d_model=32,
        n_heads=2,
        n_kv_heads=1,
        mlp_hidden_dim=64,
        prelude_layers=1,
        core_layers=1,
        coda_layers=1,
        max_seq_len=32,
    )
    model = PreludeCoreCodaLM(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1.0e-3)
    ckpt_root = tmp_path / "checkpoints"

    save_training_checkpoint(ckpt_root, step=2, model=model, optimizer=opt, keep_last_n=3)
    # Simulate an interrupted/partial checkpoint dir with a higher step number and broken latest.txt.
    corrupt_dir = ckpt_root / "step_00000099"
    corrupt_dir.mkdir(parents=True, exist_ok=True)
    (corrupt_dir / "model_optim.pt").write_bytes(b"partial")
    (ckpt_root / "latest.txt").write_text("step_00000099\n", encoding="utf-8")

    latest = find_latest_checkpoint(ckpt_root)
    assert latest is not None and latest.name == "step_00000002"


def test_sft_sigterm_preemption_and_auto_resume(tmp_path: Path) -> None:
    tok = LoopedTokenizer("byte")
    model_cfg = LoopedTransformerConfig(
        vocab_size=tok.vocab_size,
        d_model=192,
        n_heads=4,
        n_kv_heads=2,
        mlp_hidden_dim=512,
        prelude_layers=1,
        core_layers=4,
        coda_layers=1,
        max_seq_len=128,
        use_qk_norm=True,
        use_gated_attn=True,
        use_mtp=False,
        r_min=8,
        r_max=12,
        r_mean=10.0,
        r_sigma=0.2,
        default_r=10,
        k_bptt=6,
        aux_depth_loss_weight=0.1,
    )
    init_dir = tmp_path / "init_model"
    torch.manual_seed(42)
    PreludeCoreCodaLM(model_cfg).save_pretrained(init_dir)

    train_jsonl = tmp_path / "train.jsonl"
    rows = [
        {
            "messages": [
                {"role": "user", "content": "Explain recursion concisely."},
                {"role": "assistant", "content": "A function that solves a problem by calling itself on smaller inputs."},
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "What is 17 + 25?"},
                {"role": "assistant", "content": "17 + 25 = 42."},
            ]
        },
    ] * 16
    train_jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    sft_cfg_path = tmp_path / "sft_drill.yaml"
    sft_cfg = {
        "tokenizer": "byte",
        "sft": {
            "batch_size": 8,
            "seq_len": 128,
            "lr": 1.0e-3,
            "muon_lr": 1.0e-3,
            "optimizer": "muon",
            "warmup_steps": 1,
            "max_steps": 5,
            "dtype": "bfloat16" if torch.cuda.is_available() else "float32",
            "distributed_strategy": "single",
            "compile_model": False,
            "activation_checkpointing": False,
            "packing": True,
            "disable_mtp": True,
            "r_min": 8,
            "r_max": 12,
            "r_mean": 10.0,
            "r_sigma": 0.2,
            "k_bptt": 6,
            "aux_depth_loss_weight": 0.1,
            "eval_interval": 0,
            "checkpoint_interval": 0,
            "log_interval": 1,
            "seed": 42,
        },
        "datasets": [{"name": "syn", "path": str(train_jsonl), "weight": 1.0}],
    }
    sft_cfg_path.write_text(yaml.safe_dump(sft_cfg, sort_keys=False), encoding="utf-8")

    out_dir = tmp_path / "sft_out"
    cmd = [
        sys.executable,
        str(SFT_SCRIPT),
        "--config",
        str(sft_cfg_path),
        "--init-from",
        str(init_dir),
        "--output-dir",
        str(out_dir),
        "--resume",
        "auto",
    ]
    proc = subprocess.Popen(
        cmd,
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    metrics_file = out_dir / "metrics.jsonl"
    sent_sigterm = False
    deadline = time.monotonic() + 120.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            break
        recs = _read_train_records(metrics_file)
        if recs and int(recs[-1]["step"]) >= 2:
            os.kill(proc.pid, signal.SIGTERM)
            sent_sigterm = True
            break
        time.sleep(0.01)

    assert sent_sigterm, (
        f"SFT subprocess finished before step >= 2 could be preempted (rc={proc.returncode}):\n"
        f"STDERR:\n{proc.stderr.read() if proc.stderr else ''}\n"
        f"STDOUT:\n{proc.stdout.read() if proc.stdout else ''}\n"
        f"METRICS:\n{metrics_file.read_text(encoding='utf-8') if metrics_file.is_file() else '(missing)'}"
    )
    stdout, stderr = proc.communicate(timeout=30)
    assert proc.returncode == 0, f"Preempted SFT failed (rc={proc.returncode}):\n{stderr}\n{stdout}"

    mid_recs = _read_train_records(metrics_file)
    preempted_step = int(mid_recs[-1]["step"])
    assert 2 <= preempted_step < 5, f"Expected SFT preemption in [2, 4], got {preempted_step}"
    latest = find_latest_checkpoint(out_dir / "checkpoints")
    assert latest is not None and latest.name == f"step_{preempted_step:08d}"

    resume_proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert resume_proc.returncode == 0, f"SFT resume failed:\n{resume_proc.stderr}"
    all_recs = _read_train_records(metrics_file)
    assert [int(r["step"]) for r in all_recs] == [1, 2, 3, 4, 5]
    assert (out_dir / "model.safetensors").is_file()
