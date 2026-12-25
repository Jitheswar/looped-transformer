"""Stage 3 Gate: Training telemetry JSONL, multi-depth val ppl, and contraction health warnings."""

from __future__ import annotations

import json
import logging
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from looped_tf.telemetry import check_contraction_health

TRAIN_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "train.py"
TINY_CFG = Path(__file__).resolve().parent.parent / "configs" / "tiny_debug.yaml"


def _write_synthetic_memmap_dir(data_dir: Path, vocab_size: int = 2048) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    train_arr = rng.integers(0, vocab_size, size=8192, dtype=np.uint16)
    val_arr = rng.integers(0, vocab_size, size=4096, dtype=np.uint16)
    train_arr.tofile(data_dir / "train_0000.bin")
    val_arr.tofile(data_dir / "val_0000.bin")
    meta = {
        "dtype": "uint16",
        "vocab_size": vocab_size,
        "eos_id": vocab_size - 1,
        "train_shards": [{"file": "train_0000.bin", "num_tokens": int(train_arr.size)}],
        "val_shards": [{"file": "val_0000.bin", "num_tokens": int(val_arr.size)}],
        "total_train_tokens": int(train_arr.size),
        "total_val_tokens": int(val_arr.size),
    }
    (data_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def test_tiny_debug_training_telemetry_and_eval_jsonl(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "run"
    _write_synthetic_memmap_dir(data_dir, vocab_size=2048)

    cmd = [
        sys.executable,
        str(TRAIN_SCRIPT),
        "--config",
        str(TINY_CFG),
        "--data-dir",
        str(data_dir),
        "--output-dir",
        str(out_dir),
        "--strategy",
        "single",
        "--max-steps",
        "10",
        "--batch-size",
        "2",
        "--seq-len",
        "64",
        "--log-interval",
        "5",
        "--eval-interval",
        "5",
        "--eval-batches",
        "2",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"train.py failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

    metrics_path = out_dir / "metrics.jsonl"
    assert metrics_path.is_file(), "metrics.jsonl was not written"
    records = [json.loads(line) for line in metrics_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    train_recs = [r for r in records if r["type"] == "train"]
    eval_recs = [r for r in records if r["type"] == "eval"]

    assert len(train_recs) >= 3  # step 1, 5, 10
    for rec in train_recs:
        for key in ("step", "r", "loss", "loss_main", "lr", "grad_norm", "tokens_per_sec", "mfu"):
            assert key in rec and math.isfinite(float(rec[key])), f"Invalid {key} in {rec}"
        assert rec["tokens_per_sec"] > 0.0

    assert [r["step"] for r in eval_recs] == [5, 10]
    for rec in eval_recs:
        for depth in (4, 8, 16, 32):
            key = f"val_ppl_r{depth}"
            assert key in rec and math.isfinite(rec[key]) and rec[key] > 0.0, f"Bad {key} in {rec}"
        norms = rec["contraction_norms"]
        adj_kl = rec["adj_kl"]
        assert len(norms) == 32
        assert len(adj_kl) == 32
        assert all(math.isfinite(v) and v >= 0.0 for v in norms)
        assert all(math.isfinite(v) and v >= 0.0 for v in adj_kl)


def test_contraction_health_warnings_on_degenerate_trajectories(caplog: pytest.LogCaptureFixture) -> None:
    # Healthy contracting trajectory -> zero warnings.
    healthy = [1.0 * (0.85 ** k) for k in range(32)]
    with caplog.at_level(logging.WARNING, logger="looped_tf.telemetry"):
        caplog.clear()
        warns = check_contraction_health(healthy)
    assert warns == [], f"Unexpected warnings on healthy trajectory: {warns}"

    # Early identity-map collapse (< 1e-4 by step 3).
    collapsing = [0.5, 0.01, 5.0e-5] + [1.0e-5] * 29
    with caplog.at_level(logging.WARNING, logger="looped_tf.telemetry"):
        caplog.clear()
        warns = check_contraction_health(collapsing)
    assert any("CONTRACTION_COLLAPSE" in w for w in warns), f"Missing collapse warning: {warns}"
    assert any("CONTRACTION_COLLAPSE" in rec.message for rec in caplog.records)

    # Monotonic growth past step 16 (instability).
    diverging = [1.0 - 0.05 * k for k in range(15)] + [0.10 + 0.03 * k for k in range(17)]
    with caplog.at_level(logging.WARNING, logger="looped_tf.telemetry"):
        caplog.clear()
        warns = check_contraction_health(diverging)
    assert any("CONTRACTION_DIVERGENCE" in w for w in warns), f"Missing divergence warning: {warns}"
    assert any("CONTRACTION_DIVERGENCE" in rec.message for rec in caplog.records)

    # Non-finite trajectory.
    nan_traj = [0.5, float("nan"), 0.1]
    warns = check_contraction_health(nan_traj)
    assert any("CONTRACTION_NONFINITE" in w for w in warns)


def test_estimate_tbptt_step_flops_aux_counts_only_coda_head() -> None:
    import torch
    from looped_tf import LoopedTransformerConfig, PreludeCoreCodaLM, estimate_tbptt_step_flops

    cfg = LoopedTransformerConfig(
        vocab_size=50304,
        d_model=768,
        n_heads=12,
        n_kv_heads=4,
        mlp_hidden_dim=2560,
        prelude_layers=2,
        core_layers=6,
        coda_layers=2,
        max_seq_len=2048,
        use_qk_norm=True,
        use_gated_attn=True,
    )
    with torch.device("meta"):
        model = PreludeCoreCodaLM(cfg)
    b, t = 4, 2048
    no_aux = estimate_tbptt_step_flops(model, b, t, num_steps=16, k_bptt=8, has_aux=False)
    with_aux = estimate_tbptt_step_flops(model, b, t, num_steps=16, k_bptt=8, has_aux=True)
    aux_delta = with_aux - no_aux

    # Aux pass only runs Coda + lm_head (fwd + 2x bwd); must be strictly smaller than
    # 3 * estimate_flops(..., num_steps=1), which previously double-counted prelude + 1 Core step.
    lm_head = 2 * b * t * cfg.d_model * cfg.vocab_size
    f0 = model.estimate_flops(b, t, num_steps=0)
    expected_coda = (f0 - lm_head) * (cfg.coda_layers / (cfg.prelude_layers + cfg.coda_layers))
    assert aux_delta == int(3 * (expected_coda + lm_head))
    assert aux_delta < 3 * model.estimate_flops(b, t, num_steps=1)

    # Zero prelude/coda edge case -> aux delta is strictly 3 * lm_head.
    cfg_zero = LoopedTransformerConfig(
        vocab_size=128,
        d_model=32,
        n_heads=2,
        n_kv_heads=1,
        mlp_hidden_dim=64,
        prelude_layers=0,
        core_layers=1,
        coda_layers=0,
        max_seq_len=32,
    )
    with torch.device("meta"):
        m_zero = PreludeCoreCodaLM(cfg_zero)
    delta_zero = (
        estimate_tbptt_step_flops(m_zero, 2, 16, num_steps=4, k_bptt=2, has_aux=True)
        - estimate_tbptt_step_flops(m_zero, 2, 16, num_steps=4, k_bptt=2, has_aux=False)
    )
    assert delta_zero == 3 * (2 * 2 * 16 * 32 * 128)
