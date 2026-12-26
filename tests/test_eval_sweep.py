"""Stage 2 Gate: eval_sweep.py CLI end-to-end test producing sweep_results.json and pareto_report.md."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

pytest.importorskip("lm_eval")

from looped_tf.config import LoopedTransformerConfig
from looped_tf.model import PreludeCoreCodaLM

ROOT_DIR = Path(__file__).resolve().parent.parent
SWEEP_SCRIPT = ROOT_DIR / "scripts" / "eval_sweep.py"
TINY_CKPT = ROOT_DIR / "checkpoints" / "tiny_debug"


def _ensure_tiny_ckpt(tmp_path: Path) -> Path:
    if (TINY_CKPT / "model.safetensors").is_file() and (TINY_CKPT / "config.json").is_file():
        return TINY_CKPT
    ckpt_dir = tmp_path / "tiny_ckpt"
    cfg = LoopedTransformerConfig(
        vocab_size=2048,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        mlp_hidden_dim=176,
        prelude_layers=1,
        core_layers=2,
        coda_layers=1,
        max_seq_len=128,
        default_r=4,
        r_max=16,
    )
    torch.manual_seed(0)
    PreludeCoreCodaLM(cfg).save_pretrained(ckpt_dir)
    return ckpt_dir


def test_eval_sweep_arc_challenge_smoke(tmp_path: Path) -> None:
    ckpt_dir = _ensure_tiny_ckpt(tmp_path)
    out_dir = tmp_path / "sweep_out"

    cmd = [
        sys.executable,
        str(SWEEP_SCRIPT),
        "--checkpoint",
        str(ckpt_dir),
        "--tasks",
        "arc_challenge",
        "--limit",
        "2",
        "--depths",
        "2,4",
        "--include-cdb",
        "--cdb-taus",
        "5e-4",
        "--r-max",
        "6",
        "--output-dir",
        str(out_dir),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"eval_sweep.py failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

    json_path = out_dir / "sweep_results.json"
    md_path = out_dir / "pareto_report.md"
    assert json_path.is_file(), "sweep_results.json was not created"
    assert md_path.is_file(), "pareto_report.md was not created"

    data = json.loads(json_path.read_text(encoding="utf-8"))
    runs = data["runs"]
    labels = [r["label"] for r in runs]
    assert labels == ["r=2", "r=4", "cdb (tau=5e-4)"], f"Unexpected labels: {labels}"

    for run in runs:
        assert "arc_challenge" in run["results"]
        stats = run["eval_stats"]
        assert stats["mean_depth"] > 0.0
        assert stats["tok_per_s"] > 0.0
        assert stats["total_tokens"] > 0

    report = md_path.read_text(encoding="utf-8")
    for expected in ("r=2", "r=4", "cdb (tau=5e-4)"):
        assert expected in report, f"Missing row {expected!r} in pareto_report.md:\n{report}"
