"""Targeted HPC reliability & safety tests for telemetry alerts and atomic checkpointing."""

from __future__ import annotations

import errno
import json
import os
import subprocess
from pathlib import Path
from unittest import mock

import pytest
import torch

from looped_tf.checkpoint import (
    NonFiniteCheckpointError,
    _is_valid_checkpoint_dir,
    check_checkpoint_finite,
    find_latest_checkpoint,
    load_training_checkpoint,
    save_training_checkpoint,
)
from looped_tf.config import LoopedTransformerConfig
from looped_tf.model import PreludeCoreCodaLM
from looped_tf.telemetry import NonFiniteTracker, TelemetryLogger, sanitize_json_value

REPO_ROOT = Path(__file__).resolve().parent.parent


def _tiny_model_and_opt() -> tuple[PreludeCoreCodaLM, torch.optim.AdamW]:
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
    torch.manual_seed(0)
    model = PreludeCoreCodaLM(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    return model, opt


def test_nonfinite_tracker_skip_abort_and_spike_alerts() -> None:
    tracker = NonFiniteTracker(
        max_consecutive_nonfinite=3,
        grad_norm_spike_threshold=50.0,
        spike_ema_factor=5.0,
        spike_ema_decay=0.9,
        spike_min_warmup_steps=5,
    )

    # Healthy warmup steps establish EMA ~1.0.
    for s in range(1, 7):
        res = tracker.check_step(step=s, loss=2.0, grad_norm=1.0)
        assert not res.skip and not res.fatal and res.alerts == []

    # Relative EMA spike (10.0 > 5.0 * 1.0) warns without skipping.
    spike = tracker.check_step(step=7, loss=2.1, grad_norm=10.0)
    assert not spike.skip and not spike.fatal
    assert any(a["kind"] == "GRAD_NORM_SPIKE" for a in spike.alerts)

    # Absolute threshold spike (80.0 > 50.0) warns without skipping.
    abs_spike = tracker.check_step(step=8, loss=2.1, grad_norm=80.0)
    assert not abs_spike.skip and not abs_spike.fatal
    assert any(a["kind"] == "GRAD_NORM_SPIKE" for a in abs_spike.alerts)
    assert tracker.total_grad_spikes == 2

    # Two non-finite steps skip without aborting; finite step resets streak.
    r1 = tracker.check_step(step=9, loss=float("nan"), grad_norm=1.0)
    assert r1.skip and not r1.fatal
    assert json.dumps(r1.alerts, allow_nan=False)
    r2 = tracker.check_step(step=10, loss=1.5, grad_norm=float("inf"))
    assert r2.skip and not r2.fatal
    assert tracker.consecutive_nonfinite == 2
    ok = tracker.check_step(step=11, loss=1.5, grad_norm=1.0)
    assert not ok.skip and not ok.fatal and tracker.consecutive_nonfinite == 0

    # Three consecutive non-finite steps trigger fatal abort.
    assert not tracker.check_step(step=12, grad_norm=float("nan")).fatal
    assert not tracker.check_step(step=13, grad_norm=float("-inf")).fatal
    abort = tracker.check_step(step=14, loss=float("nan"), grad_norm=float("nan"))
    assert abort.skip and abort.fatal
    assert any(a["kind"] == "NONFINITE_ABORT" for a in abort.alerts)
    assert json.dumps(abort.alerts, allow_nan=False)
    assert tracker.total_skipped_steps == 5


def test_telemetry_alert_strict_json_and_enospc_resilience(tmp_path: Path) -> None:
    sanitized = sanitize_json_value({"a": float("nan"), "b": [float("inf"), float("-inf"), 1.5]})
    assert sanitized == {"a": "nan", "b": ["inf", "-inf", 1.5]}

    with TelemetryLogger(tmp_path, is_main=True, console=False) as tel:
        tel.log_alert(
            step=12,
            kind="NONFINITE_LOSS",
            message="loss became NaN",
            loss=float("nan"),
            grad_norm=float("inf"),
            nested={"x": float("-inf")},
        )

    raw_text = (tmp_path / "metrics.jsonl").read_text(encoding="utf-8").strip()
    # Strict RFC 8259 check: reject bare NaN/Infinity tokens.
    parsed = json.loads(
        raw_text,
        parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"non-JSON constant {c}")),
    )
    assert parsed["type"] == "alert"
    assert parsed["kind"] == "NONFINITE_LOSS"
    assert parsed["loss"] == "nan"
    assert parsed["grad_norm"] == "inf"
    assert parsed["nested"]["x"] == "-inf"

    # Simulated ENOSPC during telemetry write/flush must not crash training.
    with TelemetryLogger(tmp_path / "full", is_main=True, console=False) as tel:
        with mock.patch("os.fsync", side_effect=OSError(errno.ENOSPC, "No space left on device")):
            tel.flush()
        with mock.patch.object(tel._fp, "write", side_effect=OSError(errno.ENOSPC, "No space left on device")):
            tel.log_alert(step=13, kind="TEST", message="enospc write")


def test_checkpoint_rejects_nonfinite_params_and_optimizer(tmp_path: Path) -> None:
    model, opt = _tiny_model_and_opt()
    ckpt_root = tmp_path / "ckpts"

    # Save valid baseline checkpoint at step 1.
    save_training_checkpoint(ckpt_root, step=1, model=model, optimizer=opt, keep_last_n=1)
    assert find_latest_checkpoint(ckpt_root) == ckpt_root / "step_00000001"

    # Poison a model weight with NaN and ensure save is rejected without touching step 1.
    with torch.no_grad():
        saved_val = model.tok_emb.weight[0, 0].clone()
        model.tok_emb.weight[0, 0] = float("nan")
    ok, bad = check_checkpoint_finite(model, optimizer=opt)
    assert not ok and any("tok_emb.weight" in name for name in bad)

    with pytest.raises(NonFiniteCheckpointError):
        save_training_checkpoint(ckpt_root, step=2, model=model, optimizer=opt, keep_last_n=1)

    assert find_latest_checkpoint(ckpt_root) == ckpt_root / "step_00000001"
    assert not (ckpt_root / "step_00000002").exists()
    assert not list(ckpt_root.glob(".tmp_*"))

    # Restore weight, run one step to populate optimizer state, then poison optimizer exp_avg.
    with torch.no_grad():
        model.tok_emb.weight[0, 0] = saved_val
    x = torch.randint(0, 128, (1, 8))
    out = model(x, num_steps=1, labels=x)
    assert out.loss_main is not None
    out.loss_main.backward()
    opt.step()

    first_state = next(iter(opt.state.values()))
    first_state["exp_avg"].fill_(float("inf"))
    with pytest.raises(NonFiniteCheckpointError, match="optim:"):
        save_training_checkpoint(ckpt_root, step=3, model=model, optimizer=opt, keep_last_n=1)

    assert find_latest_checkpoint(ckpt_root) == ckpt_root / "step_00000001"
    assert not list(ckpt_root.glob(".tmp_*"))


def test_checkpoint_enospc_cleanup_and_backup_rollback(tmp_path: Path) -> None:
    model, opt = _tiny_model_and_opt()
    ckpt_root = tmp_path / "ckpts"

    save_training_checkpoint(ckpt_root, step=5, model=model, optimizer=opt, keep_last_n=2)
    ref_weight = model.tok_emb.weight.detach().clone()

    # 1. Simulate ENOSPC during torch.save -> staging dir removed, step 5 intact.
    with mock.patch(
        "looped_tf.checkpoint.torch.save",
        side_effect=OSError(errno.ENOSPC, "No space left on device"),
    ):
        with pytest.raises(OSError) as excinfo:
            save_training_checkpoint(ckpt_root, step=6, model=model, optimizer=opt, keep_last_n=2)
    assert excinfo.value.errno == errno.ENOSPC
    assert not list(ckpt_root.glob(".tmp_*"))
    assert not (ckpt_root / "step_00000006").exists()
    assert find_latest_checkpoint(ckpt_root) == ckpt_root / "step_00000005"

    # 2. Simulate ENOSPC during latest.txt replace -> temp latest removed, old latest.txt intact.
    real_replace = os.replace

    def fail_latest_replace(src, dst):
        if Path(dst).name == "latest.txt":
            raise OSError(errno.ENOSPC, "No space left on device")
        return real_replace(src, dst)

    with mock.patch("looped_tf.checkpoint.os.replace", side_effect=fail_latest_replace):
        with pytest.raises(OSError) as excinfo:
            save_training_checkpoint(ckpt_root, step=7, model=model, optimizer=opt, keep_last_n=2)
    assert excinfo.value.errno == errno.ENOSPC
    assert not (ckpt_root / ".latest.txt.tmp").exists()
    assert (ckpt_root / "latest.txt").read_text(encoding="utf-8").strip() == "step_00000005"

    # 3. Simulate failure when replacing existing step_00000005 -> backup restored cleanly.
    def fail_tmp_to_ckpt(src, dst):
        if Path(src).name == ".tmp_step_00000005" and Path(dst).name == "step_00000005":
            raise OSError(errno.EIO, "Simulated I/O error during replace")
        return real_replace(src, dst)

    with torch.no_grad():
        model.tok_emb.weight.add_(1.0)
    with mock.patch("looped_tf.checkpoint.os.replace", side_effect=fail_tmp_to_ckpt):
        with pytest.raises(OSError) as excinfo:
            save_training_checkpoint(ckpt_root, step=5, model=model, optimizer=opt, keep_last_n=2)
    assert excinfo.value.errno == errno.EIO
    assert not list(ckpt_root.glob(".tmp_*"))
    assert not (ckpt_root / ".old_step_00000005").exists()

    # Verify original step_00000005 weights were preserved verbatim.
    m_check, o_check = _tiny_model_and_opt()
    loaded_step = load_training_checkpoint(ckpt_root / "step_00000005", m_check, o_check)
    assert loaded_step == 5
    assert torch.equal(m_check.tok_emb.weight, ref_weight)


def test_checkpoint_validation_pruning_and_corrupt_latest(tmp_path: Path) -> None:
    model, opt = _tiny_model_and_opt()
    ckpt_root = tmp_path / "ckpts"

    # Zero-byte files and empty dcp/ directory must be rejected.
    zero_dir = ckpt_root / "step_00000010"
    zero_dir.mkdir(parents=True)
    (zero_dir / "trainer_state.pt").write_bytes(b"")
    (zero_dir / "model_optim.pt").write_bytes(b"")
    assert not _is_valid_checkpoint_dir(zero_dir)

    empty_dcp = ckpt_root / "step_00000011"
    (empty_dcp / "dcp").mkdir(parents=True)
    (empty_dcp / "trainer_state.pt").write_bytes(b"ok")
    assert not _is_valid_checkpoint_dir(empty_dcp)

    # Save 1 valid checkpoint while 2 corrupt higher-step dirs exist -> keep_last_n=1 keeps valid one!
    save_training_checkpoint(ckpt_root, step=3, model=model, optimizer=opt, keep_last_n=1)
    assert _is_valid_checkpoint_dir(ckpt_root / "step_00000003")

    # Corrupt latest.txt with invalid UTF-8 and path traversal -> falls back to step_00000003.
    (ckpt_root / "latest.txt").write_bytes(b"\xff\xfe\x00bad")
    assert find_latest_checkpoint(ckpt_root) == ckpt_root / "step_00000003"
    (ckpt_root / "latest.txt").write_text("../step_00000003\n", encoding="utf-8")
    assert find_latest_checkpoint(ckpt_root) == ckpt_root / "step_00000003"


def test_launch_hpc_env_and_data_dir_preflight(tmp_path: Path) -> None:
    launch_sh = REPO_ROOT / "scripts" / "launch_hpc.sh"

    # Pilot with missing custom --data-dir fails fast.
    bad_pilot = subprocess.run(
        ["bash", str(launch_sh), "pilot", "--data-dir", str(tmp_path / "missing"), "--dry-run"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert bad_pilot.returncode != 0
    assert "Missing dataset metadata" in bad_pilot.stderr

    # SFT dry-run does not require pretraining shards meta.json and emits valid sft.py CLI flags.
    fake_ckpt = tmp_path / "ckpt"
    fake_ckpt.mkdir()
    fake_train = tmp_path / "train.jsonl"
    fake_train.write_text("", encoding="utf-8")
    sft_ok = subprocess.run(
        [
            "bash",
            str(launch_sh),
            "sft",
            str(fake_ckpt),
            "--train-jsonl",
            str(fake_train),
            "--no-packing",
            "--dry-run",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    assert "TORCH_NCCL_ASYNC_ERROR_HANDLING=1" in sft_ok.stdout
    assert "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True" in sft_ok.stdout
    assert "TOKENIZERS_PARALLELISM=false" in sft_ok.stdout
    assert "--data-dir" not in sft_ok.stdout
    assert "--train-jsonl" in sft_ok.stdout
    assert "--no-packing" in sft_ok.stdout

    # Verify scripts/sft.py actually accepts every flag emitted after `scripts/sft.py`.
    cmd_line = sft_ok.stdout.strip().splitlines()[-1]
    assert "scripts/sft.py " in cmd_line
    sft_args = cmd_line.split("scripts/sft.py ", 1)[1].split()
    check_parse = subprocess.run(
        [
            str(REPO_ROOT / ".venv" / "bin" / "python"),
            "-c",
            (
                "import sys, importlib.util, unittest.mock; "
                "spec = importlib.util.spec_from_file_location('sft_mod', 'scripts/sft.py'); "
                "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); "
                "sys.argv = ['scripts/sft.py'] + sys.argv[1:]; "
                "unittest.mock.patch.object(m, 'run_sft', return_value=None).start(); "
                "m.main()"
            ),
            *sft_args,
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert check_parse.returncode == 0, f"sft.py rejected emitted CLI args {sft_args}:\n{check_parse.stderr}"
