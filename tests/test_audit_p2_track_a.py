"""Pass 2 Track A regression tests (A2-H1, A2-M1, A2-M2, A2-M3, A2-M4, A2-L1)."""

from __future__ import annotations

import json
import math
import os
import shutil
import stat
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import yaml
from safetensors.torch import load_file

from looped_tf import (
    LoopedTransformerConfig,
    PreludeCoreCodaLM,
    evaluate_contraction_and_depths,
    find_latest_checkpoint,
    load_training_checkpoint,
    save_training_checkpoint,
)
from looped_tf.checkpoint import _is_valid_checkpoint_dir

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAIN_SCRIPT = REPO_ROOT / "scripts" / "train.py"
LAUNCH_HPC = REPO_ROOT / "scripts" / "launch_hpc.sh"
VERIFY_FSDP = REPO_ROOT / "scripts" / "verify_multigpu_fsdp.sh"


def _tiny_cfg(**overrides: Any) -> LoopedTransformerConfig:
    base: dict[str, Any] = dict(
        vocab_size=96,
        d_model=32,
        n_heads=2,
        n_kv_heads=1,
        mlp_hidden_dim=64,
        prelude_layers=1,
        core_layers=1,
        coda_layers=1,
        max_seq_len=32,
        r_min=2,
        r_max=2,
        r_mean=2.0,
        r_sigma=0.1,
        default_r=2,
        k_bptt=2,
        aux_depth_loss_weight=0.0,
        use_qk_norm=True,
        use_gated_attn=True,
        use_mtp=False,
    )
    base.update(overrides)
    return LoopedTransformerConfig(**base)


def _write_shards(data_dir: Path, vocab_size: int = 96, n_tokens: int = 4096) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    arr = np.random.default_rng(1).integers(0, vocab_size, size=n_tokens, dtype=np.uint16)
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


def _write_tiny_yaml(cfg_path: Path, data_dir: Path, *, max_steps: int = 2) -> None:
    cfg = {
        "model": {
            "vocab_size": 96,
            "d_model": 32,
            "n_heads": 2,
            "n_kv_heads": 1,
            "mlp_hidden_dim": 64,
            "prelude_layers": 1,
            "core_layers": 1,
            "coda_layers": 1,
            "max_seq_len": 32,
            "r_min": 2,
            "r_max": 2,
            "r_mean": 2.0,
            "default_r": 2,
            "k_bptt": 2,
            "aux_depth_loss_weight": 0.0,
        },
        "train": {
            "micro_batch_size": 2,
            "seq_len": 16,
            "lr": 1.0e-3,
            "total_steps": max_steps,
            "warmup_steps": 1,
            "dtype": "float32",
            "distributed_strategy": "single",
            "data_dir": str(data_dir),
            "log_interval": 1,
            "eval_interval": 0,
            "checkpoint_interval": 0,
            "optimizer": "adamw",
            "seed": 42,
        },
    }
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")


# ---------------------------------------------------------------------------
# A2-H1: Normal completion with NonFiniteCheckpointError must never export NaN
# ---------------------------------------------------------------------------


def test_a2_h1_nonfinite_final_checkpoint_refuses_export_and_exits_nonzero(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    _write_shards(data_dir)
    cfg_path = tmp_path / "cfg.yaml"
    _write_tiny_yaml(cfg_path, data_dir, max_steps=2)

    # Adversarial case: inject NaN right before final save_training_checkpoint on normal completion.
    out_bad = tmp_path / "out_bad"
    driver = f"""
import importlib.util, sys, torch
spec = importlib.util.spec_from_file_location('tr_a2h1', {str(TRAIN_SCRIPT)!r})
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
orig_save = m.save_training_checkpoint
def inject_nan(*a, **kw):
    with torch.no_grad():
        next(kw['model'].parameters()).fill_(float('nan'))
    return orig_save(*a, **kw)
m.save_training_checkpoint = inject_nan
sys.argv = ['train.py', '--config', {str(cfg_path)!r}, '--output-dir', {str(out_bad)!r}]
m.main()
"""
    res_bad = subprocess.run(
        [sys.executable, "-c", driver],
        cwd=str(REPO_ROOT),
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res_bad.returncode != 0, (
        f"Expected non-zero exit when final save raises NonFiniteCheckpointError:\n{res_bad.stdout}\n{res_bad.stderr}"
    )
    assert not (out_bad / "model.safetensors").exists(), "Must not export model.safetensors with NaN weights"
    alerts = [
        json.loads(line)
        for line in (out_bad / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip() and json.loads(line).get("kind") == "NONFINITE_CHECKPOINT_SKIPPED"
    ]
    assert alerts, "Expected NONFINITE_CHECKPOINT_SKIPPED alert in metrics.jsonl"

    # Control: normal finite run exits 0 and writes finite model.safetensors.
    out_ok = tmp_path / "out_ok"
    res_ok = subprocess.run(
        [sys.executable, str(TRAIN_SCRIPT), "--config", str(cfg_path), "--output-dir", str(out_ok)],
        cwd=str(REPO_ROOT),
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res_ok.returncode == 0, f"Control finite run failed:\n{res_ok.stderr}\n{res_ok.stdout}"
    sd = load_file(str(out_ok / "model.safetensors"))
    assert sd and all(torch.isfinite(v).all() for v in sd.values())


# ---------------------------------------------------------------------------
# A2-M1: _is_valid_checkpoint_dir rejects corrupt rank_0_state, bad zip, bad step
# ---------------------------------------------------------------------------


def test_a2_m1_is_valid_checkpoint_dir_rejects_corrupt_rank0_zip_and_step(tmp_path: Path) -> None:
    cfg = _tiny_cfg()
    model = PreludeCoreCodaLM(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    base_root = tmp_path / "base"
    save_training_checkpoint(base_root, step=1, model=model, optimizer=opt, keep_last_n=5)
    save_training_checkpoint(base_root, step=2, model=model, optimizer=opt, keep_last_n=5)

    # Control: intact checkpoint is valid and loads step 2.
    assert _is_valid_checkpoint_dir(base_root / "step_00000002")
    assert load_training_checkpoint(base_root, model=model, optimizer=opt) == 2

    # 3a: Corrupt/truncated rank_0_state.pt -> invalid, falls back to step 1.
    r_3a = tmp_path / "case_3a"
    shutil.copytree(base_root, r_3a)
    (r_3a / "step_00000002" / "rank_0_state.pt").write_bytes(b"corrupt_rank_state")
    assert not _is_valid_checkpoint_dir(r_3a / "step_00000002")
    found_3a = find_latest_checkpoint(r_3a)
    assert found_3a is not None and found_3a.name == "step_00000001"
    assert load_training_checkpoint(r_3a, model=model, optimizer=opt) == 1

    # 3b-i: Valid ZIP model_optim.pt with data.pkl but missing PyTorch version record.
    r_3b1 = tmp_path / "case_3b_missing_version"
    shutil.copytree(base_root, r_3b1)
    with zipfile.ZipFile(r_3b1 / "step_00000002" / "model_optim.pt", "w") as zf:
        zf.writestr("archive/data.pkl", b"not_valid_pickle")
    assert not _is_valid_checkpoint_dir(r_3b1 / "step_00000002")
    assert load_training_checkpoint(r_3b1, model=model, optimizer=opt) == 1

    # 3b-ii: Valid ZIP model_optim.pt with both version and data.pkl, but corrupt pickle bytes.
    r_3b2 = tmp_path / "case_3b_bad_pickle"
    shutil.copytree(base_root, r_3b2)
    with zipfile.ZipFile(r_3b2 / "step_00000002" / "model_optim.pt", "w") as zf:
        zf.writestr("archive/version", b"3\n")
        zf.writestr("archive/data.pkl", b"not_valid_pickle")
    assert not _is_valid_checkpoint_dir(r_3b2 / "step_00000002")
    assert load_training_checkpoint(r_3b2, model=model, optimizer=opt) == 1

    # 3b-iii: Real model_optim.pt with corrupted payload byte (ZIP CRC mismatch).
    r_3b3 = tmp_path / "case_3b_bad_crc"
    shutil.copytree(base_root, r_3b3)
    mo_path = r_3b3 / "step_00000002" / "model_optim.pt"
    raw = bytearray(mo_path.read_bytes())
    with zipfile.ZipFile(mo_path, "r") as zf:
        first_info = next(i for i in zf.infolist() if i.file_size > 0)
        hdr = first_info.header_offset
    fname_len = int.from_bytes(raw[hdr + 26 : hdr + 28], "little")
    extra_len = int.from_bytes(raw[hdr + 28 : hdr + 30], "little")
    raw[hdr + 30 + fname_len + extra_len] ^= 0xFF
    mo_path.write_bytes(bytes(raw))
    assert not _is_valid_checkpoint_dir(r_3b3 / "step_00000002")
    assert load_training_checkpoint(r_3b3, model=model, optimizer=opt) == 1

    # 3c: Invalid trainer_state["step"] types/values (str, bool, negative, float).
    for label, bad_step in [("str", "not_an_int"), ("bool", True), ("neg", -1), ("float", 2.5)]:
        r_3c = tmp_path / f"case_3c_{label}"
        shutil.copytree(base_root, r_3c)
        ts_path = r_3c / "step_00000002" / "trainer_state.pt"
        ts = torch.load(ts_path, map_location="cpu", weights_only=True)
        ts["step"] = bad_step
        torch.save(ts, ts_path)
        assert not _is_valid_checkpoint_dir(r_3c / "step_00000002"), f"Accepted bad step={bad_step!r}"
        assert load_training_checkpoint(r_3c, model=model, optimizer=opt) == 1


# ---------------------------------------------------------------------------
# A2-M2: verify_multigpu_fsdp.sh checks nvidia-smi exit code & CUDA_VISIBLE_DEVICES
# ---------------------------------------------------------------------------


def test_a2_m2_verify_multigpu_fsdp_stdout_error_and_cuda_visible_devices(tmp_path: Path) -> None:
    def _run_case(name: str, smi_body: str, cvd: str | None) -> subprocess.CompletedProcess[str]:
        fake_bin = tmp_path / f"bin_{name}"
        fake_bin.mkdir()
        smi = fake_bin / "nvidia-smi"
        smi.write_text(smi_body, encoding="utf-8")
        smi.chmod(smi.stat().st_mode | stat.S_IXUSR)
        env = dict(os.environ)
        env["PATH"] = f"{fake_bin}:{env.get('PATH', '')}"
        if cvd is None:
            env.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            env["CUDA_VISIBLE_DEVICES"] = cvd
        return subprocess.run(
            ["bash", str(VERIFY_FSDP)],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
        )

    # Probe 6a: nvidia-smi writes 2 error lines to stdout and exits 9.
    r6a = _run_case(
        "6a",
        "#!/usr/bin/env bash\n"
        'echo "NVIDIA-SMI has failed because it could not communicate with the NVIDIA driver."\n'
        'echo "Make sure that the latest NVIDIA driver is installed and running."\n'
        "exit 9\n",
        cvd=None,
    )
    assert r6a.returncode == 0
    assert "[SKIP] Detected 0 GPU(s)" in r6a.stdout

    # Probe 6b: 2 physical GPUs masked by CUDA_VISIBLE_DEVICES="", "0", "-1".
    two_gpu = "#!/usr/bin/env bash\necho 'NVIDIA A100'\necho 'NVIDIA A100'\nexit 0\n"
    r6b_empty = _run_case("6b_empty", two_gpu, cvd="")
    assert r6b_empty.returncode == 0
    assert "[SKIP] Detected 0 GPU(s)" in r6b_empty.stdout

    r6b_one = _run_case("6b_one", two_gpu, cvd="0")
    assert r6b_one.returncode == 0
    assert "[SKIP] Detected 1 GPU(s)" in r6b_one.stdout

    r6b_neg = _run_case("6b_neg", two_gpu, cvd="-1")
    assert r6b_neg.returncode == 0
    assert "[SKIP] Detected 0 GPU(s)" in r6b_neg.stdout

    # Control: 1-GPU nvidia-smi skips cleanly with Detected 1 GPU(s).
    one_gpu = "#!/usr/bin/env bash\necho 'NVIDIA A100'\nexit 0\n"
    r_ctrl = _run_case("ctrl_1gpu", one_gpu, cvd=None)
    assert r_ctrl.returncode == 0
    assert "[SKIP] Detected 1 GPU(s)" in r_ctrl.stdout


# ---------------------------------------------------------------------------
# A2-M3: evaluate_contraction_and_depths propagates NaN into val_ppl
# ---------------------------------------------------------------------------


def test_a2_m3_eval_val_ppl_propagates_nan() -> None:
    cfg = _tiny_cfg()
    torch.manual_seed(0)
    model = PreludeCoreCodaLM(cfg).eval()
    x = torch.randint(0, cfg.vocab_size, (2, 8))

    # Case 1: All labels masked (-100) -> val_loss=nan, val_ppl=nan (not exp(20)).
    y_masked = torch.full((2, 8), -100, dtype=torch.long)
    res_masked = evaluate_contraction_and_depths(model, [(x, y_masked)], depths=(1, 2), max_diag_steps=2)
    assert math.isnan(res_masked["val_loss_r1"])
    assert math.isnan(res_masked["val_ppl_r1"])
    assert math.isnan(res_masked["val_loss_r2"])
    assert math.isnan(res_masked["val_ppl_r2"])

    # Case 2: NaN weights -> val_loss=nan, val_ppl=nan.
    y_ok = torch.randint(0, cfg.vocab_size, (2, 8))
    model_nan = PreludeCoreCodaLM(cfg).eval()
    with torch.no_grad():
        model_nan.lm_head.weight.fill_(float("nan"))
    res_nan = evaluate_contraction_and_depths(model_nan, [(x, y_ok)], depths=(1,), max_diag_steps=1)
    assert math.isnan(res_nan["val_loss_r1"])
    assert math.isnan(res_nan["val_ppl_r1"])

    # Control: finite labels and weights -> finite val_ppl == exp(min(20.0, val_loss)).
    res_ok = evaluate_contraction_and_depths(model, [(x, y_ok)], depths=(1,), max_diag_steps=1)
    assert math.isfinite(res_ok["val_loss_r1"])
    assert res_ok["val_ppl_r1"] == pytest.approx(math.exp(min(20.0, res_ok["val_loss_r1"])), rel=1e-12)


# ---------------------------------------------------------------------------
# A2-M4: Preemption polled immediately after eval, periodic save, and before export
# ---------------------------------------------------------------------------


def test_a2_m4_preemption_during_eval_stops_immediately(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    _write_shards(data_dir)
    cfg_path = tmp_path / "cfg.yaml"
    _write_tiny_yaml(cfg_path, data_dir, max_steps=4)

    for max_steps in (4, 2):
        out_dir = tmp_path / f"out_eval_{max_steps}"
        done_file = tmp_path / f"done_eval_{max_steps}"
        driver = f"""
import importlib.util, os, signal, sys
spec = importlib.util.spec_from_file_location('tr_eval_sig', {str(TRAIN_SCRIPT)!r})
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
orig_eval = m.evaluate_contraction_and_depths
def eval_and_sig(*a, **kw):
    res = orig_eval(*a, **kw)
    os.kill(os.getpid(), signal.SIGUSR1)
    return res
m.evaluate_contraction_and_depths = eval_and_sig
os.environ['LOOPED_TF_PREEMPT_DONE_FILE'] = {str(done_file)!r}
sys.argv = [
    'train.py', '--config', {str(cfg_path)!r}, '--output-dir', {str(out_dir)!r},
    '--strategy', 'single', '--max-steps', '{max_steps}', '--eval-interval', '2', '--eval-batches', '1',
]
m.main()
"""
        res = subprocess.run(
            [sys.executable, "-c", driver],
            cwd=str(REPO_ROOT),
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert res.returncode == 0, f"max_steps={max_steps} failed:\n{res.stderr}\n{res.stdout}"
        recs = [json.loads(l) for l in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        train_steps = [r["step"] for r in recs if r.get("type") == "train"]
        assert train_steps == [1, 2], f"max_steps={max_steps}: expected stop at step 2, got {train_steps}"
        assert not (out_dir / "model.safetensors").exists(), (
            f"max_steps={max_steps}: must skip save_pretrained on preemption during eval"
        )
        assert done_file.is_file(), f"max_steps={max_steps}: expected LOOPED_TF_PREEMPT_DONE_FILE"
        latest = find_latest_checkpoint(out_dir / "checkpoints")
        assert latest is not None and latest.name == "step_00000002"


def test_a2_m4_preemption_during_periodic_save_and_before_export(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    _write_shards(data_dir)
    cfg_path = tmp_path / "cfg.yaml"
    _write_tiny_yaml(cfg_path, data_dir, max_steps=4)

    # (a) SIGUSR1 during step-2 periodic save (max_steps=4): stop after step 2, save ONLY ONCE.
    out_per = tmp_path / "out_periodic"
    done_per = tmp_path / "done_periodic"
    driver_per = f"""
import importlib.util, os, signal, sys
spec = importlib.util.spec_from_file_location('tr_per_sig', {str(TRAIN_SCRIPT)!r})
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
orig_save = m.save_training_checkpoint
saves = []
def save_and_sig(*a, **kw):
    saves.append(kw.get('step'))
    res = orig_save(*a, **kw)
    if len(saves) == 1:
        os.kill(os.getpid(), signal.SIGUSR1)
    return res
m.save_training_checkpoint = save_and_sig
os.environ['LOOPED_TF_PREEMPT_DONE_FILE'] = {str(done_per)!r}
sys.argv = [
    'train.py', '--config', {str(cfg_path)!r}, '--output-dir', {str(out_per)!r},
    '--strategy', 'single', '--max-steps', '4', '--checkpoint-interval', '2',
]
m.main()
print('SAVES_CALLED=' + str(saves))
"""
    res_per = subprocess.run(
        [sys.executable, "-c", driver_per],
        cwd=str(REPO_ROOT),
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res_per.returncode == 0, f"Periodic save preemption failed:\n{res_per.stderr}\n{res_per.stdout}"
    recs_per = [json.loads(l) for l in (out_per / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert [r["step"] for r in recs_per if r.get("type") == "train"] == [1, 2]
    assert "SAVES_CALLED=[2]" in res_per.stdout, f"Expected single save [2], got:\n{res_per.stdout}"
    assert not (out_per / "model.safetensors").exists()
    assert done_per.is_file()

    # (b) SIGUSR1 during final save_training_checkpoint (max_steps=2): skip slow save_pretrained.
    out_fin = tmp_path / "out_final_save_sig"
    done_fin = tmp_path / "done_final_save_sig"
    driver_fin = f"""
import importlib.util, os, signal, sys
spec = importlib.util.spec_from_file_location('tr_fin_sig', {str(TRAIN_SCRIPT)!r})
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
orig_save = m.save_training_checkpoint
def save_and_sig(*a, **kw):
    res = orig_save(*a, **kw)
    os.kill(os.getpid(), signal.SIGUSR1)
    return res
m.save_training_checkpoint = save_and_sig
os.environ['LOOPED_TF_PREEMPT_DONE_FILE'] = {str(done_fin)!r}
sys.argv = [
    'train.py', '--config', {str(cfg_path)!r}, '--output-dir', {str(out_fin)!r},
    '--strategy', 'single', '--max-steps', '2', '--checkpoint-interval', '0',
]
m.main()
"""
    res_fin = subprocess.run(
        [sys.executable, "-c", driver_fin],
        cwd=str(REPO_ROOT),
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res_fin.returncode == 0, f"Final save preemption failed:\n{res_fin.stderr}\n{res_fin.stdout}"
    assert not (out_fin / "model.safetensors").exists(), "Must skip save_pretrained when preempted before export"
    assert done_fin.is_file()
    latest_fin = find_latest_checkpoint(out_fin / "checkpoints")
    assert latest_fin is not None and latest_fin.name == "step_00000002"


# ---------------------------------------------------------------------------
# A2-L1: launch_hpc.sh intercepts --config / --config=* without duplication
# ---------------------------------------------------------------------------


def test_a2_l1_launch_hpc_config_deduplication_and_preflight(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    _write_shards(data_dir)
    custom_cfg = tmp_path / "custom.yaml"
    _write_tiny_yaml(custom_cfg, data_dir, max_steps=2)

    # Space-separated --config
    r_space = subprocess.run(
        ["bash", str(LAUNCH_HPC), "pilot", "--dry-run", "--config", str(custom_cfg), "--data-dir", str(data_dir)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert r_space.returncode == 0, f"--config dry-run failed:\n{r_space.stderr}\n{r_space.stdout}"
    cmd_space = r_space.stdout.strip().splitlines()[-1]
    assert cmd_space.count("--config") == 1, f"Duplicate --config emitted: {cmd_space}"
    assert "configs/pilot_150m.yaml" not in cmd_space
    assert f"--config {custom_cfg}" in cmd_space

    # Equals-separated --config=...
    r_eq = subprocess.run(
        ["bash", str(LAUNCH_HPC), "pilot", "--dry-run", f"--config={custom_cfg}", f"--data-dir={data_dir}"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert r_eq.returncode == 0, f"--config= dry-run failed:\n{r_eq.stderr}\n{r_eq.stdout}"
    cmd_eq = r_eq.stdout.strip().splitlines()[-1]
    assert cmd_eq.count("--config") == 1, f"Duplicate --config emitted: {cmd_eq}"
    assert "configs/pilot_150m.yaml" not in cmd_eq
    assert f"--config={custom_cfg}" in cmd_eq

    # Pre-flight must fail fast on nonexistent custom --config (instead of checking default config).
    missing_cfg = tmp_path / "does_not_exist.yaml"
    r_missing = subprocess.run(
        ["bash", str(LAUNCH_HPC), "pilot", "--dry-run", "--config", str(missing_cfg), "--data-dir", str(data_dir)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert r_missing.returncode == 1
    assert f"Missing config file: {missing_cfg}" in r_missing.stderr

    # Missing value after --config exits 2.
    r_noval = subprocess.run(
        ["bash", str(LAUNCH_HPC), "pilot", "--dry-run", "--config"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert r_noval.returncode == 2
