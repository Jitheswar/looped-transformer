"""Stage 1 & Stage 3 pre-flight verification tests for 3x NVIDIA A100-80GB."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from looped_tf import load_yaml_config

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import calc_hpc_batch  # noqa: E402


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


@pytest.mark.parametrize(
    "rel_path,expected_gbt_range",
    [
        ("configs/pilot_150m.yaml", (450_000, 650_000)),
        ("configs/prod_1b.yaml", (1_000_000, 1_500_000)),
    ],
)
def test_hpc_configs_schema_and_vram_gate(
    rel_path: str, expected_gbt_range: tuple[int, int]
) -> None:
    cfg_path = REPO_ROOT / rel_path
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert raw["model"]["vocab_size"] == 50304
    assert raw["model"]["halting_probe"] == "coda"
    assert raw["train"]["data_dir"] == "data/pilot_mix_shards"
    assert raw["train"]["tokenizer"] == "hf:tokenizers/looped_50k/tokenizer.json"

    mb = int(raw["train"]["micro_batch_size"])
    ga = int(raw["train"]["grad_accum"])
    sl = int(raw["train"]["seq_len"])
    assert _is_power_of_two(mb), f"{rel_path}: micro_batch_size={mb} is not power of 2"
    assert _is_power_of_two(sl), f"{rel_path}: seq_len={sl} is not power of 2"
    assert ga >= 1

    model_cfg, train_cfg = load_yaml_config(cfg_path)
    assert model_cfg.vocab_size == 50304
    assert model_cfg.halting_probe == "coda"
    assert train_cfg.micro_batch_size == mb
    assert train_cfg.grad_accum == ga
    assert train_cfg.seq_len == sl
    assert train_cfg.total_steps == int(raw["train"]["total_steps"])
    assert train_cfg.data_dir == "data/pilot_mix_shards"
    assert train_cfg.tokenizer == "hf:tokenizers/looped_50k/tokenizer.json"
    assert train_cfg.distributed_strategy == "fsdp"

    sol = calc_hpc_batch.analyze_config(cfg_path, world_size=3, gpu_vram_gb=80.0)
    lo, hi = expected_gbt_range
    assert lo <= sol.global_batch_tokens <= hi, (
        f"{rel_path}: global_batch_tokens={sol.global_batch_tokens:,} outside [{lo:,}, {hi:,}]"
    )
    assert sol.vram.peak_vram_gb < 68.0, (
        f"{rel_path}: estimated peak VRAM {sol.vram.peak_vram_gb:.2f} GB >= 68.0 GB"
    )

    doubled = calc_hpc_batch.estimate_peak_vram(
        model_cfg, train_cfg, micro_batch_size=mb * 2, world_size=3, gpu_vram_gb=80.0
    )
    assert doubled.peak_vram_gb > 68.0, (
        f"{rel_path}: expected 2*micro_batch_size ({mb * 2}) to exceed 68.0 GB, "
        f"got {doubled.peak_vram_gb:.2f} GB"
    )


def test_calc_hpc_batch_cli_json() -> None:
    proc = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "calc_hpc_batch.py"), "--json"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    items = json.loads(proc.stdout)
    assert len(items) == 2
    by_name = {Path(item["config_path"]).name: item for item in items}
    assert "pilot_150m.yaml" in by_name
    assert "prod_1b.yaml" in by_name
    for name, item in by_name.items():
        assert item["world_size"] == 3
        assert item["vram"]["peak_vram_gb"] < 68.0, f"{name} exceeded 68 GB"
        assert item["total_steps_3b"] > 0


def test_launch_hpc_script_executable_and_dry_runs(tmp_path: Path) -> None:
    launch_sh = SCRIPTS_DIR / "launch_hpc.sh"
    assert launch_sh.is_file()
    assert os.access(launch_sh, os.X_OK), "scripts/launch_hpc.sh must be executable"

    # Pilot dry-run
    p_res = subprocess.run(
        [str(launch_sh), "pilot", "--dry-run"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    assert "--standalone --nproc_per_node=3 scripts/train.py" in p_res.stdout
    assert "--config configs/pilot_150m.yaml" in p_res.stdout
    assert "--resume auto" in p_res.stdout
    assert "TORCH_NCCL_ASYNC_ERROR_HANDLING=1" in p_res.stdout
    assert "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True" in p_res.stdout
    assert "OMP_NUM_THREADS=4" in p_res.stdout

    # Prod dry-run
    pr_res = subprocess.run(
        [str(launch_sh), "prod", "--dry-run"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    assert "--standalone --nproc_per_node=3 scripts/train.py" in pr_res.stdout
    assert "--config configs/prod_1b.yaml" in pr_res.stdout
    assert "--resume auto" in pr_res.stdout

    # SFT dry-run with existing checkpoint path
    fake_ckpt = tmp_path / "ckpt_dir"
    fake_ckpt.mkdir()
    sft_res = subprocess.run(
        [str(launch_sh), "sft", str(fake_ckpt), "--dry-run"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    assert "--standalone --nproc_per_node=3 scripts/sft.py" in sft_res.stdout
    assert "--config configs/sft_general.yaml" in sft_res.stdout
    assert f"--init-from {fake_ckpt}" in sft_res.stdout
    assert "--resume auto" in sft_res.stdout

    # SFT without checkpoint path fails cleanly
    missing_arg = subprocess.run(
        [str(launch_sh), "sft"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert missing_arg.returncode != 0

    # SFT with nonexistent checkpoint fails cleanly
    missing_ckpt = subprocess.run(
        [str(launch_sh), "sft", str(tmp_path / "does_not_exist"), "--dry-run"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert missing_ckpt.returncode != 0


def test_config_rejects_float16_invalid_log_interval_and_unknown_yaml_keys(
    tmp_path: Path,
) -> None:
    from looped_tf import TrainConfig

    with pytest.raises(ValueError, match="float16"):
        TrainConfig(dtype="float16")

    for bad_interval in (0, -1, True):
        with pytest.raises(ValueError, match="log_interval"):
            TrainConfig(log_interval=bad_interval)  # type: ignore[arg-type]

    nested_bad_train = tmp_path / "nested_bad_train.yaml"
    nested_bad_train.write_text(
        yaml.safe_dump({"model": {"d_model": 64, "n_heads": 4, "n_kv_heads": 2}, "train": {"grad_acum": 2}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="grad_acum"):
        load_yaml_config(nested_bad_train)

    nested_bad_model = tmp_path / "nested_bad_model.yaml"
    nested_bad_model.write_text(
        yaml.safe_dump({"model": {"d_modl": 64}, "train": {"batch_size": 2}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="d_modl"):
        load_yaml_config(nested_bad_model)

    nested_bad_top = tmp_path / "nested_bad_top.yaml"
    nested_bad_top.write_text(
        yaml.safe_dump({"model": {}, "train": {}, "typo_section": {}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="typo_section"):
        load_yaml_config(nested_bad_top)

    flat_bad = tmp_path / "flat_bad.yaml"
    flat_bad.write_text(
        yaml.safe_dump({"d_model": 64, "n_heads": 4, "n_kv_heads": 2, "bogus_key": 123}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="bogus_key"):
        load_yaml_config(flat_bad)

    cli_res = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "train.py"),
            "--config",
            str(REPO_ROOT / "configs" / "tiny_debug.yaml"),
            "--log-interval",
            "0",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert cli_res.returncode != 0
    assert "log_interval" in cli_res.stderr

