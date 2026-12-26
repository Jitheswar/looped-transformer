"""Regression tests locking Pass 2 Track E fixes on config.py (E2-M1, E2-L2)."""

from __future__ import annotations

from pathlib import Path

import pytest

from looped_tf import LoopedTransformerConfig, TrainConfig, load_yaml_config


@pytest.mark.parametrize(
    "kwargs",
    [
        {"vocab_size": True},
        {"d_model": True},
        {"d_model": 2, "n_heads": True, "n_kv_heads": True},
        {"mlp_hidden_dim": True},
        {"prelude_layers": False},
        {"core_layers": True},
        {"coda_layers": False},
        {"max_seq_len": True},
        {"r_min": True},
        {"r_max": True},
        {"default_r": True},
        {"k_bptt": True},
        {"cdb_min_batch": True},
        {"vocab_size": 256.5},
        {"core_layers": 2.5},
        {"max_seq_len": 64.5},
        {"tie_word_embeddings": "false"},
        {"use_step_embeddings": 1},
        {"use_qk_norm": "false"},
        {"use_gated_attn": 0},
        {"use_stateloop": "true"},
        {"use_mtp": None},
        {"rope_theta": "1e4"},
        {"rms_norm_eps": None},
        {"r_mean": "8.0"},
        {"halting_tau": False},
    ],
)
def test_e2_m1_model_config_strict_types(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        LoopedTransformerConfig(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"batch_size": True},
        {"grad_accum": True},
        {"seq_len": True},
        {"max_steps": True},
        {"warmup_steps": True},
        {"eval_batches": True},
        {"keep_last_n": True},
        {"eval_interval": True},
        {"checkpoint_interval": True},
        {"muon_ns_steps": True},
        {"seed": True},
        {"batch_size": 2.5},
        {"max_steps": 10.5},
        {"log_interval": 1.0},
        {"use_sdpa": "true"},
        {"compile_model": "false"},
        {"activation_checkpointing": 1},
        {"eval_depths": []},
        {"eval_depths": ()},
        {"eval_depths": ""},
        {"eval_depths": "4"},
        {"eval_depths": [4, True]},
        {"lr": "3e-4"},
        {"lr": None},
        {"weight_decay": True},
        {"muon_lr": "1e-4"},
        {"peak_tflops": False},
    ],
)
def test_e2_m1_train_config_strict_types(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        TrainConfig(**kwargs)  # type: ignore[arg-type]


def test_e2_m1_setters_and_alias_collisions() -> None:
    tc = TrainConfig()
    for bad in (True, False, 2.9, 1.0, "4", None, 0, -1):
        with pytest.raises(ValueError):
            tc.micro_batch_size = bad  # type: ignore[assignment]
        with pytest.raises(ValueError):
            tc.total_steps = bad  # type: ignore[assignment]

    for bad_dict in (
        {"micro_batch_size": True, "batch_size": 1},
        {"micro_batch_size": 1, "batch_size": True},
        {"total_steps": True, "max_steps": 1},
        {"total_steps": 1, "max_steps": True},
        {"micro_batch_size": None},
        {"micro_batch_size": None, "batch_size": None},
        {"total_steps": None},
        {"total_steps": 1.0, "max_steps": 1},
    ):
        with pytest.raises(ValueError):
            TrainConfig.from_dict(bad_dict)

    assert TrainConfig.from_dict({"micro_batch_size": 4, "batch_size": 4}).batch_size == 4
    assert TrainConfig.from_dict({"total_steps": 10, "max_steps": 10}).max_steps == 10


def test_e2_l2_rejects_duplicate_yaml_keys(tmp_path: Path) -> None:
    p_nested = tmp_path / "dup_nested.yaml"
    p_nested.write_text(
        "model:\n  d_model: 64\n  d_model: 128\ntrain:\n  batch_size: 2\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate YAML key"):
        load_yaml_config(p_nested)

    p_train = tmp_path / "dup_train.yaml"
    p_train.write_text(
        "model:\n  d_model: 64\ntrain:\n  batch_size: 2\n  batch_size: 8\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate YAML key"):
        load_yaml_config(p_train)

    p_flat = tmp_path / "dup_flat.yaml"
    p_flat.write_text("d_model: 64\nd_model: 32\nbatch_size: 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate YAML key"):
        load_yaml_config(p_flat)

    p_top = tmp_path / "dup_top.yaml"
    p_top.write_text(
        "model:\n  d_model: 64\nmodel:\n  d_model: 128\ntrain:\n  batch_size: 2\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate YAML key"):
        load_yaml_config(p_top)
