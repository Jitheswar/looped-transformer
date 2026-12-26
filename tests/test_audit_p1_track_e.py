"""Regression tests locking Pass 1 Track E fixes (config validation, DDP routing, streaming engine, eval dep)."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP

from looped_tf import (
    CDBStreamingEngine,
    LoopedTransformerConfig,
    PreludeCoreCodaLM,
    TrainConfig,
    load_yaml_config,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_config_rejects_conflicting_aliases(tmp_path: Path) -> None:
    p = tmp_path / "alias_collision.yaml"
    p.write_text(
        yaml.safe_dump(
            {
                "model": {"d_model": 64, "n_heads": 4, "n_kv_heads": 2},
                "train": {"micro_batch_size": 32, "batch_size": 4},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Conflicting values for micro_batch_size"):
        load_yaml_config(p)

    p2 = tmp_path / "alias_collision_steps.yaml"
    p2.write_text(
        yaml.safe_dump(
            {
                "model": {"d_model": 64, "n_heads": 4, "n_kv_heads": 2},
                "train": {"total_steps": 5000, "max_steps": 10},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Conflicting values for total_steps"):
        load_yaml_config(p2)

    # Matching duplicate aliases and single aliases remain valid.
    assert TrainConfig.from_dict({"micro_batch_size": 8, "batch_size": 8}).batch_size == 8
    assert TrainConfig.from_dict({"total_steps": 20, "max_steps": 20}).max_steps == 20
    assert TrainConfig.from_dict({"micro_batch_size": 16, "total_steps": 50}).batch_size == 16


@pytest.mark.parametrize("bad_val", [[], False, 0, "", [1, 2]])
def test_config_rejects_non_dict_yaml_sections(tmp_path: Path, bad_val: object) -> None:
    p = tmp_path / "bad_section.yaml"
    p.write_text(yaml.safe_dump({"model": bad_val, "train": {"batch_size": 2}}), encoding="utf-8")
    with pytest.raises(ValueError, match="must be a mapping"):
        load_yaml_config(p)

    p_train = tmp_path / "bad_train_section.yaml"
    p_train.write_text(yaml.safe_dump({"model": {"d_model": 64}, "train": bad_val}), encoding="utf-8")
    with pytest.raises(ValueError, match="must be a mapping"):
        load_yaml_config(p_train)


def test_config_validates_model_and_train_fields_and_cross_field(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="head_dim"):
        LoopedTransformerConfig(d_model=12, n_heads=4, n_kv_heads=2)
    with pytest.raises(ValueError, match="rms_norm_eps"):
        LoopedTransformerConfig(rms_norm_eps=0.0)
    with pytest.raises(ValueError, match="rope_theta"):
        LoopedTransformerConfig(rope_theta=0.0)
    with pytest.raises(ValueError, match="rope_theta"):
        LoopedTransformerConfig(rope_theta=-10.0)
    with pytest.raises(ValueError, match="max_seq_len"):
        LoopedTransformerConfig(max_seq_len=0)
    with pytest.raises(ValueError, match="max_seq_len"):
        LoopedTransformerConfig(max_seq_len=-4)
    with pytest.raises(ValueError, match="r_mean"):
        LoopedTransformerConfig(r_mean=float("nan"))
    with pytest.raises(ValueError, match="halting_tau"):
        LoopedTransformerConfig(halting_tau=float("nan"))
    with pytest.raises(ValueError, match="attn_dropout"):
        LoopedTransformerConfig(attn_dropout=1.0)

    for bad_kwargs in (
        {"max_steps": 0},
        {"max_steps": -5},
        {"warmup_steps": -1},
        {"weight_decay": -0.1},
        {"grad_clip": -1.0},
        {"beta1": 1.0},
        {"beta2": -0.1},
        {"eval_batches": 0},
        {"eval_depths": [4, 0]},
        {"eval_depths": [True]},
        {"lr": float("nan")},
        {"peak_tflops": float("inf")},
        {"peak_tflops": 0.0},
        {"dtype": "float16"},
    ):
        with pytest.raises(ValueError):
            TrainConfig(**bad_kwargs)

    tc = TrainConfig()
    with pytest.raises(ValueError, match="total_steps"):
        tc.total_steps = -10
    with pytest.raises(ValueError, match="total_steps"):
        tc.total_steps = False  # type: ignore[assignment]

    p_seq = tmp_path / "seq_mismatch.yaml"
    p_seq.write_text(
        yaml.safe_dump(
            {
                "model": {"d_model": 64, "n_heads": 4, "n_kv_heads": 2, "max_seq_len": 128},
                "train": {"seq_len": 256, "batch_size": 2},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="train.seq_len"):
        load_yaml_config(p_seq)


def test_config_rejects_falsy_non_dict_root_yaml(tmp_path: Path) -> None:
    for content in ("[]\n", "false\n", "0\n", '""\n'):
        p = tmp_path / "bad_root.yaml"
        p.write_text(content, encoding="utf-8")
        with pytest.raises(ValueError, match="Expected YAML mapping"):
            load_yaml_config(p)


def _ddp_calls_worker(rank: int, world_size: int, port: int, out_file: str, out_list) -> None:
    import gc
    import sys

    sys.path.insert(0, str(REPO_ROOT / "tests"))
    import test_distributed

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        cfg = test_distributed._small_config(aux_weight=0.1)
        ref = PreludeCoreCodaLM(cfg).float()
        init_sd = {k: v.detach().cpu().clone() for k, v in ref.state_dict().items()}
        g_ids = torch.randint(0, cfg.vocab_size, (4, 16))
        g_lbl = torch.randint(0, cfg.vocab_size, (4, 16))
        with torch.no_grad():
            g_s0 = ref.init_recurrent_state(ref.run_prelude(g_ids), generator=torch.Generator().manual_seed(555))

        calls = [0]
        orig_forward = DDP.forward

        def _counting_forward(self, *args, **kwargs):
            calls[0] += 1
            return orig_forward(self, *args, **kwargs)

        DDP.forward = _counting_forward  # type: ignore[method-assign]
        try:
            test_distributed._ddp_worker_body(
                rank, world_size, init_sd, g_ids, g_lbl, g_s0, out_file
            )
        finally:
            DDP.forward = orig_forward  # type: ignore[method-assign]
        out_list.append((rank, calls[0]))
        dist.barrier()
    finally:
        gc.collect()
        dist.destroy_process_group()
        gc.collect()


def test_distributed_worker_actually_invokes_ddp_forward(tmp_path: Path) -> None:
    port = _find_free_port()
    ctx = mp.get_context("spawn")
    mgr = ctx.Manager()
    out_list = mgr.list()
    out_file = str(tmp_path / "ddp_calls.pt")
    mp.spawn(_ddp_calls_worker, args=(2, port, out_file, out_list), nprocs=2, join=True)
    by_rank = dict(out_list)
    assert by_rank[0] >= 3 and by_rank[1] >= 3, f"Expected DDP.forward >= 3 calls/rank, got {by_rank}"


def test_opt_serving_test_exercises_real_streaming_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    sys.path.insert(0, str(REPO_ROOT / "tests"))
    import test_opt_serving

    def _poison(*args, **kwargs):
        raise RuntimeError("POISONED_STREAM_TOKEN_IDS")

    monkeypatch.setattr(CDBStreamingEngine, "stream_token_ids", _poison)
    with pytest.raises(RuntimeError, match="POISONED_STREAM_TOKEN_IDS"):
        test_opt_serving.test_incremental_utf8_streaming_and_sample_next_token(monkeypatch)


def test_eval_tests_collect_and_skip_cleanly_without_lm_eval() -> None:
    blocker = (
        "import sys, importlib.abc, pytest\n"
        "class _Block(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname == 'lm_eval' or fullname.startswith('lm_eval.'):\n"
        "            raise ModuleNotFoundError(\"No module named 'lm_eval'\")\n"
        "        return None\n"
        "sys.meta_path.insert(0, _Block())\n"
        "rc_collect = pytest.main(['--collect-only', '-q', 'tests/test_eval_adapter.py', 'tests/test_eval_sweep.py'])\n"
        "if rc_collect not in (0, 5):\n"
        "    sys.exit(rc_collect)\n"
        "rc_run = pytest.main(['-q', '-rs', 'tests/test_reasoning_depth.py::test_halting_probe_coda_default'])\n"
        "sys.exit(rc_run)\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", blocker],
        cwd=str(REPO_ROOT),
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode == 0, f"Unexpected rc={res.returncode}\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "ERROR collecting" not in res.stdout
    assert "SKIPPED" in res.stdout
