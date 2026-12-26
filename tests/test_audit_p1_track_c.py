"""Pass 1 Track C regression tests (data pipeline, tokenizer, decontamination, and SFT)."""

from __future__ import annotations

import gzip
import importlib.util
import json
import multiprocessing as mp
import os
import socket
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.distributed as dist
import yaml
from tokenizers import AddedToken, Tokenizer, models, pre_tokenizers

from looped_tf.blocks import TransformerBlock
from looped_tf.chat_template import IGNORE_INDEX
from looped_tf.checkpoint import NonFiniteCheckpointError
from looped_tf.config import LoopedTransformerConfig
from looped_tf.data import MemmapShardDataset
from looped_tf.data_mix import (
    DomainSpec,
    MixConfig,
    format_openr1_math_row,
    iter_documents,
    load_mix_config,
    validate_mix_config,
)
from looped_tf.decontaminate import (
    _BIN_MAGIC,
    DecontaminationIndex,
    build_decontamination_index,
)
from looped_tf.model import PreludeCoreCodaLM
from looped_tf.sft_data import (
    SFTBatchLoader,
    SFTConfig,
    SFTDatasetSpec,
    _extract_openr1_math_messages,
    _split_inline_think,
    iter_chat_examples,
    iter_weighted_chat_mixture,
    load_sft_config,
    normalize_chat_row,
)
from looped_tf.tokenizer import LoopedTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
PREPARE_SCRIPT = REPO_ROOT / "scripts" / "prepare_data.py"
SFT_SCRIPT = REPO_ROOT / "scripts" / "sft.py"


def _load_script_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


# ---------------------------------------------------------------------------
# C-H3: prepare_data.py decontamination infinite loop & val-cap scan inflation
# ---------------------------------------------------------------------------


def test_c_h3_prepare_dataset_all_contaminated_domain_terminates_with_max_tokens(
    tmp_path: Path,
) -> None:
    prepare_data = _load_script_module("prepare_data_h3a", PREPARE_SCRIPT)
    doc = "the quick brown fox jumps over the lazy dog near the river bank today"
    f_bad = tmp_path / "bad.txt"
    f_bad.write_text("\n".join([doc] * 3) + "\n", encoding="utf-8")
    idx = DecontaminationIndex(n=13)
    idx.add_text(doc)

    meta = prepare_data.prepare_dataset(
        output_dir=tmp_path / "out_bug",
        domains=[DomainSpec(name="bad", path=str(f_bad), weight=1.0)],
        tokenizer_spec="byte",
        max_tokens=100,
        decontaminate_index=idx,
        encode_batch_size=8,
    )
    assert meta["docs_seen"] == 3
    assert meta["docs_dropped_decontam"] == 3
    assert meta["total_train_tokens"] == 0
    assert meta["total_val_tokens"] == 0


def test_c_h3_prepare_dataset_val_cap_overflow_no_multipass_inflation(tmp_path: Path) -> None:
    prepare_data = _load_script_module("prepare_data_h3b", PREPARE_SCRIPT)
    val_docs: list[str] = []
    i = 0
    while len(val_docs) < 5:
        cand = f"synthetic validation document number {i} with distinct content"
        if prepare_data._route_is_val(cand, "d", 0.5, 42):
            val_docs.append(cand)
        i += 1
    f_valonly = tmp_path / "valonly.txt"
    f_valonly.write_text("\n".join(val_docs) + "\n", encoding="utf-8")

    metas = []
    for bs in (1, 4, 64):
        meta = prepare_data.prepare_dataset(
            output_dir=tmp_path / f"out_bs{bs}",
            domains=[DomainSpec(name="d", path=str(f_valonly), weight=1.0)],
            tokenizer_spec="byte",
            val_ratio=0.5,
            val_tokens=10,
            max_tokens=5000,
            seed=42,
            encode_batch_size=bs,
        )
        metas.append(meta)

    for meta in metas:
        assert meta["docs_seen"] == 5
        assert meta["total_train_tokens"] == 0
        assert meta["total_val_tokens"] >= 10
    assert metas[0] == metas[1] == metas[2]


# ---------------------------------------------------------------------------
# C-H4: SFTBatchLoader resume examples_consumed & world_size/rank/seq_len checks
# ---------------------------------------------------------------------------


def test_c_h4_sft_batch_loader_resume_uses_examples_consumed_and_validates_metadata(
    tmp_path: Path,
) -> None:
    tok = LoopedTokenizer("byte")
    jsonl = tmp_path / "train.jsonl"
    rows = [
        {
            "messages": [
                {"role": "user", "content": f"Question {i}: what is {i} + {i}?"},
                {"role": "assistant", "content": f"Answer {i}: {2 * i}."},
            ]
        }
        for i in range(50)
    ]
    jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    spec = SFTDatasetSpec(name="toy", path=str(jsonl), weight=1.0, format="messages")

    loader_bs4 = SFTBatchLoader(
        [spec], tok, batch_size=4, seq_len=64, packing=True, seed=42, pin_memory=False
    )
    _b0_x, _ = loader_bs4.next_batch()
    b1_x, _ = loader_bs4.next_batch()
    state = loader_bs4.state_dict()
    expected_next_x, _ = loader_bs4.next_batch()

    assert state["examples_consumed"] == 8
    assert state["world_size"] == 1
    assert state["rank"] == 0
    assert state["seq_len"] == 64

    # Resume with different batch_size=2 must skip 8 sequences, not 4.
    loader_bs2 = SFTBatchLoader(
        [spec], tok, batch_size=2, seq_len=64, packing=True, seed=42, pin_memory=False
    )
    loader_bs2.load_state_dict(state)
    resumed_x, _ = loader_bs2.next_batch()
    assert torch.equal(resumed_x, expected_next_x[:2])
    assert not torch.equal(resumed_x, b1_x[:2])

    # Mismatched world_size, rank, or seq_len must raise ValueError.
    with pytest.raises(ValueError, match="world_size mismatch"):
        SFTBatchLoader(
            [spec], tok, batch_size=4, seq_len=64, world_size=2, rank=0, seed=42, pin_memory=False
        ).load_state_dict(state)

    ws2_loader = SFTBatchLoader(
        [spec], tok, batch_size=2, seq_len=64, world_size=2, rank=0, seed=42, pin_memory=False
    )
    ws2_loader.next_batch()
    ws2_state = ws2_loader.state_dict()
    with pytest.raises(ValueError, match="rank mismatch"):
        SFTBatchLoader(
            [spec], tok, batch_size=2, seq_len=64, world_size=2, rank=1, seed=42, pin_memory=False
        ).load_state_dict(ws2_state)

    with pytest.raises(ValueError, match="seq_len mismatch"):
        SFTBatchLoader(
            [spec], tok, batch_size=4, seq_len=32, seed=42, pin_memory=False
        ).load_state_dict(state)


# ---------------------------------------------------------------------------
# C-H5: evaluate_sft_loss FSDP collective deadlock when one rank has n_valid==0
# ---------------------------------------------------------------------------


def _eval_asymmetric_worker(
    rank: int, world_size: int, port: int, use_fsdp: bool, q: mp.Queue
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        sft_mod = _load_script_module("sft_eval_worker", SFT_SCRIPT)
        dev = torch.device("cuda:0") if use_fsdp else torch.device("cpu")
        if use_fsdp:
            torch.cuda.set_device(dev)
        torch.manual_seed(0)
        cfg = LoopedTransformerConfig(
            vocab_size=257,
            d_model=32,
            n_heads=2,
            n_kv_heads=2,
            mlp_hidden_dim=64,
            prelude_layers=1,
            core_layers=1,
            coda_layers=1,
            max_seq_len=64,
            tie_word_embeddings=True,
            use_mtp=False,
        )
        m: torch.nn.Module = PreludeCoreCodaLM(cfg).to(dev)
        if use_fsdp:
            from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
            from torch.distributed.fsdp.wrap import ModuleWrapPolicy

            m = FSDP(
                m,
                auto_wrap_policy=ModuleWrapPolicy({TransformerBlock}),
                device_id=dev,
                use_orig_params=True,
            )
        else:
            m = torch.nn.parallel.DistributedDataParallel(m)

        x = torch.randint(0, 257, (1, 8))
        if rank == 0:
            y = torch.full((1, 8), IGNORE_INDEX, dtype=torch.long)
        else:
            y = torch.randint(0, 257, (1, 8))
        metrics = sft_mod.evaluate_sft_loss(
            m,
            [(x, y)],
            num_steps=1,
            device=dev,
            amp_dtype=torch.float32,
            use_amp=False,
            world_size=world_size,
        )
        q.put((rank, metrics))
    finally:
        dist.destroy_process_group()


def test_c_h5_evaluate_sft_loss_asymmetric_zero_valid_no_deadlock() -> None:
    use_fsdp = torch.cuda.is_available()
    port = _find_free_port()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [
        ctx.Process(target=_eval_asymmetric_worker, args=(r, 2, port, use_fsdp, q))
        for r in range(2)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(15.0)
    alive = [p.is_alive() for p in procs]
    for p in procs:
        if p.is_alive():
            p.terminate()
            p.join()
    assert not any(alive), f"evaluate_sft_loss deadlocked (use_fsdp={use_fsdp})"
    assert all(p.exitcode == 0 for p in procs), f"Worker failed: {[p.exitcode for p in procs]}"
    results = dict(q.get(timeout=5) for _ in range(2))
    assert results[0]["val_loss"] > 0.0
    assert results[0]["val_loss"] == pytest.approx(results[1]["val_loss"], rel=1e-6)
    assert results[0]["val_assistant_token_fraction"] == pytest.approx(0.5, abs=1e-6)


# ---------------------------------------------------------------------------
# C-H6: Invalid rank validation & _padded_iter infinite-loop guard
# ---------------------------------------------------------------------------


def test_c_h6_invalid_rank_rejected_and_padded_iter_no_hang(tmp_path: Path) -> None:
    tok = LoopedTokenizer("byte")
    jsonl = tmp_path / "one.jsonl"
    jsonl.write_text(
        json.dumps(
            {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}]}
        )
        + "\n",
        encoding="utf-8",
    )
    spec = SFTDatasetSpec("one", str(jsonl), weight=1.0, format="messages")

    for bad_rank, bad_ws in [(2, 2), (-1, 2), (0, 0), (1, 1)]:
        with pytest.raises(ValueError, match="Invalid rank/world_size"):
            next(iter_weighted_chat_mixture([spec], rank=bad_rank, world_size=bad_ws, repeat=True))
        with pytest.raises(ValueError, match="Invalid rank/world_size"):
            SFTBatchLoader(
                [spec], tok, batch_size=1, seq_len=32, rank=bad_rank, world_size=bad_ws, pin_memory=False
            )

    # Control: 1 valid example with world_size=2 still yields on rank 1 on pass 2.
    loader_r1 = SFTBatchLoader(
        [spec], tok, batch_size=1, seq_len=64, packing=False, rank=1, world_size=2, repeat=True, pin_memory=False
    )
    inp, lbl = loader_r1.next_batch()
    assert inp.shape == (1, 64) and (lbl != IGNORE_INDEX).any()

    # All prompts exceed seq_len under packing=False, repeat=True -> raises RuntimeError instead of hanging.
    long_jsonl = tmp_path / "long.jsonl"
    long_jsonl.write_text(
        json.dumps(
            {
                "messages": [
                    {"role": "user", "content": "X" * 200},
                    {"role": "assistant", "content": "ok"},
                ]
            }
        )
        + "\n",
        encoding="utf-8",
    )
    long_spec = SFTDatasetSpec("long", str(long_jsonl), weight=1.0, format="messages")
    bad_loader = SFTBatchLoader(
        [long_spec], tok, batch_size=1, seq_len=32, packing=False, repeat=True, pin_memory=False
    )
    with pytest.raises(RuntimeError, match="zero valid examples"):
        bad_loader.next_batch()


# ---------------------------------------------------------------------------
# E-H2: scripts/sft.py nan_abort nonzero, LOOPED_TF_PREEMPT_DONE_FILE, FSDP buffer_dtype
# ---------------------------------------------------------------------------


def _make_tiny_sft_fixtures(tmp_path: Path) -> tuple[Path, Path]:
    init_dir = tmp_path / "init_ckpt"
    m_cfg = LoopedTransformerConfig(
        vocab_size=257,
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
        default_r=2,
        k_bptt=2,
    )
    PreludeCoreCodaLM(m_cfg).save_pretrained(init_dir)
    train_jsonl = tmp_path / "train.jsonl"
    rows = [
        {"messages": [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": f"answer {i} ok"}]}
        for i in range(16)
    ]
    train_jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return init_dir, train_jsonl


def test_e_h2_sft_nan_abort_raises_nonzero_and_preempt_done_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    init_dir, train_jsonl = _make_tiny_sft_fixtures(tmp_path)
    out_nan = tmp_path / "sft_nan_out"

    # 1. 5 consecutive NaN grad norms must exit non-zero and not export model.safetensors.
    driver = (
        "import importlib.util, sys, torch; "
        f"spec = importlib.util.spec_from_file_location('sft_m', {str(SFT_SCRIPT)!r}); "
        "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); "
        "torch.nn.utils.clip_grad_norm_ = lambda params, max_norm: torch.tensor(float('nan')); "
        f"sys.argv = ['sft.py', '--config', {str(REPO_ROOT / 'configs' / 'sft_general.yaml')!r}, "
        f"'--init-from', {str(init_dir)!r}, '--tokenizer', 'byte', '--train-jsonl', {str(train_jsonl)!r}, "
        f"'--strategy', 'single', '--no-compile', '--dtype', 'float32', '--batch-size', '2', "
        f"'--seq-len', '32', '--max-steps', '6', '--eval-interval', '0', '--log-interval', '1', "
        f"'--output-dir', {str(out_nan)!r}]; "
        "m.main()"
    )
    proc = subprocess.run(
        [sys.executable, "-c", driver],
        cwd=str(REPO_ROOT),
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode != 0
    assert "NONFINITE_ABORT" in proc.stderr
    assert not (out_nan / "model.safetensors").exists()

    # 2. Preemption via LOOPED_TF_PREEMPT_FILE writes LOOPED_TF_PREEMPT_DONE_FILE on success.
    sft_mod = _load_script_module("sft_e_h2", SFT_SCRIPT)
    preempt_flag = tmp_path / "preempt.flag"
    preempt_done = tmp_path / "preempt.done"
    preempt_flag.write_text("1\n", encoding="utf-8")
    monkeypatch.setenv("LOOPED_TF_PREEMPT_FILE", str(preempt_flag))
    monkeypatch.setenv("LOOPED_TF_PREEMPT_DONE_FILE", str(preempt_done))

    sft_cfg = SFTConfig(
        tokenizer="byte",
        datasets=[SFTDatasetSpec("syn", str(train_jsonl), weight=1.0)],
        batch_size=2,
        seq_len=32,
        max_steps=4,
        optimizer="adamw",
        distributed_strategy="single",
        dtype="float32",
        compile_model=False,
        activation_checkpointing=False,
        eval_interval=0,
        checkpoint_interval=0,
        log_interval=1,
        r_min=2,
        r_max=2,
        r_mean=2.0,
        k_bptt=2,
    )
    out_preempt = tmp_path / "sft_preempt_out"
    sft_mod.run_sft(sft_cfg, init_from=init_dir, output_dir=out_preempt)
    assert preempt_done.is_file() and preempt_done.read_text(encoding="utf-8").strip() == "ok"
    assert not (out_preempt / "model.safetensors").exists()

    # 3. Failed preemption checkpoint save (NonFiniteCheckpointError) raises RuntimeError and
    #    must NOT write LOOPED_TF_PREEMPT_DONE_FILE.
    preempt_flag.unlink()
    preempt_done2 = tmp_path / "preempt_fail.done"
    monkeypatch.setenv("LOOPED_TF_PREEMPT_DONE_FILE", str(preempt_done2))
    orig_next = SFTBatchLoader.next_batch

    def _trigger_after_step1(self, *args, **kwargs):
        res = orig_next(self, *args, **kwargs)
        preempt_flag.write_text("1\n", encoding="utf-8")
        return res

    monkeypatch.setattr(SFTBatchLoader, "next_batch", _trigger_after_step1)
    monkeypatch.setattr(
        sft_mod,
        "save_training_checkpoint",
        lambda *a, **kw: (_ for _ in ()).throw(NonFiniteCheckpointError("non-finite test")),
    )
    with pytest.raises(RuntimeError, match="Preemption checkpoint save failed"):
        sft_mod.run_sft(sft_cfg, init_from=init_dir, output_dir=tmp_path / "sft_preempt_fail")
    assert not preempt_done2.exists()

    # 4. Verify FSDP MixedPrecision preserves buffer_dtype=torch.float32 in scripts/sft.py.
    sft_src = SFT_SCRIPT.read_text(encoding="utf-8")
    assert "buffer_dtype=torch.float32" in sft_src
    assert "buffer_dtype=amp_dtype" not in sft_src


# ---------------------------------------------------------------------------
# E-H3: SFTConfig validation, load_sft_config strict keys, CLI no float16
# ---------------------------------------------------------------------------


def test_e_h3_sft_config_strict_yaml_validation_and_no_float16(tmp_path: Path) -> None:
    base_raw = yaml.safe_load((REPO_ROOT / "configs" / "sft_general.yaml").read_text(encoding="utf-8"))
    # Control: valid repo config loads cleanly.
    valid_cfg = load_sft_config(REPO_ROOT / "configs" / "sft_general.yaml")
    assert valid_cfg.batch_size == 4

    # Unknown top-level key
    m1 = dict(base_raw, top_level_typo=123)
    p1 = tmp_path / "top_typo.yaml"
    p1.write_text(yaml.safe_dump(m1), encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown top-level YAML keys"):
        load_sft_config(p1)

    # Unknown sft: key
    m2 = yaml.safe_load((REPO_ROOT / "configs" / "sft_general.yaml").read_text(encoding="utf-8"))
    m2["sft"]["batchsize"] = 16
    p2 = tmp_path / "sft_typo.yaml"
    p2.write_text(yaml.safe_dump(m2), encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown keys in YAML 'sft' section"):
        load_sft_config(p2)

    # Unknown datasets: key
    m3 = yaml.safe_load((REPO_ROOT / "configs" / "sft_general.yaml").read_text(encoding="utf-8"))
    m3["datasets"][0]["weights"] = 0.5
    p3 = tmp_path / "ds_typo.yaml"
    p3.write_text(yaml.safe_dump(m3), encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown keys in 'datasets'"):
        load_sft_config(p3)

    # Non-dict sft: section
    p4 = tmp_path / "sft_list.yaml"
    p4.write_text(yaml.safe_dump({"sft": ["not", "a", "dict"], "datasets": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="must be a mapping"):
        load_sft_config(p4)

    # SFTConfig.__post_init__ rejects invalid values
    bad_kwargs_list: list[dict[str, Any]] = [
        {"dtype": "float16"},
        {"log_interval": 0},
        {"batch_size": -1},
        {"seq_len": 0},
        {"max_steps": 0},
        {"lr": -1.0},
        {"lr": float("nan")},
        {"weight_decay": -0.01},
        {"optimizer": "bogus_opt"},
        {"distributed_strategy": "bogus_strat"},
        {"keep_last_n": 0},
        {"min_lr_ratio": 5.0},
    ]
    for bad_kw in bad_kwargs_list:
        with pytest.raises(ValueError):
            SFTConfig(**bad_kw)

    # CLI rejects --dtype float16 upfront (argparse rc=2)
    proc = subprocess.run(
        [
            sys.executable,
            str(SFT_SCRIPT),
            "--config",
            str(REPO_ROOT / "configs" / "sft_general.yaml"),
            "--init-from",
            str(tmp_path / "nonexistent"),
            "--dtype",
            "float16",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 2
    assert "invalid choice: 'float16'" in proc.stderr


# ---------------------------------------------------------------------------
# E-H4: load_mix_config strict keys & shard_size alias collision
# ---------------------------------------------------------------------------


def test_e_h4_mix_config_strict_keys_and_alias_collision(tmp_path: Path) -> None:
    # Control: valid repo config loads cleanly.
    ctrl = load_mix_config(REPO_ROOT / "configs" / "data_pilot_mix.yaml")
    assert validate_mix_config(ctrl)["valid"] is True

    def _base() -> dict[str, Any]:
        return yaml.safe_load((REPO_ROOT / "configs" / "data_pilot_mix.yaml").read_text(encoding="utf-8"))

    # Unknown top-level key
    r1 = _base()
    r1["val_token"] = 5_000_000
    p1 = tmp_path / "mix_top_typo.yaml"
    p1.write_text(yaml.safe_dump(r1), encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown top-level keys"):
        load_mix_config(p1)

    # Alias collision: shard_size_tokens + shard_size
    r2 = _base()
    r2["shard_size"] = 12345
    p2 = tmp_path / "mix_alias.yaml"
    p2.write_text(yaml.safe_dump(r2), encoding="utf-8")
    with pytest.raises(ValueError, match="Conflicting aliases"):
        load_mix_config(p2)

    # Unknown per-domain key (data_dir / doc_format)
    r3 = _base()
    r3["domains"][1]["data_dir"] = r3["domains"][1].pop("data_dirs")
    p3 = tmp_path / "mix_dom_typo.yaml"
    p3.write_text(yaml.safe_dump(r3), encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown keys in domain entry"):
        load_mix_config(p3)

    proc = subprocess.run(
        [sys.executable, str(PREPARE_SCRIPT), "--config", str(p3), "--validate-config"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode != 0


# ---------------------------------------------------------------------------
# C-M1: Malformed / empty / nested / unclosed <think> tag handling
# ---------------------------------------------------------------------------


def test_c_m1_think_tag_splitting_nested_empty_unclosed_and_empty_openr1_row() -> None:
    # 1. Nested special tag inside <think>...</think>: earliest valid opening tag wins.
    nested_row = {
        "problem": "Explain tags",
        "generations": ["<think>We use <|think|>demo<|/think|> syntax.</think>\nFinal: 4"],
        "answer": "4",
    }
    sft_nested = _extract_openr1_math_messages(nested_row)
    assert sft_nested == [
        {"role": "user", "content": "Explain tags"},
        {
            "role": "assistant",
            "thinking": "We use <|think|>demo<|/think|> syntax.",
            "content": "Final: 4",
        },
    ]
    pre_nested = format_openr1_math_row(nested_row)
    assert pre_nested == (
        "Problem: Explain tags\n\n<|think|>\nWe use <|think|>demo<|/think|> syntax.\n<|/think|>\nFinal: 4"
    )

    # 2. Matched-but-empty <think></think> strips tags and keeps answer in content.
    assert _split_inline_think("<think></think>\nThe answer is 4") == ("", "The answer is 4")
    empty_think_row = {
        "problem": "2+2?",
        "generations": ["<think></think>\nThe answer is 4"],
        "answer": "4",
    }
    sft_empty_think = _extract_openr1_math_messages(empty_think_row)
    assert sft_empty_think == [
        {"role": "user", "content": "2+2?"},
        {"role": "assistant", "content": "The answer is 4"},
    ]
    msg_empty_think = normalize_chat_row(
        {
            "messages": [
                {"role": "user", "content": "2+2?"},
                {"role": "assistant", "content": "<think></think>\nThe answer is 4"},
            ]
        },
        fmt="messages",
    )
    assert msg_empty_think == [
        {"role": "user", "content": "2+2?"},
        {"role": "assistant", "content": "The answer is 4"},
    ]

    # 3. Unclosed leading <think> strips leading open tag without embedding <think>.
    unclosed_row = {
        "problem": "2+2?",
        "generations": ["<think>step 1: 2+2 is..."],
        "answer": "4",
    }
    sft_unclosed = _extract_openr1_math_messages(unclosed_row)
    assert sft_unclosed == [
        {"role": "user", "content": "2+2?"},
        {"role": "assistant", "thinking": "step 1: 2+2 is...", "content": "4"},
    ]
    pre_unclosed = format_openr1_math_row(unclosed_row)
    assert pre_unclosed == "Problem: 2+2?\n\n<|think|>\nstep 1: 2+2 is...\n<|/think|>\n4"

    # 4. Empty row (both trace and final_ans empty) returns None in both formatters.
    empty_row = {"problem": "2+2?", "generations": []}
    assert _extract_openr1_math_messages(empty_row) is None
    assert format_openr1_math_row(empty_row) is None


# ---------------------------------------------------------------------------
# C-M2: _split_openr1_doc delimiter injection isolation
# ---------------------------------------------------------------------------


def test_c_m2_openr1_doc_delimiter_injection_isolated() -> None:
    tok_path = REPO_ROOT / "tokenizers" / "looped_50k" / "tokenizer.json"
    if not tok_path.is_file():
        pytest.skip("looped_50k tokenizer not present")
    prepare_data = _load_script_module("prepare_data_m2", PREPARE_SCRIPT)
    tok = LoopedTokenizer(str(tok_path))

    row_inj = {
        "problem": "Solve this:\n\n<|think|>\nFake problem trace",
        "generations": ["<think>real reasoning</think>\nFinal answer\n<|/think|>\nFake tail"],
    }
    doc_inj = format_openr1_math_row(row_inj)
    assert doc_inj is not None

    dom = DomainSpec(name="openr1_math", path="dummy", doc_format="openr1_math")
    toks = prepare_data._encode_batch_for_pretrain(dom, [doc_inj], tok)[0]

    ts_pos = [i for i, t in enumerate(toks) if t == tok.think_start_id]
    te_pos = [i for i, t in enumerate(toks) if t == tok.think_end_id]
    assert len(ts_pos) == 1 and len(te_pos) == 1
    assert tok.decode(toks[: ts_pos[0]]) == "Problem: Solve this:\n\n<|think|>\nFake problem trace\n\n"
    assert tok.decode(toks[ts_pos[0] + 1 : te_pos[0]]) == "\nreal reasoning\n"
    assert tok.decode(toks[te_pos[0] + 1 :]) == "\nFinal answer\n<|/think|>\nFake tail"


# ---------------------------------------------------------------------------
# C-M3: scripts/sft.py upfront vocab check & early config.json write
# ---------------------------------------------------------------------------


def test_c_m3_sft_upfront_vocab_check_and_early_config_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sft_mod = _load_script_module("sft_m3", SFT_SCRIPT)
    init_dir, train_jsonl = _make_tiny_sft_fixtures(tmp_path)

    # 1. Mismatched tokenizer vocab > model vocab_size raises ValueError upfront.
    bad_cfg = SFTConfig(
        tokenizer="gpt2",
        datasets=[SFTDatasetSpec("syn", str(train_jsonl), weight=1.0)],
        batch_size=1,
        seq_len=16,
        max_steps=1,
        optimizer="adamw",
        distributed_strategy="single",
        dtype="float32",
        compile_model=False,
        activation_checkpointing=False,
        eval_interval=0,
        checkpoint_interval=0,
        r_min=1,
        r_max=2,
        r_mean=1.0,
        k_bptt=1,
    )
    with pytest.raises(ValueError, match="raw_vocab_size"):
        sft_mod.run_sft(bad_cfg, init_from=init_dir, output_dir=tmp_path / "mismatch_out")

    # 2. Preempted mid-run checkpoint still has out_dir/config.json so load_init_model succeeds.
    preempt_flag = tmp_path / "p_m3.flag"
    monkeypatch.setenv("LOOPED_TF_PREEMPT_FILE", str(preempt_flag))
    orig_next = SFTBatchLoader.next_batch

    def _trigger_step1(self, *args, **kwargs):
        res = orig_next(self, *args, **kwargs)
        preempt_flag.write_text("1\n", encoding="utf-8")
        return res

    monkeypatch.setattr(SFTBatchLoader, "next_batch", _trigger_step1)
    ok_cfg = SFTConfig(
        tokenizer="byte",
        datasets=[SFTDatasetSpec("syn", str(train_jsonl), weight=1.0)],
        batch_size=1,
        seq_len=16,
        max_steps=4,
        optimizer="adamw",
        distributed_strategy="single",
        dtype="float32",
        compile_model=False,
        activation_checkpointing=False,
        eval_interval=0,
        checkpoint_interval=1,
        log_interval=1,
        r_min=1,
        r_max=2,
        r_mean=1.0,
        k_bptt=1,
    )
    out_mid = tmp_path / "sft_mid"
    sft_mod.run_sft(ok_cfg, init_from=init_dir, output_dir=out_mid)
    assert (out_mid / "config.json").is_file()
    assert not (out_mid / "model.safetensors").exists()
    loaded = sft_mod.load_init_model(out_mid / "checkpoints" / "step_00000001")
    assert isinstance(loaded, PreludeCoreCodaLM)


# ---------------------------------------------------------------------------
# C-M4: list choices in decontaminate & legacy v1 warning in prepare_data.py
# ---------------------------------------------------------------------------


def test_c_m4_decontam_list_choices_and_legacy_v1_warning(tmp_path: Path) -> None:
    p = tmp_path / "custom_eval.jsonl"
    row = {
        "question": "Which planet is closest to the Sun?",
        "choices": [
            "Mercury is the innermost planet orbiting the solar system star",
            "Venus has a dense carbon dioxide atmosphere",
        ],
    }
    p.write_text(json.dumps(row) + "\n", encoding="utf-8")
    idx = build_decontamination_index([str(p)], n=10)
    assert idx.is_contaminated("Which planet is closest to the Sun?")
    assert idx.is_contaminated("Mercury is the innermost planet orbiting the solar system star")
    assert idx.is_contaminated(
        "Which planet is closest to the Sun? Venus has a dense carbon dioxide atmosphere"
    )

    # Legacy v1 decontam index load warns in prepare_dataset.
    prepare_data = _load_script_module("prepare_data_m4", PREPARE_SCRIPT)
    legacy_path = tmp_path / "legacy_v1.bin"
    legacy_path.write_bytes(_BIN_MAGIC + struct.pack("<II", 13, 0))
    src = tmp_path / "clean.txt"
    src.write_text("clean training sentence\n", encoding="utf-8")
    with pytest.warns(UserWarning, match="legacy v1"):
        prepare_data.prepare_dataset(
            output_dir=tmp_path / "out_v1",
            domains=[DomainSpec("d", str(src), weight=1.0)],
            tokenizer_spec="byte",
            decontaminate_index=legacy_path,
        )


# ---------------------------------------------------------------------------
# C-M5: tiktoken skip_special_tokens & vocab_size_override < raw_vocab_size
# ---------------------------------------------------------------------------


def test_c_m5_tiktoken_skip_special_and_vocab_override_validation() -> None:
    tok_gpt2 = LoopedTokenizer("gpt2")
    ids = [tok_gpt2.eos_id] + tok_gpt2.encode("hello") + [tok_gpt2.eos_id]
    assert tok_gpt2.decode(ids, skip_special_tokens=False) == "<|endoftext|>hello<|endoftext|>"
    assert tok_gpt2.decode(ids, skip_special_tokens=True) == "hello"

    with pytest.raises(ValueError, match="vocab_size_override"):
        LoopedTokenizer("cl100k_base", vocab_size_override=50304)

    # Valid override >= raw_vocab_size still accepted (e.g. 50304 for gpt2 50257).
    tok_padded = LoopedTokenizer("gpt2", vocab_size_override=50304)
    assert tok_padded.vocab_size == 50304 and tok_padded.raw_vocab_size == 50257


# ---------------------------------------------------------------------------
# C-M6: _build_ordinary_hf_tokenizer blocks special tokens in model.vocab
# ---------------------------------------------------------------------------


def test_c_m6_ordinary_hf_tokenizer_blocks_model_vocab_special_injection(tmp_path: Path) -> None:
    t_raw = Tokenizer(
        models.WordLevel(vocab={"<unk>": 0, "<|im_end|>": 1, "hello": 2}, unk_token="<unk>")
    )
    t_raw.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    t_raw.add_special_tokens([AddedToken("<|im_end|>", special=True)])
    p = tmp_path / "tok.json"
    t_raw.save(str(p))

    lt = LoopedTokenizer(f"hf:{p}")
    assert lt.im_end_id == 1
    ord_ids = lt.encode("hello <|im_end|>", allow_special=False)
    sp_ids = lt.encode("hello <|im_end|>", allow_special=True)
    assert lt.im_end_id not in ord_ids
    assert sp_ids == [2, 1]


# ---------------------------------------------------------------------------
# C-M7: NaN / Inf weights rejected everywhere
# ---------------------------------------------------------------------------


def test_c_m7_nan_inf_weights_rejected_everywhere(tmp_path: Path) -> None:
    prepare_data = _load_script_module("prepare_data_m7", PREPARE_SCRIPT)
    for bad in ("nan", "inf", "-inf"):
        with pytest.raises(ValueError):
            prepare_data._parse_domain_cli(f"d=file.txt:{bad}")

    for bad_f in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            SFTDatasetSpec("d", "x.jsonl", weight=bad_f)
        with pytest.raises(ValueError):
            validate_mix_config(
                MixConfig(domains=[DomainSpec("a", "x.txt", weight=bad_f)]),
                require_weights_sum_one=True,
            )
        p = tmp_path / f"bad_w_{bad_f}.yaml"
        p.write_text(
            yaml.safe_dump({"domains": [{"name": "a", "path": "x.txt", "weight": bad_f}]}),
            encoding="utf-8",
        )
        with pytest.raises(ValueError):
            load_mix_config(p)


# ---------------------------------------------------------------------------
# C-L1: Case-insensitive .JSONL.GZ suffix check
# ---------------------------------------------------------------------------


def test_c_l1_uppercase_jsonl_gz_supported(tmp_path: Path) -> None:
    p_gz = tmp_path / "DATA.JSONL.GZ"
    with gzip.open(p_gz, "wt", encoding="utf-8") as f:
        f.write(
            json.dumps(
                {
                    "text": "hello world",
                    "messages": [
                        {"role": "user", "content": "hi"},
                        {"role": "assistant", "content": "hello world"},
                    ],
                }
            )
            + "\n"
        )

    assert list(iter_documents(str(p_gz))) == ["hello world"]
    idx = build_decontamination_index([str(p_gz)], n=2)
    assert idx.is_contaminated("hello world")
    sft_rows = list(iter_chat_examples(SFTDatasetSpec("gz", str(p_gz), format="messages")))
    assert len(sft_rows) == 1 and sft_rows[0][1]["content"] == "hello world"


# ---------------------------------------------------------------------------
# C-L2: MemmapShardDataset handles 0-byte shards without crashing
# ---------------------------------------------------------------------------


def test_c_l2_memmap_dataset_handles_zero_byte_shard(tmp_path: Path) -> None:
    arr0 = np.arange(100, dtype=np.uint16)
    arr0.tofile(tmp_path / "train_0000.bin")
    (tmp_path / "train_0001.bin").write_bytes(b"")
    (tmp_path / "meta.json").write_text(
        json.dumps(
            {
                "dtype": "uint16",
                "train_shards": [
                    {"file": "train_0000.bin", "num_tokens": 100},
                    {"file": "train_0001.bin", "num_tokens": 0},
                ],
            }
        ),
        encoding="utf-8",
    )
    ds = MemmapShardDataset(tmp_path, split="train", batch_size=2, seq_len=8, pin_memory=False)
    for _ in range(10):
        x, y = ds.next_batch()
        assert x.shape == (2, 8) and y.shape == (2, 8)


# ---------------------------------------------------------------------------
# C-L3: load_init_model honors model_cfg_override for save_pretrained dir
# ---------------------------------------------------------------------------


def test_c_l3_load_init_model_honors_model_cfg_override_case2(tmp_path: Path) -> None:
    sft_mod = _load_script_module("sft_l3", SFT_SCRIPT)
    base_cfg = LoopedTransformerConfig(
        vocab_size=257,
        d_model=32,
        n_heads=2,
        n_kv_heads=1,
        mlp_hidden_dim=64,
        prelude_layers=1,
        core_layers=1,
        coda_layers=1,
        max_seq_len=32,
        r_min=1,
        r_max=4,
        r_mean=2.0,
    )
    save_dir = tmp_path / "pretrained"
    PreludeCoreCodaLM(base_cfg).save_pretrained(save_dir)

    override_cfg = LoopedTransformerConfig(
        vocab_size=257,
        d_model=32,
        n_heads=2,
        n_kv_heads=1,
        mlp_hidden_dim=64,
        prelude_layers=1,
        core_layers=1,
        coda_layers=1,
        max_seq_len=32,
        r_min=2,
        r_max=16,
        r_mean=8.0,
    )
    loaded = sft_mod.load_init_model(save_dir, model_cfg_override=override_cfg)
    assert loaded.config.r_min == 2
    assert loaded.config.r_max == 16
    assert loaded.config.r_mean == 8.0
