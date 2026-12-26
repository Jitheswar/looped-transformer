"""Pass 2 Track C regression tests (data pipeline, tokenizer, decontamination, SFT, config YAML)."""

from __future__ import annotations

import importlib.util
import json
import multiprocessing as mp
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml
from safetensors.torch import load_file
from tokenizers import AddedToken, Tokenizer, models, pre_tokenizers

from looped_tf.chat_template import IGNORE_INDEX, encode_chat_tokens, format_message
from looped_tf.config import LoopedTransformerConfig
from looped_tf.data_mix import (
    DomainSpec,
    MixConfig,
    format_openr1_math_row,
    load_mix_config,
    validate_mix_config,
)
from looped_tf.decontaminate import DecontaminationIndex, build_decontamination_index
from looped_tf.model import PreludeCoreCodaLM
from looped_tf.sft_data import (
    SFTBatchLoader,
    SFTConfig,
    SFTDatasetSpec,
    _extract_openr1_math_messages,
    _split_inline_think,
    load_sft_config,
)
from looped_tf.tokenizer import LoopedTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
SFT_SCRIPT = REPO_ROOT / "scripts" / "sft.py"
PREPARE_SCRIPT = REPO_ROOT / "scripts" / "prepare_data.py"
TRAIN_TOK_SCRIPT = REPO_ROOT / "scripts" / "train_tokenizer.py"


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


def _make_tiny_sft_fixtures(
    tmp_path: Path,
    *,
    use_step_embeddings: bool = False,
    r_max: int = 8,
    max_seq_len: int = 32,
) -> tuple[Path, Path]:
    init_dir = tmp_path / f"init_{'step' if use_step_embeddings else 'nostep'}_{r_max}_{max_seq_len}"
    cfg = LoopedTransformerConfig(
        vocab_size=257,
        d_model=32,
        n_heads=2,
        n_kv_heads=1,
        mlp_hidden_dim=64,
        prelude_layers=1,
        core_layers=1,
        coda_layers=1,
        max_seq_len=max_seq_len,
        use_step_embeddings=use_step_embeddings,
        r_min=1,
        r_max=r_max,
        r_mean=min(4.0, float(r_max)),
        default_r=min(4, r_max),
        k_bptt=2,
    )
    PreludeCoreCodaLM(cfg).save_pretrained(init_dir)
    train_jsonl = tmp_path / "train.jsonl"
    if not train_jsonl.exists():
        rows = [
            {
                "messages": [
                    {"role": "user", "content": f"q{i}"},
                    {"role": "assistant", "content": f"ans {i}"},
                ]
            }
            for i in range(8)
        ]
        train_jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return init_dir, train_jsonl


# ---------------------------------------------------------------------------
# C2-H1: SFT step_emb + r_max override must not corrupt checkpoints
# ---------------------------------------------------------------------------


def test_c2_h1_sft_step_emb_rmax_mismatch_rejected(tmp_path: Path) -> None:
    sft_mod = _load_script_module("sft_c2_h1", SFT_SCRIPT)
    init_step, train_jsonl = _make_tiny_sft_fixtures(tmp_path, use_step_embeddings=True, r_max=8)
    init_nostep, _ = _make_tiny_sft_fixtures(tmp_path, use_step_embeddings=False, r_max=8)

    def _mk_cfg(r_min: int | None, r_max: int | None) -> SFTConfig:
        return SFTConfig(
            tokenizer="byte",
            datasets=[SFTDatasetSpec("d", str(train_jsonl))],
            batch_size=1,
            seq_len=32,
            max_steps=1,
            optimizer="adamw",
            distributed_strategy="single",
            dtype="float32",
            compile_model=False,
            activation_checkpointing=False,
            eval_interval=0,
            checkpoint_interval=0,
            log_interval=1,
            r_min=r_min,
            r_max=r_max,
            r_mean=4.0,
            k_bptt=2,
        )

    # Mismatched r_max (both > and < step_emb.num_embeddings) raises ValueError.
    with pytest.raises(ValueError, match="use_step_embeddings"):
        sft_mod.run_sft(_mk_cfg(1, 64), init_from=init_step, output_dir=tmp_path / "out_bad_hi")
    with pytest.raises(ValueError, match="use_step_embeddings"):
        sft_mod.run_sft(_mk_cfg(1, 4), init_from=init_step, output_dir=tmp_path / "out_bad_lo")
    with pytest.raises(ValueError, match="use_step_embeddings"):
        sft_mod.run_sft(_mk_cfg(10, None), init_from=init_step, output_dir=tmp_path / "out_bad_rmin")

    # Matching r_max=8 or r_max=None succeeds and reloads cleanly.
    out_match = tmp_path / "out_step_ok"
    sft_mod.run_sft(_mk_cfg(1, 8), init_from=init_step, output_dir=out_match)
    reloaded_step = PreludeCoreCodaLM.from_pretrained(out_match)
    assert reloaded_step.config.use_step_embeddings is True
    assert reloaded_step.config.r_max == 8

    # Control: use_step_embeddings=False with r_max 8 -> 64 still works and reloads cleanly.
    out_ctrl = tmp_path / "out_nostep_ok"
    sft_mod.run_sft(_mk_cfg(1, 64), init_from=init_nostep, output_dir=out_ctrl)
    reloaded_ctrl = PreludeCoreCodaLM.from_pretrained(out_ctrl)
    assert reloaded_ctrl.config.use_step_embeddings is False
    assert reloaded_ctrl.config.r_max == 64


# ---------------------------------------------------------------------------
# C2-H2: SFT early preemption handling across startup, load, and export
# ---------------------------------------------------------------------------


def test_c2_h2_sft_preemption_startup_load_and_export(tmp_path: Path) -> None:
    init_dir, train_jsonl = _make_tiny_sft_fixtures(tmp_path, r_max=2)

    # 1. Pre-set LOOPED_TF_PREEMPT_FILE short-circuits immediately before model load / config.json.
    preempt_flag = tmp_path / "preempt.flag"
    preempt_flag.write_text("1\n", encoding="utf-8")
    done0 = tmp_path / "done0"
    out0 = tmp_path / "out0"
    p0 = subprocess.run(
        [
            sys.executable,
            str(SFT_SCRIPT),
            "--config",
            str(REPO_ROOT / "configs" / "sft_general.yaml"),
            "--init-from",
            str(tmp_path / "does_not_even_exist"),
            "--tokenizer",
            "byte",
            "--train-jsonl",
            str(train_jsonl),
            "--strategy",
            "single",
            "--no-compile",
            "--dtype",
            "float32",
            "--batch-size",
            "1",
            "--seq-len",
            "32",
            "--max-steps",
            "2",
            "--eval-interval",
            "0",
            "--output-dir",
            str(out0),
        ],
        cwd=str(REPO_ROOT),
        env=dict(
            os.environ,
            CUDA_VISIBLE_DEVICES="",
            LOOPED_TF_PREEMPT_FILE=str(preempt_flag),
            LOOPED_TF_PREEMPT_DONE_FILE=str(done0),
        ),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert p0.returncode == 0, p0.stderr
    assert done0.is_file() and done0.read_text(encoding="utf-8").strip() == "ok"
    assert not (out0 / "config.json").exists()
    assert not (out0 / "model.safetensors").exists()

    # 2. SIGTERM during load_init_model exits rc=0, writes done file, skips config.json / export.
    done1 = tmp_path / "done1"
    ready1 = tmp_path / "ready1"
    out1 = tmp_path / "out1"
    driver1 = f"""
import importlib.util, sys, time
from pathlib import Path
spec = importlib.util.spec_from_file_location('sft_d1', {str(SFT_SCRIPT)!r})
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
orig = m.load_init_model
def slow(*a, **kw):
    Path({str(ready1)!r}).write_text('1')
    time.sleep(1.5)
    return orig(*a, **kw)
m.load_init_model = slow
sys.argv = ['sft.py', '--config', {str(REPO_ROOT / 'configs' / 'sft_general.yaml')!r},
    '--init-from', {str(init_dir)!r}, '--tokenizer', 'byte', '--train-jsonl', {str(train_jsonl)!r},
    '--strategy', 'single', '--no-compile', '--dtype', 'float32', '--batch-size', '1',
    '--seq-len', '32', '--max-steps', '2', '--eval-interval', '0', '--output-dir', {str(out1)!r}]
m.main()
"""
    p1 = subprocess.Popen(
        [sys.executable, "-c", driver1],
        cwd=str(REPO_ROOT),
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="", LOOPED_TF_PREEMPT_DONE_FILE=str(done1)),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    t0 = time.time()
    while not ready1.exists() and time.time() - t0 < 15.0:
        time.sleep(0.05)
    assert ready1.exists()
    p1.send_signal(signal.SIGTERM)
    _, err1 = p1.communicate(timeout=15.0)
    assert p1.returncode == 0, err1
    assert done1.is_file() and done1.read_text(encoding="utf-8").strip() == "ok"
    assert not (out1 / "config.json").exists()
    assert not (out1 / "model.safetensors").exists()

    # 3. SIGTERM during final save_pretrained finishes export cleanly (rc=0, valid safetensors, done file).
    done2 = tmp_path / "done2"
    ready2 = tmp_path / "ready2"
    out2 = tmp_path / "out2"
    driver2 = f"""
import importlib.util, sys, time
from pathlib import Path
from looped_tf.model import PreludeCoreCodaLM
spec = importlib.util.spec_from_file_location('sft_d2', {str(SFT_SCRIPT)!r})
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
orig_save = PreludeCoreCodaLM.save_pretrained
def slow_save(self, *a, **kw):
    Path({str(ready2)!r}).write_text('1')
    time.sleep(1.5)
    return orig_save(self, *a, **kw)
PreludeCoreCodaLM.save_pretrained = slow_save
sys.argv = ['sft.py', '--config', {str(REPO_ROOT / 'configs' / 'sft_general.yaml')!r},
    '--init-from', {str(init_dir)!r}, '--tokenizer', 'byte', '--train-jsonl', {str(train_jsonl)!r},
    '--strategy', 'single', '--no-compile', '--dtype', 'float32', '--batch-size', '1',
    '--seq-len', '32', '--max-steps', '1', '--eval-interval', '0', '--output-dir', {str(out2)!r}]
m.main()
"""
    p2 = subprocess.Popen(
        [sys.executable, "-c", driver2],
        cwd=str(REPO_ROOT),
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="", LOOPED_TF_PREEMPT_DONE_FILE=str(done2)),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    t0 = time.time()
    while not ready2.exists() and time.time() - t0 < 15.0:
        time.sleep(0.05)
    assert ready2.exists()
    p2.send_signal(signal.SIGTERM)
    _, err2 = p2.communicate(timeout=15.0)
    assert p2.returncode == 0, err2
    assert (out2 / "model.safetensors").is_file()
    assert done2.is_file() and done2.read_text(encoding="utf-8").strip() == "ok"
    PreludeCoreCodaLM.from_pretrained(out2)

    # 4. Inherited SIG_IGN on SIGTERM is respected by module-level __main__ early handler.
    sig_ign_code = (
        "import signal, runpy, sys\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "sys.argv = ['sft.py', '--help']\n"
        "try:\n"
        f"    runpy.run_path({str(SFT_SCRIPT)!r}, run_name='__main__')\n"
        "except SystemExit:\n"
        "    pass\n"
        "assert signal.getsignal(signal.SIGTERM) == signal.SIG_IGN\n"
    )
    p_ign = subprocess.run(
        [sys.executable, "-c", sig_ign_code],
        cwd=str(REPO_ROOT),
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert p_ign.returncode == 0, p_ign.stderr


# ---------------------------------------------------------------------------
# C2-H3: SFT must never export NaN model.safetensors after NonFiniteCheckpointError
# ---------------------------------------------------------------------------


def test_c2_h3_sft_final_nonfinite_checkpoint_blocks_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sft_mod = _load_script_module("sft_c2_h3", SFT_SCRIPT)
    init_dir, train_jsonl = _make_tiny_sft_fixtures(tmp_path, r_max=2)

    sft_cfg = SFTConfig(
        tokenizer="byte",
        datasets=[SFTDatasetSpec("d", str(train_jsonl))],
        batch_size=1,
        seq_len=32,
        max_steps=1,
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

    orig_step = torch.optim.AdamW.step

    def _poison_step(self: Any, *args: Any, **kwargs: Any) -> Any:
        res = orig_step(self, *args, **kwargs)
        with torch.no_grad():
            self.param_groups[0]["params"][0].fill_(float("nan"))
        return res

    monkeypatch.setattr(torch.optim.AdamW, "step", _poison_step)
    out_nan = tmp_path / "out_nan"
    with pytest.raises(RuntimeError, match="Final checkpoint save failed"):
        sft_mod.run_sft(sft_cfg, init_from=init_dir, output_dir=out_nan)
    assert not (out_nan / "model.safetensors").exists()
    assert not (out_nan / "checkpoints" / "step_00000001").exists()

    # Control: finite run succeeds and exports finite safetensors.
    monkeypatch.setattr(torch.optim.AdamW, "step", orig_step)
    out_ok = tmp_path / "out_ok"
    sft_mod.run_sft(sft_cfg, init_from=init_dir, output_dir=out_ok)
    sd = load_file(str(out_ok / "model.safetensors"))
    assert all(torch.isfinite(v).all() for v in sd.values())


# ---------------------------------------------------------------------------
# C2-H4: _padded_iter zero-yield guard (no hang on empty+bad, no false positives)
# ---------------------------------------------------------------------------


def test_c2_h4_padded_iter_no_hang_and_no_false_positive_multirank(tmp_path: Path) -> None:
    tok = LoopedTokenizer("byte")
    empty_f = tmp_path / "empty.jsonl"
    empty_f.write_text("", encoding="utf-8")
    bad_f = tmp_path / "bad.jsonl"
    bad_f.write_text(
        json.dumps(
            {"messages": [{"role": "user", "content": "X" * 200}, {"role": "assistant", "content": "ok"}]}
        )
        + "\n",
        encoding="utf-8",
    )
    good_f = tmp_path / "good.jsonl"
    good_f.write_text(
        json.dumps(
            {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}]}
        )
        + "\n",
        encoding="utf-8",
    )

    # 1. Empty + oversized mixture with world_size=2 raises RuntimeError quickly (no infinite hang).
    loader_empty_bad = SFTBatchLoader(
        [SFTDatasetSpec("empty", str(empty_f), weight=0.5), SFTDatasetSpec("bad", str(bad_f), weight=0.5)],
        tok,
        batch_size=1,
        seq_len=64,
        packing=False,
        seed=42,
        rank=0,
        world_size=2,
        repeat=True,
        pin_memory=False,
    )
    with pytest.raises(RuntimeError, match="zero valid examples"):
        loader_empty_bad.next_batch()

    # 2. Valid 2-dataset mixture with world_size=4 never false-positives on any seed/rank.
    for seed in (0, 7, 14, 21, 42):
        for rank in range(4):
            loader_valid = SFTBatchLoader(
                [SFTDatasetSpec("bad", str(bad_f), weight=0.5), SFTDatasetSpec("good", str(good_f), weight=0.5)],
                tok,
                batch_size=1,
                seq_len=64,
                packing=False,
                seed=seed,
                rank=rank,
                world_size=4,
                repeat=True,
                pin_memory=False,
            )
            inp, lbl = loader_valid.next_batch()
            assert inp.shape == (1, 64)
            assert (lbl != IGNORE_INDEX).any()

    # 3. Single dataset with [valid, invalid] and ws=2: rank=0 yields, rank=1 raises instead of hanging.
    pair_f = tmp_path / "pair.jsonl"
    pair_f.write_text(
        good_f.read_text(encoding="utf-8") + bad_f.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    loader_r0 = SFTBatchLoader(
        [SFTDatasetSpec("pair", str(pair_f), weight=1.0)],
        tok,
        batch_size=1,
        seq_len=64,
        packing=False,
        seed=42,
        rank=0,
        world_size=2,
        repeat=True,
        pin_memory=False,
    )
    _, lbl0 = loader_r0.next_batch()
    assert (lbl0 != IGNORE_INDEX).any()

    loader_r1 = SFTBatchLoader(
        [SFTDatasetSpec("pair", str(pair_f), weight=1.0)],
        tok,
        batch_size=1,
        seq_len=64,
        packing=False,
        seed=42,
        rank=1,
        world_size=2,
        repeat=True,
        pin_memory=False,
    )
    with pytest.raises(RuntimeError, match="zero valid examples"):
        loader_r1.next_batch()


# ---------------------------------------------------------------------------
# C2-H5: _build_ordinary_hf_tokenizer on BPE merges and unk-less WordLevel
# ---------------------------------------------------------------------------


def test_c2_h5_ordinary_hf_tokenizer_bpe_merges_and_unkless_wordlevel(tmp_path: Path) -> None:
    # 1. BPE merge constructing a special token: filter merge without mutating vocab (no Rust panic).
    bpe1 = Tokenizer(
        models.BPE(
            vocab={
                "<": 0,
                "|": 1,
                "e": 2,
                "n": 3,
                "d": 4,
                ">": 5,
                "<|": 6,
                "<|e": 7,
                "<|en": 8,
                "<|end": 9,
                "<|end|": 10,
                "<|end|>": 11,
            },
            merges=[
                ("<", "|"),
                ("<|", "e"),
                ("<|e", "n"),
                ("<|en", "d"),
                ("<|end", "|"),
                ("<|end|", ">"),
            ],
        )
    )
    bpe1.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    bpe1.add_special_tokens([AddedToken("<|end|>", special=True)])
    p1 = tmp_path / "bpe_merge.json"
    bpe1.save(str(p1))
    lt1 = LoopedTokenizer(f"hf:{p1}")
    assert 11 not in lt1.encode("<|end|>", allow_special=False)
    assert lt1.encode("<|end|>", allow_special=True) == [11]

    # 2. BPE special token used as LHS of another merge: loads cleanly and blocks special ID.
    bpe2 = Tokenizer(
        models.BPE(
            vocab={"<unk>": 0, "E": 1, "O": 2, "S": 3, "EO": 4, "EOS": 5, "EOS!": 6, "!": 7},
            merges=[("E", "O"), ("EO", "S"), ("EOS", "!")],
            unk_token="<unk>",
        )
    )
    bpe2.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    bpe2.add_special_tokens([AddedToken("EOS", special=True)])
    p2 = tmp_path / "bpe_lhs.json"
    bpe2.save(str(p2))
    lt2 = LoopedTokenizer(f"hf:{p2}")
    assert 5 not in lt2.encode("EOS", allow_special=False)
    assert lt2.encode("EOS", allow_special=True) == [5]

    # 3. WordLevel without unk_token: fallback wrapper blocks special ID without Missing [UNK] crash.
    wl = Tokenizer(models.WordLevel(vocab={"<|im_end|>": 0, "hello": 1}))
    wl.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    wl.add_special_tokens([AddedToken("<|im_end|>", special=True)])
    p3 = tmp_path / "wl_nounk.json"
    wl.save(str(p3))
    lt3 = LoopedTokenizer(f"hf:{p3}")
    ord_ids = lt3.encode("hello <|im_end|>", allow_special=False)
    assert ord_ids == [1]
    assert lt3.encode_batch(["hello <|im_end|>", "hello"], allow_special=False) == [[1], [1]]
    assert lt3.encode("hello <|im_end|>", allow_special=True) == [1, 0]

    # Control: WordLevel with unk_token still replaces blocked token with <unk>.
    wl_ok = Tokenizer(models.WordLevel(vocab={"<unk>": 0, "<|im_end|>": 1, "hello": 2}, unk_token="<unk>"))
    wl_ok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    wl_ok.add_special_tokens([AddedToken("<|im_end|>", special=True)])
    p4 = tmp_path / "wl_ok.json"
    wl_ok.save(str(p4))
    lt4 = LoopedTokenizer(f"hf:{p4}")
    assert lt4.encode("hello <|im_end|>", allow_special=False) == [2, 0]
    assert lt4.encode("hello <|im_end|>", allow_special=True) == [2, 1]


# ---------------------------------------------------------------------------
# C2-M1: tiktoken decode skips unassigned gap IDs cleanly
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("enc_name,gap_id", [("cl100k_base", 100256), ("o200k_base", 199998)])
def test_c2_m1_tiktoken_decode_skips_gap_ids(enc_name: str, gap_id: int) -> None:
    lt = LoopedTokenizer(enc_name)
    assert 0 <= gap_id < lt.raw_vocab_size
    assert lt.decode([gap_id]) == ""
    ids = lt.encode("hello") + [gap_id] + lt.encode(" world")
    assert lt.decode(ids) == "hello world"


# ---------------------------------------------------------------------------
# C2-M2: _split_inline_think & format_openr1_math_row mixed/pre-tag/empty think
# ---------------------------------------------------------------------------


def test_c2_m2_think_tags_unclosed_outer_pretag_and_empty() -> None:
    s_mixed = "<think>We explain <|think|>demo<|/think|> syntax and then..."
    assert _split_inline_think(s_mixed) == (
        "We explain <|think|>demo<|/think|> syntax and then...",
        "",
    )
    s_mixed_rev = "<|think|>We explain <think>demo</think> syntax and then..."
    assert _split_inline_think(s_mixed_rev) == (
        "We explain <think>demo</think> syntax and then...",
        "",
    )

    doc_mixed = format_openr1_math_row({"problem": "P", "generations": [s_mixed], "answer": "4"})
    assert doc_mixed == (
        "Problem: P\n\n<|think|>\nWe explain <|think|>demo<|/think|> syntax and then...\n<|/think|>\n4"
    )

    # Preserve text before <think> in format_openr1_math_row.
    doc_pre = format_openr1_math_row({"problem": "P", "generations": ["Answer: 4\n<think>2+2=4</think>"]})
    assert doc_pre == "Problem: P\n\n<|think|>\n2+2=4\n<|/think|>\nAnswer: 4"

    # Omit empty <|think|>\n\n<|/think|> when trace is empty.
    doc_empty_think = format_openr1_math_row({"problem": "P", "generations": ["<think></think>\n4"]})
    assert doc_empty_think == "Problem: P\n\n4"
    assert "<|think|>" not in doc_empty_think
    assert _extract_openr1_math_messages({"problem": "P", "generations": ["<think></think>\n4"]}) == [
        {"role": "user", "content": "P"},
        {"role": "assistant", "content": "4"},
    ]


# ---------------------------------------------------------------------------
# C2-M3: train_bpe_tokenizer validates weights & min_frequency
# ---------------------------------------------------------------------------


def test_c2_m3_train_bpe_tokenizer_validates_weights_and_min_frequency(tmp_path: Path) -> None:
    train_tok = _load_script_module("train_tok_c2_m3", TRAIN_TOK_SCRIPT)
    f1 = tmp_path / "f1.txt"
    f1.write_text("alpha beta gamma delta\n" * 10, encoding="utf-8")

    for bad_w in (-1.0, 0.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="weight"):
            train_tok.train_bpe_tokenizer(
                domains=[DomainSpec("d", str(f1), weight=bad_w)],  # type: ignore[arg-type]
                output_dir=tmp_path / "out_bad_w",
                vocab_size=270,
                min_frequency=1,
                max_bytes=200,
                show_progress=False,
            )

    for bad_mf in (-1, True, False):
        with pytest.raises(ValueError, match="min_frequency"):
            train_tok.train_bpe_tokenizer(
                domains=[DomainSpec("d", str(f1), weight=1.0)],
                output_dir=tmp_path / "out_bad_mf",
                vocab_size=270,
                min_frequency=bad_mf,  # type: ignore[arg-type]
                max_bytes=200,
                show_progress=False,
            )

    # Control: min_frequency=0 and valid weight succeeds.
    meta = train_tok.train_bpe_tokenizer(
        domains=[DomainSpec("d", str(f1), weight=1.0)],
        output_dir=tmp_path / "out_ok",
        vocab_size=270,
        min_frequency=0,
        max_bytes=200,
        show_progress=False,
    )
    assert meta["min_frequency"] == 0


# ---------------------------------------------------------------------------
# C2-M4: prepare_dataset validates unique domain names, val_ratio, max_tokens
# ---------------------------------------------------------------------------


def test_c2_m4_prepare_dataset_validates_names_val_ratio_max_tokens(tmp_path: Path) -> None:
    prepare_mod = _load_script_module("prepare_c2_m4", PREPARE_SCRIPT)
    f1 = tmp_path / "f1.txt"
    f1.write_text("hello world one\n" * 5, encoding="utf-8")
    f2 = tmp_path / "f2.txt"
    f2.write_text("hello world two\n" * 5, encoding="utf-8")

    with pytest.raises(ValueError, match="Duplicate domain name"):
        prepare_mod.prepare_dataset(
            output_dir=tmp_path / "out_dup",
            domains=[DomainSpec("dup", str(f1), weight=0.3), DomainSpec("dup", str(f2), weight=0.7)],
            tokenizer_spec="byte",
        )

    with pytest.raises(ValueError, match="Domain name"):
        prepare_mod.prepare_dataset(
            output_dir=tmp_path / "out_empty_name",
            domains=[DomainSpec("  ", str(f1), weight=1.0)],
            tokenizer_spec="byte",
        )

    for bad_vr in (float("nan"), float("inf"), -0.1, 1.1, True):
        with pytest.raises(ValueError, match="val_ratio"):
            prepare_mod.prepare_dataset(
                output_dir=tmp_path / "out_vr",
                domains=[DomainSpec("a", str(f1), weight=1.0)],
                tokenizer_spec="byte",
                val_ratio=bad_vr,  # type: ignore[arg-type]
            )

    for bad_mt in (0, -10, True):
        with pytest.raises(ValueError, match="max_tokens"):
            prepare_mod.prepare_dataset(
                output_dir=tmp_path / "out_mt",
                domains=[DomainSpec("a", str(f1), weight=1.0)],
                tokenizer_spec="byte",
                max_tokens=bad_mt,  # type: ignore[arg-type]
            )


# ---------------------------------------------------------------------------
# C2-M5 + E2-M2 + E2-L2: strict YAML loading, duplicate keys, bool/null checks
# ---------------------------------------------------------------------------


def test_c2_m5_e2_m2_e2_l2_strict_sft_and_mix_configs(tmp_path: Path) -> None:
    # 1. Falsy non-mapping YAML roots rejected in load_sft_config and load_mix_config.
    for tag, raw_yaml in (("list", "[]\n"), ("false", "false\n"), ("zero", "0\n"), ("empty_str", "''\n")):
        p = tmp_path / f"root_{tag}.yaml"
        p.write_text(raw_yaml, encoding="utf-8")
        with pytest.raises(ValueError):
            load_sft_config(p)
        with pytest.raises(ValueError):
            load_mix_config(p)

    # Empty YAML file (None) still produces default SFTConfig.
    p_empty = tmp_path / "empty.yaml"
    p_empty.write_text("", encoding="utf-8")
    assert load_sft_config(p_empty).batch_size == 4

    # 2. Duplicate YAML keys rejected in both load_sft_config and load_mix_config.
    p_dup_sft = tmp_path / "dup_sft.yaml"
    p_dup_sft.write_text("sft:\n  batch_size: 2\n  batch_size: 4\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate YAML key"):
        load_sft_config(p_dup_sft)

    p_dup_mix = tmp_path / "dup_mix.yaml"
    p_dup_mix.write_text(
        "seed: 1\nseed: 2\ndomains:\n  - name: a\n    path: x.txt\n    weight: 1.0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate YAML key"):
        load_mix_config(p_dup_mix)

    # 3. SFTConfig enforces strict bool on flags and rejects bool on numeric fields.
    for bad_kw in (
        {"packing": "false"},
        {"compile_model": "false"},
        {"activation_checkpointing": 1},
        {"disable_mtp": "no"},
        {"lr": True},
        {"muon_lr": True},
        {"weight_decay": True},
        {"r_min": True},
        {"r_max": True},
        {"k_bptt": True},
        {"keep_last_n": True},
        {"seed": True},
        {"warmup_steps": False},
        {"eval_batches": True},
    ):
        with pytest.raises(ValueError):
            SFTConfig(**bad_kw)  # type: ignore[arg-type]

    # 4. load_mix_config rejects None/non-string name/path/text_field and bool numerics.
    for tag, payload in (
        ("null_name", {"domains": [{"name": None, "path": "a.txt", "weight": 1.0}]}),
        ("null_path", {"domains": [{"name": "a", "path": None, "weight": 1.0}]}),
        ("null_tf", {"domains": [{"name": "a", "path": "a.txt", "text_field": None, "weight": 1.0}]}),
        ("bool_weight", {"domains": [{"name": "a", "path": "a.txt", "weight": True}]}),
        ("bool_shard", {"shard_size_tokens": True, "domains": [{"name": "a", "path": "a.txt", "weight": 1.0}]}),
        ("bool_val_ratio", {"val_ratio": True, "domains": [{"name": "a", "path": "a.txt", "weight": 1.0}]}),
        ("bool_seed", {"seed": False, "domains": [{"name": "a", "path": "a.txt", "weight": 1.0}]}),
    ):
        p = tmp_path / f"mix_{tag}.yaml"
        p.write_text(yaml.safe_dump(payload), encoding="utf-8")
        with pytest.raises(ValueError):
            load_mix_config(p)

    with pytest.raises(ValueError):
        validate_mix_config(MixConfig(domains=[DomainSpec("a", "a.txt", weight=True)]))  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# C2-L1: SFT seq_len <= model_cfg.max_seq_len and rank-0 broadcast for resume="latest"
# ---------------------------------------------------------------------------


def _worker_latest_broadcast(
    rank: int, world_size: int, port: int, init_dir: str, train_jsonl: str, out_dir: str, q: mp.Queue
) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    sft_mod = _load_script_module("sft_l1_worker", SFT_SCRIPT)
    orig_find = sft_mod.find_latest_checkpoint

    # Simulate NFS staleness on rank 1: rank 1 sees None locally, so only rank-0 broadcast works.
    if rank == 1:
        sft_mod.find_latest_checkpoint = lambda _root: None
    else:
        sft_mod.find_latest_checkpoint = orig_find

    cfg = SFTConfig(
        tokenizer="byte",
        datasets=[SFTDatasetSpec("d", train_jsonl)],
        batch_size=1,
        seq_len=32,
        max_steps=2,
        optimizer="adamw",
        distributed_strategy="ddp",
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
    try:
        sft_mod.run_sft(cfg, init_from=init_dir, output_dir=out_dir, resume_from="latest")
        q.put((rank, "ok"))
    except Exception as exc:
        q.put((rank, f"{type(exc).__name__}: {exc}"))


def test_c2_l1_sft_seq_len_check_and_latest_broadcast(tmp_path: Path) -> None:
    sft_mod = _load_script_module("sft_c2_l1", SFT_SCRIPT)
    init_short, train_jsonl = _make_tiny_sft_fixtures(tmp_path, r_max=2, max_seq_len=16)

    bad_seq_cfg = SFTConfig(
        tokenizer="byte",
        datasets=[SFTDatasetSpec("d", str(train_jsonl))],
        batch_size=1,
        seq_len=64,
        max_steps=1,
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
    with pytest.raises(ValueError, match="max_seq_len"):
        sft_mod.run_sft(bad_seq_cfg, init_from=init_short, output_dir=tmp_path / "out_bad_seq")

    # Create a 1-step DDP checkpoint, then resume across 2 ranks with resume_from="latest"
    # while rank 1 returns None from find_latest_checkpoint (verifying rank-0 broadcast).
    init_ok, _ = _make_tiny_sft_fixtures(tmp_path, r_max=2, max_seq_len=32)
    with pytest.raises(FileNotFoundError, match="No resumable checkpoint"):
        sft_mod.run_sft(
            SFTConfig(
                tokenizer="byte",
                datasets=[SFTDatasetSpec("d", str(train_jsonl))],
                batch_size=1,
                seq_len=32,
                max_steps=1,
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
            ),
            init_from=init_ok,
            output_dir=tmp_path / "out_missing_latest",
            resume_from="latest",
        )

    out_ws2 = tmp_path / "out_ws2"
    port1 = _find_free_port()
    ctx = mp.get_context("spawn")
    env_base = dict(os.environ, CUDA_VISIBLE_DEVICES="", MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port1), WORLD_SIZE="2")
    p_s0 = subprocess.Popen(
        [
            sys.executable, str(SFT_SCRIPT),
            "--config", str(REPO_ROOT / "configs" / "sft_general.yaml"),
            "--init-from", str(init_ok), "--tokenizer", "byte", "--train-jsonl", str(train_jsonl),
            "--strategy", "ddp", "--optimizer", "adamw", "--no-compile", "--dtype", "float32",
            "--batch-size", "1", "--seq-len", "32", "--max-steps", "1",
            "--eval-interval", "0", "--checkpoint-interval", "1", "--output-dir", str(out_ws2),
        ],
        cwd=str(REPO_ROOT), env=dict(env_base, RANK="0", LOCAL_RANK="0"),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    p_s1 = subprocess.Popen(
        [
            sys.executable, str(SFT_SCRIPT),
            "--config", str(REPO_ROOT / "configs" / "sft_general.yaml"),
            "--init-from", str(init_ok), "--tokenizer", "byte", "--train-jsonl", str(train_jsonl),
            "--strategy", "ddp", "--optimizer", "adamw", "--no-compile", "--dtype", "float32",
            "--batch-size", "1", "--seq-len", "32", "--max-steps", "1",
            "--eval-interval", "0", "--checkpoint-interval", "1", "--output-dir", str(out_ws2),
        ],
        cwd=str(REPO_ROOT), env=dict(env_base, RANK="1", LOCAL_RANK="1"),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    _, err_s0 = p_s0.communicate(timeout=30)
    _, err_s1 = p_s1.communicate(timeout=30)
    assert p_s0.returncode == 0, err_s0
    assert p_s1.returncode == 0, err_s1

    port2 = _find_free_port()
    q = ctx.Queue()
    procs = [
        ctx.Process(
            target=_worker_latest_broadcast,
            args=(r, 2, port2, str(init_ok), str(train_jsonl), str(out_ws2), q),
        )
        for r in range(2)
    ]
    prev_cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    try:
        try:
            for p in procs:
                p.start()
        finally:
            if prev_cuda_visible is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = prev_cuda_visible
        for p in procs:
            p.join(30.0)
        assert all(not p.is_alive() and p.exitcode == 0 for p in procs), [
            (p.pid, p.is_alive(), p.exitcode) for p in procs
        ]
        res = dict(q.get(timeout=5) for _ in range(2))
        assert res == {0: "ok", 1: "ok"}
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()
                p.join(5.0)
                if p.is_alive():
                    p.kill()
                    p.join(5.0)


# ---------------------------------------------------------------------------
# C2-L2: chat_template._message_parts treats content=None as ""
# ---------------------------------------------------------------------------


def test_c2_l2_chat_template_none_content_as_empty() -> None:
    msg = {"role": "assistant", "content": None}
    assert format_message(msg) == "<|im_start|>assistant\n<|im_end|>\n"
    tok = LoopedTokenizer("byte")
    toks_none, mask_none = encode_chat_tokens([msg], tok)
    toks_empty, mask_empty = encode_chat_tokens([{"role": "assistant", "content": ""}], tok)
    assert toks_none == toks_empty
    assert mask_none == mask_empty


# ---------------------------------------------------------------------------
# C2-L3: decontaminate short_hashes empty-lengths guard, dict choices, empty choices
# ---------------------------------------------------------------------------


def test_c2_l3_decontaminate_short_guard_dict_choices_and_empty_choices(tmp_path: Path) -> None:
    # 1. short_hashes populated with empty short_lengths does not crash with IndexError.
    idx_empty_len = DecontaminationIndex(short_hashes={12345})
    assert idx_empty_len.is_contaminated("hello world") is False

    # 2. choices as list[dict] with "text" keys are indexed.
    p_mcq = tmp_path / "mcq.jsonl"
    choice_text = "one two three four five six seven eight nine ten eleven twelve thirteen"
    p_mcq.write_text(
        json.dumps({"question": "Q?", "choices": [{"label": "A", "text": choice_text}]}) + "\n",
        encoding="utf-8",
    )
    idx_mcq = build_decontamination_index([str(p_mcq)], n=10)
    assert idx_mcq.is_contaminated(choice_text) is True

    # 3. Empty choices: [] alongside answer falls through and indexes answer.
    p_ans = tmp_path / "empty_choices.jsonl"
    ans_text = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu"
    p_ans.write_text(
        json.dumps({"question": "What is the sequence?", "choices": [], "answer": ans_text}) + "\n",
        encoding="utf-8",
    )
    idx_ans = build_decontamination_index([str(p_ans)], n=10)
    assert idx_ans.is_contaminated(ans_text) is True
