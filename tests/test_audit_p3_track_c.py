"""Pass 3 Track C regression tests (tokenizer, SFT data/trainer, YAML merge, think tags, decontamination)."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file, save_file
from tokenizers import AddedToken, Tokenizer, models, normalizers, pre_tokenizers

from looped_tf.chat_template import IGNORE_INDEX
from looped_tf.config import LoopedTransformerConfig
from looped_tf.data_mix import load_mix_config, split_inline_think
from looped_tf.decontaminate import DecontaminationIndex
from looped_tf.model import PreludeCoreCodaLM
from looped_tf.sft_data import (
    SFTBatchLoader,
    SFTConfig,
    SFTDatasetSpec,
    load_sft_config,
)
from looped_tf.tokenizer import LoopedTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
SFT_SCRIPT = REPO_ROOT / "scripts" / "sft.py"


def _load_script_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_tiny_sft_fixtures(
    tmp_path: Path,
    *,
    r_min: int = 1,
    r_max: int = 4,
    poison_nan: bool = False,
) -> tuple[Path, Path]:
    init_dir = tmp_path / f"init_{r_min}_{r_max}_{'nan' if poison_nan else 'ok'}"
    cfg = LoopedTransformerConfig(
        vocab_size=257,
        d_model=32,
        n_heads=2,
        n_kv_heads=1,
        mlp_hidden_dim=64,
        prelude_layers=1,
        core_layers=1,
        coda_layers=1,
        max_seq_len=32,
        use_step_embeddings=False,
        r_min=r_min,
        r_max=r_max,
        r_mean=float(r_min),
        default_r=r_min,
        k_bptt=2,
    )
    model = PreludeCoreCodaLM(cfg)
    model.save_pretrained(init_dir)
    if poison_nan:
        sd = load_file(str(init_dir / "model.safetensors"))
        first_key = next(iter(sd))
        sd[first_key] = torch.full_like(sd[first_key], float("nan"))
        save_file(sd, str(init_dir / "model.safetensors"))

    train_jsonl = tmp_path / "train.jsonl"
    if not train_jsonl.exists():
        rows = [
            {
                "messages": [
                    {"role": "user", "content": f"q{i}"},
                    {"role": "assistant", "content": f"ans {i}"},
                ]
            }
            for i in range(6)
        ]
        train_jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return init_dir, train_jsonl


# ---------------------------------------------------------------------------
# C3-M1: Ordinary HF tokenizer (WordLevel whole-word, Lowercase normalizer,
#        BPE context/leading-space & end_of_word_suffix bypasses)
# ---------------------------------------------------------------------------


def test_c3_m1_tokenizer_wordlevel_whole_word_and_normalizer_and_bpe_context(
    tmp_path: Path,
) -> None:
    # 1. Unk-less WordLevel with whole-word token containing a special substring.
    wl1 = Tokenizer(
        models.WordLevel(vocab={"<|end|>": 0, "<|end|>foo": 1, "hello": 2})
    )
    wl1.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    wl1.add_special_tokens([AddedToken("<|end|>", special=True, single_word=True)])
    p_wl1 = tmp_path / "wl_wholeword.json"
    wl1.save(str(p_wl1))
    lt_wl1 = LoopedTokenizer(f"hf:{p_wl1}")
    assert lt_wl1.encode("hello <|end|>foo", allow_special=False) == [2, 1]
    assert lt_wl1.encode("hello <|end|> <|end|>foo", allow_special=False) == [2, 1]
    assert lt_wl1.encode_batch(
        ["hello <|end|>foo", "hello <|end|>"], allow_special=False
    ) == [[2, 1], [2]]
    assert lt_wl1.encode("hello <|end|>foo", allow_special=True) == [2, 1]
    assert lt_wl1.encode("hello <|end|>", allow_special=True) == [2, 0]

    # 2. Normalizer (Lowercase) with unk-less WordLevel must not leak on uppercase input.
    wl2 = Tokenizer(models.WordLevel(vocab={"eos": 0, "hello": 1}))
    wl2.normalizer = normalizers.Lowercase()
    wl2.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    wl2.add_special_tokens([AddedToken("eos", special=True)])
    p_wl2 = tmp_path / "wl_lower.json"
    wl2.save(str(p_wl2))
    lt_wl2 = LoopedTokenizer(f"hf:{p_wl2}")
    assert lt_wl2.encode("hello eos", allow_special=False) == [1]
    assert lt_wl2.encode("hello EOS", allow_special=False) == [1]
    assert lt_wl2.encode_batch(["hello EOS", "EOS"], allow_special=False) == [[1], []]
    assert lt_wl2.encode("hello EOS", allow_special=True) == [1, 0]

    # 3. Normalizer (Lowercase) with single-char BPE special must not leak on uppercase input.
    bpe_lower = Tokenizer(
        models.BPE(vocab={"a": 0, "b": 1, "x": 2, "ab": 3}, merges=[("a", "b")])
    )
    bpe_lower.normalizer = normalizers.Lowercase()
    bpe_lower.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    bpe_lower.add_special_tokens([AddedToken("x", special=True)])
    p_bpe_lower = tmp_path / "bpe_lower.json"
    bpe_lower.save(str(p_bpe_lower))
    lt_bpe_lower = LoopedTokenizer(f"hf:{p_bpe_lower}")
    assert lt_bpe_lower.encode("ab x", allow_special=False) == [3]
    assert lt_bpe_lower.encode("ab X", allow_special=False) == [3]
    assert lt_bpe_lower.encode_batch(["ab X", "X"], allow_special=False) == [[3], []]
    assert lt_bpe_lower.encode("ab X", allow_special=True) == [3, 2]

    # 4. ByteLevel(add_prefix_space=True, use_regex=False) BPE leading-space context bypass.
    bpe_bl = Tokenizer(
        models.BPE(
            vocab={
                "Ġ": 0,
                "x": 1,
                "<": 2,
                "|": 3,
                "e": 4,
                "n": 5,
                "d": 6,
                ">": 7,
                "Ġ<": 8,
                "<|": 9,
                "<|e": 10,
                "<|en": 11,
                "<|end": 12,
                "|>": 13,
                "<|end|>": 14,
            },
            merges=[
                ("Ġ", "<"),
                ("<", "|"),
                ("<|", "e"),
                ("<|e", "n"),
                ("<|en", "d"),
                ("|", ">"),
                ("<|end", "|>"),
            ],
        )
    )
    bpe_bl.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True, use_regex=False)
    bpe_bl.add_special_tokens([AddedToken("<|end|>", special=True)])
    p_bpe_bl = tmp_path / "bpe_bytelevel_ctx.json"
    bpe_bl.save(str(p_bpe_bl))
    lt_bpe_bl = LoopedTokenizer(f"hf:{p_bpe_bl}")
    assert 14 not in lt_bpe_bl.encode("<|end|>", allow_special=False)
    assert 14 not in lt_bpe_bl.encode("x<|end|>", allow_special=False)
    assert 14 in lt_bpe_bl.encode("x<|end|>", allow_special=True)

    # 5. BPE with end_of_word_suffix="</w>" (both merged and single-char special).
    bpe_eow = Tokenizer(
        models.BPE(
            vocab={"e": 0, "o": 1, "s</w>": 2, "eo": 3, "eos</w>": 4, "z</w>": 5},
            merges=[("e", "o"), ("eo", "s</w>")],
            end_of_word_suffix="</w>",
        )
    )
    bpe_eow.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    bpe_eow.add_special_tokens(
        [
            AddedToken("eos</w>", special=True),
            AddedToken("z</w>", special=True),
        ]
    )
    p_bpe_eow = tmp_path / "bpe_eow.json"
    bpe_eow.save(str(p_bpe_eow))
    lt_bpe_eow = LoopedTokenizer(f"hf:{p_bpe_eow}")
    assert 4 not in lt_bpe_eow.encode("eos", allow_special=False)
    assert 5 not in lt_bpe_eow.encode("z", allow_special=False)
    assert lt_bpe_eow.encode("eos</w>", allow_special=True) == [4]


# ---------------------------------------------------------------------------
# C3-M2: _padded_iter skewed-weight hang guard
# ---------------------------------------------------------------------------


def test_c3_m2_padded_iter_skewed_weight_raises_without_hang(tmp_path: Path) -> None:
    tok = LoopedTokenizer("byte")
    empty_f = tmp_path / "empty.jsonl"
    empty_f.write_text("", encoding="utf-8")
    bad_a = tmp_path / "bad_a.jsonl"
    bad_a.write_text(
        json.dumps(
            {"messages": [{"role": "user", "content": "A" * 200}, {"role": "assistant", "content": "ok"}]}
        )
        + "\n",
        encoding="utf-8",
    )
    bad_b = tmp_path / "bad_b.jsonl"
    bad_b.write_text(
        json.dumps(
            {"messages": [{"role": "user", "content": "B" * 200}, {"role": "assistant", "content": "ok"}]}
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
    pair_f = tmp_path / "pair.jsonl"
    pair_f.write_text(
        good_f.read_text(encoding="utf-8") + bad_b.read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    # 1. empty(1e-6) + oversized(1.0) raises promptly.
    t0 = time.perf_counter()
    loader1 = SFTBatchLoader(
        [
            SFTDatasetSpec("empty", str(empty_f), weight=1e-6),
            SFTDatasetSpec("bad", str(bad_b), weight=1.0),
        ],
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
        loader1.next_batch()
    assert time.perf_counter() - t0 < 2.0

    # 2. oversized_a(1e-6) + oversized_b(1.0) raises promptly.
    t1 = time.perf_counter()
    loader2 = SFTBatchLoader(
        [
            SFTDatasetSpec("bad_a", str(bad_a), weight=1e-6),
            SFTDatasetSpec("bad_b", str(bad_b), weight=1.0),
        ],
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
        loader2.next_batch()
    assert time.perf_counter() - t1 < 2.0

    # 3. empty(1e-6) + pair([valid, bad], 1.0) on rank=1, ws=2 raises promptly (rank=0 yields).
    t2 = time.perf_counter()
    loader3_r1 = SFTBatchLoader(
        [
            SFTDatasetSpec("empty", str(empty_f), weight=1e-6),
            SFTDatasetSpec("pair", str(pair_f), weight=1.0),
        ],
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
        loader3_r1.next_batch()
    assert time.perf_counter() - t2 < 2.0

    loader3_r0 = SFTBatchLoader(
        [
            SFTDatasetSpec("empty", str(empty_f), weight=1e-6),
            SFTDatasetSpec("pair", str(pair_f), weight=1.0),
        ],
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
    inp, lbl = loader3_r0.next_batch()
    assert inp.shape == (1, 64)
    assert (lbl != IGNORE_INDEX).any()

    # Control: valid low-weight dataset + oversized high-weight dataset does not false-positive.
    loader_ctrl = SFTBatchLoader(
        [
            SFTDatasetSpec("good", str(good_f), weight=0.05),
            SFTDatasetSpec("bad", str(bad_b), weight=0.95),
        ],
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
    inp_c, lbl_c = loader_ctrl.next_batch()
    assert inp_c.shape == (1, 64)
    assert (lbl_c != IGNORE_INDEX).any()


# ---------------------------------------------------------------------------
# C3-M3: YAML anchors & merge keys (<<: *anchor) in load_mix_config & load_sft_config
# ---------------------------------------------------------------------------


def test_c3_m3_yaml_merge_keys_work_and_duplicates_rejected(tmp_path: Path) -> None:
    mix_yaml = tmp_path / "mix_merge.yaml"
    mix_yaml.write_text(
        """
domains:
  - &base_dom
    name: d1
    path: a.txt
    weight: 0.5
    text_field: content
  - <<: *base_dom
    name: d2
    path: b.txt
""",
        encoding="utf-8",
    )
    mix_cfg = load_mix_config(mix_yaml)
    assert len(mix_cfg.domains) == 2
    assert mix_cfg.domains[0].name == "d1"
    assert mix_cfg.domains[1].name == "d2"
    assert mix_cfg.domains[1].path == "b.txt"
    assert mix_cfg.domains[1].weight == 0.5
    assert mix_cfg.domains[1].text_field == "content"

    sft_yaml = tmp_path / "sft_merge.yaml"
    sft_yaml.write_text(
        """
tokenizer: byte
datasets:
  - &sft_base
    name: s1
    path: a.jsonl
    weight: 0.5
    format: messages
  - <<: *sft_base
    name: s2
    path: b.jsonl
    weight: 0.25
""",
        encoding="utf-8",
    )
    sft_cfg = load_sft_config(sft_yaml)
    assert len(sft_cfg.datasets) == 2
    assert sft_cfg.datasets[1].name == "s2"
    assert sft_cfg.datasets[1].path == "b.jsonl"
    assert sft_cfg.datasets[1].weight == 0.25
    assert sft_cfg.datasets[1].format == "messages"

    # Control: explicit duplicate keys alongside merge key still raise ValueError.
    dup_yaml = tmp_path / "dup_merge.yaml"
    dup_yaml.write_text(
        """
domains:
  - &base_dom
    name: d1
    path: a.txt
    weight: 0.5
  - <<: *base_dom
    name: d2
    name: d3
    path: b.txt
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate YAML key"):
        load_mix_config(dup_yaml)


# ---------------------------------------------------------------------------
# C3-M4: split_inline_think nested same-style & prefixed unclosed outer tags
# ---------------------------------------------------------------------------


def test_c3_m4_split_inline_think_nested_and_prefixed_unclosed() -> None:
    assert split_inline_think(
        "<think>Consider <think>sub</think> then finish</think>\n42"
    ) == ("Consider <think>sub</think> then finish", "42")

    assert split_inline_think(
        "<|think|>Consider <|think|>sub<|/think|> then finish<|/think|>\n42"
    ) == ("Consider <|think|>sub<|/think|> then finish", "42")

    assert split_inline_think(
        "<think>a <think>b <think>c</think> d</think> e</think>\nans"
    ) == ("a <think>b <think>c</think> d</think> e", "ans")

    assert split_inline_think(
        "Intro:\n<think>a <think>b</think> c</think>\nDone"
    ) == ("a <think>b</think> c", "Intro:\nDone")

    unclosed_prefixed = "Intro:\n<think>We show <|think|>demo<|/think|> and cut off"
    assert split_inline_think(unclosed_prefixed) == (None, unclosed_prefixed)

    unclosed_prefixed_rev = "Intro:\n<|think|>We show <think>demo</think> and cut off"
    assert split_inline_think(unclosed_prefixed_rev) == (None, unclosed_prefixed_rev)

    assert split_inline_think("<think>a <think>b</think> cut off") == (
        "a <think>b</think> cut off",
        "",
    )


# ---------------------------------------------------------------------------
# C3-L1: sft.py restores _EARLY_PREV_HANDLERS and preserves inherited SIG_IGN
# ---------------------------------------------------------------------------


def test_c3_l1_sft_restores_early_handlers_and_preserves_sig_ign(tmp_path: Path) -> None:
    init_dir, train_jsonl = _make_tiny_sft_fixtures(tmp_path)

    # 1. runpy __main__ restores pre-existing custom handler on exit (both --help and real run).
    out_runpy = tmp_path / "out_runpy"
    code_restore = f"""
import runpy, signal, sys
def custom_handler(signum, frame):
    pass
signal.signal(signal.SIGTERM, custom_handler)
sys.argv = ['sft.py', '--help']
try:
    runpy.run_path({str(SFT_SCRIPT)!r}, run_name='__main__')
except SystemExit:
    pass
assert signal.getsignal(signal.SIGTERM) is custom_handler, signal.getsignal(signal.SIGTERM)

sys.argv = [
    'sft.py', '--config', {str(REPO_ROOT / 'configs' / 'sft_general.yaml')!r},
    '--init-from', {str(init_dir)!r}, '--tokenizer', 'byte',
    '--train-jsonl', {str(train_jsonl)!r}, '--strategy', 'single',
    '--no-compile', '--dtype', 'float32', '--batch-size', '1',
    '--seq-len', '32', '--max-steps', '1', '--eval-interval', '0',
    '--output-dir', {str(out_runpy)!r},
]
runpy.run_path({str(SFT_SCRIPT)!r}, run_name='__main__')
assert signal.getsignal(signal.SIGTERM) is custom_handler, signal.getsignal(signal.SIGTERM)
"""
    p1 = subprocess.run(
        [sys.executable, "-c", code_restore],
        cwd=str(REPO_ROOT),
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert p1.returncode == 0, p1.stderr

    # 2. Inherited SIG_IGN stays SIG_IGN during actual run_sft() execution and after exit.
    out_ign = tmp_path / "out_ign"
    code_ign = f"""
import importlib.util, signal, sys
signal.signal(signal.SIGTERM, signal.SIG_IGN)
spec = importlib.util.spec_from_file_location('sft_ign', {str(SFT_SCRIPT)!r})
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
seen = []
orig_load = m.load_init_model
def spy_load(*a, **kw):
    seen.append(signal.getsignal(signal.SIGTERM))
    return orig_load(*a, **kw)
m.load_init_model = spy_load
sys.argv = [
    'sft.py', '--config', {str(REPO_ROOT / 'configs' / 'sft_general.yaml')!r},
    '--init-from', {str(init_dir)!r}, '--tokenizer', 'byte',
    '--train-jsonl', {str(train_jsonl)!r}, '--strategy', 'single',
    '--no-compile', '--dtype', 'float32', '--batch-size', '1',
    '--seq-len', '32', '--max-steps', '1', '--eval-interval', '0',
    '--output-dir', {str(out_ign)!r},
]
m.main()
assert seen == [signal.SIG_IGN], seen
assert signal.getsignal(signal.SIGTERM) == signal.SIG_IGN
"""
    p2 = subprocess.run(
        [sys.executable, "-c", code_ign],
        cwd=str(REPO_ROOT),
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert p2.returncode == 0, p2.stderr


# ---------------------------------------------------------------------------
# C3-L2: Zero-progress non-finite SFT run must refuse save_pretrained export
# ---------------------------------------------------------------------------


def test_c3_l2_sft_zero_progress_nonfinite_blocks_export(tmp_path: Path) -> None:
    sft_mod = _load_script_module("sft_c3_l2", SFT_SCRIPT)
    nan_init, train_jsonl = _make_tiny_sft_fixtures(tmp_path, r_max=2, poison_nan=True)

    sft_cfg = SFTConfig(
        tokenizer="byte",
        datasets=[SFTDatasetSpec("d", str(train_jsonl))],
        batch_size=1,
        seq_len=32,
        max_steps=2,  # < 5 so NonFiniteTracker skips all steps without nan_abort
        optimizer="adamw",
        distributed_strategy="single",
        dtype="float32",
        compile_model=False,
        activation_checkpointing=False,
        eval_interval=0,
        checkpoint_interval=0,
        log_interval=1,
        r_min=1,
        r_max=2,
        r_mean=1.0,
        k_bptt=2,
    )
    out_nan = tmp_path / "out_zero_progress_nan"
    with pytest.raises(RuntimeError, match="non-finite"):
        sft_mod.run_sft(sft_cfg, init_from=nan_init, output_dir=out_nan)
    assert not (out_nan / "model.safetensors").exists()


# ---------------------------------------------------------------------------
# C3-L3: Remaining validation gaps (sft.py, data_mix.py, sft_data.py, decontaminate.py)
# ---------------------------------------------------------------------------


def test_c3_l3_validation_gaps(tmp_path: Path) -> None:
    # 1. sft.py: r_max < model_cfg.r_min (with r_min=None) raises ValueError instead of clamping.
    sft_mod = _load_script_module("sft_c3_l3", SFT_SCRIPT)
    mcfg = LoopedTransformerConfig(use_step_embeddings=False, r_min=4, r_max=8, default_r=4)
    scfg_lo = SFTConfig(r_min=None, r_max=2)
    with pytest.raises(ValueError, match="r_max"):
        sft_mod._apply_sft_depth_overrides(mcfg, scfg_lo)
    assert mcfg.r_min == 4 and mcfg.r_max == 8

    scfg_hi = SFTConfig(r_min=10, r_max=None)
    with pytest.raises(ValueError, match="r_max"):
        sft_mod._apply_sft_depth_overrides(mcfg, scfg_hi)

    # 2. data_mix.py: load_mix_config validates val_ratio, shard_size_tokens, val_tokens.
    for name, body in (
        ("nan_vr", "val_ratio: .nan\ndomains:\n  - {name: a, path: a.txt, weight: 1.0}\n"),
        ("gt1_vr", "val_ratio: 1.5\ndomains:\n  - {name: a, path: a.txt, weight: 1.0}\n"),
        ("neg_vr", "val_ratio: -0.1\ndomains:\n  - {name: a, path: a.txt, weight: 1.0}\n"),
        ("neg_shard", "shard_size_tokens: -5\ndomains:\n  - {name: a, path: a.txt, weight: 1.0}\n"),
        ("zero_shard", "shard_size_tokens: 0\ndomains:\n  - {name: a, path: a.txt, weight: 1.0}\n"),
        ("neg_val_tok", "val_tokens: -1\ndomains:\n  - {name: a, path: a.txt, weight: 1.0}\n"),
    ):
        p = tmp_path / f"{name}.yaml"
        p.write_text(body, encoding="utf-8")
        with pytest.raises(ValueError):
            load_mix_config(p)

    # 3. sft_data.py: reject empty split: "" in both SFTDatasetSpec and load_sft_config.
    with pytest.raises(ValueError, match="split"):
        SFTDatasetSpec(name="d", path="hf:org/ds", split="")
    with pytest.raises(ValueError, match="split"):
        SFTDatasetSpec(name="d", path="hf:org/ds", split="   ")

    sft_empty_split = tmp_path / "sft_empty_split.yaml"
    sft_empty_split.write_text(
        'datasets:\n  - {name: d, path: "hf:org/ds", split: ""}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="split"):
        load_sft_config(sft_empty_split)

    # 4. decontaminate.py: validate short_lengths elements >= 2.
    with pytest.raises(ValueError, match="short_lengths"):
        DecontaminationIndex(short_hashes={123}, short_lengths={1}, short_prefixes={"a b"})
    with pytest.raises(ValueError, match="short_lengths"):
        DecontaminationIndex(short_hashes={123}, short_lengths={0}, short_prefixes={"a b"})
    with pytest.raises(ValueError, match="short_lengths"):
        DecontaminationIndex(short_hashes={123}, short_lengths={True}, short_prefixes={"a b"})
    with pytest.raises(ValueError, match="min_short_words"):
        DecontaminationIndex(min_short_words=True)  # type: ignore[arg-type]
