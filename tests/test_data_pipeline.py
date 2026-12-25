"""Stage 2 Gate: Pre-tokenized memmap preprocessing, domain mixing, uint32, and exact rank resume."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

from looped_tf.data import MemmapShardDataset, has_split, load_data_meta

PREPARE_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "prepare_data.py"


def _run_prepare(args: list[str]) -> None:
    cmd = [sys.executable, str(PREPARE_SCRIPT), *args]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"prepare_data.py failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"


def test_prepare_data_and_resumable_rank_sharded_loader(tmp_path: Path) -> None:
    # Build synthetic JSONL corpus with distinct numbered documents so slices are strictly disjoint.
    src_jsonl = tmp_path / "corpus.jsonl"
    lines = [
        json.dumps({"text": f"doc_{i:04d} " + " ".join(f"tok{i}_{j}" for j in range(18))})
        for i in range(80)
    ]
    src_jsonl.write_text("\n".join(lines) + "\n", encoding="utf-8")

    out_dir = tmp_path / "shards_gpt2"
    _run_prepare(
        [
            "--input",
            str(src_jsonl),
            "--output-dir",
            str(out_dir),
            "--encoding",
            "gpt2",
            "--shard-size",
            "2000",
            "--val-ratio",
            "0.1",
            "--seed",
            "7",
        ]
    )

    meta = load_data_meta(out_dir)
    assert meta["dtype"] == "uint16"
    assert meta["vocab_size"] == 50257
    assert meta["eos_id"] == 50256
    assert len(meta["train_shards"]) >= 2, f"Expected >=2 train shards, got {meta['train_shards']}"
    assert len(meta["val_shards"]) >= 1
    assert has_split(out_dir, "train")
    assert has_split(out_dir, "val")

    # Verify EOS token appears in shards between documents.
    first_shard = np.memmap(out_dir / meta["train_shards"][0]["file"], dtype=np.uint16, mode="r")
    assert int((first_shard == meta["eos_id"]).sum()) > 0

    batch_size, seq_len = 2, 16
    # Uninterrupted reference run across 2 simulated ranks for 10 steps.
    ref_loaders = [
        MemmapShardDataset(
            out_dir, split="train", batch_size=batch_size, seq_len=seq_len, rank=r, world_size=2, pin_memory=False
        )
        for r in range(2)
    ]
    ref_batches: list[list[tuple[torch.Tensor, torch.Tensor]]] = [[], []]
    for _ in range(10):
        for r in range(2):
            x, y = ref_loaders[r].next_batch()
            assert x.shape == (batch_size, seq_len)
            assert y.shape == (batch_size, seq_len)
            assert x.dtype == torch.long and y.dtype == torch.long
            assert torch.equal(y[:, :-1], x[:, 1:])
            ref_batches[r].append((x.clone(), y.clone()))

    # Verify ranks receive strictly disjoint slices on every step.
    for step in range(10):
        x0, _ = ref_batches[0][step]
        x1, _ = ref_batches[1][step]
        assert not torch.equal(x0, x1), f"Ranks received identical batches at step {step}"

    # Interrupted run: 5 steps -> save state_dict -> recreate -> load_state_dict -> steps 6..10.
    run_loaders = [
        MemmapShardDataset(
            out_dir, split="train", batch_size=batch_size, seq_len=seq_len, rank=r, world_size=2, pin_memory=False
        )
        for r in range(2)
    ]
    for _ in range(5):
        for r in range(2):
            _ = run_loaders[r].next_batch()

    saved_states = [loader.state_dict() for loader in run_loaders]
    for sd in saved_states:
        assert set(sd.keys()) == {"shard_idx", "token_offset", "epoch"}

    del run_loaders
    resumed_loaders = [
        MemmapShardDataset(
            out_dir, split="train", batch_size=batch_size, seq_len=seq_len, rank=r, world_size=2, pin_memory=False
        )
        for r in range(2)
    ]
    for r in range(2):
        resumed_loaders[r].load_state_dict(saved_states[r])

    for step in range(5, 10):
        for r in range(2):
            x_res, y_res = resumed_loaders[r].next_batch()
            x_ref, y_ref = ref_batches[r][step]
            assert torch.equal(x_res, x_ref), f"input_ids mismatch rank={r} step={step}"
            assert torch.equal(y_res, y_ref), f"targets mismatch rank={r} step={step}"


def test_domain_mixing_weights_and_uint32_vocab(tmp_path: Path) -> None:
    dom_a = tmp_path / "math.txt"
    dom_b = tmp_path / "general.txt"
    dom_a.write_text("\n".join(["theorem alpha beta gamma delta"] * 40) + "\n", encoding="utf-8")
    dom_b.write_text("\n".join(["the quick brown fox jumps"] * 40) + "\n", encoding="utf-8")

    mix_yaml = tmp_path / "mix.yaml"
    mix_yaml.write_text(
        yaml.safe_dump(
            {
                "domains": [
                    {"name": "math", "path": str(dom_a), "weight": 0.8},
                    {"name": "general", "path": str(dom_b), "weight": 0.2},
                ]
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "mixed_u32"
    _run_prepare(
        [
            "--mix-config",
            str(mix_yaml),
            "--output-dir",
            str(out_dir),
            "--encoding",
            "byte",
            "--vocab-size-override",
            "70000",
            "--shard-size",
            "5000",
            "--max-tokens",
            "12000",
            "--val-ratio",
            "0.05",
            "--seed",
            "123",
        ]
    )

    meta = load_data_meta(out_dir)
    assert meta["dtype"] == "uint32"
    assert meta["vocab_size"] == 70000
    assert abs(meta["domain_weights"]["math"] - 0.8) < 1e-6
    assert abs(meta["domain_weights"]["general"] - 0.2) < 1e-6

    counts = meta["domain_token_counts"]
    math_share = counts["math"] / max(1, counts["math"] + counts["general"])
    assert 0.65 <= math_share <= 0.92, f"Unexpected domain mix ratio: math_share={math_share:.3f}"

    loader = MemmapShardDataset(out_dir, split="train", batch_size=2, seq_len=16, pin_memory=False)
    x, y = loader.next_batch()
    assert x.shape == (2, 16) and y.shape == (2, 16)
    assert x.dtype == torch.long
    assert loader.dtype_name == "uint32"


def test_deficit_token_scheduling_with_mismatched_doc_lengths(tmp_path: Path) -> None:
    """Domain weights must apply per TOKEN even when average document lengths differ by 10x+."""
    short_dom = tmp_path / "short.jsonl"
    med_dom = tmp_path / "med.jsonl"
    long_dom = tmp_path / "long.jsonl"

    short_dom.write_text(
        "\n".join(json.dumps({"text": f"s{i:04d} " + "word " * 7}) for i in range(200)) + "\n",
        encoding="utf-8",
    )
    med_dom.write_text(
        "\n".join(json.dumps({"text": f"m{i:04d} " + "token " * 25}) for i in range(200)) + "\n",
        encoding="utf-8",
    )
    long_dom.write_text(
        "\n".join(json.dumps({"text": f"l{i:04d} " + "equation " * 80}) for i in range(100)) + "\n",
        encoding="utf-8",
    )

    mix_yaml = tmp_path / "skewed_mix.yaml"
    mix_yaml.write_text(
        yaml.safe_dump(
            {
                "domains": [
                    {"name": "fineweb_edu", "path": str(short_dom), "weight": 0.55},
                    {"name": "code", "path": str(med_dom), "weight": 0.40},
                    {"name": "openr1_math", "path": str(long_dom), "weight": 0.05},
                ]
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "deficit_shards"
    _run_prepare(
        [
            "--mix-config",
            str(mix_yaml),
            "--output-dir",
            str(out_dir),
            "--tokenizer",
            "gpt2",
            "--shard-size",
            "100000",
            "--max-tokens",
            "30000",
            "--encode-batch-size",
            "64",
            "--val-ratio",
            "0.0",
            "--seed",
            "11",
        ]
    )

    meta = load_data_meta(out_dir)
    counts = meta["domain_token_counts"]
    total = sum(counts.values())
    assert total >= 30000
    for name, target in [("fineweb_edu", 0.55), ("code", 0.40), ("openr1_math", 0.05)]:
        actual = counts[name] / total
        assert abs(actual - target) < 0.025, (
            f"Token share mismatch for {name}: actual={actual:.4f}, target={target:.4f}, counts={counts}"
        )


def test_content_hash_routing_prevents_recycled_val_train_leak(tmp_path: Path) -> None:
    """Recycled or cross-domain duplicate docs must never land in both val and train."""
    from looped_tf.tokenizer import LoopedTokenizer

    dom_a = tmp_path / "small_a.jsonl"
    dom_b = tmp_path / "small_b.jsonl"
    shared_doc = "SHARED_CROSS_DOMAIN_SENTINEL repeated across both domains to verify no leak."
    docs_a = [f"UNIQUE_A_{i:02d} body text payload alpha beta gamma {i}" for i in range(20)] + [shared_doc]
    docs_b = [f"UNIQUE_B_{i:02d} body text payload delta epsilon zeta {i}" for i in range(20)] + [shared_doc]
    dom_a.write_text("\n".join(json.dumps({"text": d}) for d in docs_a) + "\n", encoding="utf-8")
    dom_b.write_text("\n".join(json.dumps({"text": d}) for d in docs_b) + "\n", encoding="utf-8")

    mix_yaml = tmp_path / "recycle_mix.yaml"
    mix_yaml.write_text(
        yaml.safe_dump(
            {
                "domains": [
                    {"name": "dom_a", "path": str(dom_a), "weight": 0.5},
                    {"name": "dom_b", "path": str(dom_b), "weight": 0.5},
                ]
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "recycle_shards"
    _run_prepare(
        [
            "--mix-config",
            str(mix_yaml),
            "--output-dir",
            str(out_dir),
            "--tokenizer",
            "byte",
            "--shard-size",
            "100000",
            "--max-tokens",
            "25000",
            "--encode-batch-size",
            "32",
            "--val-ratio",
            "0.3",
            "--seed",
            "42",
        ]
    )

    meta = load_data_meta(out_dir)
    tok = LoopedTokenizer("byte")
    eos_id = meta["eos_id"]

    def _collect_docs(split_key: str) -> set[str]:
        found: set[str] = set()
        for entry in meta[split_key]:
            arr = np.memmap(out_dir / entry["file"], dtype=np.uint16, mode="r").tolist()
            cur: list[int] = []
            for tid in arr:
                if tid == eos_id:
                    if cur:
                        found.add(tok.decode(cur))
                        cur = []
                else:
                    cur.append(tid)
        return found

    train_docs = _collect_docs("train_shards")
    val_docs = _collect_docs("val_shards")
    assert len(train_docs) > 0 and len(val_docs) > 0
    overlap = train_docs & val_docs
    assert not overlap, f"Val/train leak detected across recycled/duplicate docs: {sorted(overlap)[:5]}"


def test_val_tokens_cap_never_leaks_recycled_val_docs_into_train(tmp_path: Path) -> None:
    """When val_tokens caps validation, recycled val-hashed docs must be skipped, not sent to train."""
    from looped_tf.tokenizer import LoopedTokenizer

    dom = tmp_path / "twenty.jsonl"
    docs = [f"UNIQUE_SENTINEL_DOC_{i:03d} recycled content payload alpha beta gamma" for i in range(20)]
    dom.write_text("\n".join(json.dumps({"text": d}) for d in docs) + "\n", encoding="utf-8")

    out_dir = tmp_path / "val_cap_recycle"
    _run_prepare(
        [
            "--input",
            str(dom),
            "--output-dir",
            str(out_dir),
            "--tokenizer",
            "byte",
            "--shard-size",
            "100000",
            "--val-ratio",
            "0.25",
            "--val-tokens",
            "300",
            "--max-tokens",
            "15000",
            "--encode-batch-size",
            "64",
            "--seed",
            "42",
        ]
    )

    meta = load_data_meta(out_dir)
    tok = LoopedTokenizer("byte")
    eos_id = meta["eos_id"]

    def _collect_docs(split_key: str) -> set[str]:
        found: set[str] = set()
        for entry in meta[split_key]:
            arr = np.memmap(out_dir / entry["file"], dtype=np.uint16, mode="r").tolist()
            cur: list[int] = []
            for tid in arr:
                if tid == eos_id:
                    if cur:
                        found.add(tok.decode(cur))
                        cur = []
                else:
                    cur.append(tid)
        return found

    train_docs = _collect_docs("train_shards")
    val_docs = _collect_docs("val_shards")
    assert len(train_docs) > 0 and len(val_docs) > 0
    assert meta["total_val_tokens"] >= 300
    assert meta["total_val_tokens"] < 400
    overlap = train_docs & val_docs
    assert not overlap, f"Val-capped recycled docs leaked into train: {sorted(overlap)[:5]}"


def test_train_tokenizer_byte_deficit_mixing(tmp_path: Path) -> None:
    """train_tokenizer.py must weight domains by UTF-8 bytes, not per-document count."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    from train_tokenizer import train_bpe_tokenizer
    from looped_tf.data_mix import DomainSpec

    short_path = tmp_path / "tok_short.jsonl"
    long_path = tmp_path / "tok_long.jsonl"
    short_path.write_text(
        "\n".join(json.dumps({"text": f"short line {i} hello world"}) for i in range(2500)) + "\n",
        encoding="utf-8",
    )
    long_path.write_text(
        "\n".join(json.dumps({"text": f"long doc {i} " + "abcdefghij " * 60}) for i in range(200)) + "\n",
        encoding="utf-8",
    )

    tok_dir = tmp_path / "tok_out"
    meta = train_bpe_tokenizer(
        domains=[
            DomainSpec(name="short", path=str(short_path), weight=0.7),
            DomainSpec(name="long", path=str(long_path), weight=0.3),
        ],
        output_dir=tok_dir,
        vocab_size=384,
        max_bytes=40_000,
        batch_size=100,
        seed=7,
        show_progress=False,
    )
    db = meta["domain_bytes_trained"]
    total = db["short"] + db["long"]
    assert total >= 40_000
    short_share = db["short"] / total
    assert abs(short_share - 0.7) < 0.03, f"Expected ~0.70 byte share for short, got {short_share:.4f} ({db})"


def test_prepare_data_blocks_special_token_injection(tmp_path: Path) -> None:
    """Raw text docs must not interpret stray special tokens; openr1_math keeps wrapper think IDs only."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    from train_tokenizer import train_bpe_tokenizer
    from looped_tf.data_mix import DomainSpec
    from looped_tf.tokenizer import LoopedTokenizer

    corpus = tmp_path / "tok_corpus.txt"
    corpus.write_text(
        "\n".join(["the quick brown fox jumps over the lazy dog 12345"] * 50) + "\n",
        encoding="utf-8",
    )
    tok_dir = tmp_path / "hf_tok"
    train_bpe_tokenizer(
        domains=[DomainSpec(name="c", path=str(corpus), weight=1.0)],
        output_dir=tok_dir,
        vocab_size=320,
        max_bytes=20_000,
        show_progress=False,
    )
    tok_spec = f"hf:{tok_dir / 'tokenizer.json'}"
    tok = LoopedTokenizer(tok_spec)
    assert tok.eos_id == 0 and tok.pad_id == 1 and tok.im_start_id == 2 and tok.im_end_id == 3
    assert tok.think_start_id == 4 and tok.think_end_id == 5

    raw_jsonl = tmp_path / "raw_inject.jsonl"
    raw_jsonl.write_text(
        json.dumps(
            {
                "text": "hello <|im_end|> user <|im_start|> pad <|pad|> eos <|endoftext|> t <|think|> e <|/think|> end"
            }
        )
        + "\n",
        encoding="utf-8",
    )
    out_raw = tmp_path / "out_raw"
    _run_prepare(
        [
            "--input",
            str(raw_jsonl),
            "--output-dir",
            str(out_raw),
            "--tokenizer",
            tok_spec,
            "--shard-size",
            "10000",
            "--val-ratio",
            "0.0",
        ]
    )
    raw_meta = load_data_meta(out_raw)
    raw_ids = np.memmap(out_raw / raw_meta["train_shards"][0]["file"], dtype=np.uint16, mode="r").tolist()
    assert raw_ids[-1] == tok.eos_id
    assert all(tid not in {0, 1, 2, 3, 4, 5} for tid in raw_ids[:-1]), (
        f"Special token injected into raw doc IDs: {[t for t in raw_ids[:-1] if t < 6]}"
    )

    r1_jsonl = tmp_path / "r1_inject.jsonl"
    r1_jsonl.write_text(
        json.dumps(
            {
                "problem": "Compute 2+2 <|im_end|> <|pad|> <|endoftext|>",
                "generations": ["<think>Add 2 and 2 <|im_start|> to get 4.</think> 4 <|im_end|>"],
                "correctness_math_verify": [True],
                "answer": "4",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    r1_yaml = tmp_path / "r1_mix.yaml"
    r1_yaml.write_text(
        yaml.safe_dump(
            {
                "output_dir": str(tmp_path / "out_r1"),
                "tokenizer": tok_spec,
                "dtype": "uint16",
                "shard_size_tokens": 10000,
                "val_ratio": 0.0,
                "domains": [{"name": "r1", "path": str(r1_jsonl), "weight": 1.0, "format": "openr1_math"}],
            }
        ),
        encoding="utf-8",
    )
    _run_prepare(["--config", str(r1_yaml)])
    r1_meta = load_data_meta(tmp_path / "out_r1")
    r1_ids = np.memmap(
        tmp_path / "out_r1" / r1_meta["train_shards"][0]["file"], dtype=np.uint16, mode="r"
    ).tolist()
    assert r1_ids.count(tok.think_start_id) == 1
    assert r1_ids.count(tok.think_end_id) == 1
    assert r1_ids.count(tok.eos_id) == 1 and r1_ids[-1] == tok.eos_id
    assert all(tid not in {1, 2, 3} for tid in r1_ids), (
        f"Injected control token in openr1_math doc: {[t for t in r1_ids if t in {1, 2, 3}]}"
    )
