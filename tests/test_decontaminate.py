"""Stage 3 & Stage 4 Gate: 13-gram benchmark decontamination and pilot mix YAML validation."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from looped_tf.data import load_data_meta
from looped_tf.data_mix import format_openr1_math_row
from looped_tf.decontaminate import DecontaminationIndex, build_decontamination_index
from looped_tf.tokenizer import LoopedTokenizer

ROOT_DIR = Path(__file__).resolve().parent.parent
PREPARE_SCRIPT = ROOT_DIR / "scripts" / "prepare_data.py"
TRAIN_TOK_SCRIPT = ROOT_DIR / "scripts" / "train_tokenizer.py"
PILOT_MIX_YAML = ROOT_DIR / "configs" / "data_pilot_mix.yaml"


def _write_synthetic_benchmarks(tmp_path: Path) -> tuple[Path, Path, Path]:
    arc_path = tmp_path / "arc_challenge_test.jsonl"
    arc_row = {
        "question": "Which optical instrument bends parallel light rays together so astronomers can observe distant faint galaxies clearly?",
        "choices": {
            "text": [
                "A refracting glass telescope lens mounted carefully inside an observatory dome",
                "A wooden acoustic soundboard designed for concert hall resonance",
            ],
            "label": ["A", "B"],
        },
    }
    arc_path.write_text(json.dumps(arc_row) + "\n", encoding="utf-8")

    hs_path = tmp_path / "hellaswag_val.jsonl"
    hs_row = {
        "ctx": "A baker carefully measures sifted flour, active yeast, warm water, and sea salt into a ceramic mixing bowl",
        "endings": [
            "then kneads the elastic dough steadily on a floured wooden countertop for ten minutes",
            "then launches a satellite into geosynchronous orbit around the equator",
        ],
    }
    hs_path.write_text(json.dumps(hs_row) + "\n", encoding="utf-8")

    gsm_path = tmp_path / "gsm8k_test.jsonl"
    gsm_row = {
        "question": "Marcus bought fourteen crates of fresh green apples from the valley orchard and packed nine apples per box for the weekend market",
        "answer": "Marcus packed a total of one hundred twenty six apples across fourteen crates.",
    }
    gsm_path.write_text(json.dumps(gsm_row) + "\n", encoding="utf-8")

    return arc_path, hs_path, gsm_path


def _decode_all_shard_text(shard_dir: Path, tokenizer_spec: str = "byte") -> str:
    meta = load_data_meta(shard_dir)
    tok = LoopedTokenizer(tokenizer_spec)
    np_dtype = np.uint16 if meta["dtype"] == "uint16" else np.uint32
    chunks: list[str] = []
    for split_key in ("train_shards", "val_shards"):
        for entry in meta.get(split_key, []):
            arr = np.memmap(shard_dir / entry["file"], dtype=np_dtype, mode="r")
            chunks.append(tok.decode(arr.tolist()))
    return "\n".join(chunks)


def test_stage3_decontamination_index_roundtrip_and_filtering(tmp_path: Path) -> None:
    arc_path, hs_path, gsm_path = _write_synthetic_benchmarks(tmp_path)

    bin_cache = tmp_path / "decontam_13gram.bin"
    pkl_cache = tmp_path / "decontam_13gram.pkl"

    idx = build_decontamination_index(
        [str(arc_path), str(hs_path), str(gsm_path)],
        cache_path=bin_cache,
    )
    assert len(idx) > 0
    assert bin_cache.is_file()
    idx.save(pkl_cache)

    idx_bin = DecontaminationIndex.load(bin_cache)
    idx_pkl = DecontaminationIndex.load(pkl_cache)
    assert idx_bin.n == 13 and idx_pkl.n == 13
    assert idx_bin.hashes == idx.hashes
    assert idx_pkl.hashes == idx.hashes

    # Construct corpus with clean docs (including 12-gram overlap) and contaminated docs (exact + 13-gram noisy).
    clean_docs = [
        ("CLEAN_SENTINEL_0", "Clean training prose discussing linear algebra eigenvalues and singular value decomposition."),
        (
            "CLEAN_SENTINEL_1",
            # Exact 12-word overlap with ARC question — must NOT be dropped under 13-gram rule.
            "Note: Which optical instrument bends parallel light rays together so astronomers can observe — extra unrelated suffix.",
        ),
        ("CLEAN_SENTINEL_2", "def binary_search(nums, target):\n    return 0\n"),
        ("CLEAN_SENTINEL_3", "Clean math example explaining why prime factorization of 2026 equals 2 times 1013."),
    ]
    contam_docs = [
        (
            "DIRTY_SENTINEL_0",
            # Exact ARC copy
            "Which optical instrument bends parallel light rays together so astronomers can observe distant faint galaxies clearly?",
        ),
        (
            "DIRTY_SENTINEL_1",
            # Exact HellaSwag copy
            "A baker carefully measures sifted flour, active yeast, warm water, and sea salt into a ceramic mixing bowl",
        ),
        (
            "DIRTY_SENTINEL_2",
            # Exact GSM8K copy
            "Marcus bought fourteen crates of fresh green apples from the valley orchard and packed nine apples per box for the weekend market",
        ),
        (
            "DIRTY_SENTINEL_3",
            # 13-word substring from ARC with altered case, punctuation, and extra spaces
            "Prefix text... WHICH, optical!   INSTRUMENT bends; parallel light rays together so astronomers can observe distant!! suffix text.",
        ),
        (
            "DIRTY_SENTINEL_4",
            # 13-word substring from HellaSwag ending with altered case/punctuation
            "Cooking tip: then KNEADS, the elastic DOUGH steadily on a floured wooden countertop for ten minutes!",
        ),
        (
            "DIRTY_SENTINEL_5",
            # 13-word substring from GSM8K answer with altered punctuation/casing
            "Summary: MARCUS packed A total of one hundred twenty six apples across fourteen crates.",
        ),
    ]

    all_docs = [f"{tag}: {body}" for tag, body in clean_docs + contam_docs]
    src_jsonl = tmp_path / "stream.jsonl"
    src_jsonl.write_text("\n".join(json.dumps({"text": d}) for d in all_docs) + "\n", encoding="utf-8")

    # Run via cached .bin index.
    out_bin = tmp_path / "shards_decontam_bin"
    res = subprocess.run(
        [
            sys.executable,
            str(PREPARE_SCRIPT),
            "--input",
            str(src_jsonl),
            "--output-dir",
            str(out_bin),
            "--tokenizer",
            "byte",
            "--shard-size",
            "10000",
            "--val-ratio",
            "0.2",
            "--seed",
            "42",
            "--decontaminate-index",
            str(bin_cache),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

    meta = load_data_meta(out_bin)
    assert meta["docs_seen"] == len(all_docs)
    assert meta["docs_dropped_decontam"] == len(contam_docs)
    assert meta["drop_rate_pct"] == pytest.approx(100.0 * len(contam_docs) / len(all_docs), abs=1e-4)

    decoded = _decode_all_shard_text(out_bin, "byte")
    for tag, _ in contam_docs:
        assert tag not in decoded, f"Contaminated doc {tag} leaked into shards!"
    for tag, _ in clean_docs:
        assert tag in decoded, f"Clean doc {tag} was wrongly dropped!"

    # Also verify --decontaminate-benchmarks with local JSONLs builds index on the fly.
    out_local = tmp_path / "shards_decontam_local"
    local_cache = tmp_path / "fresh_cache.bin"
    res2 = subprocess.run(
        [
            sys.executable,
            str(PREPARE_SCRIPT),
            "--input",
            str(src_jsonl),
            "--output-dir",
            str(out_local),
            "--tokenizer",
            "byte",
            "--shard-size",
            "10000",
            "--val-ratio",
            "0.2",
            "--seed",
            "42",
            "--decontaminate-benchmarks",
            f"{arc_path},{hs_path},{gsm_path}",
            "--decontaminate-index",
            str(local_cache),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res2.returncode == 0, res2.stderr
    assert local_cache.is_file()
    meta2 = load_data_meta(out_local)
    assert meta2["docs_seen"] == len(all_docs)
    assert meta2["docs_dropped_decontam"] == len(contam_docs)


def test_stage4_pilot_mix_config_validation() -> None:
    res = subprocess.run(
        [
            sys.executable,
            str(PREPARE_SCRIPT),
            "--config",
            str(PILOT_MIX_YAML),
            "--validate-config",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    report = json.loads(res.stdout)
    assert report["valid"] is True
    assert report["weight_sum"] == pytest.approx(1.0, abs=1e-8)
    assert report["tokenizer"] == "hf:tokenizers/looped_50k/tokenizer.json"
    assert report["dtype"] == "uint16"
    assert report["shard_size_tokens"] == 100_000_000
    assert report["val_tokens"] == 20_000_000
    assert report["decontaminate_benchmarks"] == ["arc_challenge", "hellaswag", "gsm8k"]
    assert {d["name"]: d["weight"] for d in report["domains"]} == {
        "fineweb_edu": 0.55,
        "code": 0.25,
        "finemath": 0.15,
        "openr1_math": 0.05,
    }
    code_dom = next(d for d in report["domains"] if d["name"] == "code")
    assert code_dom["data_dirs"] == ["python", "c", "rust"]
    r1_dom = next(d for d in report["domains"] if d["name"] == "openr1_math")
    assert r1_dom["format"] == "openr1_math"


def test_stage4_invalid_configs_rejected(tmp_path: Path) -> None:
    base = {
        "tokenizer": "gpt2",
        "dtype": "uint16",
        "shard_size_tokens": 1000,
        "domains": [
            {"name": "a", "path": "hf:dummy/a@train", "weight": 0.5},
            {"name": "b", "path": "hf:dummy/b@train", "weight": 0.4},
        ],
    }

    # 1. Weights sum != 1.0
    bad_sum = tmp_path / "bad_sum.yaml"
    bad_sum.write_text(yaml.safe_dump(base), encoding="utf-8")
    r1 = subprocess.run(
        [sys.executable, str(PREPARE_SCRIPT), "--config", str(bad_sum), "--validate-config"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r1.returncode != 0

    # 2. Unknown benchmark name
    bad_bench = dict(base, domains=[{"name": "a", "path": "hf:dummy/a@train", "weight": 1.0}], decontaminate_benchmarks=["not_a_bench"])
    bad_bench_path = tmp_path / "bad_bench.yaml"
    bad_bench_path.write_text(yaml.safe_dump(bad_bench), encoding="utf-8")
    r2 = subprocess.run(
        [sys.executable, str(PREPARE_SCRIPT), "--config", str(bad_bench_path), "--validate-config"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r2.returncode != 0

    # 3. Empty hf: tokenizer spec
    bad_tok = dict(base, tokenizer="hf:", domains=[{"name": "a", "path": "hf:dummy/a@train", "weight": 1.0}])
    bad_tok_path = tmp_path / "bad_tok.yaml"
    bad_tok_path.write_text(yaml.safe_dump(bad_tok), encoding="utf-8")
    r3 = subprocess.run(
        [sys.executable, str(PREPARE_SCRIPT), "--config", str(bad_tok_path), "--validate-config"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r3.returncode != 0

    # 4. uint16 incompatible with cl100k_base (100k vocab > 65535)
    bad_dtype = dict(base, tokenizer="cl100k_base", dtype="uint16", domains=[{"name": "a", "path": "hf:dummy/a@train", "weight": 1.0}])
    bad_dtype_path = tmp_path / "bad_dtype.yaml"
    bad_dtype_path.write_text(yaml.safe_dump(bad_dtype), encoding="utf-8")
    r4 = subprocess.run(
        [sys.executable, str(PREPARE_SCRIPT), "--config", str(bad_dtype_path), "--validate-config"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r4.returncode != 0


def test_stage4_openr1_math_format_and_unified_local_yaml(tmp_path: Path) -> None:
    row_gen = {
        "problem": "Solve 3x + 5 = 20.",
        "generations": [
            "<think>Wrong attempt.</think> x = 99",
            "<think>Subtract 5 to get 3x = 15, then divide by 3.</think> x = 5",
        ],
        "correctness_math_verify": [False, True],
        "answer": "5",
    }
    out_gen = format_openr1_math_row(row_gen)
    assert out_gen == (
        "Problem: Solve 3x + 5 = 20.\n\n"
        "<|think|>\nSubtract 5 to get 3x = 15, then divide by 3.\n<|/think|>\n"
        "x = 5"
    )

    row_direct = {
        "problem": "What is 2^5?",
        "trace": "2*2*2*2*2 = 32.",
        "answer": "32",
    }
    out_direct = format_openr1_math_row(row_direct)
    assert out_direct == "Problem: What is 2^5?\n\n<|think|>\n2*2*2*2*2 = 32.\n<|/think|>\n32"
    assert format_openr1_math_row({"problem": "   "}) is None

    # End-to-end single YAML config driving both train_tokenizer.py and prepare_data.py.
    prose_file = tmp_path / "prose.jsonl"
    r1_file = tmp_path / "r1.jsonl"
    prose_rows = [
        {"text": f"Domain prose sample number {i} discussing recurrent reasoning models and gradient flow."}
        for i in range(120)
    ]
    r1_rows = [
        {
            "problem": f"Compute {i} + {i + 1}.",
            "generations": [f"<think>Add {i} and {i + 1} to obtain {2 * i + 1}.</think> {2 * i + 1}"],
            "correctness_math_verify": [True],
            "answer": str(2 * i + 1),
        }
        for i in range(120)
    ]
    prose_file.write_text("\n".join(json.dumps(r) for r in prose_rows) + "\n", encoding="utf-8")
    r1_file.write_text("\n".join(json.dumps(r) for r in r1_rows) + "\n", encoding="utf-8")

    tok_dir = tmp_path / "local_tok"
    shard_dir = tmp_path / "local_shards"
    cfg_path = tmp_path / "local_mix.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "output_dir": str(shard_dir),
                "tokenizer": f"hf:{tok_dir / 'tokenizer.json'}",
                "dtype": "uint16",
                "shard_size_tokens": 5000,
                "val_tokens": 250,
                "val_ratio": 0.5,
                "seed": 7,
                "domains": [
                    {"name": "prose", "path": str(prose_file), "weight": 0.7, "text_field": "text"},
                    {"name": "r1", "path": str(r1_file), "weight": 0.3, "format": "openr1_math"},
                ],
            }
        ),
        encoding="utf-8",
    )

    rt = subprocess.run(
        [
            sys.executable,
            str(TRAIN_TOK_SCRIPT),
            "--config",
            str(cfg_path),
            "--output-dir",
            str(tok_dir),
            "--vocab-size",
            "512",
            "--max-bytes",
            "200000",
            "--quiet",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert rt.returncode == 0, rt.stderr

    rp = subprocess.run(
        [sys.executable, str(PREPARE_SCRIPT), "--config", str(cfg_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert rp.returncode == 0, f"STDOUT:\n{rp.stdout}\nSTDERR:\n{rp.stderr}"

    meta = load_data_meta(shard_dir)
    assert meta["tokenizer_spec"] == f"hf:{tok_dir / 'tokenizer.json'}"
    assert meta["total_train_tokens"] > 0
    assert 0 < meta["total_val_tokens"] < 600  # capped near val_tokens=250 (one doc overshoot max)
    decoded = _decode_all_shard_text(shard_dir, f"hf:{tok_dir / 'tokenizer.json'}")
    assert "<|think|>" in decoded and "<|/think|>" in decoded


def test_short_benchmark_items_caught_without_false_positives(tmp_path: Path) -> None:
    arc_short = tmp_path / "arc_challenge_short.jsonl"
    rows = [
        {
            "question": "Which gas do plants absorb during photosynthesis?",  # 7 words
            "choices": {
                "text": [
                    "a small wooden spoon used for stirring soup",  # 8-word bare choice (must NOT short-match)
                    "carbon dioxide",
                ],
                "label": ["A", "B"],
            },
        },
        {
            "question": "What force pulls all falling objects toward Earth center?",  # 9 words
            "choices": {"text": ["gravity", "friction"], "label": ["A", "B"]},
        },
        {
            "question": "What is frozen water?",  # 4 words (< min_short_words=6)
            "choices": {"text": ["ice", "steam"], "label": ["A", "B"]},
        },
    ]
    arc_short.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    bin_cache = tmp_path / "short_idx.bin"
    pkl_cache = tmp_path / "short_idx.pkl"
    idx = build_decontamination_index([str(arc_short)], cache_path=bin_cache)
    idx.save(pkl_cache)

    for loaded in (idx, DecontaminationIndex.load(bin_cache), DecontaminationIndex.load(pkl_cache)):
        # Exact short questions (altered case/punctuation + surrounding prose) MUST be caught.
        assert loaded.is_contaminated("Quiz review: WHICH gas do plants absorb during photosynthesis?!")
        assert loaded.is_contaminated(
            "Prefix text. What force pulls all falling objects toward Earth's center? More text."
        ) is False  # "Earth's" tokenizes as "earth s" (10 words) — exact normalized check below
        assert loaded.is_contaminated(
            "Prefix text. What force pulls all falling objects toward Earth center? More text."
        )
        # Clean partial overlap (6 of 7 words) must NOT be flagged.
        assert not loaded.is_contaminated("Notice which gas do plants absorb during summer months.")
        # Bare answer choice (< 13 words) must NOT be short-matched.
        assert not loaded.is_contaminated("The chef picked up a small wooden spoon used for stirring soup.")
        # Very short question (< min_short_words=6) must NOT be short-matched.
        assert not loaded.is_contaminated("A student asked: what is frozen water? It is ice.")


def test_decontamination_cache_invalidation_and_mismatch(tmp_path: Path) -> None:
    import struct
    from looped_tf.decontaminate import DecontaminationCacheMismatch, _BIN_MAGIC

    arc_path, hs_path, _gsm_path = _write_synthetic_benchmarks(tmp_path)
    cache = tmp_path / "decontam_cache.bin"

    idx1 = build_decontamination_index([str(arc_path)], cache_path=cache)
    assert idx1.config_hash is not None

    # Same benchmark set in a different order reuses cache without warning.
    idx_same = build_decontamination_index([str(arc_path)], cache_path=cache, on_mismatch="raise")
    assert idx_same.config_hash == idx1.config_hash

    # Adding another benchmark raises when on_mismatch="raise" and rebuilds by default.
    with pytest.raises(DecontaminationCacheMismatch):
        build_decontamination_index([str(hs_path), str(arc_path)], cache_path=cache, on_mismatch="raise")

    with pytest.warns(UserWarning, match="rebuilding"):
        idx2 = build_decontamination_index([str(hs_path), str(arc_path)], cache_path=cache)
    assert idx2.is_contaminated(
        "A baker carefully measures sifted flour, active yeast, warm water, and sea salt into a ceramic mixing bowl"
    )
    assert idx2.config_hash != idx1.config_hash

    # Order-independent cache hit after rebuild.
    idx2_rev = build_decontamination_index([str(arc_path), str(hs_path)], cache_path=cache, on_mismatch="raise")
    assert idx2_rev.config_hash == idx2.config_hash

    # Different n invalidates cache.
    with pytest.raises(DecontaminationCacheMismatch):
        build_decontamination_index([str(arc_path), str(hs_path)], n=10, cache_path=cache, on_mismatch="raise")

    # Modifying benchmark file contents in place invalidates cache.
    arc_path.write_text(
        arc_path.read_text(encoding="utf-8")
        + json.dumps(
            {
                "question": "Which metallic element conducts electricity best at standard room temperature across typical laboratory wire alloys?",
                "choices": {"text": ["silver", "lead"], "label": ["A", "B"]},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(DecontaminationCacheMismatch):
        build_decontamination_index([str(arc_path), str(hs_path)], cache_path=cache, on_mismatch="raise")

    # Legacy v1 b"LTFDEC13" cache (no config fingerprint) triggers mismatch / rebuild.
    legacy = tmp_path / "legacy_v1.bin"
    legacy.write_bytes(_BIN_MAGIC + struct.pack("<II", 13, 0))
    with pytest.raises(DecontaminationCacheMismatch):
        build_decontamination_index([str(arc_path)], cache_path=legacy, on_mismatch="raise")
    with pytest.warns(UserWarning, match="legacy"):
        rebuilt = build_decontamination_index([str(arc_path)], cache_path=legacy)
    assert rebuilt.config_hash is not None
    assert rebuilt.is_contaminated(
        "Which metallic element conducts electricity best at standard room temperature across typical laboratory wire alloys?"
    )

    # prepare_data.py must validate/rebuild stale --decontaminate-index when --decontaminate-benchmarks is given.
    stale_cache = tmp_path / "stale.bin"
    build_decontamination_index([str(hs_path)], cache_path=stale_cache)  # only hellaswag
    src = tmp_path / "src_arc.jsonl"
    src.write_text(
        json.dumps({"text": "Clean doc talking about topology and manifolds."})
        + "\n"
        + json.dumps(
            {
                "text": "Which metallic element conducts electricity best at standard room temperature across typical laboratory wire alloys?"
            }
        )
        + "\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "out_rebuilt"
    res = subprocess.run(
        [
            sys.executable,
            str(PREPARE_SCRIPT),
            "--input",
            str(src),
            "--output-dir",
            str(out_dir),
            "--tokenizer",
            "byte",
            "--shard-size",
            "10000",
            "--val-ratio",
            "0.0",
            "--decontaminate-index",
            str(stale_cache),
            "--decontaminate-benchmarks",
            str(arc_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    meta = load_data_meta(out_dir)
    assert meta["docs_dropped_decontam"] == 1


def test_openr1_math_reversed_and_malformed_tags() -> None:
    reversed_only = {
        "problem": "Solve x + 1 = 2.",
        "generations": ["</think> reversed preamble <think> x = 1"],
        "correctness_math_verify": [True],
        "answer": "1",
    }
    out = format_openr1_math_row(reversed_only)
    assert out is not None and "Problem: Solve x + 1 = 2." in out and out.endswith("\n1")

    stray_close_before_pair = {
        "problem": "Compute 3 * 4.",
        "generations": ["noise </think> skip <think>Three fours make twelve.</think> 12"],
        "correctness_math_verify": [True],
        "answer": "12",
    }
    assert format_openr1_math_row(stray_close_before_pair) == (
        "Problem: Compute 3 * 4.\n\n<|think|>\nThree fours make twelve.\n<|/think|>\n12"
    )

    assert format_openr1_math_row({"problem": "P?", "generations": ["only </think>"], "answer": "A"}) is not None
    assert format_openr1_math_row({"problem": "P?", "generations": ["only <think>"], "answer": "A"}) is not None
