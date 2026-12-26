"""13-gram benchmark decontamination using compact 64-bit blake2b hash sets.

Benchmark items shorter than ``n`` words cannot be caught by the n-gram filter, so
primary benchmark items (questions / contexts, never bare answer choices) with at
least ``min_short_words`` words are additionally indexed as whole-item word
windows ("short items") and matched as contiguous normalized word sequences.

Cached indexes record a config fingerprint (benchmark list + content hashes, ``n``,
``min_short_words``); ``build_decontamination_index`` rebuilds (or raises) when a
cache was built for a different request instead of silently using it.

Keep `datasets` strictly lazy-imported inside `build_decontamination_index` so
core training and unit tests never require network access.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import pickle
import re
import struct
import warnings
from pathlib import Path
from typing import Any, Sequence

import numpy as np

DEFAULT_NGRAM_SIZE = 13
# Minimum word count for a benchmark item shorter than the n-gram size to be matched as a
# whole contiguous sequence. Below this, exact-sequence matches are too common in clean text.
DEFAULT_MIN_SHORT_WORDS = 6
INDEX_FORMAT_VERSION = 2
SUPPORTED_BENCHMARKS: tuple[str, ...] = ("arc_challenge", "hellaswag", "gsm8k")
_BIN_MAGIC = b"LTFDEC13"  # legacy (n-gram hashes only, no config fingerprint)
_BIN_MAGIC_V2 = b"LTFDEC14"  # JSON header + n-gram hashes + short-item hashes
_NON_WORD_RE = re.compile(r"[\W_]+")

_BENCHMARK_HF_SPECS: dict[str, tuple[str, str | None, str]] = {
    "arc_challenge": ("allenai/ai2_arc", "ARC-Challenge", "test"),
    "hellaswag": ("Rowan/hellaswag", None, "validation"),
    "gsm8k": ("openai/gsm8k", "main", "test"),
}


def normalize_text(text: str) -> list[str]:
    """Lowercase text, strip punctuation/underscores, collapse whitespace, and return words."""
    if not text:
        return []
    cleaned = _NON_WORD_RE.sub(" ", text.lower()).strip()
    if not cleaned:
        return []
    return cleaned.split()


def _hash_ngram(words: list[str], start: int, n: int) -> int:
    gram = " ".join(words[start : start + n]).encode("utf-8")
    digest = hashlib.blake2b(gram, digest_size=8).digest()
    return int.from_bytes(digest, "little")


def extract_ngram_hashes(text: str, n: int = DEFAULT_NGRAM_SIZE) -> list[int]:
    """Return 64-bit blake2b hashes for every word-level n-gram in `text`."""
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    words = normalize_text(text)
    limit = len(words) - n + 1
    if limit <= 0:
        return []
    return [_hash_ngram(words, i, n) for i in range(limit)]


def _extract_benchmark_items(row: dict[str, Any], benchmark: str | None = None) -> list[tuple[str, bool]]:
    """Return ``(text, allow_short)`` pairs for one benchmark row.

    ``allow_short`` marks primary items (question / context / question+choice) that may be
    matched as whole sequences when shorter than the n-gram size. Bare answer choices and
    bare GSM8K rationales are never short-matched: they are generic phrases ("a wooden
    spoon") that would cause false positives.
    """
    items: list[tuple[str, bool]] = []

    def _add(val: Any, allow_short: bool = True) -> None:
        if isinstance(val, str):
            s = val.strip()
            if s:
                items.append((s, allow_short))

    question = str(row.get("question") or "").strip()
    choices = row.get("choices")
    raw_choices: list[Any] | None = None
    if isinstance(choices, dict):
        maybe_texts = choices.get("text")
        if isinstance(maybe_texts, list):
            raw_choices = maybe_texts
    elif isinstance(choices, list):
        raw_choices = choices
    choice_texts: list[str] = []
    if raw_choices:
        for ch in raw_choices:
            if isinstance(ch, str) and ch.strip():
                choice_texts.append(ch.strip())
            elif isinstance(ch, dict) and isinstance(ch.get("text"), str) and ch["text"].strip():
                choice_texts.append(ch["text"].strip())
    if benchmark == "arc_challenge" or (question and choice_texts):
        _add(question)
        for ch_s in choice_texts:
            _add(ch_s, allow_short=False)
            if question:
                _add(f"{question} {ch_s}")
        return items

    ctx = str(row.get("ctx") or "").strip()
    if not ctx:
        ctx_a = str(row.get("ctx_a") or "").strip()
        ctx_b = str(row.get("ctx_b") or "").strip()
        ctx = f"{ctx_a} {ctx_b}".strip()
    endings = row.get("endings")
    if benchmark == "hellaswag" or (ctx and isinstance(endings, list)):
        _add(ctx)
        if isinstance(endings, list):
            for end in endings:
                if isinstance(end, str) and end.strip():
                    end_s = end.strip()
                    _add(end_s, allow_short=False)
                    if ctx:
                        _add(f"{ctx} {end_s}")
        return items

    answer = str(row.get("answer") or "").strip()
    if benchmark == "gsm8k" or (question and answer):
        _add(question)
        _add(answer, allow_short=False)
        if question and answer:
            _add(f"{question} {answer}")
        return items

    for key in ("text", "prompt", "input", "question", "answer", "ctx"):
        _add(row.get(key))
    return items


def _extract_benchmark_strings(row: dict[str, Any], benchmark: str | None = None) -> list[str]:
    return [text for text, _ in _extract_benchmark_items(row, benchmark=benchmark)]


class DecontaminationIndex:
    """Compact word-level n-gram hash set for streaming benchmark decontamination."""

    def __init__(
        self,
        hashes: set[int] | None = None,
        n: int = DEFAULT_NGRAM_SIZE,
        sources: list[str] | None = None,
        *,
        min_short_words: int = DEFAULT_MIN_SHORT_WORDS,
        short_hashes: set[int] | None = None,
        short_lengths: set[int] | None = None,
        short_prefixes: set[str] | None = None,
        config: dict[str, Any] | None = None,
        config_hash: str | None = None,
        format_version: int = INDEX_FORMAT_VERSION,
    ) -> None:
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ValueError(f"n must be >= 1, got {n}")
        if isinstance(min_short_words, bool) or not isinstance(min_short_words, int) or min_short_words < 2:
            raise ValueError(f"min_short_words must be >= 2, got {min_short_words}")
        self.hashes: set[int] = set() if hashes is None else hashes
        self.n: int = int(n)
        self.sources: list[str] = [] if sources is None else list(sources)
        self.min_short_words: int = int(min_short_words)
        # Whole-item hashes for items with min_short_words <= words < n.
        self.short_hashes: set[int] = set() if short_hashes is None else short_hashes
        self.short_lengths: set[int] = set() if short_lengths is None else set(short_lengths)
        for length in self.short_lengths:
            if isinstance(length, bool) or not isinstance(length, int) or length < 2:
                raise ValueError(
                    f"short_lengths elements must be integers >= 2, got {length!r}"
                )
        # First-two-word prefixes of short items: cheap prefilter before hashing windows.
        self.short_prefixes: set[str] = set() if short_prefixes is None else short_prefixes
        self.config: dict[str, Any] | None = config
        self.config_hash: str | None = config_hash
        self.format_version: int = int(format_version)
        self._short_lengths_sorted: list[int] = sorted(self.short_lengths)

    def __len__(self) -> int:
        return len(self.hashes) + len(self.short_hashes)

    def add_text(self, text: str, allow_short: bool = False) -> int:
        """Index n-grams of ``text``; if shorter than ``n`` words and ``allow_short``, index it whole."""
        words = normalize_text(text)
        nw = len(words)
        if nw >= self.n:
            before = len(self.hashes)
            for i in range(nw - self.n + 1):
                self.hashes.add(_hash_ngram(words, i, self.n))
            return len(self.hashes) - before
        if allow_short and nw >= self.min_short_words:
            before_s = len(self.short_hashes)
            self.short_hashes.add(_hash_ngram(words, 0, nw))
            self.short_lengths.add(nw)
            self.short_prefixes.add(f"{words[0]} {words[1]}")
            self._short_lengths_sorted = sorted(self.short_lengths)
            return len(self.short_hashes) - before_s
        return 0

    def add_benchmark_row(self, row: dict[str, Any], benchmark: str | None = None) -> int:
        added = 0
        for text, allow_short in _extract_benchmark_items(row, benchmark=benchmark):
            added += self.add_text(text, allow_short=allow_short)
        return added

    def _matches_short_item(self, words: list[str]) -> bool:
        lengths = self._short_lengths_sorted
        prefixes = self.short_prefixes
        short_hashes = self.short_hashes
        nw = len(words)
        for i in range(nw - lengths[0] + 1):
            if f"{words[i]} {words[i + 1]}" not in prefixes:
                continue
            for length in lengths:
                if i + length > nw:
                    break
                if _hash_ngram(words, i, length) in short_hashes:
                    return True
        return False

    def is_contaminated(self, text: str) -> bool:
        words = normalize_text(text)
        nw = len(words)
        limit = nw - self.n + 1
        if limit > 0:
            hashes = self.hashes
            n = self.n
            for i in range(limit):
                if _hash_ngram(words, i, n) in hashes:
                    return True
        if self.short_hashes and self._short_lengths_sorted and nw >= self._short_lengths_sorted[0]:
            return self._matches_short_item(words)
        return False

    def _header(self) -> dict[str, Any]:
        return {
            "version": INDEX_FORMAT_VERSION,
            "n": self.n,
            "min_short_words": self.min_short_words,
            "sources": self.sources,
            "config": self.config,
            "config_hash": self.config_hash,
            "count": len(self.hashes),
            "short_count": len(self.short_hashes),
            "short_lengths": sorted(self.short_lengths),
            "short_prefixes": sorted(self.short_prefixes),
        }

    def save(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.suffix.lower() == ".pkl":
            payload = {
                "n": self.n,
                "sources": self.sources,
                "hashes": self.hashes,
                "short_hashes": self.short_hashes,
                "short_lengths": sorted(self.short_lengths),
                "short_prefixes": sorted(self.short_prefixes),
                "min_short_words": self.min_short_words,
                "config": self.config,
                "config_hash": self.config_hash,
            }
            with out_path.open("wb") as f:
                pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        else:
            sorted_hashes = np.asarray(sorted(self.hashes), dtype="<u8")
            sorted_short = np.asarray(sorted(self.short_hashes), dtype="<u8")
            header = json.dumps(self._header(), sort_keys=True).encode("utf-8")
            tmp_path = out_path.with_name(out_path.name + ".tmp")
            with tmp_path.open("wb") as f:
                f.write(_BIN_MAGIC_V2)
                f.write(struct.pack("<I", len(header)))
                f.write(header)
                f.write(sorted_hashes.tobytes())
                f.write(sorted_short.tobytes())
            tmp_path.replace(out_path)
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> "DecontaminationIndex":
        in_path = Path(path)
        if not in_path.is_file():
            raise FileNotFoundError(f"Decontamination index not found: {in_path}")
        if in_path.suffix.lower() == ".pkl":
            with in_path.open("rb") as f:
                payload = pickle.load(f)
            if not isinstance(payload, dict) or "hashes" not in payload:
                raise ValueError(f"Invalid pickle decontamination index: {in_path}")
            return cls(
                hashes=set(int(h) for h in payload["hashes"]),
                n=int(payload.get("n", DEFAULT_NGRAM_SIZE)),
                sources=[str(s) for s in payload.get("sources", [])],
                min_short_words=int(payload.get("min_short_words", DEFAULT_MIN_SHORT_WORDS)),
                short_hashes=set(int(h) for h in payload.get("short_hashes", ())),
                short_lengths=set(int(x) for x in payload.get("short_lengths", ())),
                short_prefixes=set(str(x) for x in payload.get("short_prefixes", ())),
                config=payload.get("config"),
                config_hash=payload.get("config_hash"),
            )

        with in_path.open("rb") as f:
            magic = f.read(len(_BIN_MAGIC))
            if magic == _BIN_MAGIC_V2:
                raw_len = f.read(4)
                if len(raw_len) != 4:
                    raise ValueError(f"Truncated decontamination index header in {in_path}")
                (header_len,) = struct.unpack("<I", raw_len)
                header_raw = f.read(header_len)
                if len(header_raw) != header_len:
                    raise ValueError(f"Truncated decontamination index header in {in_path}")
                header = json.loads(header_raw.decode("utf-8"))
                count = int(header["count"])
                short_count = int(header["short_count"])
                raw = f.read()
                if len(raw) != (count + short_count) * 8:
                    raise ValueError(
                        f"Corrupt decontamination index {in_path}: expected "
                        f"{(count + short_count) * 8} bytes, got {len(raw)}"
                    )
                arr = np.frombuffer(raw, dtype="<u8", count=count + short_count)
                return cls(
                    hashes=set(arr[:count].tolist()),
                    n=int(header["n"]),
                    sources=[str(s) for s in header.get("sources", [])],
                    min_short_words=int(header.get("min_short_words", DEFAULT_MIN_SHORT_WORDS)),
                    short_hashes=set(arr[count:].tolist()),
                    short_lengths=set(int(x) for x in header.get("short_lengths", ())),
                    short_prefixes=set(str(x) for x in header.get("short_prefixes", ())),
                    config=header.get("config"),
                    config_hash=header.get("config_hash"),
                )
            if magic != _BIN_MAGIC:
                raise ValueError(f"Invalid binary decontamination index magic in {in_path}: {magic!r}")
            header_rest = f.read(8)
            if len(header_rest) != 8:
                raise ValueError(f"Truncated decontamination index header in {in_path}")
            n, count = struct.unpack("<II", header_rest)
            raw = f.read()
        expected_bytes = count * 8
        if len(raw) != expected_bytes:
            raise ValueError(
                f"Corrupt decontamination index {in_path}: expected {expected_bytes} bytes, got {len(raw)}"
            )
        arr = np.frombuffer(raw, dtype="<u8", count=count)
        # Legacy v1 file: no short items and no config fingerprint (cannot be validated).
        return cls(hashes=set(arr.tolist()), n=int(n), sources=[str(in_path)], format_version=1)


class DecontaminationCacheMismatch(ValueError):
    """Raised when a cached index was built for a different benchmark list / parameters."""


def _infer_benchmark_name(path: Path) -> str | None:
    stem = path.name.lower()
    for name in SUPPORTED_BENCHMARKS:
        if name in stem:
            return name
    return None


def _index_local_file(index: DecontaminationIndex, path: Path) -> None:
    name_lower = path.name.lower()
    bench_hint = _infer_benchmark_name(path)
    if name_lower.endswith(".jsonl") or name_lower.endswith(".jsonl.gz"):
        opener = gzip.open if path.suffix.lower() == ".gz" else open
        with opener(path, "rt", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if isinstance(obj, dict):
                    index.add_benchmark_row(obj, benchmark=bench_hint)
    else:
        with path.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                stripped = line.strip()
                if stripped:
                    index.add_text(stripped, allow_short=True)


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _benchmark_fingerprint(entry: str) -> str:
    local_path = Path(entry)
    if local_path.is_file():
        return f"file:{local_path.name}:{_file_sha256(local_path)}"
    if entry in _BENCHMARK_HF_SPECS:
        ds_name, cfg_name, split = _BENCHMARK_HF_SPECS[entry]
        return f"hf:{entry}:{ds_name}:{cfg_name}:{split}"
    return f"unknown:{entry}"


def compute_index_config(
    benchmarks: Sequence[str],
    n: int = DEFAULT_NGRAM_SIZE,
    min_short_words: int = DEFAULT_MIN_SHORT_WORDS,
) -> tuple[dict[str, Any], str]:
    """Return ``(config, sha256_hex)`` identifying an index request (order-independent)."""
    config = {
        "version": INDEX_FORMAT_VERSION,
        "n": int(n),
        "min_short_words": int(min_short_words),
        "benchmarks": sorted(_benchmark_fingerprint(str(b)) for b in benchmarks),
    }
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode("utf-8")).hexdigest()
    return config, digest


def build_decontamination_index(
    benchmarks: Sequence[str],
    n: int = DEFAULT_NGRAM_SIZE,
    cache_path: str | Path | None = None,
    min_short_words: int = DEFAULT_MIN_SHORT_WORDS,
    on_mismatch: str = "rebuild",
) -> DecontaminationIndex:
    """Load a cached index or build one from local files / HuggingFace eval splits.

    A cache is only reused when its stored config fingerprint (benchmark list and file
    contents, ``n``, ``min_short_words``) matches the request. Otherwise (including legacy
    caches with no fingerprint) it is rebuilt and overwritten when ``on_mismatch="rebuild"``
    (default), or ``DecontaminationCacheMismatch`` is raised when ``on_mismatch="raise"``.
    """
    if on_mismatch not in ("rebuild", "raise"):
        raise ValueError(f"on_mismatch must be 'rebuild' or 'raise', got {on_mismatch!r}")
    for entry in benchmarks:
        if not Path(entry).is_file() and entry not in _BENCHMARK_HF_SPECS:
            raise ValueError(
                f"Unknown decontamination benchmark or missing local file: {entry!r}. "
                f"Supported built-ins: {list(SUPPORTED_BENCHMARKS)}"
            )
    config, config_hash = compute_index_config(benchmarks, n=n, min_short_words=min_short_words)

    if cache_path is not None:
        cp = Path(cache_path)
        if cp.is_file():
            cached = DecontaminationIndex.load(cp)
            if cached.config_hash == config_hash:
                return cached
            reason = (
                "has no config fingerprint (legacy cache)"
                if cached.config_hash is None
                else "was built for a different benchmark list or parameters"
            )
            msg = f"Decontamination cache {cp} {reason}; requested benchmarks={list(benchmarks)}, n={n}"
            if on_mismatch == "raise":
                raise DecontaminationCacheMismatch(msg)
            warnings.warn(msg + " -- rebuilding.", stacklevel=2)

    index = DecontaminationIndex(
        n=n,
        sources=[str(b) for b in benchmarks],
        min_short_words=min_short_words,
        config=config,
        config_hash=config_hash,
    )
    for entry in benchmarks:
        local_path = Path(entry)
        if local_path.is_file():
            _index_local_file(index, local_path)
        else:
            from datasets import load_dataset  # type: ignore[import-not-found]

            ds_name, cfg_name, split = _BENCHMARK_HF_SPECS[entry]
            ds = load_dataset(ds_name, cfg_name, split=split)
            for row in ds:
                if isinstance(row, dict):
                    index.add_benchmark_row(row, benchmark=entry)

    if cache_path is not None:
        index.save(cache_path)
    return index
