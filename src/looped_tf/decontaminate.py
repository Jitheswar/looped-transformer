"""13-gram benchmark decontamination using compact 64-bit blake2b hash sets.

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
from pathlib import Path
from typing import Any, Sequence

import numpy as np

DEFAULT_NGRAM_SIZE = 13
SUPPORTED_BENCHMARKS: tuple[str, ...] = ("arc_challenge", "hellaswag", "gsm8k")
_BIN_MAGIC = b"LTFDEC13"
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


def _extract_benchmark_strings(row: dict[str, Any], benchmark: str | None = None) -> list[str]:
    texts: list[str] = []

    def _add(val: Any) -> None:
        if isinstance(val, str):
            s = val.strip()
            if s:
                texts.append(s)

    question = str(row.get("question") or "").strip()
    choices = row.get("choices")
    if benchmark == "arc_challenge" or (question and isinstance(choices, dict)):
        if question:
            texts.append(question)
        if isinstance(choices, dict):
            raw_choices = choices.get("text")
            if isinstance(raw_choices, list):
                for ch in raw_choices:
                    if isinstance(ch, str) and ch.strip():
                        ch_s = ch.strip()
                        texts.append(ch_s)
                        if question:
                            texts.append(f"{question} {ch_s}")
        elif isinstance(choices, list):
            for ch in choices:
                if isinstance(ch, str) and ch.strip():
                    ch_s = ch.strip()
                    texts.append(ch_s)
                    if question:
                        texts.append(f"{question} {ch_s}")
        return texts

    ctx = str(row.get("ctx") or "").strip()
    if not ctx:
        ctx_a = str(row.get("ctx_a") or "").strip()
        ctx_b = str(row.get("ctx_b") or "").strip()
        ctx = f"{ctx_a} {ctx_b}".strip()
    endings = row.get("endings")
    if benchmark == "hellaswag" or (ctx and isinstance(endings, list)):
        if ctx:
            texts.append(ctx)
        if isinstance(endings, list):
            for end in endings:
                if isinstance(end, str) and end.strip():
                    end_s = end.strip()
                    texts.append(end_s)
                    if ctx:
                        texts.append(f"{ctx} {end_s}")
        return texts

    answer = str(row.get("answer") or "").strip()
    if benchmark == "gsm8k" or (question and answer):
        if question:
            texts.append(question)
        if answer:
            texts.append(answer)
        if question and answer:
            texts.append(f"{question} {answer}")
        return texts

    for key in ("text", "prompt", "input", "question", "answer", "ctx"):
        _add(row.get(key))
    return texts


class DecontaminationIndex:
    """Compact word-level n-gram hash set for streaming benchmark decontamination."""

    def __init__(
        self,
        hashes: set[int] | None = None,
        n: int = DEFAULT_NGRAM_SIZE,
        sources: list[str] | None = None,
    ) -> None:
        if n < 1:
            raise ValueError(f"n must be >= 1, got {n}")
        self.hashes: set[int] = set() if hashes is None else hashes
        self.n: int = int(n)
        self.sources: list[str] = [] if sources is None else list(sources)

    def __len__(self) -> int:
        return len(self.hashes)

    def add_text(self, text: str) -> int:
        before = len(self.hashes)
        words = normalize_text(text)
        limit = len(words) - self.n + 1
        if limit <= 0:
            return 0
        for i in range(limit):
            self.hashes.add(_hash_ngram(words, i, self.n))
        return len(self.hashes) - before

    def add_benchmark_row(self, row: dict[str, Any], benchmark: str | None = None) -> int:
        added = 0
        for text in _extract_benchmark_strings(row, benchmark=benchmark):
            added += self.add_text(text)
        return added

    def is_contaminated(self, text: str) -> bool:
        words = normalize_text(text)
        limit = len(words) - self.n + 1
        if limit <= 0:
            return False
        hashes = self.hashes
        n = self.n
        for i in range(limit):
            if _hash_ngram(words, i, n) in hashes:
                return True
        return False

    def save(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.suffix.lower() == ".pkl":
            payload = {"n": self.n, "sources": self.sources, "hashes": self.hashes}
            with out_path.open("wb") as f:
                pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        else:
            sorted_hashes = np.asarray(sorted(self.hashes), dtype="<u8")
            header = _BIN_MAGIC + struct.pack("<II", self.n, int(sorted_hashes.size))
            with out_path.open("wb") as f:
                f.write(header)
                f.write(sorted_hashes.tobytes())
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
            )

        with in_path.open("rb") as f:
            magic = f.read(len(_BIN_MAGIC))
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
        return cls(hashes=set(arr.tolist()), n=int(n), sources=[str(in_path)])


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
        opener = gzip.open if path.suffix == ".gz" else open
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
                    index.add_text(stripped)


def build_decontamination_index(
    benchmarks: Sequence[str],
    n: int = DEFAULT_NGRAM_SIZE,
    cache_path: str | Path | None = None,
) -> DecontaminationIndex:
    """Load a cached 13-gram index or build one from local files / HuggingFace eval splits."""
    if cache_path is not None:
        cp = Path(cache_path)
        if cp.is_file():
            return DecontaminationIndex.load(cp)

    index = DecontaminationIndex(n=n, sources=[str(b) for b in benchmarks])
    for entry in benchmarks:
        local_path = Path(entry)
        if local_path.is_file():
            _index_local_file(index, local_path)
        elif entry in _BENCHMARK_HF_SPECS:
            from datasets import load_dataset  # type: ignore[import-not-found]

            ds_name, cfg_name, split = _BENCHMARK_HF_SPECS[entry]
            ds = load_dataset(ds_name, cfg_name, split=split)
            for row in ds:
                if isinstance(row, dict):
                    index.add_benchmark_row(row, benchmark=entry)
        else:
            raise ValueError(
                f"Unknown decontamination benchmark or missing local file: {entry!r}. "
                f"Supported built-ins: {list(SUPPORTED_BENCHMARKS)}"
            )

    if cache_path is not None:
        index.save(cache_path)
    return index
