#!/usr/bin/env python3
"""Stream text/JSONL/Parquet/HuggingFace inputs into flat binary memmap shards with domain mixing."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import yaml


@dataclass
class DomainSpec:
    """Single domain input specification with mixing weight."""

    name: str
    path: str
    weight: float = 1.0
    text_field: str = "text"


class TokenizerAdapter:
    """Minimal fast tokenizer wrapper supporting tiktoken encodings and byte-level fallback."""

    def __init__(self, encoding_name: str = "gpt2", vocab_size_override: int | None = None) -> None:
        self.encoding_name = encoding_name
        if encoding_name == "byte":
            self._enc = None
            self.vocab_size = 257 if vocab_size_override is None else vocab_size_override
            self.eos_id = 256
        else:
            import tiktoken

            enc = tiktoken.get_encoding(encoding_name)
            self._enc = enc
            self.vocab_size = enc.n_vocab if vocab_size_override is None else vocab_size_override
            self.eos_id = int(enc.eot_token)

    def encode(self, text: str) -> list[int]:
        if self._enc is None:
            return list(text.encode("utf-8", errors="ignore"))
        return self._enc.encode(text, disallowed_special=())


def _iter_txt_documents(path: Path) -> Iterator[str]:
    """Stream non-empty lines (or blank-line-separated paragraphs if blank lines exist)."""
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                yield stripped


def _iter_jsonl_documents(path: Path, text_field: str) -> Iterator[str]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if isinstance(obj, dict) and text_field in obj:
                val = obj[text_field]
                if isinstance(val, str) and val:
                    yield val


def _iter_parquet_documents(path: Path, text_field: str) -> Iterator[str]:
    import pyarrow.parquet as pq  # type: ignore[import-not-found]

    pf = pq.ParquetFile(path)
    for rg_idx in range(pf.num_row_groups):
        table = pf.read_row_group(rg_idx, columns=[text_field])
        for val in table.column(text_field).to_pylist():
            if isinstance(val, str) and val:
                yield val


def _iter_hf_documents(spec: str, text_field: str) -> Iterator[str]:
    """Stream a HuggingFace dataset specified as `hf:<name>[:<config>][@<split>]`."""
    from datasets import load_dataset  # type: ignore[import-not-found]

    raw = spec[len("hf:") :]
    split = "train"
    if "@" in raw:
        raw, split = raw.rsplit("@", 1)
    config_name: str | None = None
    if ":" in raw:
        ds_name, config_name = raw.split(":", 1)
    else:
        ds_name = raw
    ds = load_dataset(ds_name, config_name, split=split, streaming=True)
    for row in ds:
        val = row.get(text_field)
        if isinstance(val, str) and val:
            yield val


def iter_documents(source: str, text_field: str = "text") -> Iterator[str]:
    """Yield text documents from a local file (.txt/.jsonl/.jsonl.gz/.parquet) or `hf:` dataset."""
    if source.startswith("hf:"):
        yield from _iter_hf_documents(source, text_field)
        return

    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"Input source not found: {source}")

    name_lower = path.name.lower()
    if name_lower.endswith(".jsonl") or name_lower.endswith(".jsonl.gz"):
        yield from _iter_jsonl_documents(path, text_field)
    elif name_lower.endswith(".parquet"):
        yield from _iter_parquet_documents(path, text_field)
    else:
        yield from _iter_txt_documents(path)


def _route_is_val(doc_idx: int, domain_name: str, val_ratio: float, seed: int) -> bool:
    if val_ratio <= 0.0:
        return False
    if val_ratio >= 1.0:
        return True
    digest = hashlib.blake2b(
        f"{seed}:{domain_name}:{doc_idx}".encode("utf-8"), digest_size=8
    ).digest()
    u = int.from_bytes(digest, "little") / float(1 << 64)
    return u < val_ratio


class _ShardWriter:
    """Incrementally writes flat fixed-size binary token shards (`<split>_0000.bin`)."""

    def __init__(self, output_dir: Path, split: str, shard_size: int, dtype: np.dtype) -> None:
        self.output_dir = output_dir
        self.split = split
        self.shard_size = shard_size
        self.dtype = dtype
        self.shard_idx = 0
        self.buffer: list[int] = []
        self.shards: list[dict[str, Any]] = []
        self.total_tokens = 0

    def _flush_chunk(self, arr: np.ndarray) -> None:
        filename = f"{self.split}_{self.shard_idx:04d}.bin"
        out_path = self.output_dir / filename
        arr.tofile(out_path)
        n = int(arr.size)
        self.shards.append({"file": filename, "num_tokens": n})
        self.total_tokens += n
        self.shard_idx += 1

    def write(self, tokens: list[int]) -> None:
        self.buffer.extend(tokens)
        while len(self.buffer) >= self.shard_size:
            chunk = np.asarray(self.buffer[: self.shard_size], dtype=self.dtype)
            self._flush_chunk(chunk)
            del self.buffer[: self.shard_size]

    def close(self) -> None:
        if self.buffer:
            chunk = np.asarray(self.buffer, dtype=self.dtype)
            self._flush_chunk(chunk)
            self.buffer.clear()


def _parse_domain_cli(raw: str) -> DomainSpec:
    """Parse `name=path:weight` (weight optional, defaults to 1.0)."""
    if "=" not in raw:
        raise ValueError(f"Expected domain spec 'name=path:weight', got {raw!r}")
    name, rest = raw.split("=", 1)
    # Preserve `hf:` prefix when splitting optional trailing `:weight`.
    weight = 1.0
    path = rest
    colon_idx = rest.rfind(":")
    if colon_idx != -1 and not (rest.startswith("hf:") and colon_idx == 2):
        candidate_w = rest[colon_idx + 1 :]
        try:
            weight = float(candidate_w)
            path = rest[:colon_idx]
        except ValueError:
            pass
    if weight <= 0.0:
        raise ValueError(f"Domain weight must be positive for {name!r}, got {weight}")
    return DomainSpec(name=name.strip(), path=path.strip(), weight=weight)


def load_domains_from_yaml(path: str | Path) -> list[DomainSpec]:
    with Path(path).open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    entries = raw.get("domains", raw) if isinstance(raw, dict) else raw
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"Expected non-empty 'domains' list in {path}")
    domains: list[DomainSpec] = []
    for entry in entries:
        if not isinstance(entry, dict) or "name" not in entry or "path" not in entry:
            raise ValueError(f"Each domain entry needs 'name' and 'path', got {entry!r}")
        w = float(entry.get("weight", 1.0))
        if w <= 0.0:
            raise ValueError(f"Domain weight must be > 0 for {entry['name']!r}, got {w}")
        domains.append(
            DomainSpec(
                name=str(entry["name"]),
                path=str(entry["path"]),
                weight=w,
                text_field=str(entry.get("text_field", "text")),
            )
        )
    return domains


def prepare_dataset(
    output_dir: str | Path,
    domains: list[DomainSpec],
    encoding_name: str = "gpt2",
    shard_size: int = 100_000_000,
    val_ratio: float = 0.05,
    val_input: str | None = None,
    val_text_field: str = "text",
    max_tokens: int | None = None,
    seed: int = 42,
    vocab_size_override: int | None = None,
) -> dict[str, Any]:
    """Tokenize and mix domains into binary train/val shards and write `meta.json`."""
    if not domains:
        raise ValueError("At least one domain source must be provided")
    if shard_size < 1:
        raise ValueError(f"shard_size must be >= 1, got {shard_size}")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = TokenizerAdapter(
        encoding_name=encoding_name,
        vocab_size_override=vocab_size_override,
    )
    dtype_name = "uint16" if tokenizer.vocab_size < 65536 else "uint32"
    np_dtype = np.uint16 if dtype_name == "uint16" else np.uint32

    train_writer = _ShardWriter(out_dir, "train", shard_size=shard_size, dtype=np_dtype)
    val_writer = _ShardWriter(out_dir, "val", shard_size=shard_size, dtype=np_dtype)

    weights = np.asarray([d.weight for d in domains], dtype=np.float64)
    probs = weights / weights.sum()
    domain_weights = {d.name: float(p) for d, p in zip(domains, probs)}
    domain_token_counts = {d.name: 0 for d in domains}
    domain_doc_counts = {d.name: 0 for d in domains}

    rng = np.random.default_rng(seed)
    iterators = [iter_documents(d.path, text_field=d.text_field) for d in domains]
    exhausted = [False] * len(domains)

    use_explicit_val = val_input is not None
    total_written = 0

    while True:
        if max_tokens is not None and total_written >= max_tokens:
            break

        if max_tokens is None:
            active_indices = [i for i, done in enumerate(exhausted) if not done]
            if not active_indices:
                break
            active_probs = probs[active_indices]
            active_probs = active_probs / active_probs.sum()
            d_idx = int(rng.choice(active_indices, p=active_probs))
        else:
            d_idx = int(rng.choice(len(domains), p=probs))

        dom = domains[d_idx]
        try:
            doc = next(iterators[d_idx])
        except StopIteration:
            if max_tokens is None:
                exhausted[d_idx] = True
                continue
            # Cycle exhausted domain when oversampling to reach max_tokens.
            iterators[d_idx] = iter_documents(dom.path, text_field=dom.text_field)
            try:
                doc = next(iterators[d_idx])
            except StopIteration:
                exhausted[d_idx] = True
                if all(exhausted):
                    break
                continue

        tokens = tokenizer.encode(doc)
        tokens.append(tokenizer.eos_id)
        doc_num = domain_doc_counts[dom.name]
        domain_doc_counts[dom.name] += 1

        if not use_explicit_val and _route_is_val(doc_num, dom.name, val_ratio, seed):
            val_writer.write(tokens)
        else:
            train_writer.write(tokens)

        domain_token_counts[dom.name] += len(tokens)
        total_written += len(tokens)

    if use_explicit_val and val_input is not None:
        for doc in iter_documents(val_input, text_field=val_text_field):
            tokens = tokenizer.encode(doc)
            tokens.append(tokenizer.eos_id)
            val_writer.write(tokens)

    train_writer.close()
    val_writer.close()

    meta: dict[str, Any] = {
        "dtype": dtype_name,
        "vocab_size": int(tokenizer.vocab_size),
        "eos_id": int(tokenizer.eos_id),
        "tokenizer": encoding_name,
        "shard_size": int(shard_size),
        "train_shards": train_writer.shards,
        "val_shards": val_writer.shards,
        "total_train_tokens": int(train_writer.total_tokens),
        "total_val_tokens": int(val_writer.total_tokens),
        "domain_weights": domain_weights,
        "domain_token_counts": domain_token_counts,
    }
    meta_path = out_dir / "meta.json"
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, sort_keys=True)
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare pre-tokenized binary memmap shards for looped-transformer pretraining."
    )
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--input", type=str, default=None, help="Single input source path or hf: spec.")
    parser.add_argument("--text-field", type=str, default="text")
    parser.add_argument("--mix-config", type=str, default=None, help="YAML file listing weighted domains.")
    parser.add_argument(
        "--domain",
        action="append",
        default=[],
        help="Repeatable domain spec: name=path:weight",
    )
    parser.add_argument("--val-input", type=str, default=None, help="Optional explicit validation source.")
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--encoding", type=str, default="gpt2", help="tiktoken encoding name or 'byte'.")
    parser.add_argument("--vocab-size-override", type=int, default=None)
    parser.add_argument("--shard-size", type=int, default=100_000_000)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    domains: list[DomainSpec] = []
    if args.mix_config:
        domains.extend(load_domains_from_yaml(args.mix_config))
    for raw in args.domain:
        domains.append(_parse_domain_cli(raw))
    if args.input:
        domains.append(DomainSpec(name="default", path=args.input, weight=1.0, text_field=args.text_field))

    meta = prepare_dataset(
        output_dir=args.output_dir,
        domains=domains,
        encoding_name=args.encoding,
        shard_size=args.shard_size,
        val_ratio=args.val_ratio,
        val_input=args.val_input,
        val_text_field=args.text_field,
        max_tokens=args.max_tokens,
        seed=args.seed,
        vocab_size_override=args.vocab_size_override,
    )
    print(
        f"Prepared {args.output_dir}: dtype={meta['dtype']}, vocab={meta['vocab_size']}, "
        f"train_tokens={meta['total_train_tokens']:,} ({len(meta['train_shards'])} shards), "
        f"val_tokens={meta['total_val_tokens']:,} ({len(meta['val_shards'])} shards)"
    )


if __name__ == "__main__":
    main()
