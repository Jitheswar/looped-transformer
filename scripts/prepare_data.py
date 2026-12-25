#!/usr/bin/env python3
"""Stream text/JSONL/Parquet/HuggingFace inputs into flat binary memmap shards with domain mixing."""

from __future__ import annotations

import argparse
import array
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from looped_tf.data_mix import (
    DomainSpec,
    MixConfig,
    iter_documents,
    load_mix_config,
    validate_mix_config,
)
from looped_tf.decontaminate import DecontaminationIndex, build_decontamination_index
from looped_tf.tokenizer import LoopedTokenizer


class TokenizerAdapter(LoopedTokenizer):
    """Backward-compatible alias for `LoopedTokenizer`."""

    def __init__(self, encoding_name: str = "gpt2", vocab_size_override: int | None = None) -> None:
        super().__init__(spec=encoding_name, vocab_size_override=vocab_size_override)
        self.encoding_name = encoding_name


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
    """Incrementally writes flat fixed-size binary token shards with bounded RAM.

    Flushes compact ``array.array`` chunks (<= 1M tokens, ~2-4 MB) directly to the
    active ``<split>_NNNN.bin`` file and rotates files strictly at ``shard_size``.
    """

    def __init__(
        self,
        output_dir: Path,
        split: str,
        shard_size: int,
        dtype: np.dtype,
        flush_tokens: int = 1_048_576,
    ) -> None:
        self.output_dir = output_dir
        self.split = split
        self.shard_size = int(shard_size)
        self.dtype = np.dtype(dtype)
        self.flush_tokens = max(1, min(int(flush_tokens), self.shard_size))

        if self.dtype == np.dtype(np.uint16):
            self._typecode = "H"
        elif self.dtype == np.dtype(np.uint32):
            self._typecode = "I"
        else:
            raise ValueError(f"Unsupported shard dtype: {self.dtype}")

        self.shard_idx = 0
        self._cur_file = None
        self._cur_filename = ""
        self._cur_shard_tokens = 0
        self._buffer: array.array[int] = array.array(self._typecode)
        self.shards: list[dict[str, Any]] = []
        self.total_tokens = 0

    @property
    def pending_total_tokens(self) -> int:
        """Total tokens accepted so far, including unflushed in-memory buffer."""
        return self.total_tokens + len(self._buffer)

    def _open_shard(self) -> None:
        if self._cur_file is None:
            self._cur_filename = f"{self.split}_{self.shard_idx:04d}.bin"
            self._cur_file = (self.output_dir / self._cur_filename).open("wb")
            self._cur_shard_tokens = 0

    def _flush_buffer(self) -> None:
        if not self._buffer:
            return
        self._open_shard()
        assert self._cur_file is not None
        self._buffer.tofile(self._cur_file)
        n = len(self._buffer)
        self._cur_shard_tokens += n
        self.total_tokens += n
        del self._buffer[:]

    def _rotate_shard(self) -> None:
        self._flush_buffer()
        if self._cur_file is not None:
            self._cur_file.close()
            self._cur_file = None
            self.shards.append({"file": self._cur_filename, "num_tokens": int(self._cur_shard_tokens)})
            self.shard_idx += 1
            self._cur_shard_tokens = 0

    def write(self, tokens: list[int]) -> None:
        pos = 0
        n_tok = len(tokens)
        while pos < n_tok:
            remaining_in_shard = self.shard_size - (self._cur_shard_tokens + len(self._buffer))
            take = min(n_tok - pos, remaining_in_shard)
            self._buffer.extend(tokens[pos : pos + take])
            pos += take

            if self._cur_shard_tokens + len(self._buffer) >= self.shard_size:
                self._rotate_shard()
            elif len(self._buffer) >= self.flush_tokens:
                self._flush_buffer()

    def close(self) -> None:
        if self._buffer or self._cur_file is not None:
            self._rotate_shard()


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
    """Backward-compatible helper returning only `domains` from a mix YAML."""
    return load_mix_config(path).domains


def prepare_dataset(
    output_dir: str | Path,
    domains: list[DomainSpec],
    encoding_name: str = "gpt2",
    tokenizer_spec: str | None = None,
    shard_size: int = 100_000_000,
    val_ratio: float = 0.05,
    val_tokens: int | None = None,
    val_input: str | None = None,
    val_text_field: str = "text",
    max_tokens: int | None = None,
    seed: int = 42,
    vocab_size_override: int | None = None,
    dtype_override: str | None = None,
    decontaminate_index: str | Path | DecontaminationIndex | None = None,
    decontaminate_benchmarks: list[str] | None = None,
    encode_batch_size: int = 1024,
) -> dict[str, Any]:
    """Tokenize and mix domains into binary train/val shards and write `meta.json`."""
    if not domains:
        raise ValueError("At least one domain source must be provided")
    if shard_size < 1:
        raise ValueError(f"shard_size must be >= 1, got {shard_size}")
    if val_tokens is not None and val_tokens < 0:
        raise ValueError(f"val_tokens must be >= 0, got {val_tokens}")
    if encode_batch_size < 1:
        raise ValueError(f"encode_batch_size must be >= 1, got {encode_batch_size}")

    resolved_tok_spec = tokenizer_spec if tokenizer_spec is not None else encoding_name

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = LoopedTokenizer(
        spec=resolved_tok_spec,
        vocab_size_override=vocab_size_override,
    )
    if dtype_override is not None:
        if dtype_override not in ("uint16", "uint32"):
            raise ValueError(f"Unsupported dtype {dtype_override!r}; expected 'uint16' or 'uint32'")
        if dtype_override == "uint16" and tokenizer.vocab_size > 65535:
            raise ValueError(
                f"vocab_size ({tokenizer.vocab_size}) exceeds uint16 max (65535); use 'uint32'."
            )
        dtype_name = dtype_override
    else:
        dtype_name = "uint16" if tokenizer.vocab_size < 65536 else "uint32"
    np_dtype = np.uint16 if dtype_name == "uint16" else np.uint32

    decontam: DecontaminationIndex | None = None
    if isinstance(decontaminate_index, DecontaminationIndex):
        decontam = decontaminate_index
    elif decontaminate_index is not None and Path(decontaminate_index).is_file():
        decontam = DecontaminationIndex.load(decontaminate_index)
    elif decontaminate_benchmarks:
        decontam = build_decontamination_index(
            decontaminate_benchmarks,
            cache_path=decontaminate_index,
        )
    elif decontaminate_index is not None:
        raise FileNotFoundError(
            f"Decontamination index not found at {decontaminate_index} and no "
            "--decontaminate-benchmarks provided to build it."
        )

    train_writer = _ShardWriter(out_dir, "train", shard_size=shard_size, dtype=np_dtype)
    val_writer = _ShardWriter(out_dir, "val", shard_size=shard_size, dtype=np_dtype)

    weights = np.asarray([d.weight for d in domains], dtype=np.float64)
    probs = weights / weights.sum()
    domain_weights = {d.name: float(p) for d, p in zip(domains, probs)}
    domain_token_counts = {d.name: 0 for d in domains}
    domain_doc_counts = {d.name: 0 for d in domains}
    docs_seen = 0
    docs_dropped_decontam = 0

    rng = np.random.default_rng(seed)
    iterators = [
        iter_documents(
            d.path,
            text_field=d.text_field,
            data_dirs=d.data_dirs,
            doc_format=d.doc_format,
        )
        for d in domains
    ]
    exhausted = [False] * len(domains)

    use_explicit_val = val_input is not None
    total_written = 0
    hit_max_tokens = False
    pending_docs: list[tuple[DomainSpec, str, int, int]] = []
    pending_seen = 0
    pending_dropped = 0

    def _flush_pending() -> None:
        nonlocal docs_seen, docs_dropped_decontam, total_written, hit_max_tokens
        if not pending_docs:
            return
        encoded_batch = tokenizer.encode_batch([item[1] for item in pending_docs])
        for (dom_item, _doc_item, seen_delta, dropped_delta), tokens in zip(pending_docs, encoded_batch):
            if max_tokens is not None and total_written >= max_tokens:
                hit_max_tokens = True
                break
            docs_seen += seen_delta
            docs_dropped_decontam += dropped_delta
            tokens.append(tokenizer.eos_id)
            doc_num = domain_doc_counts[dom_item.name]
            domain_doc_counts[dom_item.name] += 1

            route_val = (
                not use_explicit_val
                and _route_is_val(doc_num, dom_item.name, val_ratio, seed)
                and (val_tokens is None or val_writer.pending_total_tokens < val_tokens)
            )
            if route_val:
                val_writer.write(tokens)
            else:
                train_writer.write(tokens)

            domain_token_counts[dom_item.name] += len(tokens)
            total_written += len(tokens)
        pending_docs.clear()

    while True:
        if hit_max_tokens or (max_tokens is not None and total_written >= max_tokens):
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
            iterators[d_idx] = iter_documents(
                dom.path,
                text_field=dom.text_field,
                data_dirs=dom.data_dirs,
                doc_format=dom.doc_format,
            )
            try:
                doc = next(iterators[d_idx])
            except StopIteration:
                exhausted[d_idx] = True
                if all(exhausted):
                    break
                continue

        pending_seen += 1
        if decontam is not None and decontam.is_contaminated(doc):
            pending_dropped += 1
            continue

        pending_docs.append((dom, doc, pending_seen, pending_dropped))
        pending_seen = 0
        pending_dropped = 0
        if len(pending_docs) >= encode_batch_size:
            _flush_pending()

    if not hit_max_tokens:
        _flush_pending()
        if not hit_max_tokens:
            docs_seen += pending_seen
            docs_dropped_decontam += pending_dropped

    if use_explicit_val and val_input is not None:
        val_pending: list[tuple[str, int, int]] = []
        val_seen = 0
        val_dropped = 0
        hit_val_tokens = False

        def _flush_val_pending() -> None:
            nonlocal docs_seen, docs_dropped_decontam, hit_val_tokens
            if not val_pending:
                return
            encoded_val = tokenizer.encode_batch([item[0] for item in val_pending])
            for (_doc_item, seen_delta, dropped_delta), tokens in zip(val_pending, encoded_val):
                if val_tokens is not None and val_writer.pending_total_tokens >= val_tokens:
                    hit_val_tokens = True
                    break
                docs_seen += seen_delta
                docs_dropped_decontam += dropped_delta
                tokens.append(tokenizer.eos_id)
                val_writer.write(tokens)
            val_pending.clear()

        for doc in iter_documents(val_input, text_field=val_text_field):
            if hit_val_tokens or (val_tokens is not None and val_writer.pending_total_tokens >= val_tokens):
                break
            val_seen += 1
            if decontam is not None and decontam.is_contaminated(doc):
                val_dropped += 1
                continue
            val_pending.append((doc, val_seen, val_dropped))
            val_seen = 0
            val_dropped = 0
            if len(val_pending) >= encode_batch_size:
                _flush_val_pending()

        if not hit_val_tokens:
            _flush_val_pending()
            if not hit_val_tokens:
                docs_seen += val_seen
                docs_dropped_decontam += val_dropped

    train_writer.close()
    val_writer.close()

    drop_rate_pct = round(100.0 * docs_dropped_decontam / docs_seen, 6) if docs_seen > 0 else 0.0
    meta: dict[str, Any] = {
        "dtype": dtype_name,
        "vocab_size": int(tokenizer.vocab_size),
        "eos_id": int(tokenizer.eos_id),
        "tokenizer": resolved_tok_spec,
        "tokenizer_spec": resolved_tok_spec,
        "shard_size": int(shard_size),
        "train_shards": train_writer.shards,
        "val_shards": val_writer.shards,
        "total_train_tokens": int(train_writer.total_tokens),
        "total_val_tokens": int(val_writer.total_tokens),
        "domain_weights": domain_weights,
        "domain_token_counts": domain_token_counts,
        "docs_seen": int(docs_seen),
        "docs_dropped_decontam": int(docs_dropped_decontam),
        "drop_rate_pct": float(drop_rate_pct),
    }
    meta_path = out_dir / "meta.json"
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, sort_keys=True)
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare pre-tokenized binary memmap shards for looped-transformer pretraining."
    )
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--input", type=str, default=None, help="Single input source path or hf: spec.")
    parser.add_argument("--text-field", type=str, default="text")
    parser.add_argument(
        "--config",
        "--mix-config",
        dest="mix_config",
        type=str,
        default=None,
        help="YAML file listing weighted domains and optional sharding/tokenizer/decontam settings.",
    )
    parser.add_argument(
        "--domain",
        action="append",
        default=[],
        help="Repeatable domain spec: name=path:weight",
    )
    parser.add_argument("--val-input", type=str, default=None, help="Optional explicit validation source.")
    parser.add_argument("--val-ratio", type=float, default=None)
    parser.add_argument("--val-tokens", type=int, default=None, help="Optional cap on total validation tokens.")
    parser.add_argument(
        "--tokenizer",
        type=str,
        default=None,
        help="Tokenizer spec: 'hf:/path/to/tokenizer.json', tiktoken name ('gpt2'), or 'byte'.",
    )
    parser.add_argument(
        "--encoding",
        type=str,
        default=None,
        help="Backward-compatible alias for --tokenizer.",
    )
    parser.add_argument("--dtype", type=str, default=None, choices=["uint16", "uint32"])
    parser.add_argument("--vocab-size-override", type=int, default=None)
    parser.add_argument("--shard-size", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument(
        "--encode-batch-size",
        type=int,
        default=1024,
        help="Documents accumulated per tokenizer.encode_batch() call (default: 1024).",
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--decontaminate-index",
        type=str,
        default=None,
        help="Path to cached 13-gram decontamination index (.bin or .pkl).",
    )
    parser.add_argument(
        "--decontaminate-benchmarks",
        type=str,
        default=None,
        help="Comma-separated benchmark names (arc_challenge,hellaswag,gsm8k) or local JSONL paths.",
    )
    parser.add_argument(
        "--validate-config",
        action="store_true",
        help="Validate YAML mix config schema, weights, and specs without downloading or writing shards.",
    )
    args = parser.parse_args()

    mix_cfg: MixConfig | None = load_mix_config(args.mix_config) if args.mix_config else None
    if args.validate_config:
        if mix_cfg is None:
            parser.error("--validate-config requires --config / --mix-config")
        report = validate_mix_config(mix_cfg, require_weights_sum_one=True, strict_paths=False)
        print(json.dumps(report, indent=2, sort_keys=True))
        return

    domains: list[DomainSpec] = []
    if mix_cfg is not None:
        domains.extend(mix_cfg.domains)
    for raw in args.domain:
        domains.append(_parse_domain_cli(raw))
    if args.input:
        domains.append(DomainSpec(name="default", path=args.input, weight=1.0, text_field=args.text_field))

    output_dir = args.output_dir or (mix_cfg.output_dir if mix_cfg is not None else None)
    if not output_dir:
        parser.error("--output-dir is required (either via CLI or YAML config)")

    tok_spec = (
        args.tokenizer
        or args.encoding
        or (mix_cfg.tokenizer if mix_cfg is not None else None)
        or "gpt2"
    )
    shard_size = (
        args.shard_size
        if args.shard_size is not None
        else (mix_cfg.shard_size_tokens if mix_cfg is not None and mix_cfg.shard_size_tokens is not None else 100_000_000)
    )
    val_ratio = (
        args.val_ratio
        if args.val_ratio is not None
        else (mix_cfg.val_ratio if mix_cfg is not None and mix_cfg.val_ratio is not None else 0.05)
    )
    val_tokens = (
        args.val_tokens
        if args.val_tokens is not None
        else (mix_cfg.val_tokens if mix_cfg is not None else None)
    )
    seed = (
        args.seed
        if args.seed is not None
        else (mix_cfg.seed if mix_cfg is not None and mix_cfg.seed is not None else 42)
    )
    dtype_override = args.dtype or (mix_cfg.dtype if mix_cfg is not None else None)
    decontam_index = args.decontaminate_index or (
        mix_cfg.decontaminate_index if mix_cfg is not None else None
    )
    if args.decontaminate_benchmarks is not None:
        decontam_benchmarks = [
            b.strip() for b in args.decontaminate_benchmarks.split(",") if b.strip()
        ]
    elif mix_cfg is not None and mix_cfg.decontaminate_benchmarks:
        decontam_benchmarks = list(mix_cfg.decontaminate_benchmarks)
    else:
        decontam_benchmarks = None

    meta = prepare_dataset(
        output_dir=output_dir,
        domains=domains,
        encoding_name=tok_spec,
        tokenizer_spec=tok_spec,
        shard_size=shard_size,
        val_ratio=val_ratio,
        val_tokens=val_tokens,
        val_input=args.val_input,
        val_text_field=args.text_field,
        max_tokens=args.max_tokens,
        seed=seed,
        vocab_size_override=args.vocab_size_override,
        dtype_override=dtype_override,
        decontaminate_index=decontam_index,
        decontaminate_benchmarks=decontam_benchmarks,
        encode_batch_size=args.encode_batch_size,
    )
    print(
        f"Prepared {output_dir}: dtype={meta['dtype']}, vocab={meta['vocab_size']}, "
        f"tokenizer={meta['tokenizer_spec']}, "
        f"train_tokens={meta['total_train_tokens']:,} ({len(meta['train_shards'])} shards), "
        f"val_tokens={meta['total_val_tokens']:,} ({len(meta['val_shards'])} shards), "
        f"docs_seen={meta['docs_seen']:,}, dropped={meta['docs_dropped_decontam']:,} "
        f"({meta['drop_rate_pct']:.3f}%)"
    )


if __name__ == "__main__":
    main()
