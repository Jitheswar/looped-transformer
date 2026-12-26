#!/usr/bin/env python3
"""Stream text/JSONL/Parquet/HuggingFace inputs into flat binary memmap shards with domain mixing."""

from __future__ import annotations

import argparse
import array
from collections import deque
import hashlib
import json
import math
from pathlib import Path
from typing import Any
import warnings

import numpy as np

from looped_tf.data_mix import (
    DomainSpec,
    MixConfig,
    iter_documents,
    load_mix_config,
    validate_mix_config,
)
from looped_tf.decontaminate import (
    INDEX_FORMAT_VERSION,
    DecontaminationIndex,
    build_decontamination_index,
)
from looped_tf.tokenizer import LoopedTokenizer


class TokenizerAdapter(LoopedTokenizer):
    """Backward-compatible alias for `LoopedTokenizer`."""

    def __init__(self, encoding_name: str = "gpt2", vocab_size_override: int | None = None) -> None:
        super().__init__(spec=encoding_name, vocab_size_override=vocab_size_override)
        self.encoding_name = encoding_name


def _route_is_val(doc: str, domain_name: str, val_ratio: float, seed: int) -> bool:
    """Deterministically route a document to val/train by content hash.

    Keying on normalized document content rather than an emission counter ensures
    recycled or duplicate documents always land in the same split and never leak
    between validation and training.
    """
    if val_ratio <= 0.0:
        return False
    if val_ratio >= 1.0:
        return True
    del domain_name  # Split depends strictly on content + seed, even across domains.
    h = hashlib.blake2b(digest_size=8)
    h.update(f"{seed}\0".encode("utf-8"))
    h.update(doc.strip().encode("utf-8", errors="replace"))
    u = int.from_bytes(h.digest(), "little") / float(1 << 64)
    return u < val_ratio


def _split_openr1_doc(doc: str) -> tuple[str, str, str] | None:
    """Split a formatted ``openr1_math`` doc into ``(prefix, trace, suffix)`` spans.

    Prefers exact structured spans attached by ``format_openr1_math_row`` so any
    injected ``\\n\\n<|think|>\\n`` / ``\\n<|/think|>`` / ``<|im_end|>`` inside the
    problem, trace, or answer stays inside an ordinary-text span encoded with
    ``allow_special=False``.
    """
    structured = getattr(doc, "openr1_spans", None)
    if (
        isinstance(structured, tuple)
        and len(structured) == 3
        and all(isinstance(s, str) for s in structured)
        and f"{structured[0]}<|think|>{structured[1]}<|/think|>{structured[2]}" == str(doc)
    ):
        return structured

    start_marker = "\n\n<|think|>\n"
    end_marker = "\n<|/think|>"
    s_idx = doc.find(start_marker)
    e_idx = doc.rfind(end_marker)
    if s_idx == -1 or e_idx == -1 or e_idx < s_idx + len(start_marker) - 1:
        return None
    prefix = doc[: s_idx + 2]  # includes trailing "\n\n"
    trace = doc[s_idx + len(start_marker) - 1 : e_idx + 1]  # "\n{trace}\n" (or "\n" if empty)
    suffix = doc[e_idx + len(end_marker) :]  # "" or "\n{final_ans}"
    return prefix, trace, suffix


def _encode_batch_for_pretrain(
    dom_item: DomainSpec,
    texts: list[str],
    tokenizer: LoopedTokenizer,
) -> list[list[int]]:
    """Encode raw documents with ``allow_special=False``, inserting ``<|think|>`` / ``<|/think|>``
    IDs explicitly only for wrapper spans of ``openr1_math`` documents.
    """
    if not texts:
        return []
    has_think_ids = tokenizer.think_start_id is not None and tokenizer.think_end_id is not None
    if not (has_think_ids and dom_item.doc_format == "openr1_math"):
        return tokenizer.encode_batch([str(t) for t in texts])

    results: list[list[int]] = [[] for _ in texts]
    plain_positions: list[int] = []
    plain_texts: list[str] = []
    r1_entries: list[tuple[int, int, bool]] = []  # (item_pos, span_start_idx, has_suffix)
    r1_texts: list[str] = []

    for pos, doc_text in enumerate(texts):
        spans = _split_openr1_doc(doc_text)
        if spans is not None:
            prefix, trace, suffix = spans
            start = len(r1_texts)
            r1_texts.append(prefix)
            r1_texts.append(trace)
            has_suffix = bool(suffix)
            if has_suffix:
                r1_texts.append(suffix)
            r1_entries.append((pos, start, has_suffix))
            continue
        plain_positions.append(pos)
        plain_texts.append(str(doc_text))

    if plain_texts:
        encoded_plain = tokenizer.encode_batch(plain_texts)
        for pos, toks in zip(plain_positions, encoded_plain):
            results[pos] = toks

    if r1_texts:
        assert tokenizer.think_start_id is not None and tokenizer.think_end_id is not None
        encoded_r1 = tokenizer.encode_batch(r1_texts)
        think_start = tokenizer.think_start_id
        think_end = tokenizer.think_end_id
        for pos, start, has_suffix in r1_entries:
            toks = list(encoded_r1[start])
            toks.append(think_start)
            toks.extend(encoded_r1[start + 1])
            toks.append(think_end)
            if has_suffix:
                toks.extend(encoded_r1[start + 2])
            results[pos] = toks

    return results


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
    if not (math.isfinite(weight) and weight > 0.0):
        raise ValueError(f"Domain weight must be finite and positive for {name!r}, got {weight}")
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
    seen_names: set[str] = set()
    for dom in domains:
        if not isinstance(dom.name, str) or not dom.name.strip():
            raise ValueError(f"Domain name must be a non-empty string, got {dom.name!r}")
        if dom.name in seen_names:
            raise ValueError(f"Duplicate domain name: {dom.name!r}")
        seen_names.add(dom.name)
        if (
            isinstance(dom.weight, bool)
            or not isinstance(dom.weight, (int, float))
            or not (math.isfinite(dom.weight) and dom.weight > 0.0)
        ):
            raise ValueError(f"Domain weight must be finite and > 0 for {dom.name!r}, got {dom.weight!r}")
    if (
        isinstance(val_ratio, bool)
        or not isinstance(val_ratio, (int, float))
        or not (math.isfinite(val_ratio) and 0.0 <= val_ratio <= 1.0)
    ):
        raise ValueError(f"val_ratio must be finite and in [0.0, 1.0], got {val_ratio!r}")
    if max_tokens is not None and (
        isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1
    ):
        raise ValueError(f"max_tokens must be an integer >= 1, got {max_tokens!r}")
    if isinstance(shard_size, bool) or not isinstance(shard_size, int) or shard_size < 1:
        raise ValueError(f"shard_size must be >= 1, got {shard_size!r}")
    if val_tokens is not None and (
        isinstance(val_tokens, bool) or not isinstance(val_tokens, int) or val_tokens < 0
    ):
        raise ValueError(f"val_tokens must be >= 0, got {val_tokens!r}")
    if isinstance(encode_batch_size, bool) or not isinstance(encode_batch_size, int) or encode_batch_size < 1:
        raise ValueError(f"encode_batch_size must be >= 1, got {encode_batch_size!r}")

    resolved_tok_spec = tokenizer_spec if tokenizer_spec is not None else encoding_name

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = LoopedTokenizer(
        spec=resolved_tok_spec,
        vocab_size_override=vocab_size_override,
    )
    effective_vocab = max(tokenizer.vocab_size, tokenizer.raw_vocab_size)
    if dtype_override is not None:
        if dtype_override not in ("uint16", "uint32"):
            raise ValueError(f"Unsupported dtype {dtype_override!r}; expected 'uint16' or 'uint32'")
        if dtype_override == "uint16" and effective_vocab > 65535:
            raise ValueError(
                f"vocab_size ({effective_vocab}) exceeds uint16 max (65535); use 'uint32'."
            )
        dtype_name = dtype_override
    else:
        dtype_name = "uint16" if effective_vocab < 65536 else "uint32"
    np_dtype = np.uint16 if dtype_name == "uint16" else np.uint32

    decontam: DecontaminationIndex | None = None
    if isinstance(decontaminate_index, DecontaminationIndex):
        decontam = decontaminate_index
    elif decontaminate_benchmarks:
        decontam = build_decontamination_index(
            decontaminate_benchmarks,
            cache_path=decontaminate_index,
        )
    elif decontaminate_index is not None and Path(decontaminate_index).is_file():
        decontam = DecontaminationIndex.load(decontaminate_index)
        if decontam.format_version < INDEX_FORMAT_VERSION or (
            decontam.config_hash is None and len(decontam.short_hashes) == 0
        ):
            warnings.warn(
                f"Loaded legacy v1 decontamination index {decontaminate_index} "
                f"(short_hashes={len(decontam.short_hashes)}, config_hash={decontam.config_hash!r}); "
                f"short benchmark items (< {decontam.n} words) will not be filtered. "
                "Rebuild with --decontaminate-benchmarks to generate a v2 index.",
                UserWarning,
                stacklevel=2,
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
    # Index-based exact token counts drive deficit-based scheduling (weighted fair queueing).
    domain_actual_tokens = [0] * len(domains)
    docs_seen = 0
    docs_dropped_decontam = 0

    iterators = [
        iter_documents(
            d.path,
            text_field=d.text_field,
            data_dirs=d.data_dirs,
            doc_format=d.doc_format,
        )
        for d in domains
    ]
    src_exhausted = [False] * len(domains)
    # Per-domain pre-tokenized buffers: encode in `encode_batch_size` chunks for throughput,
    # while popping one document at a time using exact token counts so scheduling is both
    # accurate from doc 0 and bit-exact across `encode_batch_size` values.
    domain_buffers: list[deque[tuple[str, list[int], int, int]]] = [deque() for _ in domains]
    domain_tail_seen = [0] * len(domains)
    domain_tail_dropped = [0] * len(domains)
    # Per-pass termination tracking: guards against infinite loops when all docs in a domain are
    # filtered by decontamination or overflow val_tokens, while preserving bit-exact parity
    # across encode_batch_size values.
    domain_clean_in_pass = [0] * len(domains)
    domain_wrote_in_pass = [False] * len(domains)
    domain_wrote_train_in_pass = [False] * len(domains)
    domain_pass_ended = [False] * len(domains)

    use_explicit_val = val_input is not None
    total_written = 0

    def _can_start_new_pass(dom_idx: int) -> bool:
        if max_tokens is None:
            return False
        if domain_clean_in_pass[dom_idx] == 0:
            return False
        if not domain_wrote_in_pass[dom_idx]:
            return False
        if (
            not use_explicit_val
            and val_tokens is not None
            and val_writer.pending_total_tokens >= val_tokens
            and not domain_wrote_train_in_pass[dom_idx]
        ):
            return False
        return True

    def _refill_domain(dom_idx: int) -> None:
        buf = domain_buffers[dom_idx]
        if buf or src_exhausted[dom_idx]:
            return
        dom = domains[dom_idx]
        if domain_pass_ended[dom_idx]:
            if not _can_start_new_pass(dom_idx):
                src_exhausted[dom_idx] = True
                return
            domain_pass_ended[dom_idx] = False
            domain_clean_in_pass[dom_idx] = 0
            domain_wrote_in_pass[dom_idx] = False
            domain_wrote_train_in_pass[dom_idx] = False
            iterators[dom_idx] = iter_documents(
                dom.path,
                text_field=dom.text_field,
                data_dirs=dom.data_dirs,
                doc_format=dom.doc_format,
            )

        raw_items: list[tuple[str, int, int]] = []
        seen_acc = domain_tail_seen[dom_idx]
        dropped_acc = domain_tail_dropped[dom_idx]
        domain_tail_seen[dom_idx] = 0
        domain_tail_dropped[dom_idx] = 0

        while len(raw_items) < encode_batch_size:
            try:
                doc = next(iterators[dom_idx])
            except StopIteration:
                if max_tokens is None or domain_clean_in_pass[dom_idx] == 0:
                    src_exhausted[dom_idx] = True
                    break
                if raw_items:
                    # Wait for the outer loop to drain buffered docs from this pass before
                    # deciding whether the pass wrote any docs and whether to reopen.
                    domain_pass_ended[dom_idx] = True
                    break
                if not _can_start_new_pass(dom_idx):
                    src_exhausted[dom_idx] = True
                    break
                domain_clean_in_pass[dom_idx] = 0
                domain_wrote_in_pass[dom_idx] = False
                domain_wrote_train_in_pass[dom_idx] = False
                iterators[dom_idx] = iter_documents(
                    dom.path,
                    text_field=dom.text_field,
                    data_dirs=dom.data_dirs,
                    doc_format=dom.doc_format,
                )
                try:
                    doc = next(iterators[dom_idx])
                except StopIteration:
                    src_exhausted[dom_idx] = True
                    break

            seen_acc += 1
            if decontam is not None and decontam.is_contaminated(doc):
                dropped_acc += 1
                continue
            domain_clean_in_pass[dom_idx] += 1
            raw_items.append((doc, seen_acc, dropped_acc))
            seen_acc = 0
            dropped_acc = 0

        domain_tail_seen[dom_idx] = seen_acc
        domain_tail_dropped[dom_idx] = dropped_acc
        if not raw_items:
            return
        encoded = _encode_batch_for_pretrain(dom, [item[0] for item in raw_items], tokenizer)
        for (doc_item, s_delta, d_delta), toks in zip(raw_items, encoded):
            toks_with_eos = list(toks)
            toks_with_eos.append(tokenizer.eos_id)
            buf.append((doc_item, toks_with_eos, s_delta, d_delta))

    while True:
        if max_tokens is not None and total_written >= max_tokens:
            break
        if (
            not use_explicit_val
            and val_ratio >= 1.0
            and val_tokens is not None
            and val_writer.pending_total_tokens >= val_tokens
        ):
            break

        active_indices = [
            i for i in range(len(domains)) if domain_buffers[i] or not src_exhausted[i]
        ]
        if not active_indices:
            break
        # Weighted fair queueing on exact written token counts:
        # always draw from the domain furthest below its proportional token share.
        d_idx = min(
            active_indices,
            key=lambda i: (domain_actual_tokens[i] / probs[i], -probs[i], i),
        )

        if not domain_buffers[d_idx]:
            _refill_domain(d_idx)
        if not domain_buffers[d_idx]:
            docs_seen += domain_tail_seen[d_idx]
            docs_dropped_decontam += domain_tail_dropped[d_idx]
            domain_tail_seen[d_idx] = 0
            domain_tail_dropped[d_idx] = 0
            continue

        dom_item = domains[d_idx]
        doc_item, tokens, seen_delta, dropped_delta = domain_buffers[d_idx].popleft()
        docs_seen += seen_delta
        docs_dropped_decontam += dropped_delta

        is_val_doc = (not use_explicit_val) and _route_is_val(doc_item, dom_item.name, val_ratio, seed)
        if is_val_doc:
            if val_tokens is not None and val_writer.pending_total_tokens >= val_tokens:
                # Never fall through to train once the val cap is reached; otherwise
                # recycled or duplicate val-hashed docs leak into the training split.
                continue
            val_writer.write(tokens)
            domain_wrote_in_pass[d_idx] = True
        else:
            train_writer.write(tokens)
            domain_wrote_in_pass[d_idx] = True
            domain_wrote_train_in_pass[d_idx] = True

        domain_doc_counts[dom_item.name] += 1
        n_tok = len(tokens)
        domain_actual_tokens[d_idx] += n_tok
        domain_token_counts[dom_item.name] += n_tok
        total_written += n_tok

    for i in range(len(domains)):
        if not domain_buffers[i] and src_exhausted[i]:
            docs_seen += domain_tail_seen[i]
            docs_dropped_decontam += domain_tail_dropped[i]
            domain_tail_seen[i] = 0
            domain_tail_dropped[i] = 0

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
