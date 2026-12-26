#!/usr/bin/env python3
"""Train a ByteLevel BPE tokenizer optimized for code indentation and math digits.

Enforces:
- Single-digit splitting (\\p{N}) so multi-digit numbers never merge inconsistently.
- Indentation preservation ([ ]{2,} and \\t+) so 4-space / 8-space indents merge cleanly.
- Explicit special token IDs reserved at indices 0..5 for SFT/reasoning templates.
- Bounded-RAM streaming from local files or weighted YAML data-mix configs.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Iterator

import numpy as np
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, processors, trainers

from looped_tf.data_mix import DomainSpec, iter_documents, load_mix_config

SPECIAL_TOKENS: tuple[str, ...] = (
    "<|endoftext|>",  # 0 (eos_id)
    "<|pad|>",  # 1 (pad_id)
    "<|im_start|>",  # 2
    "<|im_end|>",  # 3
    "<|think|>",  # 4
    "<|/think|>",  # 5
)

# Order matters:
# 1) `[ ]{2,}` and `\t+` precede letter chunks so 4- and 8-space indents stay intact for merging.
# 2) Multi-char code operators (`->`, `::`, `!=`, etc.) are isolated with optional leading space
#    and excluded from the fallback punctuation branch via negative lookahead.
# 3) `\\\\` precedes single-backslash rules so escaped backslashes stay intact; ` ?\\[A-Za-z]{2,}`
#    isolates LaTeX commands (`\frac`, `\sqrt`, etc.) and `\\[ntr](?![A-Za-z])` preserves code escapes
#    without corrupting single-digit `\0`.
# 4) `\p{N}` is strictly a single digit with no `+` or leading space so numbers split digit-by-digit.
CODE_OPS_PATTERN = r"(?:->|=>|::|!=|<=|>=|&&|\|\||==|\+=|-=|\*=|/=|<<=|>>=|<<|>>)"
LATEX_ESC_LOOKAHEAD = r"\\\\|\\[A-Za-z]{2,}|\\[ntr](?![A-Za-z])"

PRETOKENIZER_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[ ]{2,}"
    r"|\t+"
    + r"| ?" + CODE_OPS_PATTERN
    + r"|\\\\"
    + r"| ?\\[A-Za-z]{2,}"
    + r"|\\[ntr](?![A-Za-z])"
    + r"|[^\r\n\p{L}\p{N}\\]?\p{L}+"
    + r"|\p{N}"
    + r"| ?(?:(?!" + CODE_OPS_PATTERN + r"|" + LATEX_ESC_LOOKAHEAD + r")[^\s\p{L}\p{N}])+[\r\n]*"
    + r"|[\r\n]+"
    + r"|\s+"
)

COMPRESSION_SAMPLES: dict[str, str] = {
    "english_prose": (
        "Modern recurrent language models decouple parameter count from test-time compute. "
        "By iterating a shared transformer core multiple times over a latent workspace, "
        "a compact network can allocate additional reasoning depth to harder tokens while "
        "exiting early on routine syntax and factual recall."
    ),
    "python_code": (
        "def attention_forward(q, k, v, mask=None):\n"
        "    scale = q.shape[-1] ** -0.5\n"
        "    scores = (q @ k.transpose(-2, -1)) * scale\n"
        "    if mask is not None:\n"
        "        scores = scores.masked_fill(mask == 0, -1e9)\n"
        "        return scores.softmax(dim=-1) @ v\n"
        "    return scores.softmax(dim=-1) @ v\n"
    ),
    "rust_code": (
        "pub fn binary_search(xs: &[i64], target: i64) -> Option<usize> {\n"
        "    let (mut lo, mut hi) = (0usize, xs.len());\n"
        "    while lo < hi {\n"
        "        let mid = lo + (hi - lo) / 2;\n"
        "        match xs[mid].cmp(&target) {\n"
        "            std::cmp::Ordering::Less => lo = mid + 1,\n"
        "            std::cmp::Ordering::Greater => hi = mid,\n"
        "            std::cmp::Ordering::Equal => return Some(mid),\n"
        "        }\n"
        "    }\n"
        "    None\n"
        "}\n"
    ),
    "latex_math": (
        r"$$\int_{0}^{\infty} x^{n} e^{-\alpha x}\,dx = \frac{\Gamma(n+1)}{\alpha^{n+1}}, "
        r"\quad \sum_{k=1}^{100} k^2 = \frac{100 \cdot 101 \cdot 201}{6} = 338350.$$"
    ),
}


def build_base_tokenizer() -> Tokenizer:
    """Construct an untrained ByteLevel BPE tokenizer with code/math pre-tokenization."""
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(
                pattern=Regex(PRETOKENIZER_PATTERN),
                behavior="isolated",
                invert=False,
            ),
            # CRITICAL: use_regex=False so GPT-2's built-in regex cannot override our split.
            pre_tokenizers.ByteLevel(
                add_prefix_space=False,
                trim_offsets=False,
                use_regex=False,
            ),
        ]
    )
    tok.decoder = decoders.ByteLevel()
    tok.post_processor = processors.ByteLevel(trim_offsets=False)
    return tok


def _stream_batches(
    domains: list[DomainSpec],
    max_bytes: int,
    batch_size: int,
    seed: int,
    stats: dict[str, int],
    domain_bytes: dict[str, int] | None = None,
    domain_docs: dict[str, int] | None = None,
) -> Iterator[list[str]]:
    del seed  # Weighted fair queueing on bytes is deterministic.
    weights = np.asarray([d.weight for d in domains], dtype=np.float64)
    probs = weights / weights.sum()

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
    per_domain_bytes = [0] * len(domains)
    per_domain_docs = [0] * len(domains)
    bytes_yielded = 0
    docs_yielded = 0
    batch: list[str] = []

    while bytes_yielded < max_bytes:
        active_indices = [i for i, done in enumerate(exhausted) if not done]
        if not active_indices:
            break
        # Weighted fair queueing on UTF-8 bytes (token-proxy deficit) so domains with
        # different average document lengths still match their configured mix weights.
        d_idx = min(
            active_indices,
            key=lambda i: (per_domain_bytes[i] / probs[i], -probs[i], i),
        )

        try:
            doc = next(iterators[d_idx])
        except StopIteration:
            exhausted[d_idx] = True
            continue

        doc_bytes = len(doc.encode("utf-8", errors="ignore"))
        if doc_bytes == 0:
            continue

        batch.append(doc)
        per_domain_bytes[d_idx] += doc_bytes
        per_domain_docs[d_idx] += 1
        bytes_yielded += doc_bytes
        docs_yielded += 1

        if len(batch) >= batch_size:
            yield batch
            batch = []

    if batch:
        yield batch

    stats["bytes_trained"] = bytes_yielded
    stats["docs_trained"] = docs_yielded
    if domain_bytes is not None:
        domain_bytes.clear()
        for dom, n_b in zip(domains, per_domain_bytes):
            domain_bytes[dom.name] = domain_bytes.get(dom.name, 0) + n_b
    if domain_docs is not None:
        domain_docs.clear()
        for dom, n_d in zip(domains, per_domain_docs):
            domain_docs[dom.name] = domain_docs.get(dom.name, 0) + n_d


def compute_compression_stats(tok: Tokenizer) -> dict[str, dict[str, float | int]]:
    """Benchmark token count and bytes/token on prose, code, and LaTeX math vs. GPT-2."""
    import tiktoken

    gpt2 = tiktoken.get_encoding("gpt2")
    results: dict[str, dict[str, float | int]] = {}
    for name, sample in COMPRESSION_SAMPLES.items():
        n_bytes = len(sample.encode("utf-8"))
        custom_tokens = len(tok.encode(sample, add_special_tokens=False).ids)
        gpt2_tokens = len(gpt2.encode(sample, disallowed_special=()))
        results[name] = {
            "bytes": n_bytes,
            "custom_tokens": custom_tokens,
            "gpt2_tokens": gpt2_tokens,
            "custom_bytes_per_token": round(n_bytes / max(1, custom_tokens), 4),
            "gpt2_bytes_per_token": round(n_bytes / max(1, gpt2_tokens), 4),
            "ratio_vs_gpt2": round(custom_tokens / max(1, gpt2_tokens), 4),
        }
    return results


def train_bpe_tokenizer(
    domains: list[DomainSpec],
    output_dir: str | Path,
    vocab_size: int = 50304,
    min_frequency: int = 2,
    max_token_length: int | None = None,
    max_bytes: int = 1_000_000_000,
    batch_size: int = 1000,
    seed: int = 42,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Train and save `tokenizer.json` and `tokenizer_meta.json`."""
    if not domains:
        raise ValueError("At least one input file or config domain must be provided")
    for dom in domains:
        if (
            isinstance(dom.weight, bool)
            or not isinstance(dom.weight, (int, float))
            or not (math.isfinite(dom.weight) and dom.weight > 0.0)
        ):
            raise ValueError(
                f"Domain weight must be finite and > 0 for {dom.name!r}, got {dom.weight!r}"
            )
    if isinstance(min_frequency, bool) or not isinstance(min_frequency, int) or min_frequency < 0:
        raise ValueError(f"min_frequency must be an integer >= 0, got {min_frequency!r}")
    if isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or vocab_size < 256 + len(SPECIAL_TOKENS):
        raise ValueError(
            f"vocab_size ({vocab_size}) must be >= {256 + len(SPECIAL_TOKENS)} "
            "(256 byte tokens + special tokens)"
        )
    if max_token_length is not None and (
        isinstance(max_token_length, bool) or not isinstance(max_token_length, int) or max_token_length < 1
    ):
        raise ValueError(f"max_token_length must be >= 1, got {max_token_length!r}")
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 1:
        raise ValueError(f"max_bytes must be >= 1, got {max_bytes!r}")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size!r}")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = build_base_tokenizer()
    trainer_kwargs: dict[str, Any] = {
        "vocab_size": vocab_size,
        "min_frequency": min_frequency,
        "special_tokens": list(SPECIAL_TOKENS),
        "initial_alphabet": pre_tokenizers.ByteLevel.alphabet(),
        "show_progress": show_progress,
    }
    if max_token_length is not None:
        trainer_kwargs["max_token_length"] = int(max_token_length)
    trainer = trainers.BpeTrainer(**trainer_kwargs)

    stream_stats: dict[str, int] = {"bytes_trained": 0, "docs_trained": 0}
    domain_bytes_trained: dict[str, int] = {}
    domain_docs_trained: dict[str, int] = {}
    batch_iter = _stream_batches(
        domains=domains,
        max_bytes=max_bytes,
        batch_size=batch_size,
        seed=seed,
        stats=stream_stats,
        domain_bytes=domain_bytes_trained,
        domain_docs=domain_docs_trained,
    )
    tok.train_from_iterator(batch_iter, trainer=trainer)

    special_map: dict[str, int] = {}
    for special in SPECIAL_TOKENS:
        tid = tok.token_to_id(special)
        if tid is None:
            raise RuntimeError(f"Special token {special!r} missing from trained vocabulary")
        special_map[special] = int(tid)

    actual_vocab_size = int(tok.get_vocab_size())
    tok_path = out_dir / "tokenizer.json"
    tok.save(str(tok_path))

    compression_stats = compute_compression_stats(tok)
    meta: dict[str, Any] = {
        "vocab_size": actual_vocab_size,
        "requested_vocab_size": int(vocab_size),
        "eos_id": special_map["<|endoftext|>"],
        "pad_id": special_map["<|pad|>"],
        "special_tokens": special_map,
        "pretokenizer_pattern": PRETOKENIZER_PATTERN,
        "min_frequency": int(min_frequency),
        "max_token_length": None if max_token_length is None else int(max_token_length),
        "max_bytes": int(max_bytes),
        "bytes_trained": int(stream_stats["bytes_trained"]),
        "docs_trained": int(stream_stats["docs_trained"]),
        "domain_bytes_trained": domain_bytes_trained,
        "domain_docs_trained": domain_docs_trained,
        "seed": int(seed),
        "domains": [{"name": d.name, "path": d.path, "weight": d.weight} for d in domains],
        "compression_stats": compression_stats,
    }
    meta_path = out_dir / "tokenizer_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a custom ByteLevel BPE tokenizer optimized for code and math."
    )
    parser.add_argument("--output-dir", type=str, required=True, help="Directory for tokenizer.json + meta.")
    parser.add_argument(
        "--input",
        action="append",
        default=[],
        help="Repeatable local file (.txt/.jsonl/.jsonl.gz/.parquet) or hf: dataset spec.",
    )
    parser.add_argument(
        "--config",
        "--mix-config",
        dest="config",
        type=str,
        default=None,
        help="YAML data-mix config listing weighted domains.",
    )
    parser.add_argument("--text-field", type=str, default="text")
    parser.add_argument("--vocab-size", type=int, default=50304)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument(
        "--max-token-length",
        type=int,
        default=None,
        help="Optional max BPE token length (chars) passed to BpeTrainer.",
    )
    parser.add_argument("--max-bytes", type=int, default=1_000_000_000)
    parser.add_argument("--batch-size", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quiet", action="store_true", help="Disable BPE trainer progress bar.")
    args = parser.parse_args()

    domains: list[DomainSpec] = []
    if args.config:
        mix_cfg = load_mix_config(args.config)
        domains.extend(mix_cfg.domains)
    for idx, src in enumerate(args.input):
        domains.append(
            DomainSpec(
                name=f"input_{idx}",
                path=src,
                weight=1.0,
                text_field=args.text_field,
            )
        )

    meta = train_bpe_tokenizer(
        domains=domains,
        output_dir=args.output_dir,
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        max_token_length=args.max_token_length,
        max_bytes=args.max_bytes,
        batch_size=args.batch_size,
        seed=args.seed,
        show_progress=not args.quiet,
    )
    print(
        f"Saved tokenizer to {args.output_dir}/tokenizer.json "
        f"(vocab={meta['vocab_size']}, eos_id={meta['eos_id']}, "
        f"bytes_trained={meta['bytes_trained']:,}, docs={meta['docs_trained']:,})"
    )
    for name, st in meta["compression_stats"].items():
        print(
            f"  {name:14s}: custom={st['custom_tokens']:3d} tok ({st['custom_bytes_per_token']:.2f} B/tok) "
            f"vs gpt2={st['gpt2_tokens']:3d} tok ({st['gpt2_bytes_per_token']:.2f} B/tok) "
            f"[ratio={st['ratio_vs_gpt2']:.3f}]"
        )


if __name__ == "__main__":
    main()
