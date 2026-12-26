#!/usr/bin/env python3
"""Deterministic multi-domain tokenizer benchmark, structural invariants, and vocab hygiene check.

Evaluates one or more `LoopedTokenizer` specs side-by-side against `gpt2` (50k) and
`cl100k_base` (100k) across four held-out domain slices:
  - english_prose (weight 0.55)
  - code (weight 0.25)
  - latex_math (weight 0.15)
  - reasoning_traces (weight 0.05)
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from tokenizers import pre_tokenizers

from looped_tf.tokenizer import LoopedTokenizer

DOMAIN_WEIGHTS: dict[str, float] = {
    "english_prose": 0.55,
    "code": 0.25,
    "latex_math": 0.15,
    "reasoning_traces": 0.05,
}

DOMAIN_FILES: dict[str, str] = {
    "english_prose": "english_prose.jsonl",
    "code": "code.jsonl",
    "latex_math": "latex_math.jsonl",
    "reasoning_traces": "reasoning_traces.jsonl",
}

EXPECTED_SPECIAL_TOKENS: dict[str, int] = {
    "<|endoftext|>": 0,
    "<|pad|>": 1,
    "<|im_start|>": 2,
    "<|im_end|>": 3,
    "<|think|>": 4,
    "<|/think|>": 5,
}

CORE_OPERATORS: tuple[str, ...] = ("->", "::", "!=", "<=", ">=", "&&", "||", "==")
EXTENDED_OPERATORS: tuple[str, ...] = ("+=", "<<", ">>")
ALL_OPERATORS: tuple[str, ...] = CORE_OPERATORS + EXTENDED_OPERATORS

LATEX_MACROS: tuple[str, ...] = (
    r"\frac",
    r"\sqrt",
    r"\sum",
    r"\int",
    r"\left",
    r"\right",
    r"\cdot",
    r"\times",
)

DIGIT_PURITY_CASES: tuple[str, ...] = (
    "2026",
    "338350",
    "0.886227",
    "9876543210",
    "1000000",
    "x = 12345 + 67890",
    r"\frac{100}{201}",
    "1e9",
    "2026-12-25",
    "port=8080, count=42, ratio=3.14159",
    "arr[1024] = 0 + 512 * 256",
    "<|think|>\nStep 1: 47 * 89 = 4183.\n<|/think|>\n4183",
)

OPERATOR_CONTEXT_CASES: tuple[tuple[str, str], ...] = (
    ("->", "fn()->int { return ptr->next; }"),
    ("->", "def f(x: int) -> bool:"),
    ("::", "std::cmp::Ordering::Less"),
    ("::", "std::{io, fs}"),
    ("!=", "if x!=0 and a!=(b):"),
    ("!=", "if x != y:"),
    ("<=", "if x<=10 and y <= 20:"),
    (">=", "if x>=2 and y >= 100:"),
    ("&&", "if a&&b && c:"),
    ("||", "if a||b || c:"),
    ("==", 'if x=="foo" and a == b:'),
    ("+=", "x+=1; y += 2;"),
    ("<<", "a<<2; b << 3;"),
    (">>", "a>>1; b >> 4;"),
)

LATEX_INLINE_CONTEXT = (
    r"$\frac{\sqrt{x^2+1}}{2} + \sum_{k=1}^{100} \int_0^\infty "
    r"\left( a \cdot b \times c \right)$"
)

LATEX_DISPLAY_CONTEXT = (
    r"$$\int_{0}^{\infty} x^{n} e^{-\alpha x}\,dx = \frac{\Gamma(n+1)}{\alpha^{n+1}}, "
    r"\quad \sum_{k=1}^{100} k^2 = \frac{100 \cdot 101 \cdot 201}{6} = 338350.$$"
    "\n"
    r"Also $\left( \sqrt{2} \times \frac{3}{4} \right)$."
)

ESCAPE_SAFETY_CASES: tuple[str, ...] = (
    r's = "hello\nworld"',
    r't = "\t"',
    r'p = "\\path\\to\\file"',
    r'esc = "\\n" + "\n" + "\t" + "\r"',
    r'printf("val=%d\n\t", x);',
)

ROUNDTRIP_CASES: tuple[str, ...] = (
    "Hello world! It's 2026 — café, naïve, résumé, 日本語テスト, Ω≈∑π, 🚀🔥✨.",
    "def attention_forward(q, k, v, mask=None):\n"
    "    scale = q.shape[-1] ** -0.5\n"
    "    if mask is not None:\n"
    "        scores = scores.masked_fill(mask == 0, -1e9)\n"
    "\treturn scores.softmax(dim=-1) @ v\n",
    "pub fn binary_search(xs: &[i64], target: i64) -> Option<usize> {\n"
    "    match xs[mid].cmp(&target) {\n"
    "        std::cmp::Ordering::Less => lo = mid + 1,\n"
    "        std::cmp::Ordering::Equal => return Some(mid),\n"
    "        _ => {}\n"
    "    }\n"
    "    None\n"
    "}\n",
    r'int main() { char *s = "hi\n\t\\"; if (a != b && c <= d || e >= f) return x == y ? 1 : 0; }'
    "\n",
    LATEX_DISPLAY_CONTEXT,
    "Problem: Compute 17 * 23.\n<|think|>\n17 * 20 = 340, 17 * 3 = 51, 340 + 51 = 391.\n"
    "<|/think|>\n391<|endoftext|>",
    "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nHello!<|im_end|><|pad|>",
)

BUILTIN_FALLBACK_SLICES: dict[str, list[str]] = {
    "english_prose": [
        (
            "Modern recurrent language models decouple parameter count from test-time compute. "
            "By iterating a shared transformer core multiple times over a latent workspace, "
            "a compact network can allocate additional reasoning depth to harder tokens while "
            "exiting early on routine syntax and factual recall. Empirical studies demonstrate "
            "that weight-tied depth generalizes beyond training horizons when paired with "
            "contractive residual scaling and careful normalization."
        ),
        (
            "The history of scientific computing reflects a steady interplay between mathematical "
            "insight, algorithmic elegance, and hardware constraints. From early finite-difference "
            "solvers to distributed matrix multiplication kernels, progress has depended on matching "
            "memory bandwidth with arithmetic intensity while keeping numerical error bounded."
        ),
    ],
    "code": [
        (
            "def attention_forward(q, k, v, mask=None):\n"
            "    scale = q.shape[-1] ** -0.5\n"
            "    scores = (q @ k.transpose(-2, -1)) * scale\n"
            "    if mask is not None:\n"
            "        scores = scores.masked_fill(mask == 0, -1e9)\n"
            "        return scores.softmax(dim=-1) @ v\n"
            "    return scores.softmax(dim=-1) @ v\n"
        ),
        (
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
        (
            "int clamp_shift(int x, int lo, int hi) {\n"
            "    if (x != lo && x <= hi) {\n"
            "        return (x << 1) + (x >> 1);\n"
            "    } else if (x >= hi || x == 0) {\n"
            "        return hi;\n"
            "    }\n"
            "    return lo;\n"
            "}\n"
        ),
    ],
    "latex_math": [
        LATEX_DISPLAY_CONTEXT,
        (
            r"By the Cauchy-Schwarz inequality, $\left( \sum_{i=1}^{n} a_i b_i \right)^2 "
            r"\le \left( \sum_{i=1}^{n} a_i^2 \right) \left( \sum_{i=1}^{n} b_i^2 \right)$. "
            r"Moreover, $\sqrt{x^2 + y^2} \le |x| + |y|$ and "
            r"$\int_a^b f(x) \cdot g'(x)\,dx = \left[ f(x) g(x) \right]_a^b - \int_a^b f'(x) g(x)\,dx$."
        ),
    ],
    "reasoning_traces": [
        (
            "Problem: Find all integers $n$ such that $\\frac{n^2 + 3}{n + 1}$ is an integer.\n\n"
            "<|think|>\n"
            "Divide $n^2 + 3$ by $n + 1$: $n^2 + 3 = (n - 1)(n + 1) + 4$. "
            "So $\\frac{n^2 + 3}{n + 1} = n - 1 + \\frac{4}{n + 1}$. "
            "Thus $n + 1$ must divide $4$, giving $n + 1 \\in \\{-4, -2, -1, 1, 2, 4\\}$, "
            "so $n \\in \\{-5, -3, -2, 0, 1, 3\\}$.\n"
            "<|/think|>\n"
            "The integers are $-5, -3, -2, 0, 1, 3$."
        ),
    ],
}


def load_eval_slices(eval_dir: Path | None) -> tuple[dict[str, list[str]], str]:
    """Load held-out JSONL slices from `eval_dir`, or fallback to built-in samples."""
    if eval_dir is not None and eval_dir.is_dir():
        slices: dict[str, list[str]] = {}
        ok = True
        for domain, fname in DOMAIN_FILES.items():
            fpath = eval_dir / fname
            if not fpath.is_file():
                ok = False
                break
            docs: list[str] = []
            with fpath.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    text = obj.get("text") if isinstance(obj, dict) else None
                    if isinstance(text, str) and text:
                        docs.append(text)
            if not docs:
                ok = False
                break
            slices[domain] = docs
        if ok:
            return slices, str(eval_dir)
    return BUILTIN_FALLBACK_SLICES, "builtin_fallback"


def _pieces(tok: LoopedTokenizer, text: str) -> list[str]:
    return [tok.decode([tid], skip_special_tokens=False) for tid in tok.encode(text)]


def _count_tokens_for_span(tok: LoopedTokenizer, text: str, target: str) -> list[int]:
    """Count how many encoded tokens overlap each non-overlapping occurrence of `target` in `text`."""
    ids = tok.encode(text)
    if tok.backend == "hf" and tok._hf is not None:
        enc = tok._hf.encode(text, add_special_tokens=False)
        offsets = enc.offsets
    else:
        # Reconstruct byte/char offsets greedily for tiktoken/byte.
        offsets = []
        pos = 0
        for tid in ids:
            piece = tok.decode([tid], skip_special_tokens=False)
            end = pos + len(piece)
            offsets.append((pos, end))
            pos = end

    counts: list[int] = []
    start = 0
    while True:
        idx = text.find(target, start)
        if idx == -1:
            break
        end = idx + len(target)
        # Do not double-count shorter shifts/ops inside longer ones (e.g. `<<` inside `<<=`).
        overlapping = sum(1 for (s, e) in offsets if e > idx and s < end)
        counts.append(overlapping)
        start = end
    return counts


def _measure_isolation(tok: LoopedTokenizer, text: str, target: str) -> tuple[int, int]:
    """Return `(isolated_count, total_count)` where isolated means no letter/digit/newline glued."""
    if tok.backend == "hf" and tok._hf is not None:
        enc = tok._hf.encode(text, add_special_tokens=False)
        pieces = [tok.decode([tid], skip_special_tokens=False) for tid in enc.ids]
        offsets = enc.offsets
    else:
        ids = tok.encode(text)
        pieces = [tok.decode([tid], skip_special_tokens=False) for tid in ids]
        offsets = []
        pos = 0
        for p in pieces:
            offsets.append((pos, pos + len(p)))
            pos += len(p)

    isolated = 0
    total = 0
    start = 0
    while True:
        idx = text.find(target, start)
        if idx == -1:
            break
        end = idx + len(target)
        total += 1
        touched = [p for p, (s, e) in zip(pieces, offsets) if e > idx and s < end]
        ok = True
        for p in touched:
            if "\n" in p or "\r" in p:
                ok = False
                break
            if any(ch.isalnum() for ch in p):
                ok = False
                break
        if ok:
            isolated += 1
        start = end
    return isolated, total


def _build_gpt2_unicode_to_byte() -> dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_GPT2_UNICODE_TO_BYTE: dict[str, int] = _build_gpt2_unicode_to_byte()


def _token_raw_byte_len(tok: LoopedTokenizer, tid: int, piece: str) -> int:
    """Return exact raw byte length of a single token without U+FFFD replacement inflation."""
    if tok.backend == "byte":
        return 1 if 0 <= tid <= 255 else 0
    if tok.backend == "tiktoken" and tok._tiktoken is not None:
        return len(tok._tiktoken.decode_single_token_bytes(tid))
    if tok.backend == "hf" and tok._hf is not None:
        tok_str = tok._hf.id_to_token(tid)
        if tok_str is not None and all(ch in _GPT2_UNICODE_TO_BYTE for ch in tok_str):
            return len(tok_str)
    return len(piece.encode("utf-8"))


def evaluate_compression(
    tok: LoopedTokenizer,
    slices: dict[str, list[str]],
) -> dict[str, Any]:
    per_domain: dict[str, dict[str, Any]] = {}
    weighted_bpt = 0.0
    weighted_tpw = 0.0
    total_bytes_all = 0
    total_tokens_all = 0
    total_words_all = 0
    macro_bpt_sum = 0.0
    macro_tpw_sum = 0.0
    token_info_cache: dict[int, tuple[bool, int]] = {}

    for domain, docs in slices.items():
        n_bytes = sum(len(d.encode("utf-8")) for d in docs)
        n_words = sum(len(d.split()) for d in docs)
        n_digit_bytes = sum(len(ch.encode("utf-8")) for d in docs for ch in d if ch.isdigit())
        if hasattr(tok, "encode_batch"):
            encoded = tok.encode_batch(docs)
        else:
            encoded = [tok.encode(d) for d in docs]
        n_tokens = sum(len(ids) for ids in encoded)
        n_digit_tokens = 0
        n_nondigit_tokens_raw = 0
        n_nondigit_bytes = 0
        for ids in encoded:
            for tid in ids:
                cached = token_info_cache.get(tid)
                if cached is None:
                    piece = tok.decode([tid], skip_special_tokens=False)
                    has_digit = any(ch.isdigit() for ch in piece)
                    byte_len = 0 if has_digit else _token_raw_byte_len(tok, tid, piece)
                    cached = (has_digit, byte_len)
                    token_info_cache[tid] = cached
                has_digit, byte_len = cached
                if has_digit:
                    n_digit_tokens += 1
                else:
                    n_nondigit_tokens_raw += 1
                    n_nondigit_bytes += byte_len
        bpt = n_bytes / max(1, n_tokens)
        nondigit_bpt = n_nondigit_bytes / max(1, n_nondigit_tokens_raw)
        tpw = n_tokens / max(1, n_words)
        per_domain[domain] = {
            "docs": len(docs),
            "bytes": n_bytes,
            "digit_bytes": n_digit_bytes,
            "digit_byte_pct": round(100.0 * n_digit_bytes / max(1, n_bytes), 2),
            "words": n_words,
            "tokens": n_tokens,
            "digit_tokens": n_digit_tokens,
            "non_digit_tokens": n_nondigit_tokens_raw,
            "bytes_per_token": round(bpt, 4),
            "non_digit_bytes_per_token": round(nondigit_bpt, 4),
            "tokens_per_word": round(tpw, 4),
        }
        w = DOMAIN_WEIGHTS[domain]
        weighted_bpt += w * bpt
        weighted_tpw += w * tpw
        macro_bpt_sum += bpt
        macro_tpw_sum += tpw
        total_bytes_all += n_bytes
        total_tokens_all += n_tokens
        total_words_all += n_words

    n_dom = len(slices)
    return {
        "per_domain": per_domain,
        "weighted_bytes_per_token": round(weighted_bpt, 4),
        "weighted_tokens_per_word": round(weighted_tpw, 4),
        "macro_bytes_per_token": round(macro_bpt_sum / max(1, n_dom), 4),
        "macro_tokens_per_word": round(macro_tpw_sum / max(1, n_dom), 4),
        "total_bytes": total_bytes_all,
        "total_tokens": total_tokens_all,
        "total_words": total_words_all,
    }


def evaluate_invariants(tok: LoopedTokenizer) -> dict[str, Any]:
    # 1. Single-digit purity across standalone and embedded numbers.
    total_digits = 0
    pure_digits = 0
    purity_failures: list[dict[str, Any]] = []
    for case in DIGIT_PURITY_CASES:
        pieces = _pieces(tok, case)
        for p in pieces:
            digits_in_piece = [ch for ch in p if ch.isdigit()]
            if not digits_in_piece:
                continue
            total_digits += len(digits_in_piece)
            if len(p) == 1 and p.isdigit():
                pure_digits += 1
            else:
                purity_failures.append({"case": case, "piece": p})
    digit_purity_pct = 100.0 * pure_digits / max(1, total_digits)

    # 2. Code indentation efficiency.
    indent4_standalone = len(tok.encode("    "))
    indent8_standalone = len(tok.encode("        "))
    py_indent_snippet = "def f(x):\n    if x:\n        return x\n"
    py_pieces = _pieces(tok, py_indent_snippet)
    indent4_inline_toks = _count_tokens_for_span(tok, py_indent_snippet, "\n    if")
    # Count exact tokens covering the 4-space and 8-space runs in snippet.
    indent4_run_counts = _count_tokens_for_span(tok, "def f(x):\n    if x:\n", "    ")
    indent8_run_counts = _count_tokens_for_span(tok, "    if x:\n        return x\n", "        ")

    # 3. Multi-char operator efficiency & isolation.
    core_standalone_counts = [len(tok.encode(op)) for op in CORE_OPERATORS]
    ext_standalone_counts = [len(tok.encode(op)) for op in EXTENDED_OPERATORS]

    core_ctx_counts: list[int] = []
    ext_ctx_counts: list[int] = []
    isolated_ops = 0
    total_ops = 0
    per_op_detail: dict[str, dict[str, Any]] = {}
    for op in ALL_OPERATORS:
        s_toks = len(tok.encode(op))
        c_list: list[int] = []
        iso = 0
        tot = 0
        for ctx_op, ctx in OPERATOR_CONTEXT_CASES:
            if ctx_op != op:
                continue
            c_list.extend(_count_tokens_for_span(tok, ctx, op))
            i_ok, i_tot = _measure_isolation(tok, ctx, op)
            iso += i_ok
            tot += i_tot
        if op in CORE_OPERATORS:
            core_ctx_counts.extend(c_list)
        else:
            ext_ctx_counts.extend(c_list)
        isolated_ops += iso
        total_ops += tot
        per_op_detail[op] = {
            "standalone_tokens": s_toks,
            "context_avg_tokens": round(sum(c_list) / max(1, len(c_list)), 3),
            "isolated": f"{iso}/{tot}",
        }

    # 4. LaTeX math macro efficiency.
    latex_standalone: dict[str, int] = {}
    latex_inline_counts: list[int] = []
    latex_per_macro: dict[str, dict[str, Any]] = {}
    for macro in LATEX_MACROS:
        s_toks = len(tok.encode(macro))
        latex_standalone[macro] = s_toks
        c_list = _count_tokens_for_span(tok, LATEX_INLINE_CONTEXT, macro)
        latex_inline_counts.extend(c_list)
        latex_per_macro[macro] = {
            "standalone_tokens": s_toks,
            "inline_tokens": c_list,
            "inline_avg": round(sum(c_list) / max(1, len(c_list)), 3),
        }

    # 5. Escape sequence round-trip safety.
    escape_ok = True
    escape_samples: dict[str, list[str]] = {}
    for esc_case in ESCAPE_SAFETY_CASES:
        enc_ids = tok.encode(esc_case)
        dec = tok.decode(enc_ids, skip_special_tokens=False)
        if dec != esc_case:
            escape_ok = False
        escape_samples[esc_case] = [tok.decode([i], skip_special_tokens=False) for i in enc_ids]

    return {
        "digit_purity_pct": round(digit_purity_pct, 3),
        "digit_purity_counts": f"{pure_digits}/{total_digits}",
        "digit_purity_failures": purity_failures[:5],
        "indent4_standalone_tokens": indent4_standalone,
        "indent8_standalone_tokens": indent8_standalone,
        "indent4_inline_tokens": indent4_run_counts[0] if indent4_run_counts else None,
        "indent8_inline_tokens": indent8_run_counts[0] if indent8_run_counts else None,
        "core_op_standalone_avg": round(sum(core_standalone_counts) / len(core_standalone_counts), 3),
        "core_op_context_avg": round(sum(core_ctx_counts) / max(1, len(core_ctx_counts)), 3),
        "ext_op_standalone_avg": round(sum(ext_standalone_counts) / len(ext_standalone_counts), 3),
        "ext_op_context_avg": round(sum(ext_ctx_counts) / max(1, len(ext_ctx_counts)), 3),
        "op_isolation_pct": round(100.0 * isolated_ops / max(1, total_ops), 2),
        "op_isolation_counts": f"{isolated_ops}/{total_ops}",
        "per_operator": per_op_detail,
        "latex_standalone_avg": round(sum(latex_standalone.values()) / len(latex_standalone), 3),
        "latex_inline_avg": round(sum(latex_inline_counts) / max(1, len(latex_inline_counts)), 3),
        "pure_latex_display_tokens": len(tok.encode(LATEX_DISPLAY_CONTEXT)),
        "per_latex_macro": latex_per_macro,
        "escape_roundtrip_ok": escape_ok,
        "escape_samples": escape_samples,
        "py_indent_pieces": py_pieces,
        "_unused_indent4_inline": indent4_inline_toks,
    }


def evaluate_hygiene(tok: LoopedTokenizer) -> dict[str, Any]:
    # Lossless round-trip across UTF-8, code, math, and special tokens.
    roundtrip_failures: list[dict[str, str]] = []
    for sample in ROUNDTRIP_CASES:
        dec = tok.decode(tok.encode(sample), skip_special_tokens=False)
        if dec != sample:
            roundtrip_failures.append({"orig": sample[:60], "dec": dec[:60]})

    result: dict[str, Any] = {
        "vocab_size": tok.vocab_size,
        "raw_vocab_size": tok.raw_vocab_size,
        "eos_id": tok.eos_id,
        "pad_id": tok.pad_id,
        "roundtrip_ok": len(roundtrip_failures) == 0,
        "roundtrip_failures": roundtrip_failures,
    }

    if tok.backend != "hf" or tok._hf is None:
        result["is_hf"] = False
        return result

    result["is_hf"] = True
    tok_path = Path(tok.spec[3:] if tok.spec.startswith("hf:") else tok.spec)
    raw = json.loads(tok_path.read_text(encoding="utf-8"))

    model_vocab: dict[str, int] = raw.get("model", {}).get("vocab", {})
    added_tokens: list[dict[str, Any]] = raw.get("added_tokens", [])

    # Duplicate ID / duplicate token string check.
    id_to_tokens: dict[int, list[str]] = {}
    for t_str, tid in model_vocab.items():
        id_to_tokens.setdefault(int(tid), []).append(t_str)
    for entry in added_tokens:
        tid = int(entry["id"])
        t_str = str(entry["content"])
        if t_str not in id_to_tokens.get(tid, []):
            id_to_tokens.setdefault(tid, []).append(t_str)

    duplicate_ids = {tid: toks for tid, toks in id_to_tokens.items() if len(toks) > 1}
    total_model_entries = len(model_vocab)
    unique_model_ids = len(set(model_vocab.values()))
    duplicate_model_strings = total_model_entries - unique_model_ids

    # Check IDs contiguous 0..vocab_size-1.
    expected_ids = set(range(tok.raw_vocab_size))
    actual_ids = set(id_to_tokens.keys())
    missing_ids = sorted(expected_ids - actual_ids)

    # Special tokens check (0..5).
    special_ok = True
    special_map: dict[str, int | None] = {}
    for sp, expected_id in EXPECTED_SPECIAL_TOKENS.items():
        actual_id = tok._hf.token_to_id(sp)
        special_map[sp] = actual_id
        encoded_ids = tok.encode(sp, allow_special=True)
        if actual_id != expected_id or encoded_ids != [expected_id]:
            special_ok = False

    # 256/256 byte-fallback coverage check.
    byte_alphabet = set(pre_tokenizers.ByteLevel.alphabet())
    present_byte_chars = sum(1 for ch in byte_alphabet if ch in model_vocab)

    # Also test raw bytes 0..255 decode-check via ByteLevel decoder or vocab lookup.
    result["vocab_size_is_50304"] = tok.raw_vocab_size == 50304
    result["special_tokens_ok"] = special_ok
    result["special_tokens"] = special_map
    result["byte_coverage"] = f"{present_byte_chars}/256"
    result["byte_coverage_ok"] = present_byte_chars == 256
    result["duplicate_id_count"] = len(duplicate_ids)
    result["duplicate_model_strings"] = duplicate_model_strings
    result["missing_id_count"] = len(missing_ids)
    result["model_vocab_size"] = total_model_entries
    result["added_token_count"] = len(added_tokens)

    # Check exact single-token self-roundtrip rate across all model tokens (fast Rust batch).
    # Note: ByteLevel BPE has some valid intermediate multi-byte partial UTF-8 tokens that decode
    # to replacement char U+FFFD when decoded alone, so track both valid-UTF8 exactness and
    # unreachable (multi-token when encoded back) counts.
    all_ids = sorted(model_vocab.values())
    special_id_set = set(EXPECTED_SPECIAL_TOKENS.values())
    non_special_ids = [i for i in all_ids if i not in special_id_set]
    decoded_all = [tok.decode([i], skip_special_tokens=False) for i in non_special_ids]
    reencoded_all = [enc.ids for enc in tok._hf.encode_batch(decoded_all, add_special_tokens=False)]
    exact_self_rt = 0
    non_utf8_partial = 0
    reenc_mismatch = 0
    for tid, d_str, r_ids in zip(non_special_ids, decoded_all, reencoded_all):
        if "\ufffd" in d_str:
            non_utf8_partial += 1
        elif r_ids == [tid]:
            exact_self_rt += 1
        else:
            reenc_mismatch += 1
    result["valid_utf8_self_rt"] = exact_self_rt
    result["partial_utf8_tokens"] = non_utf8_partial
    result["reencode_diff_tokens"] = reenc_mismatch
    result["hygiene_ok"] = (
        special_ok
        and present_byte_chars == 256
        and len(duplicate_ids) == 0
        and len(missing_ids) == 0
        and result["roundtrip_ok"]
    )
    return result


def benchmark_tokenizer(
    label: str,
    spec: str,
    slices: dict[str, list[str]],
) -> dict[str, Any]:
    tok = LoopedTokenizer(spec)
    comp = evaluate_compression(tok, slices)
    inv = evaluate_invariants(tok)
    hyg = evaluate_hygiene(tok)
    # Remove internal scratch field
    inv.pop("_unused_indent4_inline", None)
    return {
        "label": label,
        "spec": spec,
        "vocab_size": tok.vocab_size,
        "compression": comp,
        "invariants": inv,
        "hygiene": hyg,
    }


def _add_deltas_vs_gpt2(results: list[dict[str, Any]]) -> None:
    gpt2_res = next((r for r in results if r["label"] == "gpt2"), None)
    if gpt2_res is None:
        return
    gpt2_comp = gpt2_res["compression"]
    for r in results:
        comp = r["compression"]
        deltas: dict[str, float] = {}
        nd_deltas: dict[str, float] = {}
        for dom in DOMAIN_WEIGHTS:
            base_bpt = gpt2_comp["per_domain"][dom]["bytes_per_token"]
            cur_bpt = comp["per_domain"][dom]["bytes_per_token"]
            deltas[dom] = round(100.0 * (cur_bpt - base_bpt) / max(1e-9, base_bpt), 2)
            base_nd = gpt2_comp["per_domain"][dom]["non_digit_bytes_per_token"]
            cur_nd = comp["per_domain"][dom]["non_digit_bytes_per_token"]
            nd_deltas[dom] = round(100.0 * (cur_nd - base_nd) / max(1e-9, base_nd), 2)
        base_w = gpt2_comp["weighted_bytes_per_token"]
        cur_w = comp["weighted_bytes_per_token"]
        deltas["weighted"] = round(100.0 * (cur_w - base_w) / max(1e-9, base_w), 2)
        comp["bpt_delta_pct_vs_gpt2"] = deltas
        comp["non_digit_bpt_delta_pct_vs_gpt2"] = nd_deltas


def format_markdown_report(results: list[dict[str, Any]], source_label: str) -> str:
    lines: list[str] = []
    lines.append(f"Eval slices: `{source_label}`")
    lines.append("")
    lines.append("### 1. Compression (`bytes_per_token`, higher is better) & Fertility (`tokens_per_word`, lower is better)")
    lines.append("")
    lines.append(
        "| Tokenizer | Vocab | Prose B/tok (Δ) | Code B/tok (Δ) | Math B/tok (Δ) | Think B/tok (Δ) | Weighted B/tok (Δ) | Weighted tok/w |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in results:
        c = r["compression"]
        d = c.get("bpt_delta_pct_vs_gpt2", {})
        def _fmt(dom: str) -> str:
            bpt = c["per_domain"][dom]["bytes_per_token"]
            dl = d.get(dom, 0.0)
            return f"{bpt:.3f} ({dl:+.1f}%)"
        wbpt = c["weighted_bytes_per_token"]
        wdl = d.get("weighted", 0.0)
        wtpw = c["weighted_tokens_per_word"]
        lines.append(
            f"| {r['label']} | {r['vocab_size']:,} | {_fmt('english_prose')} | {_fmt('code')} | "
            f"{_fmt('latex_math')} | {_fmt('reasoning_traces')} | {wbpt:.3f} ({wdl:+.1f}%) | {wtpw:.3f} |"
        )

    lines.append("")
    lines.append("### 1b. Non-Digit Compression (`non_digit_bytes_per_token`, isolates BPE/regex quality from mandatory 1-digit splitting)")
    lines.append("")
    lines.append(
        "| Tokenizer | Prose ND B/tok (Δ) | Code ND B/tok (Δ) | Math ND B/tok (Δ) | Think ND B/tok (Δ) | Pure-LaTeX tok |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for r in results:
        c = r["compression"]
        nd = c.get("non_digit_bpt_delta_pct_vs_gpt2", {})
        def _fmt_nd(dom: str) -> str:
            bpt = c["per_domain"][dom]["non_digit_bytes_per_token"]
            dl = nd.get(dom, 0.0)
            return f"{bpt:.3f} ({dl:+.1f}%)"
        pure_tok = r["invariants"].get("pure_latex_display_tokens", "-")
        lines.append(
            f"| {r['label']} | {_fmt_nd('english_prose')} | {_fmt_nd('code')} | "
            f"{_fmt_nd('latex_math')} | {_fmt_nd('reasoning_traces')} | {pure_tok} |"
        )

    lines.append("")
    lines.append("### 2. Structural Invariants")
    lines.append("")
    lines.append(
        "| Tokenizer | Digit Purity | Ind4 / Ind8 tok | Core Op (std/ctx) | Ext Op (std/ctx) | Op Isol | LaTeX (std/inl) | Esc RT |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |")
    for r in results:
        inv = r["invariants"]
        lines.append(
            f"| {r['label']} | {inv['digit_purity_pct']:.1f}% ({inv['digit_purity_counts']}) | "
            f"{inv['indent4_standalone_tokens']} / {inv['indent8_standalone_tokens']} | "
            f"{inv['core_op_standalone_avg']:.2f} / {inv['core_op_context_avg']:.2f} | "
            f"{inv['ext_op_standalone_avg']:.2f} / {inv['ext_op_context_avg']:.2f} | "
            f"{inv['op_isolation_pct']:.1f}% | "
            f"{inv['latex_standalone_avg']:.2f} / {inv['latex_inline_avg']:.2f} | "
            f"{'OK' if inv['escape_roundtrip_ok'] else 'FAIL'} |"
        )

    lines.append("")
    lines.append("### 3. Vocab Hygiene")
    lines.append("")
    lines.append(
        "| Tokenizer | Vocab | Specials 0..5 | Bytes | Dup IDs | Missing IDs | Round-Trip | Re-enc Diff |"
    )
    lines.append("| --- | ---: | :---: | :---: | ---: | ---: | :---: | ---: |")
    for r in results:
        h = r["hygiene"]
        if not h.get("is_hf"):
            lines.append(
                f"| {r['label']} | {h['vocab_size']:,} | n/a | n/a | n/a | n/a | "
                f"{'OK' if h['roundtrip_ok'] else 'FAIL'} | n/a |"
            )
        else:
            lines.append(
                f"| {r['label']} | {h['vocab_size']:,} | "
                f"{'OK' if h['special_tokens_ok'] else 'FAIL'} | "
                f"{h['byte_coverage']} | {h['duplicate_id_count']} | {h['missing_id_count']} | "
                f"{'OK' if h['roundtrip_ok'] else 'FAIL'} | {h['reencode_diff_tokens']} |"
            )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark LoopedTokenizer specs side-by-side against gpt2 and cl100k_base."
    )
    parser.add_argument(
        "--tokenizer",
        action="append",
        default=[],
        help="Repeatable tokenizer spec (e.g. hf:path/to/tokenizer.json). Supports optional label=spec.",
    )
    parser.add_argument(
        "--eval-dir",
        type=str,
        default=None,
        help="Directory containing english_prose/code/latex_math/reasoning_traces JSONL slices.",
    )
    parser.add_argument(
        "--json-out",
        type=str,
        default=None,
        help="Optional path to write full JSON metrics.",
    )
    parser.add_argument(
        "--no-baselines",
        action="store_true",
        help="Skip gpt2 and cl100k_base baselines.",
    )
    args = parser.parse_args()

    default_eval_dir = Path("data/tokenizer_opt/eval_slices")
    if args.eval_dir is not None:
        eval_dir: Path | None = Path(args.eval_dir)
    elif default_eval_dir.is_dir():
        eval_dir = default_eval_dir
    else:
        eval_dir = None

    slices, source_label = load_eval_slices(eval_dir)

    targets: list[tuple[str, str]] = []
    for raw in args.tokenizer:
        if "=" in raw and not raw.startswith("hf:"):
            label, spec = raw.split("=", 1)
            targets.append((label.strip(), spec.strip()))
        else:
            p = raw[3:] if raw.startswith("hf:") else raw
            label = Path(p).parent.name if p.endswith(".json") else raw
            targets.append((label, raw))

    if not args.no_baselines:
        targets.append(("gpt2", "gpt2"))
        targets.append(("cl100k_base", "cl100k_base"))

    if not targets:
        parser.error("Provide at least one --tokenizer or omit --no-baselines.")

    results = [benchmark_tokenizer(label, spec, slices) for label, spec in targets]
    _add_deltas_vs_gpt2(results)

    print(format_markdown_report(results, source_label))

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps({"eval_source": source_label, "results": results}, indent=2),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
