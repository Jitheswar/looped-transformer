"""Unified lightweight tokenizer wrapper supporting HF `tokenizer.json`, tiktoken, and byte mode."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Sequence

_RESERVED_SPECIAL_TOKENS: frozenset[str] = frozenset(
    {
        "<|endoftext|>",
        "<|pad|>",
        "<|im_start|>",
        "<|im_end|>",
        "<|think|>",
        "<|/think|>",
    }
)
_BYTE_SPECIAL_RE = re.compile(r"(<\|endoftext\|>|<\|im_end\|>)")


class _SimpleEncoding:
    __slots__ = ("ids",)

    def __init__(self, ids: list[int]) -> None:
        self.ids = ids


class _OrdinaryFallbackTokenizer:
    """Fallback wrapper that filters blocked special IDs when model.vocab cannot drop them."""

    def __init__(
        self,
        base_tok: object,
        blocked_strings: Sequence[str],
        blocked_ids: frozenset[int],
    ) -> None:
        self._base = base_tok
        ordered = sorted((s for s in blocked_strings if s), key=len, reverse=True)
        self._blocked_set = frozenset(ordered)
        self._blocked_ids = blocked_ids
        self._replacement_cache: dict[str, list[int]] = {}

    def _encode_blocked_literal(self, literal: str) -> list[int]:
        cached = self._replacement_cache.get(literal)
        if cached is not None:
            return cached
        ids: list[int] = []
        if len(literal) > 1:
            candidates = (
                (literal[: len(literal) // 2], literal[len(literal) // 2 :]),
                tuple(literal),
            )
            for parts in candidates:
                try:
                    cand: list[int] = []
                    for part in parts:
                        cand.extend(
                            self._base.encode(part, add_special_tokens=False).ids  # type: ignore[attr-defined]
                        )
                except Exception:
                    continue
                if all(tid not in self._blocked_ids for tid in cand):
                    ids = cand
                    break
        self._replacement_cache[literal] = ids
        return ids

    def _filter_encoding(self, text: str, enc: object) -> list[int]:
        ids = enc.ids  # type: ignore[attr-defined]
        if not any(tid in self._blocked_ids for tid in ids):
            return list(ids)
        offsets = enc.offsets  # type: ignore[attr-defined]
        tokens = enc.tokens  # type: ignore[attr-defined]
        out: list[int] = []
        for idx, tid in enumerate(ids):
            if tid not in self._blocked_ids:
                out.append(tid)
                continue
            start, end = offsets[idx] if idx < len(offsets) else (0, 0)
            if 0 <= start < end <= len(text):
                literal = text[start:end]
            elif idx < len(tokens):
                literal = tokens[idx]
            else:
                literal = ""
            if literal:
                out.extend(self._encode_blocked_literal(literal))
        return out

    def _encode_one(self, text: str) -> list[int]:
        if not text:
            return []
        enc = self._base.encode(text, add_special_tokens=False)  # type: ignore[attr-defined]
        return self._filter_encoding(text, enc)

    def encode(self, text: str, add_special_tokens: bool = False) -> _SimpleEncoding:
        del add_special_tokens
        return _SimpleEncoding(self._encode_one(text))

    def encode_batch(
        self, texts: Sequence[str], add_special_tokens: bool = False
    ) -> list[_SimpleEncoding]:
        del add_special_tokens
        if not texts:
            return []
        encs = self._base.encode_batch(list(texts), add_special_tokens=False)  # type: ignore[attr-defined]
        return [
            _SimpleEncoding(self._filter_encoding(t, enc))
            for t, enc in zip(texts, encs)
        ]


def _extract_merge_pair(merge_entry: object) -> tuple[str, str] | None:
    if isinstance(merge_entry, str):
        parts = merge_entry.split(" ")
        if len(parts) == 2:
            return parts[0], parts[1]
        return None
    if (
        isinstance(merge_entry, (list, tuple))
        and len(merge_entry) == 2
        and isinstance(merge_entry[0], str)
        and isinstance(merge_entry[1], str)
    ):
        return merge_entry[0], merge_entry[1]
    return None


def _build_ordinary_hf_tokenizer(hf_tok: object) -> object:
    """Return an HF ``Tokenizer`` copy (or fallback wrapper) with special tokens blocked.

    HuggingFace ``tokenizers`` still matches ``AddedToken`` entries marked
    ``special=True`` even when ``add_special_tokens=False``. Stripping those
    entries from a shadow encoder lets ordinary-text encoding keep exact BPE
    vocab/merge parity and full native Rust ``encode_batch`` speed without
    ever turning literal control strings into special token IDs. For BPE
    models, merges producing any blocked special token are unconditionally
    filtered (preserving ``model.vocab`` so downstream merges remain valid).
    For non-BPE models with an ``unk_token`` present in ``model.vocab`` (e.g.
    ``WordLevel``), leaking entries are dropped from the shadow vocab; models
    that cannot safely drop the token (such as unk-less ``WordLevel`` or
    single-char BPE specials) fall back to an ID-filtering wrapper.
    """
    from tokenizers import Tokenizer

    raw_data = json.loads(hf_tok.to_str())  # type: ignore[attr-defined]
    added = raw_data.get("added_tokens")
    blocked_strings: set[str] = set(_RESERVED_SPECIAL_TOKENS)
    changed = False

    if isinstance(added, list) and added:
        kept = []
        for entry in added:
            if isinstance(entry, dict) and (
                entry.get("special") is True or entry.get("content") in _RESERVED_SPECIAL_TOKENS
            ):
                content = entry.get("content")
                if isinstance(content, str) and content:
                    blocked_strings.add(content)
                continue
            kept.append(entry)
        if len(kept) != len(added):
            raw_data["added_tokens"] = kept
            changed = True

    blocked_id_map: dict[str, int] = {}
    for sp in sorted(blocked_strings):
        sp_id = hf_tok.token_to_id(sp)  # type: ignore[attr-defined]
        if sp_id is not None:
            blocked_id_map[sp] = int(sp_id)

    all_blocked_ids = frozenset(blocked_id_map.values())
    model_section = raw_data.get("model")
    eow_suffix = ""
    csw_prefix = ""
    if isinstance(model_section, dict):
        raw_eow = model_section.get("end_of_word_suffix")
        if isinstance(raw_eow, str):
            eow_suffix = raw_eow
        raw_csw = model_section.get("continuing_subword_prefix")
        if isinstance(raw_csw, str):
            csw_prefix = raw_csw

        model_type = model_section.get("type")
        vocab = model_section.get("vocab")
        if blocked_id_map and (model_type == "BPE" or "merges" in model_section):
            merges = model_section.get("merges")
            if isinstance(merges, list):
                blocked_vocab_keys = set(blocked_id_map.keys())
                if isinstance(vocab, dict):
                    for tok_str, tok_id in vocab.items():
                        if tok_id in all_blocked_ids:
                            blocked_vocab_keys.add(tok_str)
                filtered_merges = []
                merges_changed = False
                for m in merges:
                    pair = _extract_merge_pair(m)
                    if pair is not None:
                        merged = pair[0] + pair[1]
                        merged_no_pfx = (
                            pair[0] + pair[1][len(csw_prefix) :]
                            if csw_prefix and pair[1].startswith(csw_prefix)
                            else merged
                        )
                        if merged in blocked_vocab_keys or merged_no_pfx in blocked_vocab_keys:
                            merges_changed = True
                            continue
                    filtered_merges.append(m)
                if merges_changed:
                    model_section["merges"] = filtered_merges
                    changed = True

    shadow = Tokenizer.from_str(json.dumps(raw_data)) if changed else hf_tok

    def _find_leaking(tok_obj: object) -> list[str]:
        found: list[str] = []
        for sp, sp_id in blocked_id_map.items():
            probes = [sp, f"x{sp}", f"{sp}x", f"a {sp} b"]
            if eow_suffix and sp.endswith(eow_suffix) and len(sp) > len(eow_suffix):
                base = sp[: -len(eow_suffix)]
                probes.extend([base, f"x{base}", f"a {base} b"])
            if csw_prefix and sp.startswith(csw_prefix) and len(sp) > len(csw_prefix):
                base = sp[len(csw_prefix) :]
                probes.extend([base, f"a{base}"])
            for probe in probes:
                try:
                    ids = tok_obj.encode(probe, add_special_tokens=False).ids  # type: ignore[attr-defined]
                except Exception:
                    continue
                if sp_id in ids:
                    found.append(sp)
                    break
        return found

    leaking = _find_leaking(shadow)
    if leaking:
        if isinstance(model_section, dict):
            model_type = model_section.get("type")
            vocab = model_section.get("vocab")
            unk_tok = model_section.get("unk_token")
            leaking_set = set(leaking)
            model_changed = False

            if model_type == "BPE" or "merges" in model_section:
                pass  # BPE merges already unconditionally filtered above.
            elif isinstance(vocab, dict):
                if isinstance(unk_tok, str) and unk_tok in vocab:
                    for sp in leaking:
                        if sp != unk_tok and sp in vocab:
                            del vocab[sp]
                            model_changed = True
            elif isinstance(vocab, list):
                unk_id = model_section.get("unk_id")
                for idx, item in enumerate(vocab):
                    if (
                        idx != unk_id
                        and isinstance(item, list)
                        and item
                        and item[0] in leaking_set
                    ):
                        item[0] = f"\x00blocked_special_{idx}"
                        model_changed = True

            if model_changed:
                try:
                    shadow = Tokenizer.from_str(json.dumps(raw_data))
                except Exception:
                    pass

        still_leaking = _find_leaking(shadow)
        if still_leaking:
            return _OrdinaryFallbackTokenizer(
                shadow,
                still_leaking,
                all_blocked_ids,
            )

    return shadow


class LoopedTokenizer:
    """Unified tokenizer supporting three backends:

    1. ``hf:/path/to/tokenizer.json`` (or any ``*.json`` path) via ``tokenizers.Tokenizer.from_file``.
    2. ``tiktoken`` encoding names (e.g. ``gpt2``, ``cl100k_base``).
    3. ``byte`` (raw UTF-8 bytes 0-255, EOS=256, vocab_size=257).
    """

    def __init__(self, spec: str = "gpt2", vocab_size_override: int | None = None) -> None:
        self.spec = str(spec)
        self._hf = None
        self._hf_ordinary = None
        self._tiktoken = None
        self._tiktoken_special_ids: frozenset[int] = frozenset()

        if self.spec == "byte":
            self.backend = "byte"
            self.raw_vocab_size = 257
            self.eos_id = 256
            self.pad_id = 256
            self.im_end_id = 256
            self.im_start_id: int | None = None
            self.think_start_id: int | None = None
            self.think_end_id: int | None = None
        elif self.spec.startswith("hf:") or self.spec.lower().endswith(".json"):
            raw_path = self.spec[3:] if self.spec.startswith("hf:") else self.spec
            tok_path = Path(raw_path)
            if not tok_path.is_file():
                raise FileNotFoundError(f"Tokenizer file not found: {tok_path}")

            from tokenizers import Tokenizer

            hf_tok = Tokenizer.from_file(str(tok_path))
            self._hf = hf_tok
            self._hf_ordinary = _build_ordinary_hf_tokenizer(hf_tok)
            self.backend = "hf"
            self.raw_vocab_size = int(hf_tok.get_vocab_size())

            sibling_meta: dict[str, object] = {}
            meta_path = tok_path.parent / "tokenizer_meta.json"
            if meta_path.is_file():
                try:
                    loaded = json.loads(meta_path.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        sibling_meta = loaded
                except (OSError, json.JSONDecodeError):
                    sibling_meta = {}
            meta_specials = (
                sibling_meta.get("special_tokens")
                if isinstance(sibling_meta.get("special_tokens"), dict)
                else {}
            )

            eos_id = hf_tok.token_to_id("<|endoftext|>")
            if eos_id is None and isinstance(sibling_meta.get("eos_id"), int):
                eos_id = int(sibling_meta["eos_id"])
            if eos_id is None:
                for candidate in ("<|eot_id|>", "</s>", "<eos>"):
                    tid = hf_tok.token_to_id(candidate)
                    if tid is not None:
                        eos_id = int(tid)
                        break
            self.eos_id = 0 if eos_id is None else int(eos_id)

            pad_id = hf_tok.token_to_id("<|pad|>")
            if pad_id is None and isinstance(sibling_meta.get("pad_id"), int):
                pad_id = int(sibling_meta["pad_id"])
            self.pad_id = self.eos_id if pad_id is None else int(pad_id)

            im_end_id = hf_tok.token_to_id("<|im_end|>")
            if im_end_id is None and isinstance(meta_specials.get("<|im_end|>"), int):
                im_end_id = int(meta_specials["<|im_end|>"])
            self.im_end_id = self.eos_id if im_end_id is None else int(im_end_id)

            im_start_id = hf_tok.token_to_id("<|im_start|>")
            if im_start_id is None and isinstance(meta_specials.get("<|im_start|>"), int):
                im_start_id = int(meta_specials["<|im_start|>"])
            self.im_start_id = None if im_start_id is None else int(im_start_id)

            think_start_id = hf_tok.token_to_id("<|think|>")
            if think_start_id is None and isinstance(meta_specials.get("<|think|>"), int):
                think_start_id = int(meta_specials["<|think|>"])
            self.think_start_id = None if think_start_id is None else int(think_start_id)

            think_end_id = hf_tok.token_to_id("<|/think|>")
            if think_end_id is None and isinstance(meta_specials.get("<|/think|>"), int):
                think_end_id = int(meta_specials["<|/think|>"])
            self.think_end_id = None if think_end_id is None else int(think_end_id)
        else:
            import tiktoken

            enc = tiktoken.get_encoding(self.spec)
            self._tiktoken = enc
            self.backend = "tiktoken"
            self.raw_vocab_size = int(enc.n_vocab)
            self.eos_id = int(enc.eot_token)
            self.pad_id = self.eos_id
            self.im_end_id = self._tiktoken_single_id("<|im_end|>")
            if self.im_end_id is None:
                self.im_end_id = self.eos_id
            self.im_start_id = self._tiktoken_single_id("<|im_start|>")
            self.think_start_id = self._tiktoken_single_id("<|think|>")
            self.think_end_id = self._tiktoken_single_id("<|/think|>")
            self._tiktoken_special_ids = frozenset(
                int(enc.encode_single_token(tok_str))
                for tok_str in enc.special_tokens_set
            )

        self.stop_token_ids: tuple[int, ...] = tuple(
            dict.fromkeys((int(self.eos_id), int(self.im_end_id)))
        )
        if vocab_size_override is not None:
            override = int(vocab_size_override)
            if override < self.raw_vocab_size:
                raise ValueError(
                    f"vocab_size_override ({override}) must be >= raw_vocab_size "
                    f"({self.raw_vocab_size}) for tokenizer {self.spec!r}"
                )
            self.vocab_size = override
        else:
            self.vocab_size = int(self.raw_vocab_size)

    def _tiktoken_single_id(self, token: str) -> int | None:
        assert self._tiktoken is not None
        try:
            return int(self._tiktoken.encode_single_token(token))
        except KeyError:
            return None

    def _encode_byte_special(self, text: str) -> list[int]:
        ids: list[int] = []
        for part in _BYTE_SPECIAL_RE.split(text):
            if not part:
                continue
            if part == "<|endoftext|>" or part == "<|im_end|>":
                ids.append(self.eos_id)
            else:
                ids.extend(part.encode("utf-8", errors="ignore"))
        return ids

    def encode(self, text: str, *, allow_special: bool = False) -> list[int]:
        """Encode ``text`` into token IDs.

        By default (``allow_special=False``), special-token literals such as
        ``<|im_end|>``, ``<|im_start|>``, ``<|pad|>``, ``<|endoftext|>``,
        ``<|think|>``, and ``<|/think|>`` are tokenized as ordinary text so
        untrusted or raw text cannot inject control tokens. Pass
        ``allow_special=True`` (or call :meth:`encode_special`) to explicitly
        encode structural special tokens.
        """
        if self.backend == "byte":
            if allow_special:
                return self._encode_byte_special(text)
            return list(text.encode("utf-8", errors="ignore"))
        if self.backend == "hf":
            assert self._hf is not None and self._hf_ordinary is not None
            target = self._hf if allow_special else self._hf_ordinary
            return list(target.encode(text, add_special_tokens=False).ids)  # type: ignore[attr-defined]
        assert self._tiktoken is not None
        if allow_special:
            return self._tiktoken.encode(text, allowed_special="all")
        return self._tiktoken.encode_ordinary(text)

    def encode_special(self, text: str) -> list[int]:
        """Encode ``text`` with registered special tokens mapped to control token IDs."""
        return self.encode(text, allow_special=True)

    def encode_batch(
        self, texts: Sequence[str], *, allow_special: bool = False
    ) -> list[list[int]]:
        """Encode a sequence of strings using the backend's fastest native batch path.

        Defaults to ``allow_special=False`` so special-token literals in raw text
        are treated as ordinary text.
        """
        if not texts:
            return []
        if self.backend == "byte":
            if allow_special:
                return [self._encode_byte_special(text) for text in texts]
            return [list(text.encode("utf-8", errors="ignore")) for text in texts]
        if self.backend == "hf":
            assert self._hf is not None and self._hf_ordinary is not None
            target = self._hf if allow_special else self._hf_ordinary
            return [
                list(enc.ids)
                for enc in target.encode_batch(list(texts), add_special_tokens=False)  # type: ignore[attr-defined]
            ]
        assert self._tiktoken is not None
        if allow_special:
            return self._tiktoken.encode_batch(list(texts), allowed_special="all")
        return self._tiktoken.encode_ordinary_batch(list(texts))

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        if self.backend == "byte":
            byte_vals = bytes(int(tok) for tok in ids if 0 <= int(tok) <= 255)
            return byte_vals.decode("utf-8", errors="replace")
        valid_ids = [int(tok) for tok in ids if 0 <= int(tok) < self.raw_vocab_size]
        if self.backend == "hf":
            assert self._hf is not None
            return self._hf.decode(valid_ids, skip_special_tokens=skip_special_tokens)
        assert self._tiktoken is not None
        if skip_special_tokens and self._tiktoken_special_ids:
            valid_ids = [tid for tid in valid_ids if tid not in self._tiktoken_special_ids]
        try:
            return self._tiktoken.decode(valid_ids, errors="replace")
        except KeyError:
            decodable: list[int] = []
            for tid in valid_ids:
                try:
                    self._tiktoken.decode_single_token_bytes(tid)
                except KeyError:
                    continue
                decodable.append(tid)
            return self._tiktoken.decode(decodable, errors="replace")

    def token_to_id(self, token: str) -> int | None:
        """Return the integer token ID for an exact vocabulary token, or ``None`` if absent.

        For ``<|im_end|>``, falls back to ``self.im_end_id`` (equal to ``self.eos_id``
        on ``byte`` and ``tiktoken`` backends without a dedicated ``<|im_end|>`` token)
        so chat templates and serving stop consistently across all backends.
        """
        if self.backend == "byte":
            if token == "<|endoftext|>":
                return self.eos_id
            if token == "<|im_end|>":
                return self.im_end_id
            return None
        if self.backend == "hf":
            assert self._hf is not None
            tid = self._hf.token_to_id(token)
            if tid is not None:
                return int(tid)
            if token == "<|im_end|>":
                return self.im_end_id
            return None
        assert self._tiktoken is not None
        tid = self._tiktoken_single_id(token)
        if tid is not None:
            return tid
        if token == "<|im_end|>":
            return self.im_end_id
        return None

    def __repr__(self) -> str:
        return (
            f"LoopedTokenizer(spec={self.spec!r}, backend={self.backend!r}, "
            f"vocab_size={self.vocab_size}, eos_id={self.eos_id}, im_end_id={self.im_end_id})"
        )
