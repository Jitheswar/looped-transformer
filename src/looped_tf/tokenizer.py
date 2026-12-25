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


def _build_ordinary_hf_tokenizer(hf_tok: object) -> object:
    """Return an HF ``Tokenizer`` copy with special added tokens stripped.

    HuggingFace ``tokenizers`` still matches ``AddedToken`` entries marked
    ``special=True`` even when ``add_special_tokens=False``. Stripping those
    entries from a shadow encoder lets ordinary-text encoding keep exact BPE
    vocab/merge parity and full native Rust ``encode_batch`` speed without
    ever turning literal control strings into special token IDs.
    """
    from tokenizers import Tokenizer

    raw_data = json.loads(hf_tok.to_str())  # type: ignore[attr-defined]
    added = raw_data.get("added_tokens")
    if not isinstance(added, list) or not added:
        return hf_tok

    kept = [
        entry
        for entry in added
        if not (
            isinstance(entry, dict)
            and (entry.get("special") is True or entry.get("content") in _RESERVED_SPECIAL_TOKENS)
        )
    ]
    if len(kept) == len(added):
        return hf_tok

    raw_data["added_tokens"] = kept
    return Tokenizer.from_str(json.dumps(raw_data))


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

        self.stop_token_ids: tuple[int, ...] = tuple(
            dict.fromkeys((int(self.eos_id), int(self.im_end_id)))
        )
        self.vocab_size = int(
            self.raw_vocab_size if vocab_size_override is None else vocab_size_override
        )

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
        return self._tiktoken.decode(valid_ids, errors="replace")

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
