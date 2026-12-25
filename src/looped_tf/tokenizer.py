"""Unified lightweight tokenizer wrapper supporting HF `tokenizer.json`, tiktoken, and byte mode."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence


class LoopedTokenizer:
    """Unified tokenizer supporting three backends:

    1. ``hf:/path/to/tokenizer.json`` (or any ``*.json`` path) via ``tokenizers.Tokenizer.from_file``.
    2. ``tiktoken`` encoding names (e.g. ``gpt2``, ``cl100k_base``).
    3. ``byte`` (raw UTF-8 bytes 0-255, EOS=256, vocab_size=257).
    """

    def __init__(self, spec: str = "gpt2", vocab_size_override: int | None = None) -> None:
        self.spec = str(spec)
        self._hf = None
        self._tiktoken = None

        if self.spec == "byte":
            self.backend = "byte"
            self.raw_vocab_size = 257
            self.eos_id = 256
            self.pad_id = 256
        elif self.spec.startswith("hf:") or self.spec.lower().endswith(".json"):
            raw_path = self.spec[3:] if self.spec.startswith("hf:") else self.spec
            tok_path = Path(raw_path)
            if not tok_path.is_file():
                raise FileNotFoundError(f"Tokenizer file not found: {tok_path}")

            from tokenizers import Tokenizer

            hf_tok = Tokenizer.from_file(str(tok_path))
            self._hf = hf_tok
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
        else:
            import tiktoken

            enc = tiktoken.get_encoding(self.spec)
            self._tiktoken = enc
            self.backend = "tiktoken"
            self.raw_vocab_size = int(enc.n_vocab)
            self.eos_id = int(enc.eot_token)
            self.pad_id = self.eos_id

        self.vocab_size = int(
            self.raw_vocab_size if vocab_size_override is None else vocab_size_override
        )

    def encode(self, text: str) -> list[int]:
        if self.backend == "byte":
            return list(text.encode("utf-8", errors="ignore"))
        if self.backend == "hf":
            assert self._hf is not None
            return list(self._hf.encode(text, add_special_tokens=False).ids)
        assert self._tiktoken is not None
        return self._tiktoken.encode(text, disallowed_special=())

    def encode_batch(self, texts: Sequence[str]) -> list[list[int]]:
        """Encode a sequence of strings using the backend's fastest native batch path."""
        if not texts:
            return []
        if self.backend == "byte":
            return [list(text.encode("utf-8", errors="ignore")) for text in texts]
        if self.backend == "hf":
            assert self._hf is not None
            return [
                list(enc.ids)
                for enc in self._hf.encode_batch(list(texts), add_special_tokens=False)
            ]
        assert self._tiktoken is not None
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
        """Return the integer token ID for an exact vocabulary token, or ``None`` if absent."""
        if self.backend == "byte":
            return self.eos_id if token == "<|endoftext|>" else None
        if self.backend == "hf":
            assert self._hf is not None
            tid = self._hf.token_to_id(token)
            return int(tid) if tid is not None else None
        assert self._tiktoken is not None
        try:
            return int(self._tiktoken.encode_single_token(token))
        except KeyError:
            return None

    def __repr__(self) -> str:
        return (
            f"LoopedTokenizer(spec={self.spec!r}, backend={self.backend!r}, "
            f"vocab_size={self.vocab_size}, eos_id={self.eos_id})"
        )
