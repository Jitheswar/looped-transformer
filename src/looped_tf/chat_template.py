"""ChatML template formatting, exact assistant-only loss masking, and sequence packing.

Uses the repository's reserved special tokens:
  - ``<|endoftext|>`` (0): sequence separator / EOS
  - ``<|pad|>``       (1): padding token
  - ``<|im_start|>``  (2): turn start marker
  - ``<|im_end|>``    (3): turn end marker
  - ``<|think|>``     (4): start of optional assistant reasoning trace
  - ``<|/think|>``    (5): end of optional assistant reasoning trace
"""

from __future__ import annotations

import itertools
import weakref
from typing import Any, Iterable, Iterator, Mapping, Sequence

from .tokenizer import LoopedTokenizer

IGNORE_INDEX: int = -100

ENDOFTEXT_TOKEN: str = "<|endoftext|>"
PAD_TOKEN: str = "<|pad|>"
IM_START_TOKEN: str = "<|im_start|>"
IM_END_TOKEN: str = "<|im_end|>"
THINK_START_TOKEN: str = "<|think|>"
THINK_END_TOKEN: str = "<|/think|>"

VALID_ROLES: frozenset[str] = frozenset({"system", "user", "assistant"})

# Per-tokenizer cache of constant ChatML boundary token IDs (weak-keyed to prevent leaks).
_BOUNDARY_CACHE: weakref.WeakKeyDictionary[
    Any, tuple[tuple[int, ...], tuple[int, ...], dict[str, tuple[int, ...]]]
] = weakref.WeakKeyDictionary()


def _get_boundary_tokens(
    tokenizer: LoopedTokenizer,
) -> tuple[tuple[int, ...], tuple[int, ...], dict[str, tuple[int, ...]]]:
    try:
        cached = _BOUNDARY_CACHE.get(tokenizer)
    except TypeError:
        cached = None
    if cached is not None:
        return cached
    end_ids = tuple(tokenizer.encode(IM_END_TOKEN))
    nl_ids = tuple(tokenizer.encode("\n"))
    header_ids = {
        role: tuple(tokenizer.encode(f"{IM_START_TOKEN}{role}\n"))
        for role in ("system", "user", "assistant")
    }
    entry = (end_ids, nl_ids, header_ids)
    try:
        _BOUNDARY_CACHE[tokenizer] = entry
    except TypeError:
        pass
    return entry


def _validate_role(role: Any) -> str:
    if not isinstance(role, str) or role not in VALID_ROLES:
        raise ValueError(
            f"Message role must be one of {sorted(VALID_ROLES)}, got {role!r}"
        )
    return role


def format_assistant_content(content: str, thinking: str | None = None) -> str:
    """Wrap optional reasoning trace in ``<|think|>...<|/think|>`` before final content."""
    if thinking is not None and thinking != "":
        return f"{THINK_START_TOKEN}\n{thinking}\n{THINK_END_TOKEN}\n{content}"
    return content


def _message_body(message: Mapping[str, Any]) -> tuple[str, str]:
    role = _validate_role(message.get("role"))
    content = str(message.get("content", ""))
    if role == "assistant":
        thinking = message.get("thinking")
        thinking_str = str(thinking) if thinking is not None else None
        body = format_assistant_content(content, thinking=thinking_str)
    else:
        body = content
    return role, body


def format_message(message: Mapping[str, Any]) -> str:
    """Format a single ChatML turn as ``<|im_start|>role\\ncontent<|im_end|>\\n``."""
    role, body = _message_body(message)
    return f"{IM_START_TOKEN}{role}\n{body}{IM_END_TOKEN}\n"


def format_chat(
    messages: Sequence[Mapping[str, Any]],
    add_generation_prompt: bool = False,
) -> str:
    """Format a multi-turn conversation into a single ChatML string."""
    parts = [format_message(m) for m in messages]
    if add_generation_prompt:
        parts.append(f"{IM_START_TOKEN}assistant\n")
    return "".join(parts)


def encode_chat_tokens(
    messages: Sequence[Mapping[str, Any]],
    tokenizer: LoopedTokenizer,
) -> tuple[list[int], list[bool]]:
    """Encode a conversation piece-by-piece, returning ``(token_ids, is_assistant_target)``.

    Encoding each boundary segment separately prevents BPE merges across ``<|im_start|>role\\n``,
    response content, ``<|im_end|>``, and trailing ``\\n``. Assistant body tokens (including
    ``<|think|>``, reasoning text, ``<|/think|>``, and final answer) and the closing
    ``<|im_end|>`` token are marked ``True``; everything else is marked ``False``.
    """
    tokens: list[int] = []
    mask: list[bool] = []
    end_ids, nl_ids, header_map = _get_boundary_tokens(tokenizer)
    end_false = [False] * len(end_ids)
    end_true = [True] * len(end_ids)
    nl_false = [False] * len(nl_ids)

    for message in messages:
        role, body = _message_body(message)
        header_ids = header_map[role]
        body_ids = tokenizer.encode(body) if body else []

        tokens.extend(header_ids)
        mask.extend([False] * len(header_ids))

        if role == "assistant":
            tokens.extend(body_ids)
            mask.extend([True] * len(body_ids))
            tokens.extend(end_ids)
            mask.extend(end_true)
        else:
            tokens.extend(body_ids)
            mask.extend([False] * len(body_ids))
            tokens.extend(end_ids)
            mask.extend(end_false)

        tokens.extend(nl_ids)
        mask.extend(nl_false)

    return tokens, mask


def _encode_chat_tokens_batch(
    conversations: Sequence[Sequence[Mapping[str, Any]]],
    tokenizer: LoopedTokenizer,
) -> list[tuple[list[int], list[bool]]]:
    """Encode a batch of conversations using native ``encode_batch`` when available."""
    end_ids, nl_ids, header_map = _get_boundary_tokens(tokenizer)
    end_false = [False] * len(end_ids)
    end_true = [True] * len(end_ids)
    nl_false = [False] * len(nl_ids)

    all_bodies: list[str] = []
    parsed_convs: list[list[tuple[str, int]]] = []
    for messages in conversations:
        items: list[tuple[str, int]] = []
        for message in messages:
            role, body = _message_body(message)
            if body:
                items.append((role, len(all_bodies)))
                all_bodies.append(body)
            else:
                items.append((role, -1))
        parsed_convs.append(items)

    if all_bodies:
        batch_fn = getattr(tokenizer, "encode_batch", None)
        if batch_fn is not None:
            encoded_bodies = batch_fn(all_bodies)
        else:
            encoded_bodies = [tokenizer.encode(b) for b in all_bodies]
    else:
        encoded_bodies = []

    results: list[tuple[list[int], list[bool]]] = []
    for items in parsed_convs:
        tokens: list[int] = []
        mask: list[bool] = []
        for role, body_idx in items:
            header_ids = header_map[role]
            body_ids = encoded_bodies[body_idx] if body_idx >= 0 else ()
            tokens.extend(header_ids)
            mask.extend([False] * len(header_ids))
            if role == "assistant":
                if body_ids:
                    tokens.extend(body_ids)
                    mask.extend([True] * len(body_ids))
                tokens.extend(end_ids)
                mask.extend(end_true)
            else:
                if body_ids:
                    tokens.extend(body_ids)
                    mask.extend([False] * len(body_ids))
                tokens.extend(end_ids)
                mask.extend(end_false)
            tokens.extend(nl_ids)
            mask.extend(nl_false)
        results.append((tokens, mask))
    return results


def encode_chat_prompt(
    messages: Sequence[Mapping[str, Any]],
    tokenizer: LoopedTokenizer,
    add_generation_prompt: bool = True,
) -> list[int]:
    """Encode chat history using the exact same turn-by-turn tokenization as SFT training."""
    tokens, _ = encode_chat_tokens(messages, tokenizer)
    if add_generation_prompt:
        tokens.extend(tokenizer.encode(f"{IM_START_TOKEN}assistant\n"))
    return tokens


def _shift_and_pad(
    tokens: list[int],
    mask: list[bool],
    pad_id: int,
    seq_len: int | None = None,
    pad_to_seq_len: bool = False,
) -> tuple[list[int], list[int]]:
    if len(tokens) < 2:
        input_ids: list[int] = []
        labels: list[int] = []
    else:
        input_ids = tokens[:-1]
        labels = [
            tokens[i + 1] if mask[i + 1] else IGNORE_INDEX
            for i in range(len(tokens) - 1)
        ]

    if seq_len is not None:
        if seq_len < 1:
            raise ValueError(f"seq_len must be >= 1, got {seq_len}")
        if len(input_ids) > seq_len:
            input_ids = input_ids[:seq_len]
            labels = labels[:seq_len]
        elif pad_to_seq_len and len(input_ids) < seq_len:
            pad_count = seq_len - len(input_ids)
            input_ids = input_ids + [pad_id] * pad_count
            labels = labels + [IGNORE_INDEX] * pad_count

    return input_ids, labels


def encode_chat_example(
    messages: Sequence[Mapping[str, Any]],
    tokenizer: LoopedTokenizer,
    seq_len: int | None = None,
    pad_to_seq_len: bool = False,
) -> tuple[list[int], list[int]]:
    """Return pre-shifted ``(input_ids, labels)`` with assistant-only loss masking.

    Matches ``PreludeCoreCodaLM``, which expects ``labels[t]`` to be the target token
    for ``input_ids[t]`` (i.e. already shifted by 1). All system, user, assistant header,
    trailing newline, and padding positions are assigned ``IGNORE_INDEX = -100``.
    """
    tokens, mask = encode_chat_tokens(messages, tokenizer)
    return _shift_and_pad(
        tokens,
        mask,
        pad_id=tokenizer.pad_id,
        seq_len=seq_len,
        pad_to_seq_len=pad_to_seq_len,
    )


def pack_chat_examples(
    conversations: Iterable[Sequence[Mapping[str, Any]]],
    tokenizer: LoopedTokenizer,
    seq_len: int,
    drop_last: bool = False,
    skip_empty_loss: bool = True,
    encode_chunk_size: int = 64,
) -> Iterator[tuple[list[int], list[int]]]:
    """Pack multiple conversations into fixed-length ``seq_len`` chunks separated by ``<|endoftext|>``.

    Separator ``<|endoftext|>`` tokens are always masked (``IGNORE_INDEX``) so loss never
    leaks across conversation boundaries. Uses stride ``seq_len`` over ``(seq_len + 1)`` windows
    so every target token is predicted at most once and zero tokens are dropped between chunks.
    """
    if seq_len < 1:
        raise ValueError(f"seq_len must be >= 1, got {seq_len}")
    if encode_chunk_size < 1:
        raise ValueError(f"encode_chunk_size must be >= 1, got {encode_chunk_size}")

    tok_buf: list[int] = []
    mask_buf: list[bool] = []
    pos = 0
    eos_id = tokenizer.eos_id
    pad_id = tokenizer.pad_id
    window = seq_len + 1
    compact_threshold = max(4096, window * 2)
    conv_iter = iter(conversations)

    while True:
        # Drain any full packed windows already buffered before pulling more conversations.
        while len(tok_buf) - pos >= window:
            start = pos
            mid = start + seq_len
            end = start + window
            pos = mid

            if skip_empty_loss and not any(mask_buf[start + 1 : end]):
                continue
            input_ids = tok_buf[start:mid]
            labels = [
                tok if is_tgt else IGNORE_INDEX
                for tok, is_tgt in zip(tok_buf[start + 1 : end], mask_buf[start + 1 : end])
            ]
            yield input_ids, labels

        if pos >= compact_threshold:
            del tok_buf[:pos]
            del mask_buf[:pos]
            pos = 0

        chunk = list(itertools.islice(conv_iter, encode_chunk_size))
        if not chunk:
            break
        for conv_tokens, conv_mask in _encode_chat_tokens_batch(chunk, tokenizer):
            if not conv_tokens:
                continue
            tok_buf.extend(conv_tokens)
            mask_buf.extend(conv_mask)
            tok_buf.append(eos_id)
            mask_buf.append(False)

    remaining = len(tok_buf) - pos
    if not drop_last and remaining >= 2:
        input_ids, labels = _shift_and_pad(
            tok_buf[pos:],
            mask_buf[pos:],
            pad_id=pad_id,
            seq_len=seq_len,
            pad_to_seq_len=True,
        )
        if not (skip_empty_loss and all(lbl == IGNORE_INDEX for lbl in labels)):
            yield input_ids, labels
