"""Deterministic synthetic multi-hop reasoning task generators (compact vocab <= 256).

Zero external dependencies beyond Python stdlib and PyTorch.

Tasks:
1. PointerChasingGenerator (Primary):
   Random derangement of N nodes serialized as edges `u -> v`, followed by
   `START u HOPS [HOP * k] ANS` and target `v_k`.
2. ModularChainGenerator (Secondary):
   Sequential composition of k non-commuting bijective operations over Z_16:
   `INIT x_0 ; op_1 ... op_k ANS` and target `x_k`.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import torch
from torch import Tensor

VOCAB_SIZE = 256

# Special tokens
PAD_ID = 0
BOS_ID = 1
ARROW_ID = 2
START_ID = 3
HOPS_ID = 4
HOP_ID = 5
ANS_ID = 6
INIT_ID = 7
SEP_ID = 8

# Node / value tokens: 16 .. 143 (supports up to 128 nodes and Z_16 values 16..31)
NODE_OFFSET = 16
MAX_NODES = 128

# Non-commuting bijective Z_16 operation tokens: 144 .. 180 (37 ops total)
OP_OFFSET = 144
_ADD_CONSTS = tuple(range(1, 16))  # 15 ops: (x + c) % 16
_XOR_CONSTS = tuple(range(1, 16))  # 15 ops: x ^ c
_MUL_CONSTS = (3, 5, 7, 9, 11, 13, 15)  # 7 odd multipliers mod 16

ADD_OP_IDS = tuple(OP_OFFSET + i for i in range(len(_ADD_CONSTS)))
XOR_OP_IDS = tuple(OP_OFFSET + len(_ADD_CONSTS) + i for i in range(len(_XOR_CONSTS)))
MUL_OP_IDS = tuple(
    OP_OFFSET + len(_ADD_CONSTS) + len(_XOR_CONSTS) + i for i in range(len(_MUL_CONSTS))
)
ALL_OP_IDS = ADD_OP_IDS + XOR_OP_IDS + MUL_OP_IDS
# Compact 8-op non-commuting bijective subset over Z_16 (128 state-op pairs vs 592)
COMPACT_OP_IDS = (
    ADD_OP_IDS[0],
    ADD_OP_IDS[2],
    ADD_OP_IDS[4],
    ADD_OP_IDS[6],
    XOR_OP_IDS[0],
    XOR_OP_IDS[2],
    MUL_OP_IDS[0],
    MUL_OP_IDS[1],
)

VALID_LOSS_MODES = frozenset({"answer_only", "trace", "full"})
IGNORE_INDEX = -100


def apply_op(x: int, op_id: int, modulus: int = 16) -> int:
    """Apply a bijective Z_16 operation token to integer state `x`."""
    if not (0 <= x < modulus):
        raise ValueError(f"State x={x} out of range [0, {modulus})")
    rel = op_id - OP_OFFSET
    n_add = len(_ADD_CONSTS)
    n_xor = len(_XOR_CONSTS)
    n_mul = len(_MUL_CONSTS)
    if 0 <= rel < n_add:
        return (x + _ADD_CONSTS[rel]) % modulus
    if n_add <= rel < n_add + n_xor:
        return (x ^ _XOR_CONSTS[rel - n_add]) % modulus
    if n_add + n_xor <= rel < n_add + n_xor + n_mul:
        return (x * _MUL_CONSTS[rel - n_add - n_xor]) % modulus
    raise ValueError(f"Unknown op_id={op_id}")


def describe_op(op_id: int) -> str:
    """Human-readable label for a Z_16 operation token ID."""
    rel = op_id - OP_OFFSET
    n_add = len(_ADD_CONSTS)
    n_xor = len(_XOR_CONSTS)
    n_mul = len(_MUL_CONSTS)
    if 0 <= rel < n_add:
        return f"ADD_{_ADD_CONSTS[rel]}"
    if n_add <= rel < n_add + n_xor:
        return f"XOR_{_XOR_CONSTS[rel - n_add]}"
    if n_add + n_xor <= rel < n_add + n_xor + n_mul:
        return f"MUL_{_MUL_CONSTS[rel - n_add - n_xor]}"
    raise ValueError(f"Unknown op_id={op_id}")


@dataclass
class SyntheticBatch:
    """Batched synthetic reasoning prompts with exact answer positions and masks."""

    input_ids: Tensor  # [B, T] long, right-padded with PAD_ID
    labels: Tensor  # [B, T] long, IGNORE_INDEX on masked/pad positions
    answer_positions: Tensor  # [B] long, index of ANS_ID per row
    answer_targets: Tensor  # [B] long, ground-truth token ID at answer_positions
    hops: Tensor  # [B] long, hop count k per row
    prefix_lengths: Tensor  # [B] long, static prefix length before query/op chain

    def to(self, device: torch.device | str) -> SyntheticBatch:
        return SyntheticBatch(
            input_ids=self.input_ids.to(device),
            labels=self.labels.to(device),
            answer_positions=self.answer_positions.to(device),
            answer_targets=self.answer_targets.to(device),
            hops=self.hops.to(device),
            prefix_lengths=self.prefix_lengths.to(device),
        )


def _sample_derangement(n: int, rng: random.Random) -> list[int]:
    """Sample a uniform random derangement (permutation with zero fixed points).

    Avoids self-loops AND avoids Sattolo's single-cycle shortcut `f^N(u) == u`.
    """
    if n < 2:
        raise ValueError(f"Derangement requires n >= 2, got {n}")
    perm = list(range(n))
    while True:
        rng.shuffle(perm)
        if all(perm[i] != i for i in range(n)):
            return perm


class PointerChasingGenerator:
    """k-hop pointer chasing over random derangements of N nodes."""

    def __init__(self, num_nodes: int = 32, loss_mode: str = "answer_only") -> None:
        if not (2 <= num_nodes <= MAX_NODES):
            raise ValueError(f"num_nodes must be in [2, {MAX_NODES}], got {num_nodes}")
        if loss_mode not in VALID_LOSS_MODES:
            raise ValueError(f"loss_mode must be one of {sorted(VALID_LOSS_MODES)}, got {loss_mode!r}")
        self.num_nodes = num_nodes
        self.loss_mode = loss_mode
        self.vocab_size = VOCAB_SIZE
        self.prefix_len = 3 * num_nodes

    def sequence_length(self, k: int) -> int:
        return self.prefix_len + 4 + k

    def generate_sample(
        self,
        k: int,
        rng: random.Random,
    ) -> tuple[list[int], list[int], int, int, int, list[int]]:
        """Generate one sample.

        Returns `(input_ids, labels, answer_pos, answer_target, prefix_len, trajectory)`.
        `trajectory` holds `[v_0, v_1, ..., v_k]` as raw node indices in `[0, num_nodes)`.
        """
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        n = self.num_nodes
        perm = _sample_derangement(n, rng)
        order = list(range(n))
        rng.shuffle(order)

        seq: list[int] = []
        for u in order:
            seq.append(NODE_OFFSET + u)
            seq.append(ARROW_ID)
            seq.append(NODE_OFFSET + perm[u])

        start_u = rng.randrange(n)
        trajectory = [start_u]
        curr = start_u
        for _ in range(k):
            curr = perm[curr]
            trajectory.append(curr)

        seq.append(START_ID)
        seq.append(NODE_OFFSET + start_u)
        seq.append(HOPS_ID)
        seq.extend([HOP_ID] * k)
        seq.append(ANS_ID)

        seq_len = len(seq)
        answer_pos = seq_len - 1
        answer_target = NODE_OFFSET + trajectory[-1]

        labels = [IGNORE_INDEX] * seq_len
        if self.loss_mode == "answer_only":
            labels[answer_pos] = answer_target
        elif self.loss_mode == "trace":
            hop_start = self.prefix_len + 3
            for t in range(1, k + 1):
                labels[hop_start + (t - 1)] = NODE_OFFSET + trajectory[t]
            labels[answer_pos] = answer_target
        else:  # "full"
            for i in range(seq_len - 1):
                labels[i] = seq[i + 1]
            labels[answer_pos] = answer_target

        return seq, labels, answer_pos, answer_target, self.prefix_len, trajectory

    def sample_batch(
        self,
        batch_size: int,
        k_min: int,
        k_max: int,
        rng: random.Random,
        max_len: int | None = None,
        device: torch.device | str | None = None,
    ) -> SyntheticBatch:
        """Sample a right-padded batch with uniform `hops ~ Uniform[k_min, k_max]`."""
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if k_min < 1 or k_max < k_min:
            raise ValueError(f"Invalid hop bounds k_min={k_min}, k_max={k_max}")

        pad_len = self.sequence_length(k_max) if max_len is None else max_len
        min_needed = self.sequence_length(k_max)
        if pad_len < min_needed:
            raise ValueError(f"max_len={pad_len} < required length {min_needed} for k_max={k_max}")

        inp = torch.full((batch_size, pad_len), PAD_ID, dtype=torch.long)
        lbl = torch.full((batch_size, pad_len), IGNORE_INDEX, dtype=torch.long)
        ans_pos = torch.empty((batch_size,), dtype=torch.long)
        ans_tgt = torch.empty((batch_size,), dtype=torch.long)
        hops_t = torch.empty((batch_size,), dtype=torch.long)
        pre_t = torch.empty((batch_size,), dtype=torch.long)

        for i in range(batch_size):
            k = rng.randint(k_min, k_max)
            seq, labels, a_pos, a_tgt, p_len, _ = self.generate_sample(k, rng)
            length = len(seq)
            inp[i, :length] = torch.tensor(seq, dtype=torch.long)
            lbl[i, :length] = torch.tensor(labels, dtype=torch.long)
            ans_pos[i] = a_pos
            ans_tgt[i] = a_tgt
            hops_t[i] = k
            pre_t[i] = p_len

        batch = SyntheticBatch(
            input_ids=inp,
            labels=lbl,
            answer_positions=ans_pos,
            answer_targets=ans_tgt,
            hops=hops_t,
            prefix_lengths=pre_t,
        )
        return batch.to(device) if device is not None else batch

    def make_eval_dataset(
        self,
        k: int,
        num_samples: int,
        seed: int,
        device: torch.device | str | None = None,
    ) -> SyntheticBatch:
        """Build a deterministic fixed-`k` evaluation dataset (no padding needed)."""
        rng = random.Random(seed)
        return self.sample_batch(
            batch_size=num_samples,
            k_min=k,
            k_max=k,
            rng=rng,
            max_len=self.sequence_length(k),
            device=device,
        )

    def sample_induction_warmup_batch(
        self,
        batch_size: int,
        n_active_nodes: int,
        rng: random.Random,
        max_queries: int = 16,
        device: torch.device | str | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Sample a 1-hop associative-recall batch on `n_active_nodes` using exact edge format.

        Generates `[u, ->, v] * n_active_nodes` followed by `min(n_active_nodes, max_queries)`
        1-hop queries `[START, u, HOPS, HOP, ANS]`, supervising both `HOP` and `ANS` with `perm[u]`.
        """
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if not (2 <= n_active_nodes <= MAX_NODES):
            raise ValueError(
                f"n_active_nodes must be in [2, {MAX_NODES}], got {n_active_nodes}"
            )
        if max_queries < 1:
            raise ValueError(f"max_queries must be >= 1, got {max_queries}")

        n_q = min(n_active_nodes, max_queries)
        seq_len = 3 * n_active_nodes + 5 * n_q
        inp = torch.full((batch_size, seq_len), PAD_ID, dtype=torch.long)
        lbl = torch.full((batch_size, seq_len), IGNORE_INDEX, dtype=torch.long)

        for i in range(batch_size):
            perm = _sample_derangement(n_active_nodes, rng)
            order = list(range(n_active_nodes))
            rng.shuffle(order)
            seq: list[int] = []
            for u in order:
                seq.extend([NODE_OFFSET + u, ARROW_ID, NODE_OFFSET + perm[u]])
            labels = [IGNORE_INDEX] * len(seq)
            qs = rng.sample(range(n_active_nodes), n_q)
            for u in qs:
                v1 = NODE_OFFSET + perm[u]
                seq.extend([START_ID, NODE_OFFSET + u, HOPS_ID, HOP_ID, ANS_ID])
                labels.extend([IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, v1, v1])
            inp[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            lbl[i, : len(seq)] = torch.tensor(labels, dtype=torch.long)

        if device is not None:
            return inp.to(device), lbl.to(device)
        return inp, lbl


class ModularChainGenerator:
    """Sequential state-tracking over Z_16 with non-commuting bijective ops."""

    def __init__(
        self,
        modulus: int = 16,
        loss_mode: str = "answer_only",
        op_ids: tuple[int, ...] = COMPACT_OP_IDS,
    ) -> None:
        if modulus != 16:
            raise ValueError(f"Only modulus=16 is supported with the bijective op table, got {modulus}")
        if loss_mode not in VALID_LOSS_MODES:
            raise ValueError(f"loss_mode must be one of {sorted(VALID_LOSS_MODES)}, got {loss_mode!r}")
        if len(op_ids) < 2:
            raise ValueError(f"op_ids must contain at least 2 operations, got {len(op_ids)}")
        self.modulus = modulus
        self.loss_mode = loss_mode
        self.op_ids = tuple(op_ids)
        self.vocab_size = VOCAB_SIZE
        self.prefix_len = 3

    def sequence_length(self, k: int) -> int:
        return self.prefix_len + 1 + k

    def generate_sample(
        self,
        k: int,
        rng: random.Random,
    ) -> tuple[list[int], list[int], int, int, int, list[int]]:
        """Generate one sample.

        Returns `(input_ids, labels, answer_pos, answer_target, prefix_len, trajectory)`.
        `trajectory` holds `[x_0, x_1, ..., x_k]` in `[0, 16)`.
        """
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        x = rng.randrange(self.modulus)
        trajectory = [x]
        ops: list[int] = []
        for _ in range(k):
            op_id = rng.choice(self.op_ids)
            ops.append(op_id)
            x = apply_op(x, op_id, modulus=self.modulus)
            trajectory.append(x)

        seq = [INIT_ID, NODE_OFFSET + trajectory[0], SEP_ID]
        seq.extend(ops)
        seq.append(ANS_ID)

        seq_len = len(seq)
        answer_pos = seq_len - 1
        answer_target = NODE_OFFSET + trajectory[-1]

        labels = [IGNORE_INDEX] * seq_len
        if self.loss_mode == "answer_only":
            labels[answer_pos] = answer_target
        elif self.loss_mode == "trace":
            op_start = self.prefix_len
            for t in range(1, k + 1):
                labels[op_start + (t - 1)] = NODE_OFFSET + trajectory[t]
            labels[answer_pos] = answer_target
        else:  # "full"
            for i in range(seq_len - 1):
                labels[i] = seq[i + 1]
            labels[answer_pos] = answer_target

        return seq, labels, answer_pos, answer_target, self.prefix_len, trajectory

    def sample_batch(
        self,
        batch_size: int,
        k_min: int,
        k_max: int,
        rng: random.Random,
        max_len: int | None = None,
        device: torch.device | str | None = None,
    ) -> SyntheticBatch:
        """Sample a right-padded batch with uniform `hops ~ Uniform[k_min, k_max]`."""
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if k_min < 1 or k_max < k_min:
            raise ValueError(f"Invalid hop bounds k_min={k_min}, k_max={k_max}")

        pad_len = self.sequence_length(k_max) if max_len is None else max_len
        min_needed = self.sequence_length(k_max)
        if pad_len < min_needed:
            raise ValueError(f"max_len={pad_len} < required length {min_needed} for k_max={k_max}")

        inp = torch.full((batch_size, pad_len), PAD_ID, dtype=torch.long)
        lbl = torch.full((batch_size, pad_len), IGNORE_INDEX, dtype=torch.long)
        ans_pos = torch.empty((batch_size,), dtype=torch.long)
        ans_tgt = torch.empty((batch_size,), dtype=torch.long)
        hops_t = torch.empty((batch_size,), dtype=torch.long)
        pre_t = torch.empty((batch_size,), dtype=torch.long)

        for i in range(batch_size):
            k = rng.randint(k_min, k_max)
            seq, labels, a_pos, a_tgt, p_len, _ = self.generate_sample(k, rng)
            length = len(seq)
            inp[i, :length] = torch.tensor(seq, dtype=torch.long)
            lbl[i, :length] = torch.tensor(labels, dtype=torch.long)
            ans_pos[i] = a_pos
            ans_tgt[i] = a_tgt
            hops_t[i] = k
            pre_t[i] = p_len

        batch = SyntheticBatch(
            input_ids=inp,
            labels=lbl,
            answer_positions=ans_pos,
            answer_targets=ans_tgt,
            hops=hops_t,
            prefix_lengths=pre_t,
        )
        return batch.to(device) if device is not None else batch

    def make_eval_dataset(
        self,
        k: int,
        num_samples: int,
        seed: int,
        device: torch.device | str | None = None,
    ) -> SyntheticBatch:
        """Build a deterministic fixed-`k` evaluation dataset (no padding needed)."""
        rng = random.Random(seed)
        return self.sample_batch(
            batch_size=num_samples,
            k_min=k,
            k_max=k,
            rng=rng,
            max_len=self.sequence_length(k),
            device=device,
        )


def make_task_generator(
    task: str,
    num_nodes: int = 32,
    loss_mode: str = "answer_only",
) -> PointerChasingGenerator | ModularChainGenerator:
    """Factory returning the requested synthetic reasoning generator."""
    if task == "pointer":
        return PointerChasingGenerator(num_nodes=num_nodes, loss_mode=loss_mode)
    if task == "modular":
        return ModularChainGenerator(modulus=16, loss_mode=loss_mode)
    raise ValueError(f"Unknown task {task!r}; expected 'pointer' or 'modular'")
