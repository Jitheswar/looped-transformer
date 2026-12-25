"""Truncated BPTT training step with optional depth-uniform auxiliary supervision."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from .config import LoopedTransformerConfig
from .model import PreludeCoreCodaLM
from .sampling import sample_depth_distributed


@dataclass
class TrainStepOutput:
    """Loss breakdown and metadata from a truncated BPTT step."""

    loss: Tensor
    loss_main: Tensor
    loss_aux: Tensor | None
    num_steps: int
    k_bptt: int
    aux_step_idx: int | None
    loss_mtp: Tensor | None = None


def tbptt_forward_and_loss(
    model: PreludeCoreCodaLM,
    input_ids: Tensor,
    labels: Tensor,
    config: LoopedTransformerConfig,
    num_steps: int | None = None,
    aux_step_idx: int | None = None,
    k_bptt: int | None = None,
    init_state: Tensor | None = None,
    generator: torch.Generator | None = None,
    process_group: Any = None,
) -> TrainStepOutput:
    """Run Prelude -> no_grad warmup -> last-k autograd Core -> Coda loss (+ optional aux loss).

    Never defaults to full unrolled BPTT across all `r` iterations.
    """
    k = config.k_bptt if k_bptt is None else k_bptt
    if k < 1:
        raise ValueError(f"k_bptt must be >= 1, got {k}")

    if num_steps is None:
        r, sampled_aux = sample_depth_distributed(
            config=config,
            generator=generator,
            device=input_ids.device,
            process_group=process_group,
        )
        eff_aux_idx = sampled_aux if aux_step_idx is None else aux_step_idx
    else:
        if num_steps < 1:
            raise ValueError(f"num_steps must be >= 1, got {num_steps}")
        r = num_steps
        eff_aux_idx = aux_step_idx

    # Route through model(...) so FSDP/DDP root forward hooks and _lazy_init run cleanly.
    effective_aux = eff_aux_idx if config.aux_depth_loss_weight > 0.0 else None
    use_mtp = config.use_mtp and config.mtp_loss_weight > 0.0 and labels.shape[1] > 1
    mtp_next_tokens = (
        torch.where(labels[:, :-1] >= 0, labels[:, :-1], input_ids[:, 1:]) if use_mtp else None
    )
    out = model(
        input_ids,
        num_steps=r,
        aux_step_idx=effective_aux,
        init_state=init_state,
        generator=generator,
        tbptt_k=k,
        mtp_next_tokens=mtp_next_tokens,
        labels=labels,
    )

    if out.loss_main is not None:
        loss_main = out.loss_main
        loss_aux = out.loss_aux if config.aux_depth_loss_weight > 0.0 else None
        loss_mtp = out.loss_mtp if use_mtp else None
        loss = loss_main
        if loss_aux is not None:
            loss = loss + config.aux_depth_loss_weight * loss_aux
        if loss_mtp is not None:
            loss = loss + config.mtp_loss_weight * loss_mtp
    else:
        logits = out.logits
        vocab_size = logits.shape[-1]
        loss_main = F.cross_entropy(
            logits.reshape(-1, vocab_size),
            labels.reshape(-1),
            ignore_index=-100,
        )

        loss_aux = None
        loss = loss_main
        if config.aux_depth_loss_weight > 0.0 and out.aux_logits is not None:
            loss_aux = F.cross_entropy(
                out.aux_logits.reshape(-1, vocab_size),
                labels.reshape(-1),
                ignore_index=-100,
            )
            loss = loss + config.aux_depth_loss_weight * loss_aux

        loss_mtp = None
        if use_mtp and out.mtp_logits is not None:
            loss_mtp = F.cross_entropy(
                out.mtp_logits.reshape(-1, vocab_size),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )
            loss = loss + config.mtp_loss_weight * loss_mtp

    return TrainStepOutput(
        loss=loss,
        loss_main=loss_main,
        loss_aux=loss_aux,
        num_steps=r,
        k_bptt=k,
        aux_step_idx=effective_aux if loss_aux is not None else None,
        loss_mtp=loss_mtp,
    )
