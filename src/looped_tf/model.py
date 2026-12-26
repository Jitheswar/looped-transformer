"""Prelude-Core-Coda Looped Transformer language model."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False
from torch import Tensor
from torch.utils.checkpoint import checkpoint as activation_checkpoint

from .attention import RotaryEmbedding
from .blocks import TransformerBlock
from .config import LoopedTransformerConfig
from .norms import RMSNorm
from .stateloop import StateLoopCell

if TYPE_CHECKING:
    from .kv_cache import BaseLoopedKVCache


@dataclass
class ModelOutput:
    """Forward output container for PreludeCoreCodaLM."""

    logits: Tensor
    final_state: Tensor
    aux_logits: Tensor | None = None
    mtp_logits: Tensor | None = None
    trajectory: list[Tensor] | None = None
    num_steps: int = 0
    loss_main: Tensor | None = None
    loss_aux: Tensor | None = None
    loss_mtp: Tensor | None = None


if _HAS_TRITON:

    @triton.jit
    def _ce_inplace_fwd_bwd_kernel(
        logits_ptr,
        labels_ptr,
        losses_ptr,
        stride_row,
        V: tl.constexpr,
        ignore_index: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        WRITE_GRAD: tl.constexpr,
    ):
        row_idx = tl.program_id(0)
        row_ptr = logits_ptr + row_idx * stride_row
        target = tl.load(labels_ptr + row_idx).to(tl.int64)
        out_dtype = logits_ptr.dtype.element_ty

        if target == ignore_index:
            tl.store(losses_ptr + row_idx, 0.0)
            if WRITE_GRAD:
                zero_block = tl.zeros([BLOCK_SIZE], dtype=out_dtype)
                for off in range(0, V, BLOCK_SIZE):
                    cols = off + tl.arange(0, BLOCK_SIZE)
                    tl.store(row_ptr + cols, zero_block, mask=cols < V)
            return

        m = -float("inf")
        d = 0.0
        for off in range(0, V, BLOCK_SIZE):
            cols = off + tl.arange(0, BLOCK_SIZE)
            x = tl.load(row_ptr + cols, mask=cols < V, other=-float("inf")).to(tl.float32)
            m_new = tl.maximum(m, tl.max(x, axis=0))
            d = d * tl.exp(m - m_new) + tl.sum(tl.exp(x - m_new), axis=0)
            m = m_new

        target_val = tl.load(row_ptr + target).to(tl.float32)
        tl.store(losses_ptr + row_idx, (m + tl.log(d)) - target_val)

        if WRITE_GRAD:
            inv_d = 1.0 / d
            for off in range(0, V, BLOCK_SIZE):
                cols = off + tl.arange(0, BLOCK_SIZE)
                mask = cols < V
                x = tl.load(row_ptr + cols, mask=mask, other=-float("inf")).to(tl.float32)
                p = tl.exp(x - m) * inv_d
                p = tl.where(cols.to(tl.int64) == target, p - 1.0, p)
                tl.store(row_ptr + cols, p.to(out_dtype), mask=mask)


class _ChunkedLinearCrossEntropyFn(torch.autograd.Function):
    """Zero-recompute chunked linear projection + fused in-place Triton cross-entropy.

    Computes loss and exact gradients (d_hidden, d_weight) chunk-by-chunk during
    forward, overwriting chunk logits in-place with d_logits and saving only
    (grad_h, grad_w) for backward (safe under FSDP FULL_SHARD resharding).
    Falls back to pure PyTorch on CPU or when Triton is unavailable.
    """

    @staticmethod
    def forward(
        ctx,
        hidden: Tensor,
        weight: Tensor,
        labels: Tensor,
        chunk_size: int = 1024,
        ignore_index: int = -100,
    ) -> Tensor:
        orig_h_dtype = hidden.dtype
        orig_w_dtype = weight.dtype
        dev = hidden.device
        dev_type = dev.type
        compute_dtype = (
            torch.get_autocast_dtype(dev_type)
            if torch.is_autocast_enabled(dev_type)
            else orig_h_dtype
        )

        h_2d = hidden.reshape(-1, hidden.shape[-1])
        y_1d = labels.reshape(-1).contiguous()
        n_tokens, d_model = h_2d.shape
        vocab_size = weight.shape[0]

        need_gh = bool(ctx.needs_input_grad[0])
        need_gw = bool(ctx.needs_input_grad[1])
        need_grad = need_gh or need_gw

        if n_tokens == 0:
            ctx.has_gh = need_gh
            ctx.has_gw = need_gw
            ctx.h_shape = hidden.shape
            if need_grad:
                ctx.save_for_backward(
                    torch.zeros((0, d_model), device=dev, dtype=orig_h_dtype)
                    if need_gh
                    else torch.empty(0, device=dev),
                    torch.zeros((vocab_size, d_model), device=dev, dtype=orig_w_dtype)
                    if need_gw
                    else torch.empty(0, device=dev),
                )
            return torch.zeros((), device=dev, dtype=torch.float32)

        w_c = weight if weight.dtype == compute_dtype else weight.to(compute_dtype)

        valid_mask_all = y_1d != ignore_index
        valid_count_f = valid_mask_all.sum().to(torch.float32)
        inv_n = torch.where(
            valid_count_f > 0, valid_count_f.reciprocal(), torch.zeros_like(valid_count_f)
        )

        use_triton = _HAS_TRITON and hidden.is_cuda
        block_size = min(4096, triton.next_power_of_2(vocab_size)) if use_triton else 0

        loss_sum = torch.zeros((), device=dev, dtype=torch.float32)
        grad_h = (
            torch.empty((n_tokens, d_model), device=dev, dtype=orig_h_dtype)
            if need_gh
            else None
        )
        grad_w_c: Tensor | None = None
        accum_triton_gw_fp32 = (
            use_triton
            and need_gw
            and n_tokens > chunk_size
            and compute_dtype != torch.float32
        )
        grad_w_f: Tensor | None = (
            torch.zeros((vocab_size, d_model), device=dev, dtype=torch.float32)
            if (need_gw and not use_triton)
            else None
        )

        for start in range(0, n_tokens, chunk_size):
            end = min(start + chunk_size, n_tokens)
            c_len = end - start
            h_c = h_2d[start:end]
            h_c_comp = h_c if h_c.dtype == compute_dtype else h_c.to(compute_dtype)
            y_c = y_1d[start:end]

            if use_triton:
                logits_c = F.linear(h_c_comp, w_c).contiguous()
                nll_c = torch.empty((c_len,), device=dev, dtype=torch.float32)
                _ce_inplace_fwd_bwd_kernel[(c_len,)](
                    logits_c,
                    y_c,
                    nll_c,
                    logits_c.stride(0),
                    V=vocab_size,
                    ignore_index=ignore_index,
                    BLOCK_SIZE=block_size,
                    WRITE_GRAD=need_grad,
                    num_warps=8,
                )
                loss_sum = loss_sum + nll_c.sum()
                if need_grad:
                    dl_c = logits_c
                    if need_gh and grad_h is not None:
                        grad_h[start:end] = (dl_c @ w_c).to(orig_h_dtype)
                    if need_gw:
                        if accum_triton_gw_fp32:
                            chunk_gw = dl_c.T @ h_c_comp
                            if grad_w_f is None:
                                grad_w_f = chunk_gw.float()
                            else:
                                grad_w_f.add_(chunk_gw)
                            del chunk_gw
                        elif grad_w_c is None:
                            grad_w_c = dl_c.T @ h_c_comp
                        else:
                            grad_w_c.addmm_(dl_c.T, h_c_comp)
                del logits_c, nll_c
            else:
                vm_c = valid_mask_all[start:end]
                vm_f = vm_c.to(torch.float32)
                y_safe = y_c.masked_fill(~vm_c, 0)
                logits_f = F.linear(h_c_comp, w_c).float()
                log_p_c = F.log_softmax(logits_f, dim=-1)
                del logits_f
                nll_c = -log_p_c.gather(-1, y_safe.unsqueeze(-1)).squeeze(-1)
                loss_sum = loss_sum + (nll_c * vm_f).sum()

                if need_grad:
                    p_c = log_p_c.exp_()
                    p_c.scatter_add_(
                        -1,
                        y_safe.unsqueeze(-1),
                        -torch.ones((c_len, 1), device=dev, dtype=torch.float32),
                    )
                    p_c.mul_(vm_f.unsqueeze(-1))
                    dl_c = p_c.to(compute_dtype)
                    del p_c
                    if need_gh and grad_h is not None:
                        grad_h[start:end] = (dl_c @ w_c).to(orig_h_dtype)
                    if need_gw and grad_w_f is not None:
                        grad_w_f.add_((dl_c.T @ h_c_comp).float())
                    del dl_c
                else:
                    del log_p_c

        loss = loss_sum * inv_n
        if need_grad:
            if grad_h is not None:
                grad_h.mul_(inv_n.to(orig_h_dtype))
            if need_gw:
                if grad_w_f is not None:
                    grad_w = grad_w_f.mul_(inv_n).to(orig_w_dtype)
                    del grad_w_f
                else:
                    assert grad_w_c is not None
                    grad_w = grad_w_c.to(orig_w_dtype)
                    grad_w.mul_(inv_n.to(orig_w_dtype))
                    del grad_w_c
            else:
                grad_w = None
            ctx.save_for_backward(
                grad_h if grad_h is not None else torch.empty(0, device=dev),
                grad_w if grad_w is not None else torch.empty(0, device=dev),
            )
            ctx.h_shape = hidden.shape
            ctx.has_gh = need_gh
            ctx.has_gw = need_gw
        else:
            ctx.has_gh = False
            ctx.has_gw = False
        return loss

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        if not (ctx.has_gh or ctx.has_gw):
            return None, None, None, None, None
        grad_h, grad_w = ctx.saved_tensors
        out_gh = (grad_h * grad_output.to(grad_h.dtype)).reshape(ctx.h_shape) if ctx.has_gh else None
        out_gw = (grad_w * grad_output.to(grad_w.dtype)) if ctx.has_gw else None
        return out_gh, out_gw, None, None, None


def chunked_linear_cross_entropy(
    hidden: Tensor,
    weight: Tensor,
    labels: Tensor,
    chunk_size: int = 1024,
    ignore_index: int = -100,
) -> Tensor:
    """Compute cross-entropy over `hidden @ weight.T` without materializing full logits."""
    return _ChunkedLinearCrossEntropyFn.apply(hidden, weight, labels, chunk_size, ignore_index)


class MTPHead(nn.Module):
    """DeepSeek-V3 sequential D=1 Multi-Token Prediction head (shares tok_emb/final_norm/lm_head)."""

    def __init__(self, config: LoopedTransformerConfig) -> None:
        super().__init__()
        d = config.d_model
        self.norm_h = RMSNorm(d, eps=config.rms_norm_eps)
        self.norm_e = RMSNorm(d, eps=config.rms_norm_eps)
        self.proj = nn.Linear(2 * d, d, bias=False)
        self.block = TransformerBlock(config, sandwich_norm=False)

    def forward(
        self,
        h_prev: Tensor,
        e_next: Tensor,
        rope: RotaryEmbedding,
        position_ids: Tensor | None = None,
        attn_mask: Tensor | None = None,
    ) -> Tensor:
        if position_ids is not None and not torch.compiler.is_compiling():
            rope.ensure_capacity(h_prev.shape[1], h_prev.device, position_ids=position_ids)
        fused = self.proj(torch.cat([self.norm_h(h_prev), self.norm_e(e_next)], dim=-1))
        # Lossless widening under autocast(bf16) so mtp_head.block matches Prelude/Coda input dtype
        # and avoids an extra torch.compile specialization on TransformerBlock.forward.
        if fused.dtype != h_prev.dtype:
            fused = fused.to(h_prev.dtype)
        return self.block(fused, rope=rope, position_ids=position_ids, attn_mask=attn_mask)


class LoopConditioner(nn.Module):
    """Zero-initialized low-rank conditioning on loop index `i` (1-indexed) and budget `R`.

    Features are a precomputed non-persistent table `[r_max + 1, r_max + 1, F]` of sinusoidal
    encodings of `i` and `R` plus `i / R` and log-scaled `i`, `R`. Indexing it with Python
    ints in eager mode adds no host sync and no Dynamo guards. `up` is zero-initialized, so the
    conditioned model is exactly the unconditioned model at step 0.
    """

    def __init__(self, config: LoopedTransformerConfig) -> None:
        super().__init__()
        self.r_max = int(config.r_max)
        n_freq = int(config.loop_cond_num_freqs)
        self.feat_dim = 4 * n_freq + 3
        idx = torch.arange(self.r_max + 1, dtype=torch.float64)
        max_period = 4.0 * max(2, self.r_max)
        periods = torch.logspace(
            math.log10(2.0), math.log10(max_period), n_freq, dtype=torch.float64
        )
        omega = 2.0 * math.pi / periods

        def _enc(x: Tensor) -> Tensor:
            ang = x[:, None] * omega[None, :]
            return torch.cat([ang.sin(), ang.cos()], dim=-1)

        enc = _enc(idx)  # [r_max + 1, 2F]
        i_grid = idx[:, None].expand(-1, self.r_max + 1)
        r_grid = idx[None, :].expand(self.r_max + 1, -1)
        log_norm = math.log1p(self.r_max)
        table = torch.cat(
            [
                enc[:, None, :].expand(-1, self.r_max + 1, -1),
                enc[None, :, :].expand(self.r_max + 1, -1, -1),
                (i_grid / r_grid.clamp(min=1.0)).clamp(max=1.0)[..., None],
                (torch.log1p(i_grid) / log_norm)[..., None],
                (torch.log1p(r_grid) / log_norm)[..., None],
            ],
            dim=-1,
        )
        self.register_buffer("feat_table", table.float(), persistent=False)
        self.down = nn.Linear(self.feat_dim, int(config.loop_cond_rank), bias=True)
        self.up = nn.Linear(int(config.loop_cond_rank), config.d_model, bias=False)

    def forward(self, loop_idx: int | Tensor, loop_budget: int) -> Tensor:
        """Return conditioning `[D]` (int `loop_idx`) or `[B, D]` (1D tensor `loop_idx`)."""
        r_b = max(1, min(int(loop_budget), self.r_max))
        if isinstance(loop_idx, Tensor):
            feats = self.feat_table[:, r_b].index_select(
                0, loop_idx.to(device=self.feat_table.device, dtype=torch.long).clamp(1, self.r_max)
            )
        else:
            feats = self.feat_table[max(1, min(int(loop_idx), self.r_max)), r_b]
        return self.up(F.silu(self.down(feats.to(self.down.weight.dtype))))


class PreludeCoreCodaLM(nn.Module):
    """Prelude-Core-Coda Looped Transformer.

    - Prelude (`P_theta`): `L_prelude` standard pre-RMSNorm blocks producing anchor `e`.
    - State init: scaled Gaussian noise matched to embedding RMS (never `s_0 = e`).
    - Adapter (`A_theta`): `nn.Linear(2 * D, D, bias=False)` injecting `e` at every Core step.
    - Core (`R_theta`): `L_core` weight-shared Sandwich-RMSNorm blocks looped `r` times.
    - Coda (`C_theta`): `L_coda` standard pre-RMSNorm blocks + final RMSNorm + LM head.
    """

    def __init__(self, config: LoopedTransformerConfig) -> None:
        super().__init__()
        self.config = config
        d = config.d_model

        self.tok_emb = nn.Embedding(config.vocab_size, d)
        self.rope = RotaryEmbedding(
            head_dim=config.head_dim,
            max_seq_len=config.max_seq_len,
            theta=config.rope_theta,
        )

        self.prelude = nn.ModuleList(
            [TransformerBlock(config, sandwich_norm=False) for _ in range(config.prelude_layers)]
        )
        # Input injection adapter: ALWAYS present and invoked on every loop step.
        self.adapter = nn.Linear(2 * d, d, bias=False)
        self.core = nn.ModuleList(
            [TransformerBlock(config, sandwich_norm=True) for _ in range(config.core_layers)]
        )
        self.coda = nn.ModuleList(
            [TransformerBlock(config, sandwich_norm=False) for _ in range(config.coda_layers)]
        )
        self.final_norm = RMSNorm(d, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(d, config.vocab_size, bias=False)

        if config.use_step_embeddings:
            self.step_emb: nn.Embedding | None = nn.Embedding(config.r_max, d)
        else:
            self.step_emb = None

        self.stateloop: StateLoopCell | None = (
            StateLoopCell(config) if config.use_stateloop else None
        )
        self.mtp_head: MTPHead | None = MTPHead(config) if config.use_mtp else None

        # Dory 2.0 opt-in recurrence upgrades (absent => identical parameters/state_dict to main).
        # Built under a forked CPU RNG (and initialized last in `_init_weights`) so enabling them
        # leaves every shared weight bit-identical to a flags-off model with the same seed.
        with torch.random.fork_rng(devices=[]):
            self.delta_gate: nn.Linear | None = (
                nn.Linear(2 * d, d, bias=True) if config.use_adaptive_delta else None
            )
            self.loop_cond: LoopConditioner | None = (
                LoopConditioner(config) if config.use_loop_conditioning else None
            )
        # Optional diagnostics sink: when a list, core steps append detached mean(beta_i).
        self._delta_stats: list[Tensor] | None = None

        self._init_weights()

        if config.tie_word_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        self._compiled_mode: str | None = None
        self.activation_checkpointing: bool = False

    def set_activation_checkpointing(self, enabled: bool) -> PreludeCoreCodaLM:
        """Enable or disable activation checkpointing across Core Transformer blocks."""
        self.activation_checkpointing = bool(enabled)
        return self

    def compile_modules(self, mode: str = "default") -> PreludeCoreCodaLM:
        """Compile individual submodules in-place without compiling the outer variable-r loop.

        Uses `Module.compile(mode=mode)` in-place so `isinstance(block, TransformerBlock)`
        and `state_dict()` parameter names (no `_orig_mod.` prefix) remain intact for FSDP,
        `save_pretrained()`, and DCP checkpointing.
        """
        for block in self.prelude:
            block.compile(mode=mode)
        self.adapter.compile(mode=mode)
        if self.delta_gate is not None:
            self.delta_gate.compile(mode=mode)
        for block in self.core:
            block.compile(mode=mode)
        if self.stateloop is not None:
            self.stateloop.compile(mode=mode)
        for block in self.coda:
            block.compile(mode=mode)
        if self.mtp_head is not None:
            self.mtp_head.proj.compile(mode=mode)
            self.mtp_head.block.compile(mode=mode)
        self._compiled_mode = mode
        return self

    def _init_weights(self) -> None:
        total_layers = max(1, self.config.total_physical_layers)
        residual_scale = 1.0 / math.sqrt(2.0 * total_layers)

        dory_ids = {
            id(m)
            for root in (getattr(self, "delta_gate", None), getattr(self, "loop_cond", None))
            if root is not None
            for m in root.modules()
        }
        for module in self.modules():
            if id(module) in dory_ids:
                continue
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

        # Residual output projection scaling on standard pre-RMSNorm blocks (Prelude & Coda).
        for block_list in (self.prelude, self.coda):
            for block in block_list:
                assert isinstance(block, TransformerBlock)
                nn.init.normal_(block.attn.o_proj.weight, mean=0.0, std=0.02 * residual_scale)
                nn.init.normal_(block.mlp.down_proj.weight, mean=0.0, std=0.02 * residual_scale)

        # Core blocks use SandwichNorm, where norm_post washes out sublayer weight scaling;
        # place residual scaling on norm_post.weight so Core step RMS matches Prelude/Coda.
        core_post_scale = self.config.core_norm_post_init_scale / math.sqrt(
            2.0 * max(1, self.config.core_layers)
        )
        for block in self.core:
            assert isinstance(block, TransformerBlock)
            nn.init.constant_(block.attn_block.norm_post.weight, core_post_scale)
            nn.init.constant_(block.mlp_block.norm_post.weight, core_post_scale)

        # Identity-contractive initialization for adapter: s_in = 0.5 * s + 0.5 * e
        # preserves the prelude/coda residual basis and has strict spectral radius 0.5.
        d = self.config.d_model
        with torch.no_grad():
            self.adapter.weight.zero_()
            eye = torch.eye(d, device=self.adapter.weight.device, dtype=self.adapter.weight.dtype)
            self.adapter.weight[:, :d].copy_(0.5 * eye)
            self.adapter.weight[:, d:].copy_(0.5 * eye)

        if self.stateloop is not None:
            sl_scale = 0.02 / math.sqrt(2.0 * max(1, self.config.core_layers))
            nn.init.normal_(self.stateloop.out_proj.weight, mean=0.0, std=sl_scale)
            nn.init.zeros_(self.stateloop.delta_proj.bias)

        if self.mtp_head is not None:
            nn.init.normal_(
                self.mtp_head.proj.weight,
                mean=0.0,
                std=1.0 / math.sqrt(2.0 * self.config.d_model),
            )
            nn.init.normal_(
                self.mtp_head.block.attn.o_proj.weight, mean=0.0, std=0.02 * residual_scale
            )
            nn.init.normal_(
                self.mtp_head.block.mlp.down_proj.weight, mean=0.0, std=0.02 * residual_scale
            )

        # Dory 2.0 params are initialized last so every shared weight draws the same RNG stream
        # as a flags-off model with the same seed (controlled A/B bake-offs).
        if self.delta_gate is not None:
            # beta_0 = sigmoid(bias) per channel (~0.95 at bias=3.0): near the plain s_i = core(s)
            # update at init while keeping a non-saturated sigmoid gradient.
            nn.init.zeros_(self.delta_gate.weight)
            nn.init.constant_(self.delta_gate.bias, self.config.adaptive_delta_init_bias)

        if self.loop_cond is not None:
            with torch.random.fork_rng(devices=[]):  # do not advance the global RNG stream
                nn.init.normal_(
                    self.loop_cond.down.weight, mean=0.0, std=1.0 / math.sqrt(self.loop_cond.feat_dim)
                )
            nn.init.zeros_(self.loop_cond.down.bias)
            nn.init.zeros_(self.loop_cond.up.weight)  # exact identity at step 0

    def init_recurrent_state(
        self,
        e: Tensor,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Initialize `s_0` from scaled Gaussian noise matched to embedding RMS (never `s_0 = e`)."""
        rms = e.detach().float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1.0e-6)
        rms = rms.to(dtype=e.dtype)
        noise = torch.randn(e.shape, generator=generator, device=e.device, dtype=e.dtype)
        return noise * (rms * self.config.init_state_scale)

    def run_prelude(
        self,
        input_ids: Tensor,
        position_ids: Tensor | None = None,
        attn_mask: Tensor | None = None,
        kv_cache: BaseLoopedKVCache | None = None,
        cache_slot_indices: Tensor | None = None,
    ) -> Tensor:
        """Run token embedding + Prelude blocks to produce static anchor `e: [B, T, D]`."""
        if (
            position_ids is not None
            and self._compiled_mode is not None
            and not torch.compiler.is_compiling()
        ):
            self.rope.ensure_capacity(input_ids.shape[1], input_ids.device, position_ids=position_ids)
        x = self.tok_emb(input_ids)
        for idx, block in enumerate(self.prelude):
            # Avoid Dynamo guard specialization on layer_idx when KV cache is unused.
            block_layer_idx = idx if kv_cache is not None else 0
            x = block(
                x,
                rope=self.rope,
                position_ids=position_ids,
                attn_mask=attn_mask,
                kv_cache=kv_cache,
                layer_idx=block_layer_idx,
                step_idx=0,
                is_core=False,
                cache_slot_indices=cache_slot_indices,
            )
        return x

    def init_loop_state(self, e: Tensor) -> Tensor | None:
        """Initialize persistent StateLoop memory `S_0 = 0` when enabled."""
        if self.stateloop is None:
            return None
        return torch.zeros(
            (e.shape[0], e.shape[1], self.stateloop.state_dim),
            device=e.device,
            dtype=e.dtype,
        )

    def core_step_stateful(
        self,
        s: Tensor,
        e: Tensor,
        loop_state: Tensor | None = None,
        step_idx: int | Tensor = 0,
        position_ids: Tensor | None = None,
        attn_mask: Tensor | None = None,
        kv_cache: BaseLoopedKVCache | None = None,
        cache_slot_indices: Tensor | None = None,
        loop_budget: int | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        """Execute one recurrent Core iteration, returning `(s_next, loop_state_next)`.

        `step_idx` is the 0-indexed loop step; `loop_budget` is the target loop count `R`
        used by optional loop conditioning (defaults to `config.r_max`, e.g. under CDB).
        """
        if (
            position_ids is not None
            and self._compiled_mode is not None
            and not torch.compiler.is_compiling()
        ):
            self.rope.ensure_capacity(s.shape[1], s.device, position_ids=position_ids)
        s_in = self.adapter(torch.cat([s, e], dim=-1))
        # Lossless widening under autocast(bf16) with fp32 master weights: adapter (Linear) emits
        # bf16 while SandwichNorm emits fp32, which otherwise doubles core[0] compile graphs.
        if s_in.dtype != s.dtype:
            s_in = s_in.to(s.dtype)
        if self.step_emb is not None:
            max_idx = self.step_emb.num_embeddings - 1
            if isinstance(step_idx, Tensor):
                if step_idx.ndim == 0:
                    idx_t = step_idx.to(device=s_in.device, dtype=torch.long).clamp(0, max_idx)
                    s_in = s_in + self.step_emb(idx_t)
                elif step_idx.ndim == 1 and step_idx.shape[0] == s_in.shape[0]:
                    idx_t = step_idx.to(device=s_in.device, dtype=torch.long).clamp(0, max_idx)
                    s_in = s_in + self.step_emb(idx_t).unsqueeze(1)
                else:
                    raise ValueError(
                        f"Tensor step_idx must be scalar or 1D of shape ({s_in.shape[0]},), "
                        f"got shape {tuple(step_idx.shape)}"
                    )
            else:
                clamped_idx = max(0, min(int(step_idx), max_idx))
                idx_t = torch.tensor(clamped_idx, device=s_in.device, dtype=torch.long)
                s_in = s_in + self.step_emb(idx_t)
        if self.loop_cond is not None:
            budget = self.config.r_max if loop_budget is None else int(loop_budget)
            if isinstance(step_idx, Tensor):
                if step_idx.ndim == 0:
                    cond = self.loop_cond(step_idx.reshape(1) + 1, budget)
                elif step_idx.ndim == 1 and step_idx.shape[0] == s_in.shape[0]:
                    cond = self.loop_cond(step_idx + 1, budget).unsqueeze(1)
                else:
                    raise ValueError(
                        f"Tensor step_idx must be scalar or 1D of shape ({s_in.shape[0]},), "
                        f"got shape {tuple(step_idx.shape)}"
                    )
            else:
                cond = self.loop_cond(int(step_idx) + 1, budget)
            s_in = s_in + cond.to(s_in.dtype)

        x = s_in
        base_layer = self.config.prelude_layers
        # Avoid Dynamo guard specialization on layer_idx / step_idx when KV cache is unused.
        block_step_idx: int | Tensor = step_idx if kv_cache is not None else 0
        use_ckpt = (
            self.activation_checkpointing
            and self.training
            and torch.is_grad_enabled()
            and kv_cache is None
        )
        for offset, block in enumerate(self.core):
            if use_ckpt:
                x = activation_checkpoint(
                    block,
                    x,
                    self.rope,
                    position_ids,
                    attn_mask,
                    None,
                    0,
                    0,
                    True,
                    None,
                    use_reentrant=False,
                )
            else:
                block_layer_idx = (base_layer + offset) if kv_cache is not None else 0
                x = block(
                    x,
                    rope=self.rope,
                    position_ids=position_ids,
                    attn_mask=attn_mask,
                    kv_cache=kv_cache,
                    layer_idx=block_layer_idx,
                    step_idx=block_step_idx,
                    is_core=True,
                    cache_slot_indices=cache_slot_indices,
                )

        mem_next: Tensor | None = None
        if self.stateloop is not None:
            mem = self.init_loop_state(e) if loop_state is None else loop_state
            assert mem is not None
            x, mem_next = self.stateloop(x, mem)
        if self.delta_gate is not None:
            x = self._adaptive_delta_update(s, x)
        return x, mem_next

    def _adaptive_delta_update(self, s_prev: Tensor, revision: Tensor) -> Tensor:
        """Dory 2.0 Adaptive-Delta: `s_i = s_{i-1} + sigmoid(W[s_{i-1}, r_i] + b) * (r_i - s_{i-1})`."""
        assert self.delta_gate is not None
        s_p = s_prev.to(revision.dtype)
        gate = self.delta_gate(torch.cat([s_p, revision], dim=-1))
        beta = torch.sigmoid(gate.float())
        if self._delta_stats is not None:
            self._delta_stats.append(beta.detach().mean())
        s_pf = s_p.float()
        return (s_pf + beta * (revision.float() - s_pf)).to(revision.dtype)

    def core_step(
        self,
        s: Tensor,
        e: Tensor,
        step_idx: int | Tensor = 0,
        position_ids: Tensor | None = None,
        attn_mask: Tensor | None = None,
        kv_cache: BaseLoopedKVCache | None = None,
        cache_slot_indices: Tensor | None = None,
        loop_budget: int | None = None,
    ) -> Tensor:
        """Execute one recurrent iteration of the weight-shared Core with mandatory `e` injection."""
        s_next, _ = self.core_step_stateful(
            s,
            e,
            loop_state=None,
            step_idx=step_idx,
            position_ids=position_ids,
            attn_mask=attn_mask,
            kv_cache=kv_cache,
            cache_slot_indices=cache_slot_indices,
            loop_budget=loop_budget,
        )
        return s_next

    def run_coda_hidden(
        self,
        s: Tensor,
        position_ids: Tensor | None = None,
        attn_mask: Tensor | None = None,
        kv_cache: BaseLoopedKVCache | None = None,
        cache_slot_indices: Tensor | None = None,
    ) -> Tensor:
        """Run Coda blocks returning pre-norm hidden state `x: [B, T, D]`."""
        if (
            position_ids is not None
            and self._compiled_mode is not None
            and not torch.compiler.is_compiling()
        ):
            self.rope.ensure_capacity(s.shape[1], s.device, position_ids=position_ids)
        x = s
        base_layer = self.config.prelude_layers + self.config.core_layers
        for offset, block in enumerate(self.coda):
            # Avoid Dynamo guard specialization on layer_idx when KV cache is unused.
            block_layer_idx = (base_layer + offset) if kv_cache is not None else 0
            x = block(
                x,
                rope=self.rope,
                position_ids=position_ids,
                attn_mask=attn_mask,
                kv_cache=kv_cache,
                layer_idx=block_layer_idx,
                step_idx=0,
                is_core=False,
                cache_slot_indices=cache_slot_indices,
            )
        return x

    def run_coda(
        self,
        s: Tensor,
        position_ids: Tensor | None = None,
        attn_mask: Tensor | None = None,
        kv_cache: BaseLoopedKVCache | None = None,
        cache_slot_indices: Tensor | None = None,
    ) -> Tensor:
        """Run Coda blocks + final RMSNorm + LM head on recurrent state `s`."""
        x = self.run_coda_hidden(
            s,
            position_ids=position_ids,
            attn_mask=attn_mask,
            kv_cache=kv_cache,
            cache_slot_indices=cache_slot_indices,
        )
        return self.lm_head(self.final_norm(x))

    def run_logit_lens(self, s: Tensor) -> Tensor:
        """Fast readout bypassing Coda blocks for zero-param halting probes."""
        return self.lm_head(self.final_norm(s))

    def forward(
        self,
        input_ids: Tensor,
        num_steps: int | None = None,
        position_ids: Tensor | None = None,
        attn_mask: Tensor | None = None,
        kv_cache: BaseLoopedKVCache | None = None,
        cache_slot_indices: Tensor | None = None,
        init_state: Tensor | None = None,
        aux_step_idx: int | None = None,
        return_trajectory: bool = False,
        generator: torch.Generator | None = None,
        tbptt_k: int | None = None,
        mtp_next_tokens: Tensor | None = None,
        labels: Tensor | None = None,
        ce_chunk_size: int = 1024,
    ) -> ModelOutput:
        """Forward pass supporting both unrolled evaluation and truncated BPTT training.

        When `tbptt_k` is provided, runs the first `max(0, r - tbptt_k)` Core steps under
        `torch.no_grad()` and detaches before the final `tbptt_k` autograd steps. Keeping
        this inside `forward()` ensures FSDP/DDP root wrappers initialize and manage
        parameter sharding cleanly.
        """
        r = self.config.default_r if num_steps is None else num_steps
        if r < 1:
            raise ValueError(f"num_steps must be >= 1, got {r}")
        if tbptt_k is not None and tbptt_k < 1:
            raise ValueError(f"tbptt_k must be >= 1, got {tbptt_k}")

        if position_ids is not None and not torch.compiler.is_compiling():
            self.rope.ensure_capacity(input_ids.shape[1], input_ids.device, position_ids=position_ids)

        e = self.run_prelude(
            input_ids,
            position_ids=position_ids,
            attn_mask=attn_mask,
            kv_cache=kv_cache,
            cache_slot_indices=cache_slot_indices,
        )
        s = (
            init_state
            if init_state is not None
            else self.init_recurrent_state(e, generator=generator)
        )

        trajectory: list[Tensor] | None = [] if return_trajectory else None
        s_aux: Tensor | None = None
        loop_state = self.init_loop_state(e)

        if tbptt_k is not None:
            warmup = max(0, r - tbptt_k)
            if warmup > 0:
                with torch.no_grad():
                    s_warm = s
                    mem_warm = loop_state
                    for step_idx in range(warmup):
                        s_warm, mem_warm = self.core_step_stateful(
                            s_warm,
                            e,
                            loop_state=mem_warm,
                            step_idx=step_idx,
                            position_ids=position_ids,
                            attn_mask=attn_mask,
                            kv_cache=kv_cache,
                            cache_slot_indices=cache_slot_indices,
                            loop_budget=r,
                        )
                        if trajectory is not None:
                            trajectory.append(s_warm.detach())
                        if aux_step_idx is not None and step_idx == aux_step_idx:
                            s_aux = s_warm.detach()
                s = s_warm.detach()
                loop_state = mem_warm.detach() if mem_warm is not None else None

            for step_idx in range(warmup, r):
                s, loop_state = self.core_step_stateful(
                    s,
                    e,
                    loop_state=loop_state,
                    step_idx=step_idx,
                    position_ids=position_ids,
                    attn_mask=attn_mask,
                    kv_cache=kv_cache,
                    cache_slot_indices=cache_slot_indices,
                    loop_budget=r,
                )
                if trajectory is not None:
                    trajectory.append(s)
                if aux_step_idx is not None and step_idx == aux_step_idx:
                    s_aux = s
        else:
            for step_idx in range(r):
                s, loop_state = self.core_step_stateful(
                    s,
                    e,
                    loop_state=loop_state,
                    step_idx=step_idx,
                    position_ids=position_ids,
                    attn_mask=attn_mask,
                    kv_cache=kv_cache,
                    cache_slot_indices=cache_slot_indices,
                    loop_budget=r,
                )
                if trajectory is not None:
                    trajectory.append(s)
                if aux_step_idx is not None and step_idx == aux_step_idx:
                    s_aux = s

        h_coda = self.run_coda_hidden(
            s,
            position_ids=position_ids,
            attn_mask=attn_mask,
            kv_cache=kv_cache,
            cache_slot_indices=cache_slot_indices,
        )
        has_mtp = (
            self.mtp_head is not None
            and mtp_next_tokens is not None
            and h_coda.shape[1] > 1
        )
        mtp_position_ids: Tensor | None = None
        mtp_attn_mask: Tensor | None = None
        if has_mtp:
            if position_ids is not None:
                mtp_position_ids = position_ids[..., :-1]
            if attn_mask is not None:
                if attn_mask.ndim >= 2:
                    q_slice = slice(None, -1) if attn_mask.shape[-2] > 1 else slice(None)
                    k_slice = slice(None, -1) if attn_mask.shape[-1] > 1 else slice(None)
                    mtp_attn_mask = attn_mask[..., q_slice, k_slice]
                else:
                    mtp_attn_mask = attn_mask[..., :-1]
        if labels is not None:
            loss_main = chunked_linear_cross_entropy(
                self.final_norm(h_coda),
                self.lm_head.weight,
                labels,
                chunk_size=ce_chunk_size,
            )
            loss_mtp: Tensor | None = None
            if has_mtp:
                assert mtp_next_tokens is not None
                e_next = self.tok_emb(mtp_next_tokens)
                h_mtp = self.mtp_head(
                    h_coda[:, :-1, :],
                    e_next,
                    rope=self.rope,
                    position_ids=mtp_position_ids,
                    attn_mask=mtp_attn_mask,
                )
                loss_mtp = chunked_linear_cross_entropy(
                    self.final_norm(h_mtp),
                    self.lm_head.weight,
                    labels[:, 1:],
                    chunk_size=ce_chunk_size,
                )
            loss_aux: Tensor | None = None
            if s_aux is not None:
                h_aux = self.run_coda_hidden(s_aux, position_ids=position_ids, attn_mask=attn_mask)
                loss_aux = chunked_linear_cross_entropy(
                    self.final_norm(h_aux),
                    self.lm_head.weight,
                    labels,
                    chunk_size=ce_chunk_size,
                )
            return ModelOutput(
                logits=h_coda.new_empty(0),
                final_state=s,
                aux_logits=None,
                mtp_logits=None,
                trajectory=trajectory,
                num_steps=r,
                loss_main=loss_main,
                loss_aux=loss_aux,
                loss_mtp=loss_mtp,
            )

        logits = self.lm_head(self.final_norm(h_coda))
        mtp_logits: Tensor | None = None
        if has_mtp:
            assert mtp_next_tokens is not None
            e_next = self.tok_emb(mtp_next_tokens)
            h_mtp = self.mtp_head(
                h_coda[:, :-1, :],
                e_next,
                rope=self.rope,
                position_ids=mtp_position_ids,
                attn_mask=mtp_attn_mask,
            )
            mtp_logits = self.lm_head(self.final_norm(h_mtp))

        aux_logits = (
            self.run_coda(s_aux, position_ids=position_ids, attn_mask=attn_mask)
            if s_aux is not None
            else None
        )
        return ModelOutput(
            logits=logits,
            final_state=s,
            aux_logits=aux_logits,
            mtp_logits=mtp_logits,
            trajectory=trajectory,
            num_steps=r,
        )

    def num_parameters(self, unique_only: bool = True) -> int:
        if unique_only:
            seen: set[tuple[str | torch.device, int]] = set()
            total = 0
            for p in self.parameters():
                key: tuple[str | torch.device, int] = (
                    ("meta", id(p)) if p.is_meta else (p.device, p.data_ptr())
                )
                if key not in seen:
                    seen.add(key)
                    total += p.numel()
            return total
        return sum(p.numel() for p in self.parameters())

    def estimate_flops(self, batch_size: int, seq_len: int, num_steps: int) -> int:
        """Analytical forward FLOPs estimate scaling linearly with `num_steps`."""
        cfg = self.config
        b, t, d = batch_size, seq_len, cfg.d_model
        h_dim = cfg.head_dim
        kv_dim = cfg.n_kv_heads * h_dim
        mlp_h = cfg.mlp_hidden_dim

        def block_flops() -> int:
            qkv = 2 * b * t * d * (d + 2 * kv_dim)
            o_proj = 2 * b * t * d * d
            attn_qk_av = 4 * b * cfg.n_heads * t * t * h_dim
            attn_gate = (2 * b * t * d * cfg.n_heads) if cfg.use_gated_attn else 0
            mlp = 6 * b * t * d * mlp_h  # gate, up, down
            return qkv + o_proj + attn_qk_av + attn_gate + mlp

        adapter_flops = 2 * b * t * (2 * d) * d
        if cfg.use_adaptive_delta:
            adapter_flops += 2 * b * t * (2 * d) * d + 4 * b * t * d
        stateloop_flops = 0
        if cfg.use_stateloop:
            d_s = max(16, int(round(d * cfg.stateloop_dim_ratio)))
            stateloop_flops = 2 * b * t * (2 * d * d_s + d_s * d)
        prelude_flops = cfg.prelude_layers * block_flops()
        core_step_flops = adapter_flops + stateloop_flops + cfg.core_layers * block_flops()
        coda_flops = cfg.coda_layers * block_flops()
        lm_head_flops = 2 * b * t * d * cfg.vocab_size
        return prelude_flops + num_steps * core_step_flops + coda_flops + lm_head_flops

    def save_pretrained(
        self,
        save_dir: str | Path,
        state_dict: dict[str, Tensor] | None = None,
    ) -> Path:
        """Save weights as `model.safetensors` and metadata as `config.json`."""
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        sd = self.state_dict() if state_dict is None else state_dict
        clean_sd: dict[str, Tensor] = {}
        for k, v in sd.items():
            if self.config.tie_word_embeddings and k == "lm_head.weight":
                continue
            clean_sd[k] = v.detach().cpu().contiguous()
        save_file(clean_sd, str(out_dir / "model.safetensors"))
        self.config.save_json(out_dir / "config.json")
        return out_dir

    @classmethod
    def from_pretrained(
        cls,
        load_dir: str | Path,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> PreludeCoreCodaLM:
        """Load model weights and config from a `save_pretrained` directory."""
        in_dir = Path(load_dir)
        config = LoopedTransformerConfig.from_json(in_dir / "config.json")
        model = cls(config)
        sd = load_file(str(in_dir / "model.safetensors"), device="cpu")
        if config.tie_word_embeddings and "lm_head.weight" not in sd:
            sd["lm_head.weight"] = sd["tok_emb.weight"]
        model.load_state_dict(sd, strict=True)
        if dtype is not None:
            model = model.to(dtype=dtype)
        if device is not None:
            model = model.to(device=device)
        return model
