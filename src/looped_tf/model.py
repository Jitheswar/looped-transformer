"""Prelude-Core-Coda Looped Transformer language model."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file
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
        fused = self.proj(torch.cat([self.norm_h(h_prev), self.norm_e(e_next)], dim=-1))
        return self.block(fused, rope=rope, position_ids=position_ids, attn_mask=attn_mask)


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

        for module in self.modules():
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
        # place residual scaling on norm_post.weight so Core step RMS (~0.02) matches Prelude/Coda.
        core_post_scale = 0.02 / math.sqrt(2.0 * max(1, self.config.core_layers))
        for block in self.core:
            assert isinstance(block, TransformerBlock)
            nn.init.constant_(block.attn_block.norm_post.weight, core_post_scale)
            nn.init.constant_(block.mlp_block.norm_post.weight, core_post_scale)

        # Variance-preserving initialization for adapter: E[||s_in||^2] ~ 0.5*(||s||^2 + ||e||^2).
        nn.init.normal_(
            self.adapter.weight,
            mean=0.0,
            std=1.0 / math.sqrt(2.0 * self.config.d_model),
        )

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
        x = self.tok_emb(input_ids)
        for idx, block in enumerate(self.prelude):
            x = block(
                x,
                rope=self.rope,
                position_ids=position_ids,
                attn_mask=attn_mask,
                kv_cache=kv_cache,
                layer_idx=idx,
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
        step_idx: int = 0,
        position_ids: Tensor | None = None,
        attn_mask: Tensor | None = None,
        kv_cache: BaseLoopedKVCache | None = None,
        cache_slot_indices: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        """Execute one recurrent Core iteration, returning `(s_next, loop_state_next)`."""
        s_in = self.adapter(torch.cat([s, e], dim=-1))
        if self.step_emb is not None:
            clamped_idx = min(step_idx, self.step_emb.num_embeddings - 1)
            idx_t = torch.tensor(clamped_idx, device=s_in.device, dtype=torch.long)
            s_in = s_in + self.step_emb(idx_t)

        x = s_in
        base_layer = self.config.prelude_layers
        # Avoid Dynamo guard specialization on step_idx when KV cache is unused.
        block_step_idx = step_idx if kv_cache is not None else 0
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
                    base_layer + offset,
                    0,
                    True,
                    None,
                    use_reentrant=False,
                )
            else:
                x = block(
                    x,
                    rope=self.rope,
                    position_ids=position_ids,
                    attn_mask=attn_mask,
                    kv_cache=kv_cache,
                    layer_idx=base_layer + offset,
                    step_idx=block_step_idx,
                    is_core=True,
                    cache_slot_indices=cache_slot_indices,
                )

        if self.stateloop is not None:
            mem = self.init_loop_state(e) if loop_state is None else loop_state
            assert mem is not None
            return self.stateloop(x, mem)
        return x, None

    def core_step(
        self,
        s: Tensor,
        e: Tensor,
        step_idx: int = 0,
        position_ids: Tensor | None = None,
        attn_mask: Tensor | None = None,
        kv_cache: BaseLoopedKVCache | None = None,
        cache_slot_indices: Tensor | None = None,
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
        x = s
        base_layer = self.config.prelude_layers + self.config.core_layers
        for offset, block in enumerate(self.coda):
            x = block(
                x,
                rope=self.rope,
                position_ids=position_ids,
                attn_mask=attn_mask,
                kv_cache=kv_cache,
                layer_idx=base_layer + offset,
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
        logits = self.lm_head(self.final_norm(h_coda))
        mtp_logits: Tensor | None = None
        if (
            self.mtp_head is not None
            and mtp_next_tokens is not None
            and h_coda.shape[1] > 1
        ):
            e_next = self.tok_emb(mtp_next_tokens)
            h_mtp = self.mtp_head(h_coda[:, :-1, :], e_next, rope=self.rope)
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
            seen: set[int] = set()
            total = 0
            for p in self.parameters():
                pid = p.data_ptr()
                if pid not in seen:
                    seen.add(pid)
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
