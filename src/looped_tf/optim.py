"""Hybrid Muon + AdamW optimizer with FSDP1 FULL_SHARD and DCP compatibility."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
from torch import Tensor

from .config import TrainConfig

# `delta_gate` / `loop_cond` (Dory 2.0 gates + zero-init low-rank conditioning) stay on AdamW:
# they are small gating/conditioning maps, not hidden-state projections.
_ADAMW_ONLY_TOKENS = ("tok_emb", "lm_head", "step_emb", "delta_gate", "loop_cond")


def _clean_param_name(name: str) -> str:
    return (
        name.replace("_fsdp_wrapped_module.", "")
        .replace("_orig_mod.", "")
        .replace("module.", "")
    )


def _is_muon_param(clean_name: str, shape: tuple[int, ...]) -> bool:
    if len(shape) != 2:
        return False
    return not any(tok in clean_name for tok in _ADAMW_ONLY_TOKENS)


def _is_core_norm_post_param(clean_name: str) -> bool:
    return clean_name.startswith("core.") and clean_name.endswith(".norm_post.weight")


def _newton_schulz_5(
    grad: Tensor,
    steps: int = 5,
    eps: float = 1.0e-7,
    *,
    _inplace_ok: bool = False,
    _scratch_pool: dict[tuple[torch.device, torch.dtype, int, int], tuple[Tensor, Tensor, Tensor, Tensor]] | None = None,
) -> Tensor:
    """Quintic Newton-Schulz orthogonalization (Keller Jordan / Moonlight coefficients).

    Uses bf16 on CUDA for Tensor Core speed and fp32 on CPU for speed & determinism.
    Preallocates row-major scratch buffers to avoid per-iteration allocations while
    preserving bit-exact cuBLAS layout and reduction order (0.00e+00 diff vs eager).
    """
    a, b, c = (3.4445, -4.7750, 2.0315)
    compute_dtype = torch.bfloat16 if grad.is_cuda else torch.float32
    if _inplace_ok and grad.dtype == compute_dtype:
        x = grad
    else:
        x = grad.to(dtype=compute_dtype, copy=True)
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.T
    x.div_(x.norm().clamp(min=eps))
    if steps > 0:
        m, n = x.shape
        key = (x.device, compute_dtype, m, n)
        if _scratch_pool is not None and key in _scratch_pool:
            gram, gram_update, buf_a, buf_b = _scratch_pool[key]
        else:
            gram = torch.empty((m, m), dtype=compute_dtype, device=x.device)
            gram_update = torch.empty((m, m), dtype=compute_dtype, device=x.device)
            buf_a = torch.empty((m, n), dtype=compute_dtype, device=x.device)
            buf_b = (
                torch.empty((m, n), dtype=compute_dtype, device=x.device)
                if (steps > 1 or _scratch_pool is not None)
                else buf_a
            )
            if _scratch_pool is not None:
                _scratch_pool[key] = (gram, gram_update, buf_a, buf_b)
        for i in range(steps):
            out_x = buf_a if (i & 1) == 0 else buf_b
            torch.mm(x, x.T, out=gram)
            torch.addmm(gram, gram, gram, beta=b, alpha=c, out=gram_update)
            torch.addmm(x, gram_update, x, beta=a, out=out_x)
            x = out_x
    if transposed:
        x = x.T
    return x


def _all_gather_1d_shards(
    local_shard: Tensor,
    device: torch.device,
    cached_lens: list[int] | None = None,
) -> tuple[Tensor, int, int, list[int]]:
    """Gather flattened 1D FSDP parameter shards across all ranks (including 0-numel shards).

    Returns `(full_1d, local_offset, local_len, lens)`.
    """
    world_size = dist.get_world_size()
    rank = dist.get_rank()
    comm_device = torch.device("cpu") if dist.get_backend() == "gloo" else device

    local_len = int(local_shard.numel())
    if cached_lens is not None:
        lens = cached_lens
    else:
        len_t = torch.tensor([local_len], dtype=torch.int64, device=comm_device)
        lens_t = [torch.zeros_like(len_t) for _ in range(world_size)]
        dist.all_gather(lens_t, len_t)
        lens = [int(t.item()) for t in lens_t]
    max_len = max(lens)

    buf = torch.zeros(max_len, dtype=local_shard.dtype, device=comm_device)
    if local_len > 0:
        buf[:local_len] = local_shard.reshape(-1).to(device=comm_device)
    gathered_flat = torch.empty(world_size * max_len, dtype=local_shard.dtype, device=comm_device)
    dist.all_gather_into_tensor(gathered_flat, buf)

    if all(l == max_len for l in lens):
        full_1d = gathered_flat.to(device=device)
    else:
        pieces = [
            gathered_flat[i * max_len : i * max_len + l]
            for i, l in enumerate(lens)
            if l > 0
        ]
        full_1d = torch.cat(pieces, dim=0).to(device=device)
    offset = sum(lens[:rank])
    return full_1d, offset, local_len, lens


class HybridMuonAdamW(torch.optim.Optimizer):
    """Single Optimizer running Muon on 2D hidden matrices and AdamW on embeddings/head/1D params.

    - Uses RMS-matching LR scale ``0.5 * sqrt(max(rows, cols))`` so ``muon_lr = lr``
      matches AdamW's effective entrywise update RMS out of the box.
    - Under FSDP1 (`use_orig_params=True`), keeps ``momentum_buffer`` sharded at ``p.shape``
      (100% DCP-compatible) and temporarily ``all_gather``s the flattened Nesterov update shard
      across ranks to run exact 2D Newton-Schulz orthogonalization before slicing back locally.
    """

    def __init__(
        self,
        muon_params: list[nn.Parameter],
        muon_shapes: list[tuple[int, ...]],
        adamw_decay_params: list[nn.Parameter],
        adamw_no_decay_params: list[nn.Parameter],
        lr: float = 3.0e-4,
        muon_lr: float | None = None,
        weight_decay: float = 0.1,
        muon_weight_decay: float | None = None,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1.0e-8,
        muon_momentum: float = 0.95,
        muon_ns_steps: int = 5,
        adamw_core_norm_post_params: list[nn.Parameter] | None = None,
        core_norm_post_lr_mult: float = 1.0,
    ) -> None:
        if len(muon_params) != len(muon_shapes):
            raise ValueError("muon_params and muon_shapes must have the same length")
        eff_muon_lr = lr if muon_lr is None else muon_lr
        eff_muon_wd = weight_decay if muon_weight_decay is None else muon_weight_decay

        param_groups: list[dict[str, Any]] = [
            {
                "params": muon_params,
                "is_muon": True,
                "orig_shapes": muon_shapes,
                "lr": eff_muon_lr,
                "weight_decay": eff_muon_wd,
                "momentum": muon_momentum,
                "ns_steps": muon_ns_steps,
                "nesterov": True,
                "betas": betas,
                "eps": eps,
            },
            {
                "params": adamw_decay_params,
                "is_muon": False,
                "lr": lr,
                "weight_decay": weight_decay,
                "betas": betas,
                "eps": eps,
            },
            {
                "params": adamw_no_decay_params,
                "is_muon": False,
                "lr": lr,
                "weight_decay": 0.0,
                "betas": betas,
                "eps": eps,
            },
        ]
        if adamw_core_norm_post_params:
            param_groups.append(
                {
                    "params": adamw_core_norm_post_params,
                    "is_muon": False,
                    "lr": lr * core_norm_post_lr_mult,
                    "weight_decay": 0.0,
                    "betas": betas,
                    "eps": eps,
                }
            )
        super().__init__(param_groups, defaults={})
        self._shard_lens_cache: dict[tuple[int, int], list[int]] = {}

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        is_dist = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1

        for group in self.param_groups:
            if group.get("is_muon", False):
                self._step_muon_group(group, is_dist=is_dist)
            else:
                self._step_adamw_group(group)
        return loss

    def _step_muon_group(self, group: dict[str, Any], is_dist: bool) -> None:
        lr = float(group["lr"])
        wd = float(group["weight_decay"])
        momentum = float(group["momentum"])
        ns_steps = int(group["ns_steps"])
        nesterov = bool(group.get("nesterov", True))
        orig_shapes: list[tuple[int, ...]] = group["orig_shapes"]

        params: list[nn.Parameter] = group["params"]
        fsdp_has_grad: list[int] | None = None
        if is_dist and any(p.ndim == 1 for p in params):
            first_dev = next(p.device for p in params if p.ndim == 1)
            comm_device = torch.device("cpu") if dist.get_backend() == "gloo" else first_dev
            has_grad_t = torch.tensor(
                [1 if (p.grad is not None and p.numel() > 0) else 0 for p in params],
                dtype=torch.int32,
                device=comm_device,
            )
            dist.all_reduce(has_grad_t, op=dist.ReduceOp.MAX)
            fsdp_has_grad = has_grad_t.tolist()

        scratch_pool: dict[
            tuple[torch.device, torch.dtype, int, int], tuple[Tensor, Tensor, Tensor, Tensor]
        ] = {}
        for idx, (p, orig_shape) in enumerate(zip(params, orig_shapes)):
            rows, cols = orig_shape
            is_fsdp_shard = is_dist and p.ndim == 1
            if is_fsdp_shard:
                assert fsdp_has_grad is not None
                if fsdp_has_grad[idx] == 0:
                    continue
            elif p.grad is None:
                continue

            world_key = (id(p), dist.get_world_size()) if is_fsdp_shard else None
            comm_dtype = torch.bfloat16 if p.is_cuda else torch.float32

            # Ensure all ranks enter collective for FSDP shards even when numel() == 0.
            if p.numel() == 0:
                if is_fsdp_shard:
                    assert world_key is not None
                    dummy = torch.empty(0, device=p.device, dtype=comm_dtype)
                    _, _, _, lens = _all_gather_1d_shards(
                        dummy, device=p.device, cached_lens=self._shard_lens_cache.get(world_key)
                    )
                    self._shard_lens_cache[world_key] = lens
                continue

            assert p.grad is not None, "Expected gradient on non-empty Muon parameter"
            grad = p.grad.detach()
            state = self.state[p]
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(grad)
            buf: Tensor = state["momentum_buffer"]
            buf.lerp_(grad, 1.0 - momentum)
            update = grad.lerp(buf, momentum) if nesterov else buf

            # RMS-matching learning rate scale.
            lr_scale = 0.5 * math.sqrt(max(rows, cols))
            scaled_lr = lr * lr_scale

            if is_fsdp_shard:
                assert world_key is not None
                u_comm = update.to(dtype=comm_dtype)
                full_1d, offset, local_len, lens = _all_gather_1d_shards(
                    u_comm, device=p.device, cached_lens=self._shard_lens_cache.get(world_key)
                )
                self._shard_lens_cache[world_key] = lens
                ortho_full = _newton_schulz_5(
                    full_1d.view(rows, cols),
                    steps=ns_steps,
                    _inplace_ok=True,
                    _scratch_pool=scratch_pool,
                )
                ortho_local = ortho_full.reshape(-1)[offset : offset + local_len]
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(ortho_local.to(dtype=p.dtype), alpha=-scaled_lr)
            else:
                ortho = _newton_schulz_5(
                    update,
                    steps=ns_steps,
                    _inplace_ok=nesterov,
                    _scratch_pool=scratch_pool,
                )
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(ortho.to(dtype=p.dtype), alpha=-scaled_lr)

    def _step_adamw_group(self, group: dict[str, Any]) -> None:
        lr = float(group["lr"])
        wd = float(group["weight_decay"])
        beta1, beta2 = group["betas"]
        eps = float(group["eps"])

        fused_buckets: dict[
            tuple[torch.device, torch.dtype],
            tuple[list[Tensor], list[Tensor], list[Tensor], list[Tensor], list[Tensor]],
        ] = {}
        fallback_params: list[Tensor] = []
        can_use_fused = hasattr(torch, "_fused_adamw_")

        for p in group["params"]:
            if p.grad is None or p.numel() == 0:
                continue
            grad = p.grad.detach()
            if (
                can_use_fused
                and p.is_cuda
                and p.is_floating_point()
                and p.dtype == grad.dtype
                and p.dtype in (torch.float32, torch.bfloat16, torch.float16)
            ):
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = torch.tensor(0.0, dtype=torch.float32, device=p.device)
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                elif state["step"].device != p.device or state["step"].dtype != torch.float32:
                    state["step"] = state["step"].to(device=p.device, dtype=torch.float32)
                key = (p.device, p.dtype)
                bucket = fused_buckets.get(key)
                if bucket is None:
                    bucket = ([], [], [], [], [])
                    fused_buckets[key] = bucket
                bucket[0].append(p)
                bucket[1].append(grad)
                bucket[2].append(state["exp_avg"])
                bucket[3].append(state["exp_avg_sq"])
                bucket[4].append(state["step"])
            else:
                fallback_params.append(p)

        for params, grads, exp_avgs, exp_avg_sqs, steps in fused_buckets.values():
            torch._foreach_add_(steps, 1.0)
            torch._fused_adamw_(
                params,
                grads,
                exp_avgs,
                exp_avg_sqs,
                [],
                steps,
                lr=lr,
                beta1=beta1,
                beta2=beta2,
                weight_decay=wd,
                eps=eps,
                amsgrad=False,
                maximize=False,
            )

        for p in fallback_params:
            grad = p.grad.detach()  # type: ignore[union-attr]
            state = self.state[p]
            if len(state) == 0:
                state["step"] = torch.tensor(0.0, dtype=torch.float32)
                state["exp_avg"] = torch.zeros_like(p)
                state["exp_avg_sq"] = torch.zeros_like(p)
            elif state["step"].dtype != torch.float32:
                state["step"] = state["step"].to(dtype=torch.float32)
            exp_avg: Tensor = state["exp_avg"]
            exp_avg_sq: Tensor = state["exp_avg_sq"]
            step_t: Tensor = state["step"]
            step_t += 1.0
            step = float(step_t.item())

            if wd != 0.0:
                p.mul_(1.0 - lr * wd)

            exp_avg.lerp_(grad, 1.0 - beta1)
            exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

            bc1 = 1.0 - beta1**step
            bc2 = 1.0 - beta2**step
            denom = (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(eps)
            p.addcdiv_(exp_avg, denom, value=-(lr / bc1))


def make_adamw_optimizer(
    param_groups: list[dict[str, Any]],
    *,
    lr: float,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1.0e-8,
) -> torch.optim.AdamW:
    """Construct ``torch.optim.AdamW`` using ``fused=True`` on CUDA with safe fallbacks."""
    all_params = [p for g in param_groups for p in g.get("params", ())]
    if all_params and all(
        p.is_cuda
        and p.is_floating_point()
        and p.dtype in (torch.float32, torch.bfloat16, torch.float16)
        for p in all_params
    ):
        try:
            return torch.optim.AdamW(
                param_groups, lr=lr, betas=betas, eps=eps, fused=True
            )
        except (RuntimeError, ValueError, TypeError):
            pass
    if all_params and all(p.is_floating_point() for p in all_params):
        try:
            return torch.optim.AdamW(
                param_groups, lr=lr, betas=betas, eps=eps, foreach=True
            )
        except (RuntimeError, ValueError, TypeError):
            pass
    return torch.optim.AdamW(param_groups, lr=lr, betas=betas, eps=eps)


def build_optimizer(
    model: nn.Module,
    train_cfg: TrainConfig,
    orig_shapes: dict[str, tuple[int, ...]] | None = None,
) -> torch.optim.Optimizer:
    """Build AdamW or HybridMuonAdamW with clean-name routing safe for DDP and FSDP1."""
    muon_params: list[nn.Parameter] = []
    muon_shapes: list[tuple[int, ...]] = []
    decay_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []
    core_norm_post_params: list[nn.Parameter] = []

    shape_map: dict[str, tuple[int, ...]] = {}
    if orig_shapes is not None:
        shape_map = {_clean_param_name(k): tuple(v) for k, v in orig_shapes.items()}

    use_muon = train_cfg.optimizer == "muon"
    lr_mult = float(train_cfg.core_norm_post_lr_mult)
    split_core_np = lr_mult != 1.0
    for raw_name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        clean_name = _clean_param_name(raw_name)
        shape = shape_map.get(clean_name, tuple(p.shape))

        if use_muon and _is_muon_param(clean_name, shape):
            muon_params.append(p)
            muon_shapes.append(shape)
        elif len(shape) >= 2:
            decay_params.append(p)
        elif split_core_np and _is_core_norm_post_param(clean_name):
            core_norm_post_params.append(p)
        else:
            no_decay_params.append(p)

    if use_muon:
        return HybridMuonAdamW(
            muon_params=muon_params,
            muon_shapes=muon_shapes,
            adamw_decay_params=decay_params,
            adamw_no_decay_params=no_decay_params,
            lr=train_cfg.lr,
            muon_lr=train_cfg.muon_lr,
            weight_decay=train_cfg.weight_decay,
            muon_weight_decay=train_cfg.muon_weight_decay,
            betas=(train_cfg.beta1, train_cfg.beta2),
            muon_momentum=train_cfg.muon_momentum,
            muon_ns_steps=train_cfg.muon_ns_steps,
            adamw_core_norm_post_params=core_norm_post_params if core_norm_post_params else None,
            core_norm_post_lr_mult=lr_mult,
        )

    adamw_groups: list[dict[str, Any]] = [
        {"params": decay_params, "weight_decay": train_cfg.weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    if core_norm_post_params:
        adamw_groups.append(
            {
                "params": core_norm_post_params,
                "lr": train_cfg.lr * lr_mult,
                "weight_decay": 0.0,
            }
        )
    return make_adamw_optimizer(
        adamw_groups,
        lr=train_cfg.lr,
        betas=(train_cfg.beta1, train_cfg.beta2),
    )
