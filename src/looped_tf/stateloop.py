"""StateLoop (Song et al., 2026): persistent per-token selective-SSM state along the loop axis."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .norms import RMSNorm

if TYPE_CHECKING:
    from .config import LoopedTransformerConfig


class StateLoopCell(nn.Module):
    """Selective-SSM loop-axis memory cell coupled to the Recurrent Core output.

    Equations (Song et al., arXiv:2610.35544):
        U_k     = RMSNorm_h(H_k)
        P_k     = U_k W_u^T
        Delta_k = softplus(U_k W_Delta^T + b_Delta)
        lam     = exp(A_log)
        S_{k+1} = exp(-lam * Delta_k) * S_k + (1 - exp(-lam * Delta_k)) * P_k
        Z_{k+1} = H_k + RMSNorm_s(S_{k+1}) W_{s->z}^T
    """

    def __init__(self, config: LoopedTransformerConfig) -> None:
        super().__init__()
        d_model = config.d_model
        state_dim = max(16, int(round(d_model * config.stateloop_dim_ratio)))
        self.d_model = d_model
        self.state_dim = state_dim

        self.norm_h = RMSNorm(d_model, eps=config.rms_norm_eps)
        self.u_proj = nn.Linear(d_model, state_dim, bias=False)
        self.delta_proj = nn.Linear(d_model, state_dim, bias=True)
        self.a_log = nn.Parameter(torch.linspace(math.log(0.5), math.log(4.0), state_dim))
        self.norm_s = RMSNorm(state_dim, eps=config.rms_norm_eps)
        self.out_proj = nn.Linear(state_dim, d_model, bias=False)

    def forward(self, h: Tensor, s_mem: Tensor) -> tuple[Tensor, Tensor]:
        u = self.norm_h(h)
        p = self.u_proj(u)

        # Selective decay update in float32 for numerical stability across deep loops.
        delta = F.softplus(self.delta_proj(u).float())
        lam = torch.exp(self.a_log.float().clamp(min=math.log(1.0e-4), max=math.log(50.0)))
        decay = torch.exp(-lam * delta)
        s_next_f = decay * s_mem.float() + (1.0 - decay) * p.float()
        s_next = s_next_f.to(dtype=h.dtype)

        z_next = h + self.out_proj(self.norm_s(s_next))
        return z_next, s_next
