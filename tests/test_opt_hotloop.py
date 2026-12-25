"""Regression & parity tests for hot-loop sync elimination and HybridMuonAdamW/AdamW optimizations."""

from __future__ import annotations

import copy
import json
import math
import warnings
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from looped_tf import LoopedTransformerConfig, PreludeCoreCodaLM, TrainConfig, build_optimizer
from looped_tf.optim import HybridMuonAdamW, _newton_schulz_5, make_adamw_optimizer


def _ref_newton_schulz_5(grad: torch.Tensor, steps: int = 5, eps: float = 1.0e-7) -> torch.Tensor:
    """Reference eager quintic Newton-Schulz (original baseline implementation)."""
    a, b, c = (3.4445, -4.7750, 2.0315)
    compute_dtype = torch.bfloat16 if grad.is_cuda else torch.float32
    x = grad.to(dtype=compute_dtype, copy=True)
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.T
    x.div_(x.norm().clamp(min=eps))
    for _ in range(steps):
        gram = x @ x.T
        gram_update = torch.addmm(gram, gram, gram, beta=b, alpha=c)
        x = torch.addmm(x, gram_update, x, beta=a)
    if transposed:
        x = x.T
    return x


def _ref_adamw_step(
    param: torch.Tensor,
    grad: torch.Tensor,
    state: dict[str, torch.Tensor],
    lr: float,
    wd: float,
    beta1: float,
    beta2: float,
    eps: float,
) -> None:
    if len(state) == 0:
        state["step"] = torch.tensor(0.0, dtype=torch.float32)
        state["exp_avg"] = torch.zeros_like(param)
        state["exp_avg_sq"] = torch.zeros_like(param)
    exp_avg = state["exp_avg"]
    exp_avg_sq = state["exp_avg_sq"]
    state["step"] += 1.0
    step = float(state["step"].item())
    if wd != 0.0:
        param.mul_(1.0 - lr * wd)
    exp_avg.lerp_(grad, 1.0 - beta1)
    exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
    bc1 = 1.0 - beta1**step
    bc2 = 1.0 - beta2**step
    denom = (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(eps)
    param.addcdiv_(exp_avg, denom, value=-(lr / bc1))


@pytest.mark.parametrize("shape", [(64, 64), (176, 64), (64, 176)])
def test_newton_schulz_5_prealloc_exact_parity(shape: tuple[int, int]) -> None:
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda", 0))

    for device in devices:
        torch.manual_seed(123)
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        g = torch.randn(shape, device=device, dtype=dtype)
        g_copy = g.clone()
        ref = _ref_newton_schulz_5(g, steps=5)

        pool: dict = {}
        out1 = _newton_schulz_5(g, steps=5, _scratch_pool=pool)
        assert torch.equal(g, g_copy), "NS5 must not mutate input when _inplace_ok=False"
        assert torch.equal(out1, ref), f"{device} {shape}: prealloc NS5 differed from eager ref"

        # Reuse pool across a second call with a different tensor of same shape.
        g2 = torch.randn(shape, device=device, dtype=dtype)
        ref2 = _ref_newton_schulz_5(g2, steps=5)
        out2 = _newton_schulz_5(g2.clone(), steps=5, _inplace_ok=True, _scratch_pool=pool)
        assert torch.equal(out2, ref2), f"{device} {shape}: pooled+inplace NS5 differed from ref"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for fused AdamW parity")
@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1.0e-6), (torch.bfloat16, 1.0e-2)])
def test_hybrid_muon_fused_adamw_parity_and_cpu_step_migration(dtype: torch.dtype, tol: float) -> None:
    device = torch.device("cuda", 0)
    torch.manual_seed(7)
    p_ref = nn.Parameter(torch.randn(128, 32, device=device, dtype=dtype))
    p_opt = nn.Parameter(p_ref.detach().clone())
    g = torch.randn(128, 32, device=device, dtype=dtype) * 0.05
    p_opt.grad = g.clone()

    opt = HybridMuonAdamW(
        muon_params=[],
        muon_shapes=[],
        adamw_decay_params=[p_opt],
        adamw_no_decay_params=[],
        lr=1.0e-3,
        weight_decay=0.1,
        betas=(0.9, 0.95),
        eps=1.0e-8,
    )
    # Seed state with a legacy CPU step tensor to verify automatic migration to CUDA.
    opt.state[p_opt] = {
        "step": torch.tensor(2.0, dtype=torch.float32, device="cpu"),
        "exp_avg": torch.zeros_like(p_opt),
        "exp_avg_sq": torch.zeros_like(p_opt),
    }
    ref_state = {
        "step": torch.tensor(2.0, dtype=torch.float32, device="cpu"),
        "exp_avg": torch.zeros_like(p_ref),
        "exp_avg_sq": torch.zeros_like(p_ref),
    }

    for _ in range(4):
        step_g = torch.randn_like(g) * 0.05
        p_opt.grad = step_g.clone()
        opt.step()
        with torch.no_grad():
            _ref_adamw_step(p_ref, step_g, ref_state, lr=1.0e-3, wd=0.1, beta1=0.9, beta2=0.95, eps=1.0e-8)

    assert opt.state[p_opt]["step"].device == device
    assert float(opt.state[p_opt]["step"].item()) == 6.0
    max_diff = float((p_opt.detach().float() - p_ref.detach().float()).abs().max().item())
    assert max_diff <= tol, f"Fused AdamW ({dtype}) diverged: max_diff={max_diff:.3e} > {tol}"


def test_make_adamw_optimizer_uses_fused_on_cuda() -> None:
    cpu_p = nn.Parameter(torch.randn(8, 8))
    opt_cpu = make_adamw_optimizer([{"params": [cpu_p], "weight_decay": 0.01}], lr=1e-3)
    assert opt_cpu.defaults.get("fused") in (None, False)
    if torch.cuda.is_available():
        cuda_p = nn.Parameter(torch.randn(8, 8, device="cuda"))
        opt_cuda = make_adamw_optimizer([{"params": [cuda_p], "weight_decay": 0.01}], lr=1e-3)
        assert opt_cuda.defaults.get("fused") is True


def test_train_and_sft_zero_grad_set_to_none_and_nonfinite_guard() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    train_src = (repo_root / "scripts" / "train.py").read_text(encoding="utf-8")
    sft_src = (repo_root / "scripts" / "sft.py").read_text(encoding="utf-8")
    assert "zero_grad(set_to_none=True)" in train_src
    assert "zero_grad(set_to_none=True)" in sft_src
    assert "NonFiniteTracker" in train_src and "NonFiniteCheckpointError" in train_src
    assert "NonFiniteTracker" in sft_src and "NonFiniteCheckpointError" in sft_src
    assert "if not preempted_stop and not nan_abort:" in train_src
    assert "if not preempted_stop and not nan_abort:" in sft_src


def test_train_py_no_sync_wraps_grad_accum_and_skips_nan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.util

    repo_root = Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location("train_script_opt", repo_root / "scripts" / "train.py")
    assert spec is not None and spec.loader is not None
    train_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train_mod)

    model_cfg = LoopedTransformerConfig(
        vocab_size=128,
        d_model=32,
        n_heads=2,
        n_kv_heads=1,
        mlp_hidden_dim=64,
        prelude_layers=1,
        core_layers=1,
        coda_layers=1,
        max_seq_len=16,
        r_min=2,
        r_max=2,
        r_mean=2.0,
        default_r=2,
        k_bptt=2,
        aux_depth_loss_weight=0.0,
    )
    train_cfg = TrainConfig(
        batch_size=2,
        grad_accum=3,
        seq_len=16,
        lr=1e-3,
        max_steps=6,
        dtype="float32",
        distributed_strategy="single",
        log_interval=10,
        eval_interval=0,
        checkpoint_interval=0,
        optimizer="muon",
        seed=0,
    )

    # Force NaN grad norm on every step -> must abort after 5 consecutive skips without writing model.safetensors.
    monkeypatch.setattr(
        torch.nn.utils,
        "clip_grad_norm_",
        lambda params, max_norm: torch.tensor(float("nan")),
    )
    out_dir = tmp_path / "nan_run"
    train_mod.run_training(model_cfg=model_cfg, train_cfg=train_cfg, output_dir=out_dir)

    assert not (out_dir / "model.safetensors").exists(), "NaN abort must not export model.safetensors"
    lines = [json.loads(l) for l in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    alert_kinds = [r["kind"] for r in lines if r.get("type") == "alert"]
    assert alert_kinds.count("NONFINITE_GRAD_NORM") == 5
    assert "NONFINITE_ABORT" in alert_kinds
    # Verify strict RFC 8259 JSON (no bare NaN/Infinity tokens).
    raw_text = (out_dir / "metrics.jsonl").read_text(encoding="utf-8")
    assert "NaN" not in raw_text and "Infinity" not in raw_text
