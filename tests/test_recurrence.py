"""Gate 2: Verify invariant parameter count, linear FLOPs scaling, and mandatory input injection."""

from __future__ import annotations

import torch
from torch.utils.flop_counter import FlopCounterMode

from looped_tf import LoopedTransformerConfig, PreludeCoreCodaLM


def _make_config(default_r: int) -> LoopedTransformerConfig:
    return LoopedTransformerConfig(
        vocab_size=512,
        d_model=256,
        n_heads=4,
        n_kv_heads=2,
        mlp_hidden_dim=688,
        prelude_layers=2,
        core_layers=4,
        coda_layers=2,
        max_seq_len=128,
        default_r=default_r,
    )


def test_invariant_param_count_across_depth() -> None:
    model_r4 = PreludeCoreCodaLM(_make_config(default_r=4))
    model_r32 = PreludeCoreCodaLM(_make_config(default_r=32))
    assert model_r4.num_parameters() == model_r32.num_parameters()


def test_linear_flops_scaling_with_r() -> None:
    torch.manual_seed(0)
    cfg = _make_config(default_r=4)
    model = PreludeCoreCodaLM(cfg).eval()
    input_ids = torch.randint(0, cfg.vocab_size, (1, 16))
    e = model.run_prelude(input_ids)
    s0 = model.init_recurrent_state(e)

    depths = [4, 8, 16, 32]
    measured_flops: list[int] = []
    with torch.no_grad():
        for r in depths:
            with FlopCounterMode(display=False) as fc:
                _ = model(input_ids, num_steps=r, init_state=s0)
            measured_flops.append(fc.get_total_flops())

    # Finite-difference linearity: (F(32) - F(16)) / (F(16) - F(8)) == 2.0
    delta_hi = measured_flops[3] - measured_flops[2]
    delta_lo = measured_flops[2] - measured_flops[1]
    ratio = delta_hi / delta_lo
    assert abs(ratio - 2.0) < 0.01, f"Expected linear FLOPs ratio 2.0, got {ratio:.4f}"

    # Linear regression R^2 > 0.9999
    x = torch.tensor(depths, dtype=torch.float64)
    y = torch.tensor(measured_flops, dtype=torch.float64)
    x_mean, y_mean = x.mean(), y.mean()
    slope = ((x - x_mean) * (y - y_mean)).sum() / ((x - x_mean) ** 2).sum()
    intercept = y_mean - slope * x_mean
    y_hat = slope * x + intercept
    ss_res = ((y - y_hat) ** 2).sum()
    ss_tot = ((y - y_mean) ** 2).sum()
    r2 = float((1.0 - ss_res / ss_tot).item())
    assert r2 > 0.9999, f"Expected R^2 > 0.9999 for FLOPs vs r, got {r2:.6f}"


def test_adapter_invoked_every_loop_step_and_injection_matters() -> None:
    torch.manual_seed(1)
    cfg = _make_config(default_r=6)
    model = PreludeCoreCodaLM(cfg).eval()
    input_ids = torch.randint(0, cfg.vocab_size, (2, 16))
    e = model.run_prelude(input_ids)
    s0 = model.init_recurrent_state(e)

    call_count = 0

    def _hook(_mod: torch.nn.Module, _inp: tuple[torch.Tensor, ...], _out: torch.Tensor) -> None:
        nonlocal call_count
        call_count += 1

    handle = model.adapter.register_forward_hook(_hook)
    try:
        with torch.no_grad():
            out_real = model(input_ids, num_steps=6, init_state=s0)
            s_zero = s0
            for i in range(6):
                s_zero = model.core_step(s_zero, torch.zeros_like(e), step_idx=i)
            logits_zero = model.run_coda(s_zero)
    finally:
        handle.remove()

    assert call_count == 12, f"Expected 6 + 6 adapter calls, got {call_count}"
    max_diff = float((out_real.logits - logits_zero).abs().max().item())
    assert max_diff > 1e-2, f"Input injection `e` had negligible effect: max_diff={max_diff}"
