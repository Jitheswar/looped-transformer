"""Gate 3: Verify flat peak VRAM under TBPTT (k=8) across r = 8, 32, 64 and full gradient flow."""

from __future__ import annotations

import gc

import pytest
import torch

from looped_tf import LoopedTransformerConfig, PreludeCoreCodaLM
from looped_tf.sampling import sample_lognormal_poisson
from looped_tf.train_step import tbptt_forward_and_loss


def _make_config(aux_weight: float = 0.0) -> LoopedTransformerConfig:
    return LoopedTransformerConfig(
        vocab_size=2048,
        d_model=256,
        n_heads=4,
        n_kv_heads=2,
        mlp_hidden_dim=688,
        prelude_layers=2,
        core_layers=4,
        coda_layers=2,
        max_seq_len=256,
        r_min=1,
        r_max=64,
        r_mean=16.0,
        r_sigma=0.5,
        k_bptt=8,
        aux_depth_loss_weight=aux_weight,
    )


def test_lognormal_poisson_bounds_and_mean() -> None:
    gen = torch.Generator().manual_seed(42)
    samples = [
        sample_lognormal_poisson(r_mean=16.0, r_sigma=0.5, r_min=2, r_max=48, generator=gen)
        for _ in range(2000)
    ]
    assert all(2 <= s <= 48 for s in samples)
    emp_mean = sum(samples) / len(samples)
    assert 13.0 < emp_mean < 19.0, f"Empirical mean {emp_mean:.2f} too far from 16.0"


def _measure_peak_vram(
    model: PreludeCoreCodaLM,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    cfg: LoopedTransformerConfig,
    r: int,
    aux_step_idx: int | None = None,
) -> int:
    model.zero_grad(set_to_none=True)
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = tbptt_forward_and_loss(
            model,
            input_ids,
            labels,
            cfg,
            num_steps=r,
            aux_step_idx=aux_step_idx,
            k_bptt=8,
        )
    out.loss.backward()
    torch.cuda.synchronize()
    peak = int(torch.cuda.max_memory_allocated())
    model.zero_grad(set_to_none=True)
    del out
    return peak


@pytest.mark.parametrize("aux_weight", [0.0, 0.1])
def test_tbptt_flat_peak_vram_across_depths(aux_weight: float) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for peak VRAM test")

    torch.manual_seed(0)
    device = torch.device("cuda")
    cfg = _make_config(aux_weight=aux_weight)
    model = PreludeCoreCodaLM(cfg).to(device=device, dtype=torch.bfloat16).train()
    input_ids = torch.randint(0, cfg.vocab_size, (8, 128), device=device)
    labels = torch.randint(0, cfg.vocab_size, (8, 128), device=device)

    # Warmup CUDA kernels and allocator.
    _ = _measure_peak_vram(
        model,
        input_ids,
        labels,
        cfg,
        r=8,
        aux_step_idx=(4 if aux_weight > 0 else None),
    )

    peaks: dict[int, int] = {}
    for r in (8, 32, 64):
        aux_idx = (r - 4) if aux_weight > 0 else None
        peaks[r] = _measure_peak_vram(model, input_ids, labels, cfg, r=r, aux_step_idx=aux_idx)

    lo = min(peaks.values())
    hi = max(peaks.values())
    rel_spread = (hi - lo) / lo
    assert rel_spread <= 0.05, (
        f"Peak VRAM variance exceeded 5% (aux={aux_weight}): "
        f"{ {k: round(v / 1e6, 2) for k, v in peaks.items()} } MB (spread={rel_spread:.4f})"
    )


def test_tbptt_gradient_flow_all_components() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    torch.manual_seed(123)
    cfg = _make_config(aux_weight=0.1)
    model = PreludeCoreCodaLM(cfg).to(device=device, dtype=dtype).train()
    input_ids = torch.randint(0, cfg.vocab_size, (4, 32), device=device)
    labels = torch.randint(0, cfg.vocab_size, (4, 32), device=device)

    out = tbptt_forward_and_loss(
        model, input_ids, labels, cfg, num_steps=32, aux_step_idx=27, k_bptt=8
    )
    assert out.num_steps == 32
    assert out.k_bptt == 8
    assert out.loss_aux is not None and torch.isfinite(out.loss_aux)
    out.loss.backward()

    def _has_nonzero_grad(module: torch.nn.Module) -> bool:
        return any(p.grad is not None and p.grad.float().abs().sum().item() > 0.0 for p in module.parameters())

    assert _has_nonzero_grad(model.tok_emb), "No grad in tok_emb"
    for i, blk in enumerate(model.prelude):
        assert _has_nonzero_grad(blk), f"No grad in prelude[{i}]"
    assert _has_nonzero_grad(model.adapter), "No grad in adapter"
    for i, blk in enumerate(model.core):
        assert _has_nonzero_grad(blk), f"No grad in core[{i}]"
    for i, blk in enumerate(model.coda):
        assert _has_nonzero_grad(blk), f"No grad in coda[{i}]"
    assert _has_nonzero_grad(model.lm_head), "No grad in lm_head"
