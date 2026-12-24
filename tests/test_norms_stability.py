"""Gate 1: Verify bounded RMS norms and zero NaN/Inf across r = 1..64."""

from __future__ import annotations

import pytest
import torch

from looped_tf import LoopedTransformerConfig, PreludeCoreCodaLM, SandwichNorm


def _rms(x: torch.Tensor) -> float:
    return float(x.detach().float().pow(2).mean().sqrt().item())


def _tiny_config() -> LoopedTransformerConfig:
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
        use_step_embeddings=False,
    )


def test_core_uses_sandwich_norm_and_no_step_embeddings() -> None:
    cfg = _tiny_config()
    model = PreludeCoreCodaLM(cfg)

    assert model.step_emb is None
    for block in model.prelude:
        assert not block.sandwich_norm
    for block in model.coda:
        assert not block.sandwich_norm
    for block in model.core:
        assert block.sandwich_norm
        assert isinstance(block.attn_block, SandwichNorm)
        assert isinstance(block.mlp_block, SandwichNorm)


def test_init_recurrent_state_is_noise_matched_to_embedding_rms() -> None:
    cfg = _tiny_config()
    model = PreludeCoreCodaLM(cfg)
    torch.manual_seed(0)
    input_ids = torch.randint(0, cfg.vocab_size, (4, 32))
    e = model.run_prelude(input_ids)
    g = torch.Generator(device=e.device).manual_seed(123)
    s0 = model.init_recurrent_state(e, generator=g)

    assert s0.shape == e.shape
    assert not torch.allclose(s0, e)

    rms_e = _rms(e)
    rms_s0 = _rms(s0)
    ratio = rms_s0 / rms_e
    assert 0.8 < ratio < 1.2, f"Expected s0 RMS matched to e RMS, got ratio={ratio:.3f}"


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_bounded_rms_norms_across_depths(dtype: torch.dtype) -> None:
    if dtype == torch.bfloat16 and not torch.cuda.is_available():
        pytest.skip("CUDA required for bf16 stability check")
    device = torch.device("cuda" if dtype == torch.bfloat16 else "cpu")

    torch.manual_seed(42)
    cfg = _tiny_config()
    model = PreludeCoreCodaLM(cfg).to(device=device, dtype=dtype).eval()
    input_ids = torch.randint(0, cfg.vocab_size, (2, 64), device=device)

    e = model.run_prelude(input_ids)
    g = torch.Generator(device=device).manual_seed(7)
    s0 = model.init_recurrent_state(e, generator=g)

    rms_by_r: dict[int, float] = {}
    with torch.no_grad():
        for r in (1, 8, 32, 64):
            out = model(input_ids, num_steps=r, init_state=s0, return_trajectory=True)
            assert out.trajectory is not None and len(out.trajectory) == r
            assert torch.isfinite(out.logits).all(), f"Non-finite logits at r={r} ({dtype})"
            assert torch.isfinite(out.final_state).all(), f"Non-finite state at r={r} ({dtype})"

            for idx, state in enumerate(out.trajectory):
                s_rms = _rms(state)
                assert 0.01 < s_rms < 15.0, f"Unbounded RMS {s_rms} at step {idx + 1}/{r}"

            rms_by_r[r] = _rms(out.final_state)

    growth = rms_by_r[64] / rms_by_r[8]
    assert growth < 2.0, f"RMS grew excessively from r=8 to r=64: {rms_by_r} (ratio={growth:.3f})"
