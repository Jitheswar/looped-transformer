"""Gate 4: Verify KV cache parity (strict fp32 + bf16 prob/logit bounds) and r-invariant memory."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from looped_tf import (
    CopyOnExitCache,
    ExactDepthCache,
    LoopedTransformerConfig,
    PreludeCoreCodaLM,
    RecycledFinalStateCache,
    create_kv_cache,
)


def _make_config(mode: str = "recycled") -> LoopedTransformerConfig:
    return LoopedTransformerConfig(
        vocab_size=512,
        d_model=256,
        n_heads=4,
        n_kv_heads=2,
        mlp_hidden_dim=688,
        prelude_layers=2,
        core_layers=4,
        coda_layers=2,
        max_seq_len=64,
        kv_cache_mode=mode,
    )


def _decode_token_by_token(
    model: PreludeCoreCodaLM,
    input_ids: torch.Tensor,
    init_state: torch.Tensor,
    num_steps: int,
    cache: RecycledFinalStateCache | CopyOnExitCache | ExactDepthCache,
) -> torch.Tensor:
    _, seq_len = input_ids.shape
    device = input_ids.device
    chunks: list[torch.Tensor] = []
    with torch.no_grad():
        for t in range(seq_len):
            pos = torch.tensor([t], device=device, dtype=torch.long)
            out = model(
                input_ids[:, t : t + 1],
                num_steps=num_steps,
                position_ids=pos,
                kv_cache=cache,
                init_state=init_state[:, t : t + 1, :],
            )
            cache.commit_exit(position_ids=pos)
            chunks.append(out.logits)
    return torch.cat(chunks, dim=1)


def _require_cuda_bf16() -> tuple[torch.device, torch.dtype]:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for bf16 KV parity test")
    return torch.device("cuda"), torch.bfloat16


def test_cache_memory_invariant_to_r() -> None:
    cfg = _make_config()
    footprints_recycled: list[int] = []
    footprints_coe: list[int] = []
    expected_layers = cfg.prelude_layers + cfg.core_layers + cfg.coda_layers

    for r in (1, 8, 32, 64):
        c_rec = create_kv_cache(cfg, batch_size=2, max_seq_len=64, mode="recycled", num_steps=r)
        c_coe = create_kv_cache(cfg, batch_size=2, max_seq_len=64, mode="copy_on_exit", num_steps=r)
        assert c_rec.num_cached_layers == expected_layers
        assert c_coe.num_cached_layers == expected_layers
        footprints_recycled.append(c_rec.memory_footprint_bytes())
        footprints_coe.append(c_coe.memory_footprint_bytes())

    assert len(set(footprints_recycled)) == 1
    assert len(set(footprints_coe)) == 1


@pytest.mark.parametrize(
    ("mode", "num_steps"),
    [("recycled", 1), ("copy_on_exit", 1), ("exact_depth", 4), ("exact_depth", 8)],
)
def test_exact_fp32_parity_strict(mode: str, num_steps: int) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    cfg = _make_config(mode=mode)
    model = PreludeCoreCodaLM(cfg).to(device=device, dtype=torch.float32).eval()

    input_ids = torch.randint(0, cfg.vocab_size, (2, 16), device=device)
    with torch.no_grad():
        e = model.run_prelude(input_ids)
        gen = torch.Generator(device=device).manual_seed(99)
        s0 = model.init_recurrent_state(e, generator=gen)
        uncached = model(input_ids, num_steps=num_steps, init_state=s0).logits

    cache = create_kv_cache(
        cfg,
        batch_size=2,
        max_seq_len=64,
        device=device,
        dtype=torch.float32,
        num_steps=num_steps,
        mode=mode,
    )
    cached = _decode_token_by_token(model, input_ids, s0, num_steps=num_steps, cache=cache)

    max_diff = float((uncached - cached).abs().max().item())
    assert max_diff <= 1.0e-4, f"fp32 mode={mode} r={num_steps} max_diff={max_diff:.6e} > 1e-4"


@pytest.mark.parametrize(
    ("mode", "num_steps", "logit_tol"),
    [
        ("recycled", 1, 0.04),
        ("copy_on_exit", 1, 0.04),
        ("exact_depth", 4, 0.08),
        ("exact_depth", 8, 0.15),
    ],
)
def test_bf16_full_sequence_vs_cached_parity(mode: str, num_steps: int, logit_tol: float) -> None:
    device, dtype = _require_cuda_bf16()
    torch.manual_seed(1)
    cfg = _make_config(mode=mode)
    model = PreludeCoreCodaLM(cfg).to(device=device, dtype=dtype).eval()

    input_ids = torch.randint(0, cfg.vocab_size, (2, 16), device=device)
    with torch.no_grad():
        e = model.run_prelude(input_ids)
        gen = torch.Generator(device=device).manual_seed(101)
        s0 = model.init_recurrent_state(e, generator=gen)
        uncached = model(input_ids, num_steps=num_steps, init_state=s0).logits
        uncached_tok0_single = model(
            input_ids[:, :1], num_steps=num_steps, init_state=s0[:, :1, :]
        ).logits

    cache = create_kv_cache(
        cfg,
        batch_size=2,
        max_seq_len=64,
        device=device,
        dtype=dtype,
        num_steps=num_steps,
        mode=mode,
    )
    cached = _decode_token_by_token(model, input_ids, s0, num_steps=num_steps, cache=cache)

    # 1. Token-0 cached vs single-token uncached (same GEMV kernel path): strictly <= 1e-3.
    tok0_diff = float((cached[:, :1, :] - uncached_tok0_single).abs().max().item())
    assert tok0_diff <= 1.0e-3, f"bf16 tok0 mismatch mode={mode} r={num_steps}: {tok0_diff:.6e}"

    # 2. Softmax probability parity across the full sequence: strictly <= 1e-3.
    p_unc = F.softmax(uncached.float(), dim=-1)
    p_cac = F.softmax(cached.float(), dim=-1)
    prob_diff = float((p_unc - p_cac).abs().max().item())
    assert prob_diff <= 1.0e-3, f"bf16 prob mismatch mode={mode} r={num_steps}: {prob_diff:.6e}"

    # 3. Cosine similarity of flattened logits >= 0.998 (36 bf16 layers at r=8; >=0.999 for r<=4).
    cos_sim = float(F.cosine_similarity(uncached.float().flatten(), cached.float().flatten(), dim=0).item())
    min_cos = 0.999 if num_steps <= 4 else 0.998
    assert cos_sim >= min_cos, f"bf16 cosine sim too low mode={mode} r={num_steps}: {cos_sim:.6f}"

    # 4. Logit max abs diff bounded to irreducible bf16 GEMM-vs-GEMV floor.
    logit_diff = float((uncached - cached).abs().max().item())
    assert logit_diff <= logit_tol, (
        f"bf16 logit diff exceeded floor mode={mode} r={num_steps}: {logit_diff:.6f} > {logit_tol}"
    )


@pytest.mark.parametrize("num_steps", [4, 8])
def test_recycled_vs_copy_on_exit_multistep_bf16(num_steps: int) -> None:
    device, dtype = _require_cuda_bf16()
    torch.manual_seed(2)
    cfg = _make_config(mode="recycled")
    model = PreludeCoreCodaLM(cfg).to(device=device, dtype=dtype).eval()

    input_ids = torch.randint(0, cfg.vocab_size, (2, 16), device=device)
    with torch.no_grad():
        e = model.run_prelude(input_ids)
        gen = torch.Generator(device=device).manual_seed(77)
        s0 = model.init_recurrent_state(e, generator=gen)

    c_rec = RecycledFinalStateCache(cfg, batch_size=2, max_seq_len=64, device=device, dtype=dtype)
    c_coe = CopyOnExitCache(
        cfg, batch_size=2, max_seq_len=64, max_scratch_len=1, device=device, dtype=dtype
    )
    out_rec = _decode_token_by_token(model, input_ids, s0, num_steps=num_steps, cache=c_rec)
    out_coe = _decode_token_by_token(model, input_ids, s0, num_steps=num_steps, cache=c_coe)

    diff_caches = float((out_rec - out_coe).abs().max().item())
    assert diff_caches <= 1.0e-3, f"recycled vs copy_on_exit r={num_steps} diff={diff_caches:.6f}"


def test_recycled_fixed_point_multistep_parity() -> None:
    """At a contractive fixed point s*, Recycled cache matches uncached full-seq at r=4."""
    device, _ = _require_cuda_bf16()
    torch.manual_seed(3)
    cfg = _make_config(mode="recycled")
    model_fp32 = PreludeCoreCodaLM(cfg).to(device=device, dtype=torch.float32).eval()

    # Make the Core + recurrent adapter contractive so fixed-point iteration converges rapidly.
    with torch.no_grad():
        model_fp32.adapter.weight[:, : cfg.d_model].mul_(0.5)
        for blk in model_fp32.core:
            blk.attn_block.norm_post.weight.mul_(0.01)
            blk.mlp_block.norm_post.weight.mul_(0.01)

    input_ids = torch.randint(0, cfg.vocab_size, (2, 16), device=device)
    with torch.no_grad():
        e = model_fp32.run_prelude(input_ids)
        s_star = model_fp32.init_recurrent_state(
            e, generator=torch.Generator(device=device).manual_seed(55)
        )
        for i in range(24):
            s_star = model_fp32.core_step(s_star, e, step_idx=i)
        s_next = model_fp32.core_step(s_star, e, step_idx=24)
        fp_residual = float((s_next - s_star).norm(dim=-1).max().item())
        assert fp_residual < 1.0e-3, f"Expected fixed point convergence, residual={fp_residual:.6e}"

        # fp32 strict parity: logits max_abs_diff <= 1e-3.
        unc_fp32 = model_fp32(input_ids, num_steps=4, init_state=s_star).logits
    c_fp32 = RecycledFinalStateCache(cfg, batch_size=2, max_seq_len=64, device=device, dtype=torch.float32)
    cac_fp32 = _decode_token_by_token(model_fp32, input_ids, s_star, num_steps=4, cache=c_fp32)
    diff_fp32 = float((unc_fp32 - cac_fp32).abs().max().item())
    assert diff_fp32 <= 1.0e-3, f"fp32 fixed-point recycled r=4 diff={diff_fp32:.6e} > 1e-3"

    # CUDA bf16 softmax probability parity: max_abs_diff <= 1e-3.
    model_bf16 = model_fp32.to(dtype=torch.bfloat16)
    s_star_bf16 = s_star.to(dtype=torch.bfloat16)
    with torch.no_grad():
        unc_bf16 = model_bf16(input_ids, num_steps=4, init_state=s_star_bf16).logits
    c_bf16 = RecycledFinalStateCache(cfg, batch_size=2, max_seq_len=64, device=device, dtype=torch.bfloat16)
    cac_bf16 = _decode_token_by_token(model_bf16, input_ids, s_star_bf16, num_steps=4, cache=c_bf16)
    prob_diff_bf16 = float(
        (F.softmax(unc_bf16.float(), dim=-1) - F.softmax(cac_bf16.float(), dim=-1)).abs().max().item()
    )
    assert prob_diff_bf16 <= 1.0e-3, f"bf16 fixed-point recycled r=4 prob_diff={prob_diff_bf16:.6e} > 1e-3"


def test_copy_on_exit_reset_clears_scratch() -> None:
    cfg = _make_config(mode="copy_on_exit")
    cache = CopyOnExitCache(cfg, batch_size=2, max_seq_len=16, max_scratch_len=4, device="cpu")
    cache.k_cache.fill_(1.0)
    cache.v_cache.fill_(2.0)
    cache.k_scratch.fill_(3.0)
    cache.v_scratch.fill_(4.0)
    cache._last_scratch_len.fill_(2)
    cache.reset()
    assert float(cache.k_cache.abs().max()) == 0.0
    assert float(cache.v_cache.abs().max()) == 0.0
    assert float(cache.k_scratch.abs().max()) == 0.0
    assert float(cache.v_scratch.abs().max()) == 0.0
    assert int(cache._last_scratch_len.abs().max()) == 0


def test_cdb_cached_log_p_matches_reference_kl() -> None:
    from looped_tf.halting import CDBRequest, ContinuousDepthBatcher, compute_step_kl

    torch.manual_seed(9)
    cfg = _make_config(mode="recycled")
    model = PreludeCoreCodaLM(cfg).eval()
    tau = 0.05
    r_min, r_max = 2, 8

    toks = [3, 17, 42, 99, 128, 255]
    reqs = []
    ref_depths = []
    ref_logits = []
    for idx, tok in enumerate(toks):
        t = torch.tensor([[tok]], dtype=torch.long)
        pos = torch.tensor([[0]], dtype=torch.long)
        e = model.run_prelude(t, position_ids=pos)
        s0 = torch.randn_like(e)
        reqs.append(CDBRequest(request_id=idx, token_id=tok, position=0, init_state=s0.squeeze(0)))

        # Reference step-by-step KL halting using compute_step_kl.
        s = s0
        prev_logits = None
        halt_d = r_max
        for d in range(1, r_max + 1):
            s = model.core_step(s, e, step_idx=d - 1, position_ids=pos)
            cur = model.run_logit_lens(s).squeeze(1)
            if prev_logits is not None and d >= r_min:
                kl_val = float(compute_step_kl(cur, prev_logits).item())
                if kl_val < tau:
                    halt_d = d
                    break
            prev_logits = cur
        ref_depths.append(halt_d)
        ref_logits.append(model.run_coda(s, position_ids=pos).squeeze(1))

    batcher = ContinuousDepthBatcher(
        model,
        max_active_slots=3,
        min_stage_batch=2,
        r_min=r_min,
        r_max=r_max,
        tau=tau,
        halting_probe="logit_lens",
        use_kv_cache=False,
    )
    res = batcher.run(reqs, sync_cuda=False)
    assert res.exit_depths.tolist() == ref_depths
    ref_logits_t = torch.cat(ref_logits, dim=0)
    assert torch.allclose(res.logits, ref_logits_t, atol=1.0e-5, rtol=1.0e-5)
