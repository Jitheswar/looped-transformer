"""Compile & Triton optimization regression tests (compile-triton track)."""

from __future__ import annotations

import warnings

import pytest
import torch
import torch._dynamo
import torch.nn.functional as F

from looped_tf import LoopedTransformerConfig, PreludeCoreCodaLM
from looped_tf.model import _ce_inplace_fwd_bwd_kernel, chunked_linear_cross_entropy
from looped_tf.train_step import tbptt_forward_and_loss


def _cfg(**overrides) -> LoopedTransformerConfig:
    kwargs = dict(
        vocab_size=512,
        d_model=128,
        n_heads=4,
        n_kv_heads=2,
        mlp_hidden_dim=352,
        prelude_layers=2,
        core_layers=4,
        coda_layers=2,
        max_seq_len=128,
        r_min=1,
        r_max=32,
        r_mean=12.0,
        r_sigma=0.5,
        default_r=12,
        k_bptt=4,
        aux_depth_loss_weight=0.1,
        use_qk_norm=True,
        use_gated_attn=True,
        use_mtp=True,
        mtp_loss_weight=0.3,
    )
    kwargs.update(overrides)
    return LoopedTransformerConfig(**kwargs)


def test_position_ids_zero_graph_breaks_and_capacity_growth() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for compiled position_ids graph-break test")

    device = torch.device("cuda")
    cfg = _cfg(use_mtp=False, max_seq_len=64)
    torch.manual_seed(0)
    model = PreludeCoreCodaLM(cfg).to(device=device).train()
    model.compile_modules(mode="default")

    x = torch.randint(0, cfg.vocab_size, (2, 32), device=device)
    y = torch.randint(0, cfg.vocab_size, (2, 32), device=device)
    pos_2d = torch.arange(32, device=device).unsqueeze(0).expand(2, -1).contiguous()
    pos_1d = torch.arange(32, device=device)

    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()

    for r in (6, 4, 8):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(x, num_steps=r, position_ids=pos_2d, aux_step_idx=r - 2, tbptt_k=4, labels=y)
            loss = out.loss_main + 0.1 * out.loss_aux
        loss.backward()
        model.zero_grad(set_to_none=True)

    # Also test 1D position_ids beyond initial max_seq_len (must grow safely without OOB).
    pos_ext = torch.arange(80, 112, device=device)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_ext = model(x, num_steps=4, position_ids=pos_ext)
    assert model.rope.cos_cached.shape[0] >= 112
    assert torch.isfinite(out_ext.logits).all()

    # Also test direct core_step / run_coda calls with extended position_ids on compiled model.
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        pos_ext2 = torch.arange(140, 172, device=device)
        e = model.run_prelude(x)
        s = model.core_step(e, e, step_idx=0, position_ids=pos_ext2)
        logits = model.run_coda(s, position_ids=pos_ext2)
    assert model.rope.cos_cached.shape[0] >= 172
    assert torch.isfinite(logits).all()

    c = torch._dynamo.utils.counters
    assert sum(c["graph_break"].values()) == 0, f"Unexpected graph breaks: {dict(c['graph_break'])}"
    assert sum(c["recompiles"].values()) == 0, f"Unexpected recompiles: {dict(c['recompiles'])}"


def test_fp32_master_weights_autocast_train_eval_no_recompile_limit(
    caplog: pytest.LogCaptureFixture,
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for fp32 master + autocast(bf16) compile test")

    device = torch.device("cuda")
    cfg = _cfg(use_mtp=True, vocab_size=1024)
    torch.manual_seed(11)
    model = PreludeCoreCodaLM(cfg).to(device=device).train()
    model.compile_modules(mode="default")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    x = torch.randint(0, cfg.vocab_size, (2, 64), device=device)
    y = torch.randint(0, cfg.vocab_size, (2, 64), device=device)

    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        # Warmup covering r > k_bptt and r <= k_bptt
        for r in (12, 4, 16):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = tbptt_forward_and_loss(
                    model, x, y, cfg, num_steps=r, aux_step_idx=(r - 2), k_bptt=4
                )
            out.loss.backward()
            opt.step()

        warm_graphs = torch._dynamo.utils.counters["stats"].get("unique_graphs", 0)
        torch._dynamo.utils.counters.clear()

        for r in (8, 14, 6, 10, 4, 12):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = tbptt_forward_and_loss(
                    model, x, y, cfg, num_steps=r, aux_step_idx=(r - 2), k_bptt=4
                )
            assert torch.isfinite(out.loss)
            out.loss.backward()
            opt.step()

        # Eval phase (matches scripts/train.py eval_depths)
        model.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for r in (4, 8, 16):
                ev = model(x, num_steps=r)
                assert torch.isfinite(ev.logits).all()

    assert "recompile_limit" not in caplog.text, f"Hit dynamo recompile_limit: {caplog.text}"
    assert not any("recompile_limit" in str(w.message) for w in caught)
    assert warm_graphs <= 8, f"Expected <= 8 warmup graphs, got {warm_graphs}"
    assert sum(torch._dynamo.utils.counters["graph_break"].values()) == 0
    assert sum(torch._dynamo.utils.counters["recompiles"].values()) == 0


def test_compiled_vs_eager_fp32_master_autocast_parity() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for compiled vs eager parity test")

    device = torch.device("cuda")
    cfg = _cfg(use_mtp=True, vocab_size=1024)
    torch.manual_seed(23)
    eager = PreludeCoreCodaLM(cfg).to(device=device).train()
    compiled = PreludeCoreCodaLM(cfg).to(device=device).train()
    compiled.load_state_dict(eager.state_dict(), strict=True)
    compiled.compile_modules(mode="default")

    x = torch.randint(0, cfg.vocab_size, (2, 64), device=device)
    y = torch.randint(0, cfg.vocab_size, (2, 64), device=device)
    pos = torch.arange(64, device=device).unsqueeze(0).expand(2, -1).contiguous()
    with torch.no_grad():
        e_ref = eager.run_prelude(x, position_ids=pos)
        s0 = eager.init_recurrent_state(
            e_ref, generator=torch.Generator(device=device).manual_seed(99)
        )

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        le = eager(x, num_steps=8, position_ids=pos, init_state=s0, tbptt_k=4).logits
        lc = compiled(x, num_steps=8, position_ids=pos, init_state=s0, tbptt_k=4).logits
    assert torch.allclose(le.float(), lc.float(), atol=5.0e-2, rtol=5.0e-2)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        oe = tbptt_forward_and_loss(
            eager, x, y, cfg, num_steps=8, aux_step_idx=6, k_bptt=4, init_state=s0
        )
        oc = tbptt_forward_and_loss(
            compiled, x, y, cfg, num_steps=8, aux_step_idx=6, k_bptt=4, init_state=s0
        )
    oe.loss.backward()
    oc.loss.backward()

    assert abs(float(oe.loss_main.item()) - float(oc.loss_main.item())) <= 5.0e-2
    assert abs(float(oe.loss_aux.item()) - float(oc.loss_aux.item())) <= 5.0e-2
    assert abs(float(oe.loss_mtp.item()) - float(oc.loss_mtp.item())) <= 5.0e-2

    ne = sum(float(p.grad.detach().float().pow(2).sum().item()) for p in eager.parameters() if p.grad is not None) ** 0.5
    nc = sum(float(p.grad.detach().float().pow(2).sum().item()) for p in compiled.parameters() if p.grad is not None) ** 0.5
    assert abs(ne - nc) / max(ne, 1e-8) <= 5.0e-2


def test_chunked_ce_fullgraph_compile_and_triton_correctness() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for Triton CE compile & correctness test")

    device = torch.device("cuda")
    torch.manual_seed(17)

    # 1. Verify torch.compile(fullgraph=True) traces _ChunkedLinearCrossEntropyFn cleanly.
    h_ref = torch.randn(2, 32, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
    w_ref = torch.randn(1024, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
    y = torch.randint(0, 1024, (2, 32), device=device)
    y[0, :5] = -100

    loss_ref = chunked_linear_cross_entropy(h_ref, w_ref, y, chunk_size=32)
    loss_ref.backward()

    h_c = h_ref.detach().clone().requires_grad_(True)
    w_c = w_ref.detach().clone().requires_grad_(True)
    torch._dynamo.reset()
    cfn = torch.compile(lambda a, b, c: chunked_linear_cross_entropy(a, b, c, chunk_size=32), fullgraph=True)
    loss_c = cfn(h_c, w_c, y)
    loss_c.backward()

    assert torch.allclose(loss_c, loss_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(h_c.grad, h_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(w_c.grad, w_ref.grad, atol=1e-5, rtol=1e-5)

    # 2. Verify production Triton kernel tile (BLOCK_SIZE=4096, num_warps=8) at V=50304.
    V, C = 50304, 128
    logits_orig = torch.randn(C, V, device=device, dtype=torch.bfloat16)
    labels = torch.randint(0, V, (C,), device=device, dtype=torch.long)
    labels[::11] = -100
    ref_nll = F.cross_entropy(logits_orig.float(), labels, ignore_index=-100, reduction="none")
    ref_p = F.softmax(logits_orig.float(), dim=-1)
    vm = labels != -100
    ref_p[vm, labels[vm]] -= 1.0
    ref_p[~vm] = 0.0
    ref_p = ref_p.to(torch.bfloat16)

    for _ in range(5):
        buf = logits_orig.clone()
        nll = torch.full((C,), -999.0, device=device, dtype=torch.float32)
        compiled = _ce_inplace_fwd_bwd_kernel[(C,)](
            buf, labels, nll, buf.stride(0),
            V=V, ignore_index=-100, BLOCK_SIZE=4096, WRITE_GRAD=True,
            num_warps=8,
        )
        torch.cuda.synchronize()
        assert compiled.n_spills == 0
        assert torch.allclose(nll, ref_nll, atol=1e-4, rtol=1e-4)
        assert torch.allclose(buf.float(), ref_p.float(), atol=1e-4, rtol=1e-4)
