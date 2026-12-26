"""Pass 1 Track B regression tests (model math, precision, attention, norms, stateloop, optim, sampling)."""

from __future__ import annotations

import datetime
import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp.wrap import ModuleWrapPolicy

from looped_tf.attention import GQAAttention, RotaryEmbedding, _merge_attn_masks
from looped_tf.blocks import TransformerBlock
from looped_tf.config import LoopedTransformerConfig, TrainConfig
from looped_tf.model import PreludeCoreCodaLM, chunked_linear_cross_entropy
from looped_tf.norms import RMSNorm
from looped_tf.optim import (
    HybridMuonAdamW,
    _clean_param_name,
    _newton_schulz_5,
    build_optimizer,
)
from looped_tf.sampling import _sample_one_on_rank0, sample_depth_distributed
from looped_tf.stateloop import StateLoopCell


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _fsdp_unused_muon_worker(rank: int, world_size: int, port: int, use_cuda: bool) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=world_size,
        timeout=datetime.timedelta(seconds=30),
    )
    try:
        device = torch.device("cuda:0") if use_cuda else torch.device("cpu")
        torch.manual_seed(123)
        cfg = LoopedTransformerConfig(
            vocab_size=256,
            d_model=64,
            n_heads=4,
            n_kv_heads=2,
            mlp_hidden_dim=128,
            prelude_layers=1,
            core_layers=1,
            coda_layers=1,
            max_seq_len=32,
            use_mtp=True,
        )
        tcfg = TrainConfig(optimizer="muon", lr=1.0e-3)
        base = PreludeCoreCodaLM(cfg).to(device)
        orig_shapes = {k: tuple(v.shape) for k, v in base.named_parameters()}
        fsdp_kwargs = {
            "auto_wrap_policy": ModuleWrapPolicy({TransformerBlock}),
            "use_orig_params": True,
        }
        if use_cuda:
            fsdp_kwargs["device_id"] = device
        fsdp_model = FSDP(base, **fsdp_kwargs)
        opt = build_optimizer(fsdp_model, tcfg, orig_shapes=orig_shapes)

        # Snapshot unused mtp_head.block and active core params before step.
        mtp_before = {
            k: p.detach().clone()
            for k, p in fsdp_model.named_parameters()
            if "mtp_head.block" in k
        }
        core_before = {
            k: p.detach().clone()
            for k, p in fsdp_model.named_parameters()
            if ".core." in k and p.numel() > 0
        }

        # Forward without mtp_next_tokens leaves mtp_head.block FSDP unit with grad=None.
        x = torch.randint(0, 256, (2, 8), device=device)
        y = torch.randint(0, 256, (2, 8), device=device)
        out = fsdp_model(x, num_steps=2, labels=y)
        assert out.loss_main is not None
        out.loss_main.backward()

        opt.step()

        # Unused mtp_head.block shards must remain unchanged; active core shards must update.
        for k, p in fsdp_model.named_parameters():
            if k in mtp_before:
                assert torch.equal(p.detach(), mtp_before[k]), f"Unused param {k} changed"
            if k in core_before:
                assert not torch.equal(p.detach(), core_before[k]), f"Active param {k} did not update"
    finally:
        dist.destroy_process_group()


def test_bh1_fsdp1_muon_unused_param_skips_cleanly() -> None:
    """[B-H1] HybridMuonAdamW skips unused FSDP1 ModuleWrapPolicy Muon params without crashing/hanging."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for FSDP1 test")
    port = _find_free_port()
    mp.spawn(
        _fsdp_unused_muon_worker,
        args=(2, port, True),
        nprocs=2,
        join=True,
    )


def test_bh3_core_step_stateful_per_row_step_idx_tensor() -> None:
    """[B-H3] core_step_stateful supports 1D per-row Tensor step_idx for step_emb (with clamping)."""
    torch.manual_seed(0)
    cfg = LoopedTransformerConfig(
        vocab_size=128,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        mlp_hidden_dim=128,
        prelude_layers=1,
        core_layers=1,
        coda_layers=1,
        max_seq_len=32,
        r_max=4,
        use_step_embeddings=True,
    )
    model = PreludeCoreCodaLM(cfg).eval()
    x = torch.randint(0, 128, (3, 5))
    with torch.no_grad():
        e = model.run_prelude(x)
        s = torch.randn_like(e)
        step_vec = torch.tensor([0, 2, 10], dtype=torch.long)  # 10 clamps to r_max - 1 = 3
        s_batched, _ = model.core_step_stateful(s, e, step_idx=step_vec)

        for i, d in enumerate([0, 2, 3]):
            s_solo, _ = model.core_step_stateful(s[i : i + 1], e[i : i + 1], step_idx=d)
            assert torch.allclose(s_batched[i : i + 1], s_solo, atol=1.0e-6, rtol=1.0e-6)

        # 0D scalar tensor also works and matches int.
        s_scalar_t, _ = model.core_step_stateful(s, e, step_idx=torch.tensor(2))
        s_int, _ = model.core_step_stateful(s, e, step_idx=2)
        assert torch.allclose(s_scalar_t, s_int, atol=1.0e-6, rtol=1.0e-6)

        # Invalid tensor shape raises ValueError.
        with pytest.raises(ValueError, match="Tensor step_idx"):
            model.core_step_stateful(s, e, step_idx=torch.tensor([0, 1]))


def test_bh5_mtp_head_receives_sliced_position_ids_and_attn_mask() -> None:
    """[B-H5] PreludeCoreCodaLM.forward passes sliced position_ids and attn_mask to MTPHead."""
    torch.manual_seed(0)
    cfg = LoopedTransformerConfig(
        vocab_size=256,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        mlp_hidden_dim=128,
        prelude_layers=1,
        core_layers=1,
        coda_layers=1,
        max_seq_len=64,
        use_mtp=True,
        mtp_loss_weight=0.3,
    )
    model = PreludeCoreCodaLM(cfg).eval()
    assert model.mtp_head is not None
    x = torch.randint(0, 256, (2, 8))
    y = torch.randint(0, 256, (2, 8))
    mtp_next = y[:, :-1]
    pos_a = torch.arange(0, 8).unsqueeze(0).expand(2, -1)
    pos_b = torch.arange(20, 28).unsqueeze(0).expand(2, -1)

    # Packed 2-doc block-diagonal causal mask: tokens 0..3 and 4..7 are separate documents.
    doc_mask = torch.zeros((1, 1, 8, 8), dtype=torch.bool)
    doc_mask[:, :, :4, :4] = torch.tril(torch.ones(4, 4, dtype=torch.bool))
    doc_mask[:, :, 4:, 4:] = torch.tril(torch.ones(4, 4, dtype=torch.bool))

    with torch.no_grad():
        captured: dict[str, torch.Tensor | None] = {}
        orig_fwd = model.mtp_head.forward

        def spy_fwd(h_prev, e_next, rope, position_ids=None, attn_mask=None):
            captured["position_ids"] = position_ids
            captured["attn_mask"] = attn_mask
            return orig_fwd(h_prev, e_next, rope, position_ids=position_ids, attn_mask=attn_mask)

        model.mtp_head.forward = spy_fwd  # type: ignore[method-assign]
        try:
            # Path 1: labels provided (chunked CE training path)
            out_labels = model(
                x,
                num_steps=2,
                position_ids=pos_b,
                attn_mask=doc_mask,
                mtp_next_tokens=mtp_next,
                labels=y,
            )
            assert out_labels.loss_mtp is not None
            assert captured["position_ids"] is not None
            assert torch.equal(captured["position_ids"], pos_b[:, :-1])
            assert captured["attn_mask"] is not None
            assert torch.equal(captured["attn_mask"], doc_mask[:, :, :-1, :-1])

            # Path 2: labels=None (logits path)
            captured.clear()
            out_logits = model(
                x,
                num_steps=2,
                position_ids=pos_b,
                attn_mask=doc_mask,
                mtp_next_tokens=mtp_next,
            )
            assert out_logits.mtp_logits is not None
            assert captured["position_ids"] is not None
            assert torch.equal(captured["position_ids"], pos_b[:, :-1])
            assert captured["attn_mask"] is not None
            assert torch.equal(captured["attn_mask"], doc_mask[:, :, :-1, :-1])
        finally:
            model.mtp_head.forward = orig_fwd  # type: ignore[method-assign]

        # Packed document isolation: perturbing doc 1 token 0 must not leak into doc 2.
        x1 = x.clone()
        x2 = x.clone()
        x2[:, 0] = (x2[:, 0] + 1) % 256
        s0 = torch.zeros(2, 8, 64)
        o1 = model(
            x1, num_steps=2, position_ids=pos_a, attn_mask=doc_mask, init_state=s0, mtp_next_tokens=mtp_next
        )
        o2 = model(
            x2, num_steps=2, position_ids=pos_a, attn_mask=doc_mask, init_state=s0, mtp_next_tokens=mtp_next
        )
        assert o1.mtp_logits is not None and o2.mtp_logits is not None
        assert (o1.logits[:, 4:, :] - o2.logits[:, 4:, :]).abs().max().item() == 0.0
        assert (o1.mtp_logits[:, 4:, :] - o2.mtp_logits[:, 4:, :]).abs().max().item() == 0.0


def test_bh6_compiled_direct_methods_rope_ensure_capacity() -> None:
    """[B-H6] Compiled run_prelude, core_step_stateful, run_coda_hidden grow RoPE beyond max_seq_len."""
    torch.manual_seed(0)
    cfg = LoopedTransformerConfig(
        vocab_size=256,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        mlp_hidden_dim=128,
        prelude_layers=1,
        core_layers=1,
        coda_layers=1,
        max_seq_len=32,
    )
    eager = PreludeCoreCodaLM(cfg).eval()
    comp = PreludeCoreCodaLM(cfg).eval()
    comp.load_state_dict(eager.state_dict())
    comp.compile_modules(mode="default")

    x = torch.randint(0, 256, (1, 1))
    pos_ok = torch.tensor([[10]], dtype=torch.long)
    pos_ext = torch.tensor([[40]], dtype=torch.long)

    with torch.no_grad():
        # Warm up compiled blocks at in-bounds position.
        e_ok = comp.run_prelude(x, position_ids=pos_ok)
        s_ok, _ = comp.core_step_stateful(e_ok, e_ok, position_ids=pos_ok)
        _ = comp.run_coda_hidden(s_ok, position_ids=pos_ok)

        # Reset RoPE table to initial max_seq_len=32 before each direct method call at pos=40.
        comp.rope._build_cache(32, device=x.device)
        e_ext = comp.run_prelude(x, position_ids=pos_ext)
        assert comp.rope.cos_cached.shape[0] >= 41
        assert torch.allclose(e_ext, eager.run_prelude(x, position_ids=pos_ext), atol=1.0e-5, rtol=1.0e-5)

        comp.rope._build_cache(32, device=x.device)
        s_ext, _ = comp.core_step_stateful(e_ok, e_ok, position_ids=pos_ext)
        assert comp.rope.cos_cached.shape[0] >= 41
        s_ref, _ = eager.core_step_stateful(e_ok, e_ok, position_ids=pos_ext)
        assert torch.allclose(s_ext, s_ref, atol=1.0e-5, rtol=1.0e-5)

        comp.rope._build_cache(32, device=x.device)
        h_ext = comp.run_coda_hidden(s_ok, position_ids=pos_ext)
        assert comp.rope.cos_cached.shape[0] >= 41
        assert torch.allclose(h_ext, eager.run_coda_hidden(s_ok, position_ids=pos_ext), atol=1.0e-5, rtol=1.0e-5)


def test_bh7_merge_attn_masks_dtype_and_no_overflow() -> None:
    """[B-H7] _merge_attn_masks casts float masks to query dtype and merges float+bool without -inf overflow."""
    f32_mask = torch.full((1, 1, 4, 4), float("-inf"), dtype=torch.float32).triu(1)
    b_mask = torch.ones((1, 1, 4, 4), dtype=torch.bool).tril()

    # Single float mask cast to query dtype.
    m_single_a = _merge_attn_masks(f32_mask, None, dtype=torch.bfloat16)
    m_single_b = _merge_attn_masks(None, f32_mask, dtype=torch.bfloat16)
    assert m_single_a is not None and m_single_a.dtype == torch.bfloat16
    assert m_single_b is not None and m_single_b.dtype == torch.bfloat16

    # Float + bool mask produces query dtype and no finfo.min + finfo.min -> -inf overflow.
    m_fb = _merge_attn_masks(f32_mask, b_mask, dtype=torch.bfloat16)
    m_bf = _merge_attn_masks(b_mask, f32_mask, dtype=torch.bfloat16)
    assert m_fb is not None and m_fb.dtype == torch.bfloat16
    assert m_bf is not None and m_bf.dtype == torch.bfloat16

    fmin_mask = torch.zeros((1, 1, 4, 4), dtype=torch.bfloat16).masked_fill(
        ~b_mask, torch.finfo(torch.bfloat16).min
    )
    m_no_ovf = _merge_attn_masks(fmin_mask, b_mask, dtype=torch.bfloat16)
    assert m_no_ovf is not None
    assert m_no_ovf.dtype == torch.bfloat16
    assert not torch.isneginf(m_no_ovf).any()
    assert torch.isfinite(m_no_ovf).all()

    # Pure bf16 GQAAttention with fp32 additive mask works on CPU and CUDA.
    cfg = LoopedTransformerConfig(
        vocab_size=256,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        mlp_hidden_dim=128,
        prelude_layers=1,
        core_layers=1,
        coda_layers=1,
        max_seq_len=32,
    )
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))
    for dev in devices:
        attn_bf = GQAAttention(cfg).to(device=dev, dtype=torch.bfloat16).eval()
        rope = RotaryEmbedding(cfg.head_dim, cfg.max_seq_len).to(device=dev)
        x = torch.randn(2, 8, 64, device=dev, dtype=torch.bfloat16)
        mask_f32 = torch.full((1, 1, 8, 8), float("-inf"), device=dev, dtype=torch.float32).triu(1)
        with torch.no_grad():
            out_f32_mask = attn_bf(x, rope, attn_mask=mask_f32)
            out_bf16_mask = attn_bf(x, rope, attn_mask=mask_f32.to(torch.bfloat16))
        assert out_f32_mask.dtype == torch.bfloat16
        assert torch.isfinite(out_f32_mask).all()
        assert torch.allclose(out_f32_mask, out_bf16_mask, atol=1.0e-5, rtol=1.0e-5)


def test_bm1_chunked_ce_triton_grad_w_fp32_accumulation() -> None:
    """[B-M1] Triton chunked CE accumulates grad_w in fp32 across chunks under autocast(bf16)."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for Triton chunked CE fp32 grad_w accumulation test")

    device = torch.device("cuda")
    torch.manual_seed(42)
    V, D = 8192, 128
    chunk_size = 512
    n_chunks = 8
    T = n_chunks * chunk_size

    h = torch.randn(1, T, D, device=device, dtype=torch.float32) * 0.5
    w = torch.randn(V, D, device=device, dtype=torch.float32) * 0.02
    y = torch.randint(10, V, (1, T), device=device)
    y[0, ::8] = 0  # frequent token
    y[0, 5] = 1  # rare token

    h1 = h.clone().requires_grad_(True)
    w1 = w.clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        loss1 = chunked_linear_cross_entropy(h1, w1, y, chunk_size=chunk_size)
    loss1.backward()

    # Reference: exact same bf16 forward logits & bf16 dl_c, fp32 grad_w accumulation.
    w_bf = w.to(torch.bfloat16)
    grad_w_ref = torch.zeros((V, D), device=device, dtype=torch.float32)
    for start in range(0, T, chunk_size):
        hc = h[0, start : start + chunk_size].to(torch.bfloat16)
        yc = y[0, start : start + chunk_size]
        logits = F.linear(hc, w_bf).float()
        probs = F.softmax(logits, dim=-1)
        probs[torch.arange(chunk_size, device=device), yc] -= 1.0
        dl_bf = probs.to(torch.bfloat16)
        grad_w_ref.add_((dl_bf.T @ hc).float())
    grad_w_ref.div_(T)

    assert w1.grad is not None
    gw1 = w1.grad.float()
    rel_all = (gw1 - grad_w_ref).norm().item() / grad_w_ref.norm().item()
    rel_freq = (gw1[0] - grad_w_ref[0]).norm().item() / grad_w_ref[0].norm().item()
    rel_rare = (gw1[1] - grad_w_ref[1]).norm().item() / grad_w_ref[1].norm().item()
    assert rel_all < 1.0e-4, f"grad_w rel_all too high: {rel_all:.4e}"
    assert rel_freq < 1.0e-4, f"grad_w rel_freq too high: {rel_freq:.4e}"
    assert rel_rare < 1.0e-4, f"grad_w rel_rare too high: {rel_rare:.4e}"


def test_bm2_sampling_kbptt1_returns_no_aux_idx() -> None:
    """[B-M2] k_bptt=1 never duplicates the final step as aux_step_idx."""
    cfg_k1 = LoopedTransformerConfig(
        vocab_size=256,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        mlp_hidden_dim=128,
        r_min=4,
        r_max=16,
        r_mean=8.0,
        r_sigma=0.5,
        k_bptt=1,
        aux_depth_loss_weight=0.1,
    )
    gen = torch.Generator().manual_seed(0)
    for _ in range(20):
        r, aux = _sample_one_on_rank0(cfg_k1, gen)
        assert r >= 4
        assert aux == -1
        r_dist, aux_dist = sample_depth_distributed(cfg_k1, generator=gen)
        assert r_dist >= 4
        assert aux_dist is None

    # Control: k_bptt=2 samples aux_idx == r - 2 < r - 1.
    cfg_k2 = LoopedTransformerConfig(
        vocab_size=256,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        mlp_hidden_dim=128,
        r_min=4,
        r_max=16,
        r_mean=8.0,
        r_sigma=0.5,
        k_bptt=2,
        aux_depth_loss_weight=0.1,
    )
    gen2 = torch.Generator().manual_seed(0)
    for _ in range(20):
        r, aux = _sample_one_on_rank0(cfg_k2, gen2)
        assert aux == r - 2 and aux != r - 1


def test_bm4_build_optimizer_strips_orig_mod_prefix() -> None:
    """[B-M4] _clean_param_name strips _orig_mod. so build_optimizer preserves groups on torch.compile(model)."""
    assert (
        _clean_param_name("_fsdp_wrapped_module._orig_mod.module.core.0.attn_block.norm_post.weight")
        == "core.0.attn_block.norm_post.weight"
    )
    cfg = LoopedTransformerConfig(
        vocab_size=256,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        mlp_hidden_dim=128,
        prelude_layers=1,
        core_layers=2,
        coda_layers=1,
        max_seq_len=32,
    )
    tcfg = TrainConfig(optimizer="muon", lr=1.0e-3, core_norm_post_lr_mult=0.25)

    m_raw = PreludeCoreCodaLM(cfg)
    orig_shapes = {k: tuple(v.shape) for k, v in m_raw.named_parameters()}
    opt_raw = build_optimizer(m_raw, tcfg, orig_shapes=orig_shapes)

    m_comp = torch.compile(PreludeCoreCodaLM(cfg))
    opt_comp = build_optimizer(m_comp, tcfg, orig_shapes=orig_shapes)

    assert len(opt_comp.param_groups) == len(opt_raw.param_groups) == 4
    assert [g["lr"] for g in opt_comp.param_groups] == [g["lr"] for g in opt_raw.param_groups]
    assert [len(g["params"]) for g in opt_comp.param_groups] == [
        len(g["params"]) for g in opt_raw.param_groups
    ]


def test_bm5_hybrid_adamw_casts_int64_step_tensor() -> None:
    """[B-M5] HybridMuonAdamW casts non-float32 state['step'] tensors cleanly on CPU and CUDA."""
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))

    for dev in devices:
        torch.manual_seed(0)
        base_w = torch.randn(16, device=dev, dtype=torch.float32)
        base_g = torch.randn(16, device=dev, dtype=torch.float32)

        # Reference with float32 step tensor.
        p_ref = torch.nn.Parameter(base_w.clone())
        opt_ref = HybridMuonAdamW([], [], [p_ref], [], lr=1.0e-3, weight_decay=0.1)
        opt_ref.state[p_ref] = {
            "step": torch.tensor(5.0, dtype=torch.float32, device=dev),
            "exp_avg": torch.zeros_like(p_ref),
            "exp_avg_sq": torch.zeros_like(p_ref),
        }
        p_ref.grad = base_g.clone()
        opt_ref.step()

        for dt in (torch.int64, torch.float64):
            p = torch.nn.Parameter(base_w.clone())
            opt = HybridMuonAdamW([], [], [p], [], lr=1.0e-3, weight_decay=0.1)
            opt.state[p] = {
                "step": torch.tensor(5, dtype=dt, device=dev),
                "exp_avg": torch.zeros_like(p),
                "exp_avg_sq": torch.zeros_like(p),
            }
            p.grad = base_g.clone()
            opt.step()
            assert opt.state[p]["step"].dtype == torch.float32
            assert opt.state[p]["step"].item() == pytest.approx(6.0)
            assert torch.allclose(p.detach(), p_ref.detach(), atol=1.0e-6, rtol=1.0e-6)


def test_bm6_rmsnorm_bf16_input_fp32_weight_precision() -> None:
    """[B-M6] RMSNorm avoids premature bf16 rounding before multiplying by fp32 weight."""
    torch.manual_seed(0)
    norm = RMSNorm(64)
    x_bf16 = torch.randn(2, 8, 64, dtype=torch.bfloat16)
    y = norm(x_bf16)

    x_f = x_bf16.float()
    y_ref = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + norm.eps) * norm.weight
    assert y.dtype == torch.float32
    assert (y - y_ref).abs().max().item() < 1.0e-6

    # Pure bf16 weights still return bf16.
    norm_bf16 = RMSNorm(64).to(dtype=torch.bfloat16)
    y_bf16 = norm_bf16(x_bf16)
    assert y_bf16.dtype == torch.bfloat16


def test_bl1_stateloop_extreme_alog_finite_grad() -> None:
    """[B-L1] StateLoopCell clamps a_log in log-space before exp so extreme values have finite grads."""
    torch.manual_seed(0)
    cfg = LoopedTransformerConfig(
        vocab_size=256,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        mlp_hidden_dim=128,
        prelude_layers=1,
        core_layers=1,
        coda_layers=1,
        max_seq_len=32,
        use_stateloop=True,
    )
    cell = StateLoopCell(cfg)
    with torch.no_grad():
        cell.a_log[0] = 100.0
        cell.a_log[1] = -100.0
    h = torch.randn(2, 4, 64, requires_grad=True)
    s_mem = torch.zeros(2, 4, cell.state_dim)
    z, s_next = cell(h, s_mem)
    assert torch.isfinite(z).all()
    assert torch.isfinite(s_next).all()
    z.sum().backward()
    assert cell.a_log.grad is not None
    assert torch.isfinite(cell.a_log.grad).all()
    assert cell.a_log.grad[0].item() == 0.0
    assert cell.a_log.grad[1].item() == 0.0


def test_bl2_rope_meta_to_empty_rebuilds_buffers() -> None:
    """[B-L2] RotaryEmbedding._apply rebuilds fp32 RoPE buffers when materializing off meta."""
    ref = RotaryEmbedding(head_dim=32, max_seq_len=64)
    with torch.device("meta"):
        rope = RotaryEmbedding(head_dim=32, max_seq_len=64)
    rope = rope.to_empty(device="cpu")
    assert rope.inv_freq.dtype == torch.float32
    assert rope.cos_cached.dtype == torch.float32
    assert rope.sin_cached.dtype == torch.float32
    assert torch.allclose(rope.inv_freq, ref.inv_freq)
    assert torch.allclose(rope.cos_cached, ref.cos_cached)
    assert torch.allclose(rope.sin_cached, ref.sin_cached)

    if torch.cuda.is_available():
        with torch.device("meta"):
            rope_cuda = RotaryEmbedding(head_dim=32, max_seq_len=64)
        rope_cuda = rope_cuda.to_empty(device="cuda")
        assert rope_cuda.cos_cached.device.type == "cuda"
        assert torch.allclose(rope_cuda.cos_cached.cpu(), ref.cos_cached)
        assert torch.allclose(rope_cuda.sin_cached.cpu(), ref.sin_cached)


def test_bl3_newton_schulz_scratch_pool_steps1_then_steps5() -> None:
    """[B-L3] _newton_schulz_5 scratch_pool does not alias buf_b is buf_a across steps=1 -> steps=5."""
    torch.manual_seed(0)
    g = torch.randn(16, 32)
    ref5 = _newton_schulz_5(g, steps=5)
    pool: dict[tuple[torch.device, torch.dtype, int, int], tuple[torch.Tensor, ...]] = {}
    _ = _newton_schulz_5(g, steps=1, _scratch_pool=pool)  # type: ignore[arg-type]
    entry = next(iter(pool.values()))
    assert entry[2] is not entry[3]
    out5 = _newton_schulz_5(g, steps=5, _scratch_pool=pool)  # type: ignore[arg-type]
    assert torch.isfinite(out5).all()
    assert torch.equal(out5, ref5)
