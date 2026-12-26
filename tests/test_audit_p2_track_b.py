"""Pass 2 Track B regression tests (attention, RoPE compile/bounds, distributed sampling, meta params)."""

from __future__ import annotations

import datetime
import os
import socket

import pytest
import torch
import torch._dynamo
import torch.distributed as dist
import torch.multiprocessing as mp

from looped_tf.attention import GQAAttention, RotaryEmbedding, apply_rotary_emb
from looped_tf.config import LoopedTransformerConfig
from looped_tf.kv_cache import CopyOnExitCache, ExactDepthCache, RecycledFinalStateCache
from looped_tf.model import PreludeCoreCodaLM
from looped_tf.sampling import sample_depths_distributed


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_b2_h1_qk_norm_autocast_bf16_kv_caches() -> None:
    """[B2-H1] GQAAttention aligns q/k to v.dtype after QK-norm + RoPE so all KV caches work under autocast(bf16)."""
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))

    for device in devices:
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
            use_qk_norm=True,
        )
        model = PreludeCoreCodaLM(cfg).to(device).eval()  # fp32 master weights
        x = torch.randint(0, 256, (2, 8), device=device)
        s0 = torch.zeros(2, 8, cfg.d_model, device=device, dtype=torch.float32)

        with torch.no_grad(), torch.amp.autocast(device.type, dtype=torch.bfloat16):
            ref_out = model(x, num_steps=2, init_state=s0)
            assert torch.isfinite(ref_out.logits).all()

            for cache in (
                RecycledFinalStateCache(
                    cfg, batch_size=2, max_seq_len=32, device=device, dtype=torch.bfloat16
                ),
                CopyOnExitCache(
                    cfg, batch_size=2, max_seq_len=32, device=device, dtype=torch.bfloat16
                ),
                ExactDepthCache(
                    cfg, batch_size=2, num_steps=2, max_seq_len=32, device=device, dtype=torch.bfloat16
                ),
            ):
                out = model(x, num_steps=2, init_state=s0, kv_cache=cache)
                assert torch.isfinite(out.logits).all()
                assert torch.allclose(out.logits.float(), ref_out.logits.float(), atol=5.0e-2, rtol=5.0e-2)

    # Verify fp32 precision is preserved through QK-norm + RoPE before casting to v.dtype.
    torch.manual_seed(1)
    cfg_small = LoopedTransformerConfig(
        vocab_size=128,
        d_model=32,
        n_heads=2,
        n_kv_heads=2,
        mlp_hidden_dim=64,
        max_seq_len=16,
        use_qk_norm=True,
        use_gated_attn=False,
    )
    attn = GQAAttention(cfg_small).eval()
    rope = RotaryEmbedding(cfg_small.head_dim, cfg_small.max_seq_len)
    x_in = torch.randn(1, 4, 32, dtype=torch.float32)
    with torch.no_grad(), torch.amp.autocast("cpu", dtype=torch.bfloat16):
        q = attn.q_proj(x_in).view(1, 4, 2, 16).transpose(1, 2)
        k = attn.k_proj(x_in).view(1, 4, 2, 16).transpose(1, 2)
        v = attn.v_proj(x_in).view(1, 4, 2, 16).transpose(1, 2)
        assert v.dtype == torch.bfloat16
        assert attn.q_norm is not None and attn.k_norm is not None
        q = attn.q_norm(q)
        k = attn.k_norm(k)
        assert q.dtype == torch.float32 and k.dtype == torch.float32
        cos, sin = rope.get_cos_sin(seq_len=4, device=x_in.device)
        q_rot, k_rot = apply_rotary_emb(q, k, cos, sin)
        q_ref, k_ref = q_rot.to(v.dtype), k_rot.to(v.dtype)
        expected = torch.nn.functional.scaled_dot_product_attention(q_ref, k_ref, v, is_causal=True)
        expected = attn.o_proj(expected.transpose(1, 2).contiguous().view(1, 4, 32))
        actual = attn(x_in, rope)
    assert torch.allclose(actual.float(), expected.float(), atol=1.0e-5, rtol=1.0e-5)


def test_b2_h2_compiled_rope_position_ids_beyond_max_seq_len() -> None:
    """[B2-H2] Compiled RoPE handles position_ids > max_seq_len without OOB under torch.compile(model) & compile_modules()."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)

    # 1. Exact fp32 parity of compiled on-the-fly RoPE vs eager cached lookup (1D and 2D).
    rope_ref = RotaryEmbedding(head_dim=16, max_seq_len=16).to(device)
    rope_comp = RotaryEmbedding(head_dim=16, max_seq_len=16).to(device)
    torch._dynamo.reset()
    compiled_get = torch.compile(
        lambda p: rope_comp.get_cos_sin(seq_len=p.shape[-1], device=p.device, position_ids=p),
        fullgraph=True,
    )
    for pos in (
        torch.tensor([20, 21, 22, 23], device=device, dtype=torch.long),
        torch.tensor([[20, 21, 22, 23], [5, 30, 45, 63]], device=device, dtype=torch.long),
    ):
        cos_e, sin_e = rope_ref.get_cos_sin(seq_len=pos.shape[-1], device=device, position_ids=pos)
        cos_c, sin_c = compiled_get(pos)
        assert cos_c.dtype == torch.float32 and sin_c.dtype == torch.float32
        assert torch.allclose(cos_c, cos_e, atol=1.0e-6, rtol=1.0e-6)
        assert torch.allclose(sin_c, sin_e, atol=1.0e-6, rtol=1.0e-6)

    cfg = LoopedTransformerConfig(
        vocab_size=256,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        mlp_hidden_dim=128,
        prelude_layers=1,
        core_layers=1,
        coda_layers=1,
        max_seq_len=16,
        use_mtp=True,
    )
    x = torch.randint(0, 256, (1, 4), device=device)
    s0 = torch.zeros(1, 4, cfg.d_model, device=device)
    pos_in = torch.tensor([[0, 1, 2, 3]], device=device, dtype=torch.long)
    pos_ext = torch.tensor([[20, 21, 22, 23]], device=device, dtype=torch.long)

    m_eager = PreludeCoreCodaLM(cfg).to(device).eval()

    # 2. Whole-model torch.compile(model) with position_ids > max_seq_len.
    m_full = PreludeCoreCodaLM(cfg).to(device).eval()
    m_full.load_state_dict(m_eager.state_dict())
    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()
    cm = torch.compile(m_full)
    with torch.no_grad():
        out_eager = m_eager(x, num_steps=1, position_ids=pos_ext, init_state=s0)
        out_full = cm(x, num_steps=1, position_ids=pos_ext, init_state=s0)
        if device.type == "cuda":
            torch.cuda.synchronize()
    assert torch.isfinite(out_full.logits).all()
    assert torch.allclose(out_full.logits, out_eager.logits, atol=1.0e-4, rtol=1.0e-4)
    assert sum(torch._dynamo.utils.counters["graph_break"].values()) == 0

    # 3. Direct mtp_head call on compile_modules() model with position_ids > max_seq_len.
    m_sub = PreludeCoreCodaLM(cfg).to(device).eval()
    m_sub.load_state_dict(m_eager.state_dict())
    m_sub.compile_modules(mode="default")
    assert m_sub.mtp_head is not None and m_eager.mtp_head is not None
    h = torch.randn(1, 4, cfg.d_model, device=device)
    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()
    with torch.no_grad():
        _ = m_sub.mtp_head(h, h, rope=m_sub.rope, position_ids=pos_in)
        out_mtp_comp = m_sub.mtp_head(h, h, rope=m_sub.rope, position_ids=pos_ext)
        out_mtp_eager = m_eager.mtp_head(h, h, rope=m_eager.rope, position_ids=pos_ext)
        if device.type == "cuda":
            torch.cuda.synchronize()
    assert m_sub.rope.cos_cached.shape[0] >= 24
    assert torch.isfinite(out_mtp_comp).all()
    assert torch.allclose(out_mtp_comp, out_mtp_eager, atol=1.0e-4, rtol=1.0e-4)
    assert sum(torch._dynamo.utils.counters["graph_break"].values()) == 0


def _b2_m1_subgroup_worker(rank: int, world_size: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(
        "gloo", rank=rank, world_size=world_size, timeout=datetime.timedelta(seconds=20)
    )
    try:
        cfg = LoopedTransformerConfig(r_min=2, r_max=8, r_mean=4.0, k_bptt=4)
        # Control: default world process group (contains global rank 0).
        world_res = sample_depths_distributed(
            cfg, 3, generator=torch.Generator().manual_seed(100 + rank)
        )
        ref_world = sample_depths_distributed(
            cfg, 3, generator=torch.Generator().manual_seed(100), process_group=None
        )
        # On ranks != 0, the second call above also broadcasts rank 0's seed=100 draws.
        assert world_res == ref_world

        # Subgroup [1, 2] does not contain global rank 0; group-local rank 0 is global rank 1.
        sub_pg = dist.new_group(ranks=[1, 2])
        if rank in (1, 2):
            sub_res = sample_depths_distributed(
                cfg, 3, generator=torch.Generator().manual_seed(200 + rank), process_group=sub_pg
            )
            # Compute expected draws from group-local rank 0's seed (200 + 1 = 201) locally.
            expected_gen = torch.Generator().manual_seed(201)
            from looped_tf.sampling import _sample_one_on_rank0

            expected = [
                (r, None if a < 0 else a) for r, a in (_sample_one_on_rank0(cfg, expected_gen) for _ in range(3))
            ]
            assert sub_res == expected, f"rank {rank}: got {sub_res}, expected {expected}"
    finally:
        dist.destroy_process_group()


def test_b2_m1_sample_depths_distributed_subgroup_without_global_rank0() -> None:
    """[B2-M1] sample_depths_distributed broadcasts from group-local rank 0 on subgroups lacking global rank 0."""
    port = _find_free_port()
    mp.spawn(_b2_m1_subgroup_worker, args=(3, port), nprocs=3, join=True)


def test_b2_l1_num_parameters_meta_device_unique_only() -> None:
    """[B2-L1] num_parameters(unique_only=True) counts all unique parameters on the meta device."""
    for tie in (True, False):
        cfg = LoopedTransformerConfig(
            vocab_size=128,
            d_model=32,
            n_heads=4,
            n_kv_heads=2,
            mlp_hidden_dim=64,
            prelude_layers=1,
            core_layers=1,
            coda_layers=1,
            max_seq_len=16,
            tie_word_embeddings=tie,
        )
        m_cpu = PreludeCoreCodaLM(cfg)
        with torch.device("meta"):
            m_meta = PreludeCoreCodaLM(cfg)

        assert m_meta.num_parameters(unique_only=True) == m_cpu.num_parameters(unique_only=True)
        assert m_meta.num_parameters(unique_only=False) == m_cpu.num_parameters(unique_only=False)
        assert m_meta.num_parameters(unique_only=True) > m_meta.tok_emb.weight.numel()


def test_b2_l2_rope_rejects_negative_position_ids() -> None:
    """[B2-L2] RotaryEmbedding rejects negative position_ids in eager ensure_capacity and get_cos_sin."""
    rope = RotaryEmbedding(head_dim=8, max_seq_len=16)

    for neg_pos in (
        torch.tensor([-1], dtype=torch.long),
        torch.tensor([0, 2, -5], dtype=torch.long),
        torch.tensor([[0, 1], [2, -1]], dtype=torch.long),
    ):
        with pytest.raises(ValueError, match="position_ids must be non-negative"):
            rope.get_cos_sin(neg_pos.shape[-1], torch.device("cpu"), position_ids=neg_pos)
        with pytest.raises(ValueError, match="position_ids must be non-negative"):
            rope.ensure_capacity(neg_pos.shape[-1], torch.device("cpu"), position_ids=neg_pos)

    # Control: valid non-negative position_ids are invariant across cache growth.
    pos_ok = torch.tensor([5], dtype=torch.long)
    c1, s1 = rope.get_cos_sin(1, torch.device("cpu"), position_ids=pos_ok)
    rope.ensure_capacity(32, torch.device("cpu"))
    c2, s2 = rope.get_cos_sin(1, torch.device("cpu"), position_ids=pos_ok)
    assert torch.equal(c1, c2)
    assert torch.equal(s1, s2)
