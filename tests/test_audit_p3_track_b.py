"""Pass 3 Track B regression tests (KV cache dtype alignment, NCCL broadcast device, compiled RoPE float pos)."""

from __future__ import annotations

import datetime
import os
import socket

import pytest
import torch
import torch._dynamo
import torch.distributed as dist

from looped_tf.attention import RotaryEmbedding
from looped_tf.config import LoopedTransformerConfig
from looped_tf.kv_cache import CopyOnExitCache, ExactDepthCache, RecycledFinalStateCache
from looped_tf.model import PreludeCoreCodaLM
from looped_tf.sampling import _resolve_broadcast_device, sample_depths_distributed


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_b3_m1_kv_cache_dtype_mismatch_autocast_and_fp32() -> None:
    """[B3-M1] GQAAttention aligns k/v to cache dtype, q to returned k dtype, and out back for o_proj."""
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))

    for device in devices:
        for use_gated_attn in (False, True):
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
                use_gated_attn=use_gated_attn,
            )
            model = PreludeCoreCodaLM(cfg).to(device).eval()  # fp32 master weights
            x = torch.randint(0, 256, (2, 8), device=device)
            s0 = torch.zeros(2, 8, cfg.d_model, device=device, dtype=torch.float32)

            # Case 1: fp32 model under autocast(bf16) with default fp32 KV caches (prefill + bsz=1 decode).
            with torch.no_grad(), torch.amp.autocast(device.type, dtype=torch.bfloat16):
                ref_out = model(x, num_steps=2, init_state=s0)
                assert torch.isfinite(ref_out.logits).all()

                for cache in (
                    RecycledFinalStateCache(
                        cfg, batch_size=2, max_seq_len=32, device=device, dtype=torch.float32
                    ),
                    CopyOnExitCache(
                        cfg, batch_size=2, max_seq_len=32, device=device, dtype=torch.float32
                    ),
                    ExactDepthCache(
                        cfg, batch_size=2, num_steps=2, max_seq_len=32, device=device, dtype=torch.float32
                    ),
                ):
                    out = model(x, num_steps=2, init_state=s0, kv_cache=cache)
                    assert torch.isfinite(out.logits).all()
                    assert torch.allclose(out.logits.float(), ref_out.logits.float(), atol=5.0e-2, rtol=5.0e-2)

                c_rec = RecycledFinalStateCache(
                    cfg, batch_size=1, max_seq_len=32, device=device, dtype=torch.float32
                )
                out1 = model(x[:1, :1], num_steps=2, init_state=s0[:1, :1], kv_cache=c_rec)
                assert torch.isfinite(out1.logits).all()

            # Case 2: pure fp32 model (no autocast) with bf16 KV caches (prefill + bsz=1 decode).
            with torch.no_grad():
                ref_fp32 = model(x, num_steps=2, init_state=s0)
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
                    assert torch.allclose(out.logits.float(), ref_fp32.logits.float(), atol=1.0e-1, rtol=1.0e-1)

                c_rec_bf16 = RecycledFinalStateCache(
                    cfg, batch_size=1, max_seq_len=32, device=device, dtype=torch.bfloat16
                )
                out1_bf16 = model(x[:1, :1], num_steps=2, init_state=s0[:1, :1], kv_cache=c_rec_bf16)
                assert torch.isfinite(out1_bf16.logits).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for NCCL backend test")
def test_b3_l1_resolve_broadcast_device_nccl_coerces_cpu() -> None:
    """[B3-L1] _resolve_broadcast_device coerces non-CUDA device args to current CUDA device under NCCL."""
    assert not dist.is_initialized()
    port = _find_free_port()
    env_keys = ("MASTER_ADDR", "MASTER_PORT")
    prev_env = {k: os.environ.get(k) for k in env_keys}
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(
        "nccl",
        rank=0,
        world_size=1,
        device_id=torch.device("cuda", torch.cuda.current_device()),
        timeout=datetime.timedelta(seconds=20),
    )
    try:
        expected = torch.device("cuda", torch.cuda.current_device())
        assert _resolve_broadcast_device(None, None) == expected
        assert _resolve_broadcast_device("cpu", None) == expected
        assert _resolve_broadcast_device(torch.device("cpu"), None) == expected
        assert _resolve_broadcast_device(expected, None) == expected

        cfg = LoopedTransformerConfig(r_min=2, r_max=6, r_mean=4.0, k_bptt=2)
        res_cpu = sample_depths_distributed(
            cfg, 2, generator=torch.Generator().manual_seed(42), device="cpu"
        )
        res_cuda = sample_depths_distributed(
            cfg, 2, generator=torch.Generator().manual_seed(42), device=expected
        )
        assert res_cpu == res_cuda
    finally:
        dist.destroy_process_group()
        for k, v in prev_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_b3_l2_compiled_rope_float_position_ids_match_eager() -> None:
    """[B3-L2] Compiled RoPE truncates non-integer float position_ids to long to match eager."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rope = RotaryEmbedding(head_dim=16, max_seq_len=32).to(device)
    torch._dynamo.reset()
    compiled_get = torch.compile(
        lambda p: rope.get_cos_sin(seq_len=p.shape[-1], device=p.device, position_ids=p),
        fullgraph=True,
    )

    for pos in (
        torch.tensor([1.5, 2.7, 0.9, 10.2], device=device, dtype=torch.float32),
        torch.tensor([[1.5, 2.7], [3.9, 20.8]], device=device, dtype=torch.float32),
        torch.tensor([1, 2, 3, 4], device=device, dtype=torch.long),
    ):
        cos_e, sin_e = rope.get_cos_sin(seq_len=pos.shape[-1], device=device, position_ids=pos)
        cos_c, sin_c = compiled_get(pos)
        assert cos_c.dtype == torch.float32 and sin_c.dtype == torch.float32
        assert torch.allclose(cos_c, cos_e, atol=1.0e-6, rtol=1.0e-6)
        assert torch.allclose(sin_c, sin_e, atol=1.0e-6, rtol=1.0e-6)
