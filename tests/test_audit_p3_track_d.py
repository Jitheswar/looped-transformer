"""Permanent regression tests for Pass 3 Track D audit findings (#89)."""

from __future__ import annotations

import importlib.util
import io
import socket
import struct
import sys
import threading
import time
from contextlib import redirect_stderr
from pathlib import Path
from typing import Any

import pytest
import torch

from looped_tf.config import LoopedTransformerConfig
from looped_tf.halting import CDBRequest, ContinuousDepthBatcher
from looped_tf.kv_cache import CopyOnExitCache, RecycledFinalStateCache
from looped_tf.model import PreludeCoreCodaLM
from looped_tf.serving import CDBStreamingEngine
from looped_tf.tokenizer import LoopedTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_script(rel_path: str, module_name: str) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _tiny_cfg(**overrides: Any) -> LoopedTransformerConfig:
    params: dict[str, Any] = dict(
        vocab_size=64,
        d_model=32,
        n_heads=4,
        n_kv_heads=2,
        mlp_hidden_dim=64,
        prelude_layers=1,
        core_layers=2,
        coda_layers=1,
        max_seq_len=16,
        r_min=1,
        r_max=4,
        default_r=2,
    )
    params.update(overrides)
    return LoopedTransformerConfig(**params)


def _raw_http(port: int, req_bytes: bytes) -> bytes:
    with socket.create_connection(("127.0.0.1", port), timeout=5) as s:
        s.sendall(req_bytes)
        out = b""
        while True:
            d = s.recv(4096)
            if not d:
                break
            out += d
        return out


# ---------------------------------------------------------------------------
# D3-M1: CopyOnExitCache.commit_exit pending validation & full-flag tracking
# ---------------------------------------------------------------------------


def test_d3_m1_copy_on_exit_rejects_recommit_and_partial_full_flag() -> None:
    cfg = _tiny_cfg(prelude_layers=1, core_layers=2, coda_layers=1, max_seq_len=16)
    s0 = torch.tensor([0], dtype=torch.long)
    s1 = torch.tensor([1], dtype=torch.long)

    k3 = torch.tensor([10.0, 20.0, 30.0]).view(1, 1, 3, 1).expand(1, cfg.n_kv_heads, 3, cfg.head_dim).clone()
    v3 = -k3

    # 1. Partial commit [0, 1] then committing with scratch_indices=None or [0] must raise.
    coe = CopyOnExitCache(cfg, batch_size=2, max_seq_len=16, max_scratch_len=4)
    for l_idx in (1, 2):
        coe.update(l_idx, k3, v3, position_ids=torch.tensor([0, 1, 2]), slot_indices=s0)
    coe.commit_exit(
        slot_indices=s0,
        position_ids=torch.tensor([0, 1]),
        layers="core",
        scratch_indices=torch.tensor([0, 1]),
    )
    assert coe._scratch_pending[0, 0, :3].tolist() == [False, False, True]
    assert coe._scratch_pending[1, 0, :3].tolist() == [False, False, True]

    with pytest.raises(ValueError, match="not pending"):
        coe.commit_exit(slot_indices=s0, position_ids=torch.tensor([2]), layers="core")
    assert float(coe.k_cache[1, 0, :, 2, :].abs().max().item()) == 0.0
    assert coe._scratch_pending[0, 0, 2].item() is True

    with pytest.raises(ValueError, match="not pending"):
        coe.commit_exit(
            slot_indices=s0,
            position_ids=torch.tensor([2]),
            layers="core",
            scratch_indices=torch.tensor([0]),
        )
    assert float(coe.k_cache[1, 0, :, 2, :].abs().max().item()) == 0.0

    # Completing remaining pending token succeeds cleanly.
    coe.commit_exit(
        slot_indices=s0,
        position_ids=torch.tensor([2]),
        layers="core",
        scratch_indices=torch.tensor([2]),
    )
    assert float(coe.k_cache[1, 0, :, 2, :].mean().item()) == pytest.approx(30.0)
    assert coe._last_scratch_len[:2, 0].tolist() == [0, 0]

    # 2. Full-batch update -> partial commit of slot 0 token 0 clears full flag and blocks re-commit.
    kb = torch.tensor([1.0, 2.0]).view(1, 1, 2, 1).expand(2, cfg.n_kv_heads, 2, cfg.head_dim).clone()
    coe2 = CopyOnExitCache(cfg, batch_size=2, max_seq_len=16, max_scratch_len=4)
    for l_idx in (1, 2):
        coe2.update(l_idx, kb, kb, position_ids=torch.tensor([0, 1]))
    assert coe2._layer_last_update_was_full[:2].tolist() == [True, True]

    coe2.commit_exit(
        slot_indices=s0,
        position_ids=torch.tensor([0]),
        layers="core",
        scratch_indices=torch.tensor([0]),
    )
    assert coe2._layer_last_update_was_full[:2].tolist() == [False, False]
    with pytest.raises(ValueError, match="explicit slot_indices"):
        coe2.commit_exit(slot_indices=None, position_ids=torch.tensor([0, 1]), layers="core")
    with pytest.raises(ValueError, match="not pending"):
        coe2.commit_exit(slot_indices=s0, position_ids=torch.tensor([0, 1]), layers="core")
    # Slot 1 still has both tokens pending; slot 0 still has token 1 pending.
    coe2.commit_exit(
        slot_indices=s0,
        position_ids=torch.tensor([1]),
        layers="core",
        scratch_indices=torch.tensor([1]),
    )
    coe2.commit_exit(slot_indices=s1, position_ids=torch.tensor([0, 1]), layers="core")
    assert int(coe2._last_scratch_len[:2].abs().max().item()) == 0

    # 3. Uniform partial commits across ALL slots keep full flag until all tokens are committed.
    coe3 = CopyOnExitCache(cfg, batch_size=2, max_seq_len=16, max_scratch_len=4)
    for l_idx in (1, 2):
        coe3.update(l_idx, kb, kb, position_ids=torch.tensor([0, 1]))
    coe3.commit_exit(
        slot_indices=None,
        position_ids=torch.tensor([0]),
        layers="core",
        scratch_indices=torch.tensor([0]),
    )
    assert coe3._layer_last_update_was_full[:2].tolist() == [True, True]
    coe3.commit_exit(
        slot_indices=None,
        position_ids=torch.tensor([1]),
        layers="core",
        scratch_indices=torch.tensor([1]),
    )
    assert coe3._layer_last_update_was_full[:2].tolist() == [False, False]
    assert int(coe3._last_scratch_len[:2].abs().max().item()) == 0

    # 4. Atomicity across multi-layer Core: failing pending check on layer 2 must not write layer 1.
    coe4 = CopyOnExitCache(cfg, batch_size=1, max_seq_len=16, max_scratch_len=4)
    coe4.update(1, k3, v3, position_ids=torch.tensor([0, 1, 2]), slot_indices=s0)
    coe4.update(2, k3, v3, position_ids=torch.tensor([0, 1, 2]), slot_indices=s0)
    coe4._scratch_pending[1, 0, 1] = False
    with pytest.raises(ValueError, match="not pending"):
        coe4.commit_exit(slot_indices=s0, position_ids=torch.tensor([0, 1, 2]), layers="core")
    assert float(coe4.k_cache[1, 0, :, :3, :].abs().max().item()) == 0.0
    assert float(coe4.k_cache[2, 0, :, :3, :].abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# D3-M2 & D3-M3: scripts/serve.py Content-Length digit cap/OWS & OSError guard
# ---------------------------------------------------------------------------


def test_d3_m2_and_d3_m3_serve_content_length_and_rst_disconnect() -> None:
    serve_mod = _load_script("scripts/serve.py", "serve_p3_audit")
    tok_b = LoopedTokenizer("byte")
    cfg = _tiny_cfg(vocab_size=257, core_layers=1, r_max=2)
    eng = CDBStreamingEngine(PreludeCoreCodaLM(cfg).eval(), tok_b, tau=5e-4, r_min=1, r_max=2)
    server = serve_mod.create_http_server(
        eng,
        host="127.0.0.1",
        port=0,
        default_max_new_tokens=1,
        default_temperature=0.0,
        socket_timeout_s=1.0,
    )
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    port = server.server_address[1]
    body = b'{"messages":[{"role":"user","content":"Hi"}],"max_tokens":1}'
    try:
        # D3-M2: 5000-digit Content-Length must return 413 without leaking Python's limit error.
        resp_huge = _raw_http(
            port,
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            + b"Content-Length: " + b"9" * 5000 + b"\r\nConnection: close\r\n\r\n",
        )
        assert b" 413 " in resp_huge.splitlines()[0], resp_huge
        assert b"Exceeds the limit" not in resp_huge

        # 5000 leading zeros must return 400 (not 500).
        resp_zeros = _raw_http(
            port,
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            + b"Content-Length: " + b"0" * 5000 + b"\r\nConnection: close\r\n\r\n",
        )
        assert b" 400 " in resp_zeros.splitlines()[0], resp_zeros

        # Non-RFC whitespace (\x0c form feed) must return 400.
        resp_ff = _raw_http(
            port,
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            + f"Content-Length: \x0c{len(body)}\r\nConnection: close\r\n\r\n".encode()
            + body,
        )
        assert b" 400 " in resp_ff.splitlines()[0], resp_ff

        # Valid RFC OWS (SP/HTAB) around Content-Length must succeed.
        resp_ows = _raw_http(
            port,
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            + f"Content-Length: \t {len(body)} \t\r\nConnection: close\r\n\r\n".encode()
            + body,
        )
        assert b" 200 " in resp_ows.splitlines()[0], resp_ows

        # D3-M3: Abrupt RST disconnects on GET /health, GET /unknown, POST /unknown must be quiet.
        stderr_buf = io.StringIO()
        with redirect_stderr(stderr_buf):
            for req in (
                b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
                b"GET /unknown HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
                b"POST /unknown HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            ):
                s = socket.create_connection(("127.0.0.1", port), timeout=5)
                s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
                s.sendall(req)
                s.close()
            time.sleep(0.25)
        err_text = stderr_buf.getvalue()
        assert "Traceback" not in err_text
        assert "BrokenPipeError" not in err_text
        assert "ConnectionResetError" not in err_text
    finally:
        server.shutdown()
        server.server_close()
        th.join(timeout=5)


# ---------------------------------------------------------------------------
# D3-L1: Bool num_steps in LoopedTFHarnessLM; strict int r_max/seed in serving
# ---------------------------------------------------------------------------


def test_d3_l1_serving_and_eval_adapter_strict_int_validation(tmp_path: Path) -> None:
    cfg = _tiny_cfg(vocab_size=257, core_layers=1, r_max=3)
    model = PreludeCoreCodaLM(cfg).eval()
    tok = LoopedTokenizer("byte")
    eng = CDBStreamingEngine(model, tok, tau=5e-4, r_min=1, r_max=3)

    for bad_r_max in (1.5, True, False):
        with pytest.raises(ValueError, match="r_max"):
            list(eng.stream_token_ids([1, 2], max_new_tokens=1, r_max=bad_r_max))  # type: ignore[arg-type]

    for bad_seed in (True, False, 1.5):
        with pytest.raises(ValueError, match="seed"):
            list(eng.stream_token_ids([1, 2], max_new_tokens=1, seed=bad_seed))  # type: ignore[arg-type]

    chunks = list(eng.stream_token_ids([1, 2], max_new_tokens=1, r_max=2, seed=7))
    assert len(chunks) == 1

    pytest.importorskip("lm_eval")
    from looped_tf.eval_adapter import LoopedTFHarnessLM

    ckpt = tmp_path / "ckpt"
    model.save_pretrained(ckpt)
    for bad_steps in (True, False):
        with pytest.raises(ValueError, match="booleans"):
            LoopedTFHarnessLM(
                pretrained=ckpt,
                dtype="float32",
                tokenizer="byte",
                num_steps=bad_steps,
                device="cpu",
            )


# ---------------------------------------------------------------------------
# D3-L2: RecycledFinalStateCache is_core stage validation & 3D position_ids
# ---------------------------------------------------------------------------


def test_d3_l2_recycled_cache_is_core_and_3d_position_ids() -> None:
    cfg = _tiny_cfg(prelude_layers=1, core_layers=2, coda_layers=1, max_seq_len=8)
    rec = RecycledFinalStateCache(cfg, batch_size=2, max_seq_len=8)
    k1 = torch.ones(1, cfg.n_kv_heads, 1, cfg.head_dim)
    v1 = torch.ones(1, cfg.n_kv_heads, 1, cfg.head_dim)
    s0 = torch.tensor([0], dtype=torch.long)

    # Prelude (0) and Coda (3) rejected when is_core=True.
    for bad_layer in (0, 3):
        with pytest.raises(ValueError, match="Core layer_idx"):
            rec.update(bad_layer, k1, v1, position_ids=torch.tensor([0]), is_core=True, slot_indices=s0)

    # Core layers (1, 2) accepted when is_core=True.
    for good_layer in (1, 2):
        rec.update(good_layer, k1, v1, position_ids=torch.tensor([0]), is_core=True, slot_indices=s0)

    # 3D and 0D position_ids rejected on bsz=1, q_len=1 fast path.
    for bad_pos in (torch.tensor([[[0]]]), torch.tensor(0)):
        with pytest.raises(ValueError, match="position_ids"):
            rec.update(0, k1, v1, position_ids=bad_pos, slot_indices=s0)

    # 1D and 2D singleton position_ids accepted on fast path.
    rec.update(0, k1, v1, position_ids=torch.tensor([0]), slot_indices=s0)
    rec.update(0, k1, v1, position_ids=torch.tensor([[1]]), slot_indices=s0)


# ---------------------------------------------------------------------------
# D3-L4: bench_reasoning_depth.py omits/nulls muon_lr when optimizer != "muon"
# ---------------------------------------------------------------------------


def test_d3_l4_bench_reasoning_depth_adamw_ignores_explicit_muon_lr() -> None:
    brd = _load_script("scripts/bench_reasoning_depth.py", "brd_p3_audit")
    from looped_tf.synthetic_tasks import make_task_generator

    gen_ptr = make_task_generator("pointer", num_nodes=16, loss_mode="answer_only")
    m_cfg = brd.build_default_model_config(
        max_seq_len=256,
        d_model=32,
        n_heads=4,
        n_kv_heads=2,
        mlp_hidden_dim=64,
        prelude_layers=1,
        core_layers=1,
        coda_layers=1,
        r_min=2,
        r_max=2,
        r_mean=2.0,
        k_bptt=2,
    )
    for warmup_steps in (0, 1):
        _, summ = brd.train_reasoning_model(
            "pointer",
            gen_ptr,
            m_cfg,
            max_steps=10,
            min_steps_before_early_stop=1,
            early_stop_acc=0.0,
            eval_interval=1,
            id_eval_samples=2,
            id_eval_ks=(2,),
            batch_size=2,
            lr=1.0e-4,
            muon_lr=5.0e-4,
            optimizer_name="adamw",
            compile_model=False,
            induction_warmup_steps_per_stage=warmup_steps,
            device=torch.device("cpu"),
            ckpt_dir=None,
        )
        assert summ["optimizer"] == "adamw"
        assert summ["muon_lr"] is None
        dummy = {
            "training": summ,
            "extrapolation": {"eval_ks": [2], "eval_rs": [2], "matrix": {"2": {"2": 0.5}}, "contraction_norms": {}},
            "kv_audit": {},
            "cdb": {},
        }
        md = brd.render_markdown_report([dummy])
        assert "muon_lr=" not in md

    # Even if a pre-existing summary dict carries muon_lr for adamw, report omits it.
    stale_summ = dict(summ, optimizer="adamw", muon_lr=5.0e-4)
    md_stale = brd.render_markdown_report(
        [
            {
                "training": stale_summ,
                "extrapolation": {"eval_ks": [2], "eval_rs": [2], "matrix": {"2": {"2": 0.5}}, "contraction_norms": {}},
                "kv_audit": {},
                "cdb": {},
            }
        ]
    )
    assert "muon_lr=" not in md_stale


# ---------------------------------------------------------------------------
# Bonus (#98): ContinuousDepthBatcher.run() fp32 model under autocast(bf16)
# ---------------------------------------------------------------------------


def test_bonus_cdb_fp32_model_under_autocast_bf16() -> None:
    cfg = _tiny_cfg(prelude_layers=1, core_layers=1, coda_layers=1, max_seq_len=16, r_min=1, r_max=6)
    torch.manual_seed(0)
    model = PreludeCoreCodaLM(cfg).eval()
    reqs = [
        CDBRequest(request_id=0, token_id=1, position=0),
        CDBRequest(request_id=1, token_id=20, position=0),
        CDBRequest(request_id=2, token_id=42, position=0),
    ]
    for mode in ("recycled", "copy_on_exit", "exact_depth"):
        # Staggered exits exercise both partial (:912) and final (:867) out_logits writes.
        cdb = ContinuousDepthBatcher(
            model,
            max_active_slots=3,
            min_stage_batch=1,
            tau=1.0e-4,
            r_min=1,
            r_max=6,
            kv_cache_mode=mode,
            halting_probe="coda",
            use_kv_cache=True,
            max_seq_len=16,
        )
        with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
            res = cdb.run(reqs, sync_cuda=False)
        assert res.logits.shape == (3, cfg.vocab_size)
        assert res.logits.dtype == torch.float32
        assert torch.isfinite(res.logits).all()
        assert len(set(res.exit_depths.tolist())) > 1

        # Sequential single-slot exits also exercise out_logits[idx_t] = reused_logits (:867).
        cdb_seq = ContinuousDepthBatcher(
            model,
            max_active_slots=1,
            min_stage_batch=1,
            tau=1.0,
            r_min=1,
            r_max=6,
            kv_cache_mode=mode,
            halting_probe="coda",
            use_kv_cache=True,
            max_seq_len=16,
        )
        with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
            res_seq = cdb_seq.run(reqs[:2], sync_cuda=False)
        assert res_seq.logits.shape == (2, cfg.vocab_size)
        assert res_seq.logits.dtype == torch.float32
        assert torch.isfinite(res_seq.logits).all()

