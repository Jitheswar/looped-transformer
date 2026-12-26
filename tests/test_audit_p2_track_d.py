"""Permanent regression tests for Pass 2 Track D audit findings (#56)."""

from __future__ import annotations

import ast
import importlib.util
import io
import socket
import sys
import threading
import time
from contextlib import redirect_stderr
from pathlib import Path
from typing import Any

import pytest
import torch

from looped_tf.config import LoopedTransformerConfig
from looped_tf.halting import (
    CDBRequest,
    ContinuousDepthBatcher,
    adaptive_halting_step,
    compute_step_kl,
)
from looped_tf.kv_cache import (
    CopyOnExitCache,
    ExactDepthCache,
    RecycledFinalStateCache,
)
from looped_tf.model import PreludeCoreCodaLM
from looped_tf.serving import CDBStreamingEngine, sample_next_token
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


# ---------------------------------------------------------------------------
# D2-H1: CopyOnExitCache.commit_exit partial/duplicate/mixed/sequential commits
# ---------------------------------------------------------------------------


def test_d2_h1_copy_on_exit_partial_duplicate_mixed_and_sequential_commits() -> None:
    cfg = _tiny_cfg(prelude_layers=1, core_layers=1, coda_layers=1, max_seq_len=16)
    s0 = torch.tensor([0], dtype=torch.long)
    k3 = torch.full((1, cfg.n_kv_heads, 3, cfg.head_dim), 7.0)
    v3 = torch.full((1, cfg.n_kv_heads, 3, cfg.head_dim), 8.0)
    k1 = torch.full((1, cfg.n_kv_heads, 1, cfg.head_dim), 9.0)

    # 1. Partial scratch_indices ([0, 1] then [2]) must clear Core scratch and block stale commit.
    coe = CopyOnExitCache(cfg, batch_size=2, max_seq_len=16, max_scratch_len=4)
    coe.update(1, k3, v3, position_ids=torch.tensor([0, 1, 2]), slot_indices=s0)
    coe.update(2, k3, v3, position_ids=torch.tensor([0, 1, 2]), slot_indices=s0)
    coe.commit_exit(
        slot_indices=s0,
        position_ids=torch.tensor([0, 1]),
        layers="core",
        scratch_indices=torch.tensor([0, 1]),
    )
    assert coe._last_scratch_len[0, 0].item() == 3
    coe.commit_exit(
        slot_indices=s0,
        position_ids=torch.tensor([2]),
        layers="core",
        scratch_indices=torch.tensor([2]),
    )
    assert coe._last_scratch_len[0, 0].item() == 0
    coe.commit_exit(slot_indices=s0, position_ids=torch.tensor([0, 1, 2]), layers="coda")
    assert coe._last_scratch_len[:, 0].tolist() == [0, 0]

    # Updating only Coda at pos=3 must NOT allow commit_exit(layers="all") to leak stale Core 7.0.
    coe.update(2, k1, k1, position_ids=torch.tensor([3]), slot_indices=s0)
    with pytest.raises(ValueError, match="slot scratch"):
        coe.commit_exit(slot_indices=s0, position_ids=torch.tensor([3]), layers="all")
    assert float(coe.k_cache[1, 0, :, 3, :].abs().max().item()) == 0.0

    # 2. Duplicate scratch_indices must be rejected without zeroing _last_scratch_len.
    coe2 = CopyOnExitCache(cfg, batch_size=1, max_seq_len=16, max_scratch_len=4)
    coe2.update(1, k3, v3, position_ids=torch.tensor([0, 1, 2]), slot_indices=s0)
    with pytest.raises(ValueError, match="duplicates"):
        coe2.commit_exit(
            slot_indices=s0,
            position_ids=torch.tensor([0, 1, 2]),
            layers="core",
            scratch_indices=torch.tensor([0, 0, 0]),
        )
    assert coe2._last_scratch_len[0, 0].item() == 3

    # 3. Mixed-length slots ([1, 3]) committing token 0 clears slot 0 while preserving slot 1.
    coe3 = CopyOnExitCache(cfg, batch_size=2, max_seq_len=16, max_scratch_len=4)
    coe3.update(1, k1, k1, position_ids=torch.tensor([0]), slot_indices=torch.tensor([0]))
    coe3.update(1, k3, v3, position_ids=torch.tensor([0, 1, 2]), slot_indices=torch.tensor([1]))
    coe3.commit_exit(
        slot_indices=torch.tensor([0, 1]),
        position_ids=torch.tensor([0]),
        layers="core",
        scratch_indices=torch.tensor([0]),
    )
    assert coe3._last_scratch_len[0].tolist() == [0, 3]

    # 4. Full-batch Core+Coda update -> sequential commit_exit(core) then commit_exit(coda) with slot_indices=None.
    coe4 = CopyOnExitCache(cfg, batch_size=2, max_seq_len=16, max_scratch_len=4)
    kb = torch.ones(2, cfg.n_kv_heads, 1, cfg.head_dim)
    coe4.update(1, kb, kb, position_ids=torch.tensor([0]))
    coe4.update(2, kb, kb, position_ids=torch.tensor([0]))
    coe4.commit_exit(position_ids=torch.tensor([0]), layers="core")
    coe4.commit_exit(position_ids=torch.tensor([0]), layers="coda")
    assert int(coe4._last_scratch_len.abs().max().item()) == 0
    assert torch.allclose(coe4.k_cache[1, :, :, 0, :], kb[:, :, 0, :])
    assert torch.allclose(coe4.k_cache[2, :, :, 0, :], kb[:, :, 0, :])


# ---------------------------------------------------------------------------
# D2-H2: OOB position_ids and invalid/negative/wrong-stage layer_idx
# ---------------------------------------------------------------------------


def test_d2_h2_kv_cache_oob_positions_and_invalid_layer_idx() -> None:
    cfg = _tiny_cfg(prelude_layers=1, core_layers=1, coda_layers=1, max_seq_len=4)
    k1 = torch.ones(1, cfg.n_kv_heads, 1, cfg.head_dim)
    k2 = torch.ones(1, cfg.n_kv_heads, 2, cfg.head_dim)
    s0 = torch.tensor([0], dtype=torch.long)

    # CopyOnExitCache OOB positions in update and commit_exit.
    coe = CopyOnExitCache(cfg, batch_size=1, max_seq_len=4, max_scratch_len=4)
    for k_t, pos_t in [
        (k1, torch.tensor([10])),
        (k2, torch.tensor([4, 5])),
        (k2, torch.tensor([5, 6])),
    ]:
        with pytest.raises(ValueError, match="out of bounds"):
            coe.update(1, k_t, k_t, position_ids=pos_t, slot_indices=s0)

    coe.update(1, k1, k1, position_ids=torch.tensor([0]), slot_indices=s0)
    with pytest.raises(ValueError, match="out of bounds"):
        coe.commit_exit(slot_indices=s0, position_ids=torch.tensor([10]), layers="core")

    # RecycledFinalStateCache (bsz=1 fast path & bsz=2 general path) & ExactDepthCache OOB positions.
    rec = RecycledFinalStateCache(cfg, batch_size=2, max_seq_len=4)
    for bsz in (1, 2):
        kt = torch.ones(bsz, cfg.n_kv_heads, 1, cfg.head_dim)
        pt = torch.full((bsz, 1), 10, dtype=torch.long)
        st = torch.arange(bsz, dtype=torch.long)
        with pytest.raises(ValueError, match="out of bounds"):
            rec.update(0, kt, kt, position_ids=pt, slot_indices=st)

    ed = ExactDepthCache(cfg, batch_size=1, num_steps=2, max_seq_len=4)
    with pytest.raises(ValueError, match="out of bounds"):
        ed.update(0, k1, k1, position_ids=torch.tensor([10]), slot_indices=s0)

    # Negative / OOB / wrong-stage layer_idx checks.
    with pytest.raises(ValueError, match="layer_idx"):
        coe.update(-1, k1, k1, position_ids=torch.tensor([0]), slot_indices=s0)
    with pytest.raises(ValueError, match="layer_idx"):
        coe.update(3, k1, k1, position_ids=torch.tensor([0]), slot_indices=s0)
    with pytest.raises(ValueError, match="Core layer_idx"):
        coe.update(0, k1, k1, position_ids=torch.tensor([0]), is_core=True, slot_indices=s0)
    with pytest.raises(ValueError, match="layer_idx"):
        rec.update(-1, k1, k1, position_ids=torch.tensor([0]), slot_indices=s0)
    with pytest.raises(ValueError, match="layer_idx"):
        ed._slot_idx(-1, 0, False)
    with pytest.raises(ValueError, match="Core layer_idx"):
        ed._slot_idx(0, 0, True)
    with pytest.raises(ValueError, match="is_core=True"):
        ed._slot_idx(1, 0, False)


# ---------------------------------------------------------------------------
# D2-H3: ContinuousDepthBatcher slot collision & external_cache validation
# ---------------------------------------------------------------------------


def test_d2_h3_cdb_slot_collision_and_external_cache_validation() -> None:
    torch.manual_seed(0)
    cfg = _tiny_cfg(r_max=2)
    model = PreludeCoreCodaLM(cfg).eval()
    s0_a = torch.randn(1, cfg.d_model)
    s0_b = torch.randn(1, cfg.d_model)

    cdb = ContinuousDepthBatcher(
        model,
        max_active_slots=2,
        min_stage_batch=1,
        tau=0.0,
        r_min=1,
        r_max=2,
        kv_cache_mode="recycled",
        halting_probe="coda",
        use_kv_cache=True,
    )
    ref_a = cdb.run([CDBRequest(0, 5, position=0, init_state=s0_a)], sync_cuda=False)

    # Mixed explicit + None cache_slot in both orders must not collide on slot 0.
    for reqs in [
        [
            CDBRequest(0, 5, position=0, init_state=s0_a, cache_slot=0),
            CDBRequest(1, 20, position=0, init_state=s0_b, cache_slot=None),
        ],
        [
            CDBRequest(1, 20, position=0, init_state=s0_b, cache_slot=None),
            CDBRequest(0, 5, position=0, init_state=s0_a, cache_slot=0),
        ],
    ]:
        res_mix = cdb.run(reqs, sync_cuda=False)
        idx_a = 0 if reqs[0].request_id == 0 else 1
        assert torch.allclose(res_mix.logits[idx_a], ref_a.logits[0], atol=1.0e-5, rtol=1.0e-5)

    # Duplicate explicit cache_slot in internal mode must raise ValueError.
    with pytest.raises(ValueError, match="cache_slot"):
        cdb.run(
            [
                CDBRequest(0, 5, position=0, init_state=s0_a, cache_slot=0),
                CDBRequest(1, 20, position=0, init_state=s0_b, cache_slot=0),
            ],
            sync_cuda=False,
        )

    # external_cache=True with cache_slot=None (even when len > max_active_slots) must raise ValueError.
    c_ext = RecycledFinalStateCache(cfg, batch_size=4, max_seq_len=16)
    with pytest.raises(ValueError, match="cache_slot"):
        cdb.run(
            [CDBRequest(i, 1 + i, position=0) for i in range(3)],
            kv_cache=c_ext,
            sync_cuda=False,
        )
    # external_cache=True with duplicate cache_slot must raise ValueError.
    with pytest.raises(ValueError, match="unique cache_slot"):
        cdb.run(
            [
                CDBRequest(0, 1, position=0, cache_slot=0),
                CDBRequest(1, 2, position=0, cache_slot=0),
            ],
            kv_cache=c_ext,
            sync_cuda=False,
        )


# ---------------------------------------------------------------------------
# D2-H4 & D2-M5: scripts/serve.py Slowloris headers, dual TE, strict CL,
#                BrokenPipeError handling, bool max_tokens_limit
# ---------------------------------------------------------------------------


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


def test_d2_h4_and_d2_m5_serve_http_hardening() -> None:
    serve_mod = _load_script("scripts/serve.py", "serve_p2_audit")
    tok_b = LoopedTokenizer("byte")
    cfg = _tiny_cfg(vocab_size=257, core_layers=1, r_max=2)
    eng = CDBStreamingEngine(PreludeCoreCodaLM(cfg).eval(), tok_b, tau=5e-4, r_min=1, r_max=2)

    # D2-M5: bool max_tokens_limit must be rejected.
    with pytest.raises(ValueError, match="max_tokens_limit"):
        serve_mod.create_http_server(eng, host="127.0.0.1", port=0, max_tokens_limit=True)

    server = serve_mod.create_http_server(
        eng,
        host="127.0.0.1",
        port=0,
        default_max_new_tokens=2,
        default_temperature=0.0,
        socket_timeout_s=0.2,
    )
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    port = server.server_address[1]
    body = b'{"messages":[{"role":"user","content":"Hi"}],"max_tokens":1}'
    try:
        # D2-H4(b): Dual Transfer-Encoding (gzip + chunked) + Content-Length -> 400.
        resp_te = _raw_http(
            port,
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            b"Transfer-Encoding: gzip\r\nTransfer-Encoding: chunked\r\n"
            + f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode()
            + body,
        )
        assert b" 400 " in resp_te.splitlines()[0]

        # D2-H4(c): Non-RFC Content-Length (+59 and 5_9) -> 400.
        for bad_cl in (f"+{len(body)}", f"{str(len(body))[0]}_{str(len(body))[1:]}"):
            resp_cl = _raw_http(
                port,
                b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                + f"Content-Length: {bad_cl}\r\nConnection: close\r\n\r\n".encode()
                + body,
            )
            assert b" 400 " in resp_cl.splitlines()[0], (bad_cl, resp_cl)

        # D2-H4(a): Slowloris header dribble must time out within monotonic socket_timeout_s.
        t0 = time.monotonic()
        resp_hd = b""
        dribble_failed = False
        with socket.create_connection(("127.0.0.1", port), timeout=5) as s:
            try:
                s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n")
                for i in range(12):
                    s.sendall(f"X-Slow-{i}: a\r\n".encode())
                    time.sleep(0.06)
                s.sendall(
                    f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode() + body
                )
                while True:
                    d = s.recv(4096)
                    if not d:
                        break
                    resp_hd += d
            except OSError:
                dribble_failed = True
        elapsed = time.monotonic() - t0
        assert not (resp_hd and b" 200 " in resp_hd.splitlines()[0])
        assert dribble_failed or resp_hd == b"" or b" 408 " in resp_hd.splitlines()[0]
        assert elapsed < 1.2

        # D2-M5: Client closing mid-body must not emit BrokenPipeError traceback to stderr.
        stderr_buf = io.StringIO()
        with redirect_stderr(stderr_buf):
            s_drop = socket.create_connection(("127.0.0.1", port), timeout=5)
            s_drop.sendall(
                b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                b"Content-Length: 1000\r\nConnection: close\r\n\r\nhello"
            )
            s_drop.close()
            time.sleep(0.3)
        err_text = stderr_buf.getvalue()
        assert "Traceback" not in err_text
        assert "BrokenPipeError" not in err_text
    finally:
        server.shutdown()
        server.server_close()
        th.join(timeout=5)


# ---------------------------------------------------------------------------
# D2-M1: Sampling, init validation, and generate_until None gen_kwargs
# ---------------------------------------------------------------------------


def test_d2_m1_sampler_and_init_validation() -> None:
    logits = torch.tensor([1.0, 2.5, 0.5, -1.0])
    assert sample_next_token(logits, temperature=0.0, top_p=1.0) == 1
    assert sample_next_token(logits, temperature=1e-40, top_p=1.0) == 1
    assert sample_next_token(logits, temperature=1.0, top_p=0.0) == 1

    for bad_kw in [
        dict(temperature=float("nan")),
        dict(temperature=float("inf")),
        dict(temperature=-1.0),
        dict(temperature=True),
        dict(top_p=float("nan")),
        dict(top_p=-0.5),
        dict(top_p=2.0),
        dict(top_p=True),
    ]:
        with pytest.raises(ValueError):
            sample_next_token(logits, **bad_kw)

    cfg = _tiny_cfg(vocab_size=257, core_layers=1, r_max=3)
    model = PreludeCoreCodaLM(cfg).eval()
    tok = LoopedTokenizer("byte")

    for bad_eng in [
        dict(tau=float("nan")),
        dict(tau=float("inf")),
        dict(tau=-0.1),
        dict(kv_cache_mode="bogus"),
        dict(halting_probe="bogus"),
        dict(r_min=0),
        dict(r_min=3, r_max=2),
    ]:
        with pytest.raises(ValueError):
            CDBStreamingEngine(model, tok, **bad_eng)

    for bad_cdb in [
        dict(r_min=0, r_max=2),
        dict(r_min=3, r_max=2),
        dict(r_min=1, r_max=0),
        dict(tau=-1.0),
        dict(tau=float("nan")),
        dict(min_stage_batch=0),
        dict(kv_cache_mode="bogus"),
    ]:
        with pytest.raises(ValueError):
            ContinuousDepthBatcher(model, max_active_slots=2, **bad_cdb)

    with pytest.raises(ValueError, match="tau"):
        adaptive_halting_step(model, torch.tensor([[1]]), tau=float("nan"), r_min=1, r_max=2)


def test_d2_m1_eval_adapter_validation_and_none_gen_kwargs(tmp_path: Path) -> None:
    pytest.importorskip("lm_eval")
    from lm_eval.api.instance import Instance

    from looped_tf.eval_adapter import LoopedTFHarnessLM, _sample_next_tokens

    lg = torch.tensor([[1.0, 2.5, 0.5, -1.0]])
    for bad_kw in [
        dict(do_sample=True, temperature=float("nan"), top_p=1.0),
        dict(do_sample=True, temperature=float("inf"), top_p=1.0),
        dict(do_sample=True, temperature=-1.0, top_p=1.0),
        dict(do_sample=True, temperature=1.0, top_p=float("nan")),
        dict(do_sample=True, temperature=1.0, top_p=-0.5),
        dict(do_sample=True, temperature=1.0, top_p=2.0),
    ]:
        with pytest.raises(ValueError):
            _sample_next_tokens(lg, **bad_kw)

    cfg = _tiny_cfg(vocab_size=257, core_layers=1, r_max=3)
    ckpt = tmp_path / "ckpt"
    PreludeCoreCodaLM(cfg).save_pretrained(ckpt)

    for bad_tau in (float("nan"), float("inf"), -0.5):
        with pytest.raises(ValueError, match="tau"):
            LoopedTFHarnessLM(
                pretrained=ckpt,
                dtype="float32",
                tokenizer="byte",
                halting_mode="cdb",
                tau=bad_tau,
                r_max=3,
                device="cpu",
            )

    lm = LoopedTFHarnessLM(
        pretrained=ckpt,
        dtype="float32",
        tokenizer="byte",
        halting_mode="cdb",
        tau=0.0,
        r_max=2,
        max_gen_toks=2,
        device="cpu",
    )
    for ok_kw in [
        {"temperature": None, "max_gen_toks": 2},
        {"top_p": None, "max_gen_toks": 2},
        {"max_gen_toks": None},
    ]:
        out = lm.generate_until([Instance("generate_until", {}, ("Hi", ok_kw), 0)])
        assert len(out) == 1 and isinstance(out[0], str)

    for bad_kw in [
        {"temperature": float("nan"), "do_sample": True, "max_gen_toks": 2},
        {"temperature": -1.0, "do_sample": True, "max_gen_toks": 2},
    ]:
        with pytest.raises(ValueError):
            lm.generate_until([Instance("generate_until", {}, ("Hi", bad_kw), 0)])


# ---------------------------------------------------------------------------
# D2-M2: scripts/bench_tokenizer.py raw byte length & non-clamped count
# ---------------------------------------------------------------------------


def test_d2_m2_bench_tokenizer_utf8_raw_bytes_and_zero_nondigit() -> None:
    bt = _load_script("scripts/bench_tokenizer.py", "bench_tokenizer_p2_audit")
    slices = {
        "english_prose": ["🚀🔥✨"],
        "code": ["1234567890"],
        "latex_math": [""],
        "reasoning_traces": ["日本語テスト"],
    }
    specs = ["byte", "gpt2"]
    hf_path = REPO_ROOT / "tokenizers" / "looped_50k" / "tokenizer.json"
    if hf_path.is_file():
        specs.append(f"hf:{hf_path}")

    for spec in specs:
        tok = LoopedTokenizer(spec)
        comp = bt.evaluate_compression(tok, slices)["per_domain"]
        # Pure non-digit multi-byte UTF-8: non_digit_bytes_per_token must equal bytes_per_token.
        for dom in ("english_prose", "reasoning_traces"):
            assert comp[dom]["digit_tokens"] == 0
            assert comp[dom]["non_digit_tokens"] == comp[dom]["tokens"]
            assert comp[dom]["non_digit_bytes_per_token"] == pytest.approx(
                comp[dom]["bytes_per_token"], abs=1.0e-4
            )
        # All-digit and empty slices must report non_digit_tokens == 0 (not clamped to 1).
        for dom in ("code", "latex_math"):
            assert comp[dom]["non_digit_tokens"] == 0
            assert comp[dom]["non_digit_bytes_per_token"] == 0.0


# ---------------------------------------------------------------------------
# D2-M3: eval_adapter._forward_cdb_sequence freezes halted token K/V
# ---------------------------------------------------------------------------


def test_d2_m3_forward_cdb_sequence_freezes_halted_kv_parity(tmp_path: Path) -> None:
    pytest.importorskip("lm_eval")
    from looped_tf.eval_adapter import LoopedTFHarnessLM

    torch.manual_seed(3)
    cfg = LoopedTransformerConfig(
        vocab_size=257,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        mlp_hidden_dim=128,
        prelude_layers=2,
        core_layers=2,
        coda_layers=1,
        max_seq_len=32,
        r_min=1,
        r_max=6,
        default_r=4,
    )
    model = PreludeCoreCodaLM(cfg)
    with torch.no_grad():
        for blk in model.prelude:
            blk.attn.o_proj.weight.mul_(15.0)
            blk.mlp.down_proj.weight.mul_(15.0)
    ckpt = tmp_path / "ckpt"
    model.save_pretrained(ckpt)

    inp = torch.tensor([[65, 66, 67, 68, 69, 70]], dtype=torch.long)
    lm0 = LoopedTFHarnessLM(
        pretrained=ckpt,
        dtype="float32",
        tokenizer="byte",
        halting_mode="cdb",
        tau=0.0,
        r_max=6,
        device="cpu",
        seed=42,
    )
    with torch.no_grad():
        e = lm0.model.run_prelude(inp)
        s0 = lm0._init_states_batch(e, [inp[0].tolist()])
        ls = lm0.model.init_loop_state(e)
        s1, ls = lm0.model.core_step_stateful(s0, e, loop_state=ls, step_idx=0)
        lg1 = lm0.model.run_coda(s1)
        s2, _ = lm0.model.core_step_stateful(s1, e, loop_state=ls, step_idx=1)
        lg2 = lm0.model.run_coda(s2)
        kls2 = compute_step_kl(lg2, lg1)[0]
        sorted_kls = torch.sort(kls2).values
        tau_mid = float(0.5 * (sorted_kls[2] + sorted_kls[3]).item())

    lm_mid = LoopedTFHarnessLM(
        pretrained=ckpt,
        dtype="float32",
        tokenizer="byte",
        halting_mode="cdb",
        tau=tau_mid,
        r_max=6,
        halting_probe="coda",
        device="cpu",
        seed=42,
    )
    with torch.no_grad():
        lg_seq, _, d_seq, _, _ = lm_mid._forward_cdb_sequence(inp, [6], [inp[0].tolist()])
        c_rec = RecycledFinalStateCache(cfg, batch_size=1, max_seq_len=32)
        captured: list[torch.Tensor] = []
        orig_coda = lm_mid.model.run_coda

        def _spy_coda(*args: Any, **kwargs: Any) -> torch.Tensor:
            out = orig_coda(*args, **kwargs)
            if kwargs.get("kv_cache") is not None:
                captured.append(out.clone())
            return out

        lm_mid.model.run_coda = _spy_coda  # type: ignore[method-assign]
        try:
            _, d_pre, _ = lm_mid._prefill_cdb_prefix(inp[0].tolist(), slot=0, kv_cache=c_rec)
        finally:
            lm_mid.model.run_coda = orig_coda  # type: ignore[method-assign]

    assert d_seq == d_pre
    assert torch.allclose(lg_seq, captured[0], atol=1.0e-5, rtol=1.0e-5)


# ---------------------------------------------------------------------------
# D2-M4: CopyOnExitCache.update rejects duplicate per-row position_ids
# ---------------------------------------------------------------------------


def test_d2_m4_copy_on_exit_rejects_duplicate_positions() -> None:
    cfg = _tiny_cfg(prelude_layers=1, core_layers=1, coda_layers=1, max_seq_len=16)
    coe = CopyOnExitCache(cfg, batch_size=2, max_seq_len=16, max_scratch_len=8)
    k1 = torch.randn(1, cfg.n_kv_heads, 2, cfg.head_dim)
    k2 = torch.randn(2, cfg.n_kv_heads, 2, cfg.head_dim)

    for pos_t in (torch.tensor([0, 0]), torch.tensor([1, 1])):
        with pytest.raises(ValueError, match="duplicate"):
            coe.update(1, k1, k1, position_ids=pos_t, slot_indices=torch.tensor([0]))

    with pytest.raises(ValueError, match="duplicate"):
        coe.update(1, k2, k2, position_ids=torch.tensor([[1, 1], [0, 0]]))


# ---------------------------------------------------------------------------
# D2-L1: scripts/bench_reasoning_depth.py AdamW muon_lr default gating
# ---------------------------------------------------------------------------


def test_d2_l1_bench_reasoning_depth_adamw_no_muon_lr_leak() -> None:
    brd_src = (REPO_ROOT / "scripts" / "bench_reasoning_depth.py").read_text(encoding="utf-8")
    assert 'task == "pointer" and args.optimizer == "muon"' in brd_src

    brd = _load_script("scripts/bench_reasoning_depth.py", "brd_p2_audit")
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
    _, summ = brd.train_reasoning_model(
        "pointer",
        gen_ptr,
        m_cfg,
        max_steps=500,
        min_steps_before_early_stop=1,
        early_stop_acc=0.0,
        eval_interval=1,
        id_eval_samples=2,
        id_eval_ks=(2,),
        batch_size=2,
        lr=1.0e-4,
        muon_lr=None,
        optimizer_name="adamw",
        compile_model=False,
        induction_warmup_steps_per_stage=1,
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


# ---------------------------------------------------------------------------
# D2-L2: scripts/eval_scaling.py and scripts/eval_sweep.py validation
# ---------------------------------------------------------------------------


def test_d2_l2_eval_scaling_and_eval_sweep_validation() -> None:
    es = _load_script("scripts/eval_scaling.py", "eval_scaling_p2_audit")
    cfg = _tiny_cfg(core_layers=1, r_max=2)
    model = PreludeCoreCodaLM(cfg).eval()

    for bad_kw in [
        dict(depths=[], num_batches=1, batch_size=1, seq_len=8),
        dict(depths=[0], num_batches=1, batch_size=1, seq_len=8),
        dict(depths=[1], num_batches=0, batch_size=1, seq_len=8),
        dict(depths=[1], num_batches=1, batch_size=0, seq_len=8),
        dict(depths=[1], num_batches=1, batch_size=1, seq_len=0),
        dict(depths=[1], num_batches=True, batch_size=1, seq_len=8),
    ]:
        with pytest.raises(ValueError):
            es.evaluate_scaling(model, seed=1, device=torch.device("cpu"), **bad_kw)

    pytest.importorskip("lm_eval")
    esw = _load_script("scripts/eval_sweep.py", "eval_sweep_p2_audit")
    assert esw._parse_limit(None) is None
    assert esw._parse_limit("10") == 10
    assert esw._parse_limit("0.25") == 0.25
    for bad_lim in ("0", "-5", "nan", "inf", "-inf"):
        with pytest.raises(ValueError):
            esw._parse_limit(bad_lim)
    for bad_matrix in [
        ("0,-1", False, "", 32),
        ("", True, "nan,-1", 32),
        ("", True, "inf", 32),
        ("4", True, "5e-4", 0),
        ("4", True, "5e-4", True),
    ]:
        with pytest.raises(ValueError):
            esw.build_run_matrix(*bad_matrix)


# ---------------------------------------------------------------------------
# D2-L3: scripts/ablate_local.py header, grad_accum, and fork_rng warmup
# ---------------------------------------------------------------------------


def test_d2_l3_ablate_local_header_grad_accum_and_fork_rng(tmp_path: Path) -> None:
    abl = _load_script("scripts/ablate_local.py", "ablate_local_p2_audit")
    md_path = tmp_path / "ablation.md"
    rec = {
        "name": "custom_1_2_1",
        "params": 1000,
        "total_tokens": 2048,
        "val_ppl_r4": 10.0,
        "val_ppl_r8": 9.0,
        "val_ppl_r16": 8.0,
        "val_ppl_r32": 7.0,
        "val_ppl_r64": 7.5,
        "depth_gain": 3.0,
        "extrap_64_vs_32": 0.5,
        "tok_per_sec": 1000.0,
        "peak_vram_mb": 100.0,
        "recompiles": 0,
        "warnings": [],
        "decision": "KEEP",
        "flags": {"prelude_layers": 1, "core_layers": 2, "coda_layers": 1},
    }
    abl._format_md_table(md_path, rec)
    md_text = md_path.read_text(encoding="utf-8")
    assert "`1-2-1`" in md_text
    assert "`2-4-2`" not in md_text

    src = (REPO_ROOT / "scripts" / "ablate_local.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    train_cfg_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "TrainConfig"
    ]
    assert train_cfg_calls
    assert any(
        kw.arg == "grad_accum" for call in train_cfg_calls for kw in call.keywords
    ), "ablate_local.py must pass grad_accum=args.grad_accum to TrainConfig"
    assert "torch.random.fork_rng" in src


# ---------------------------------------------------------------------------
# D2-L4: scripts/calc_hpc_batch.py exact root_params accounting
# ---------------------------------------------------------------------------


def test_d2_l4_calc_hpc_batch_exact_root_params() -> None:
    chb = _load_script("scripts/calc_hpc_batch.py", "calc_hpc_batch_p2_audit")
    for use_mtp in (False, True):
        cfg = LoopedTransformerConfig(
            vocab_size=256,
            d_model=64,
            n_heads=4,
            n_kv_heads=2,
            mlp_hidden_dim=128,
            prelude_layers=2,
            core_layers=4,
            coda_layers=2,
            use_mtp=use_mtp,
        )
        tot, _, _, _, root, _ = chb._inspect_param_counts(cfg)
        with torch.device("meta"):
            model = PreludeCoreCodaLM(cfg)
        true_blocks = (
            sum(p.numel() for p in model.prelude.parameters())
            + sum(p.numel() for p in model.core.parameters())
            + sum(p.numel() for p in model.coda.parameters())
            + (
                sum(p.numel() for p in model.mtp_head.block.parameters())
                if model.mtp_head is not None
                else 0
            )
        )
        assert root == tot - true_blocks
