"""Stage 3 Gate: Live CDB streaming parity, stop-token handling, and HTTP/SSE endpoint tests."""

from __future__ import annotations

import importlib.util
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from looped_tf import (
    CDBRequest,
    CDBStreamingEngine,
    ContinuousDepthBatcher,
    LoopedTokenizer,
    LoopedTransformerConfig,
    PreludeCoreCodaLM,
    RecycledFinalStateCache,
    StreamChunk,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
SPECIAL_TOKENS = [
    "<|endoftext|>",  # 0
    "<|pad|>",  # 1
    "<|im_start|>",  # 2
    "<|im_end|>",  # 3
    "<|think|>",  # 4
    "<|/think|>",  # 5
]


def _make_tiny_tokenizer(out_dir: Path, vocab_size: int = 320) -> LoopedTokenizer:
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=1,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=SPECIAL_TOKENS,
    )
    tok.train_from_iterator(["hello world user assistant hi ok"] * 4, trainer=trainer)
    tok_path = out_dir / "tokenizer.json"
    tok.save(str(tok_path))
    return LoopedTokenizer(f"hf:{tok_path}")


def _make_tiny_model(vocab_size: int = 320, r_max: int = 8) -> PreludeCoreCodaLM:
    torch.manual_seed(17)
    cfg = LoopedTransformerConfig(
        vocab_size=vocab_size,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        mlp_hidden_dim=176,
        prelude_layers=1,
        core_layers=2,
        coda_layers=1,
        max_seq_len=64,
        r_min=1,
        r_max=r_max,
        default_r=4,
        halting_tau=5.0e-4,
        kv_cache_mode="recycled",
    )
    return PreludeCoreCodaLM(cfg).eval()


def _load_serve_module():
    spec = importlib.util.spec_from_file_location("serve_script", ROOT_DIR / "scripts" / "serve.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_streaming_matches_non_streaming_cdb_greedy(tmp_path: Path) -> None:
    tok = _make_tiny_tokenizer(tmp_path / "tok")
    r_max = 8
    tau = 5.0e-4
    seed = 123
    max_new = 8
    model = _make_tiny_model(vocab_size=tok.vocab_size, r_max=r_max)
    engine = CDBStreamingEngine(model=model, tokenizer=tok, tau=tau, r_min=1, r_max=r_max)
    assert engine.halting_probe == "coda"
    assert engine.kv_cache_mode == "recycled"

    prompt_ids = tok.encode("<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n")
    chunks = list(
        engine.stream_token_ids(
            prompt_ids,
            max_new_tokens=max_new,
            temperature=0.0,
            seed=seed,
            stop_token_ids=set(),  # Disable early stop so full length parity is tested.
        )
    )
    assert len(chunks) == max_new
    for chunk in chunks:
        assert isinstance(chunk, StreamChunk)
        token_id, text, exit_depth = chunk
        assert isinstance(token_id, int) and 0 <= token_id < tok.vocab_size
        assert isinstance(text, str)
        assert isinstance(exit_depth, int) and 1 <= exit_depth <= r_max

    # Independent non-streaming ContinuousDepthBatcher greedy reference.
    cache = RecycledFinalStateCache(
        model.config,
        batch_size=1,
        max_seq_len=model.config.max_seq_len,
        device=engine.device,
        dtype=engine.dtype,
    )
    batcher = ContinuousDepthBatcher(
        model=model,
        max_active_slots=1,
        min_stage_batch=1,
        tau=tau,
        r_min=1,
        r_max=r_max,
        kv_cache_mode="recycled",
        halting_probe="coda",
        use_kv_cache=True,
        max_seq_len=model.config.max_seq_len,
    )
    gen = torch.Generator(device=engine.device).manual_seed(seed)
    ref_tokens: list[int] = []
    ref_depths: list[int] = []
    with torch.inference_mode():
        for pos, tid in enumerate(prompt_ids[:-1]):
            batcher.run(
                [CDBRequest(request_id=0, token_id=tid, position=pos, cache_slot=0)],
                sync_cuda=False,
                kv_cache=cache,
                generator=gen,
            )
        cur_tok = prompt_ids[-1]
        cur_pos = len(prompt_ids) - 1
        for _ in range(max_new):
            res = batcher.run(
                [CDBRequest(request_id=0, token_id=cur_tok, position=cur_pos, cache_slot=0)],
                sync_cuda=False,
                kv_cache=cache,
                generator=gen,
            )
            nxt = int(res.logits[0].argmax(dim=-1).item())
            ref_tokens.append(nxt)
            ref_depths.append(int(res.exit_depths[0].item()))
            cur_tok = nxt
            cur_pos += 1

    assert [c.token_id for c in chunks] == ref_tokens
    assert [c.exit_depth for c in chunks] == ref_depths
    assert engine.last_stats is not None
    assert engine.last_stats.completion_tokens == max_new
    assert engine.last_stats.finish_reason == "length"
    assert 1.0 <= engine.last_stats.mean_depth <= r_max


def test_streaming_stops_cleanly_on_im_end(tmp_path: Path) -> None:
    tok = _make_tiny_tokenizer(tmp_path / "tok")
    model = _make_tiny_model(vocab_size=tok.vocab_size, r_max=6)
    im_end_id = tok.token_to_id("<|im_end|>")
    assert im_end_id == 3

    # Run once with stop disabled to observe the first generated token, then add that token as
    # a stop check AND separately force immediate <|im_end|> emission to verify exact stop logic.
    engine = CDBStreamingEngine(model=model, tokenizer=tok, tau=5.0e-4, r_min=1, r_max=6)
    prompt_ids = tok.encode("<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n")

    # Force model to emit <|im_end|> (id=3) on step 2 by wrapping lm_head.forward after 1 decode.
    call_state = {"calls": 0}
    orig_run_coda = model.run_coda

    def _patched_run_coda(*args, **kwargs):
        logits = orig_run_coda(*args, **kwargs)
        # Only hijack logits once we've reached the 2nd generated position.
        pos = kwargs.get("position_ids")
        if pos is not None and int(pos.max().item()) == len(prompt_ids):
            call_state["calls"] += 1
            out = logits.clone()
            out[..., im_end_id] = 1.0e4
            return out
        return logits

    model.run_coda = _patched_run_coda  # type: ignore[method-assign]
    chunks = list(
        engine.stream_token_ids(prompt_ids, max_new_tokens=10, temperature=0.0, seed=7)
    )
    assert len(chunks) == 1
    assert all(c.token_id != im_end_id for c in chunks)
    assert call_state["calls"] >= 1
    assert engine.last_stats is not None
    assert engine.last_stats.finish_reason == "stop"
    assert engine.last_stats.completion_tokens == 1


def test_http_sse_endpoint_and_errors(tmp_path: Path) -> None:
    serve_mod = _load_serve_module()
    tok = _make_tiny_tokenizer(tmp_path / "tok")
    r_max = 6
    model = _make_tiny_model(vocab_size=tok.vocab_size, r_max=r_max)
    engine = CDBStreamingEngine(model=model, tokenizer=tok, tau=5.0e-4, r_min=1, r_max=r_max)

    server = serve_mod.create_http_server(
        engine,
        host="127.0.0.1",
        port=0,
        default_max_new_tokens=6,
        default_temperature=0.0,
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        # 1. GET /health
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as resp:
            assert resp.status == 200
            health = json.loads(resp.read().decode("utf-8"))
            assert health["status"] == "ok"
            assert health["halting_probe"] == "coda"

        # 2. POST /v1/chat/completions (streaming SSE)
        body = json.dumps(
            {
                "messages": [{"role": "user", "content": "Hi"}],
                "max_tokens": 6,
                "temperature": 0.0,
                "seed": 42,
                "stream": True,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        events: list[str] = []
        with urllib.request.urlopen(req, timeout=10) as resp:
            assert resp.status == 200
            assert "text/event-stream" in resp.headers.get("Content-Type", "")
            raw = resp.read().decode("utf-8")
            for line in raw.splitlines():
                if line.startswith("data: "):
                    events.append(line[len("data: ") :])

        assert len(events) >= 3
        assert events[-1] == "[DONE]"
        final_event = json.loads(events[-2])
        assert final_event["done"] is True
        assert "usage" in final_event and "depth_stats" in final_event

        token_events = [json.loads(e) for e in events[:-2]]
        assert len(token_events) == final_event["usage"]["completion_tokens"]
        for ev in token_events:
            assert "token" in ev and isinstance(ev["token"], str)
            assert "depth" in ev and 1 <= ev["depth"] <= r_max
            assert "mean_depth" in ev and 1.0 <= ev["mean_depth"] <= r_max

        # 3. POST /v1/chat/completions (non-streaming JSON)
        body_ns = json.dumps(
            {
                "messages": [{"role": "user", "content": "Hi"}],
                "max_tokens": 4,
                "temperature": 0.0,
                "seed": 42,
                "stream": False,
            }
        ).encode("utf-8")
        req_ns = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=body_ns,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_ns, timeout=10) as resp:
            assert resp.status == 200
            ns_data = json.loads(resp.read().decode("utf-8"))
            assert ns_data["object"] == "chat.completion"
            assert len(ns_data["depths"]) == ns_data["usage"]["completion_tokens"]

        # 4. Invalid request -> HTTP 400
        bad_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=b'{"messages": []}',
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            urllib.request.urlopen(bad_req, timeout=5)
            raise AssertionError("Expected HTTP 400 for empty messages")
        except urllib.error.HTTPError as err:
            assert err.code == 400

        # 5. Depth formatter sanity check.
        rendered = serve_mod.format_depth_token("hi", 3, 2.5, show_depth=True, use_color=False)
        assert rendered == "hi[r=3|μ=2.5]"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
