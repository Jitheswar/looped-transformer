"""Regression and parity tests for CDB, KV cache, and streaming serving optimizations."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from looped_tf import (
    CDBRequest,
    CDBStreamingEngine,
    ContinuousDepthBatcher,
    CopyOnExitCache,
    ExactDepthCache,
    LoopedTokenizer,
    LoopedTransformerConfig,
    PreludeCoreCodaLM,
    RecycledFinalStateCache,
)
from looped_tf.serving import sample_next_token

_SPECIAL_TOKENS = [
    "<|endoftext|>",
    "<|pad|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|think|>",
    "<|/think|>",
]


def _make_cfg(
    mode: str = "recycled",
    *,
    vocab_size: int = 128,
    r_max: int = 8,
    use_step_embeddings: bool = False,
) -> LoopedTransformerConfig:
    return LoopedTransformerConfig(
        vocab_size=vocab_size,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        mlp_hidden_dim=176,
        prelude_layers=2,
        core_layers=2,
        coda_layers=2,
        max_seq_len=32,
        r_min=1,
        r_max=r_max,
        default_r=4,
        halting_tau=0.05,
        kv_cache_mode=mode,
        use_step_embeddings=use_step_embeddings,
    )


def test_kv_cache_needs_commit_flags() -> None:
    cfg = _make_cfg()
    assert RecycledFinalStateCache(cfg, batch_size=1, max_seq_len=16).needs_commit is False
    assert ExactDepthCache(cfg, batch_size=1, num_steps=2, max_seq_len=16).needs_commit is False
    assert CopyOnExitCache(cfg, batch_size=1, max_seq_len=16).needs_commit is True


def test_recycled_cache_hint_fast_path_and_stale_guard() -> None:
    cfg = _make_cfg("recycled")
    cache = RecycledFinalStateCache(cfg, batch_size=4, max_seq_len=16, device="cpu", dtype=torch.float32)

    # Single-slot zero-copy view path with hint.
    pos1 = torch.tensor([[3]], dtype=torch.long)
    slot1 = torch.tensor([2], dtype=torch.long)
    k1 = torch.randn(1, cfg.n_kv_heads, 1, cfg.head_dim)
    v1 = torch.randn(1, cfg.n_kv_heads, 1, cfg.head_dim)
    cache.set_step_hint(position_ids=pos1, slot_indices=slot1, max_pos=4, pos_val=3, slot_val=2)
    kv, vv, mask = cache.update(0, k1, v1, position_ids=pos1, slot_indices=slot1)
    assert kv.shape == (1, cfg.n_kv_heads, 4, cfg.head_dim)
    assert vv.shape == (1, cfg.n_kv_heads, 4, cfg.head_dim)
    assert mask is None
    assert kv.data_ptr() == cache.k_cache.data_ptr() or kv.untyped_storage().data_ptr() == cache.k_cache.untyped_storage().data_ptr()

    # Stale hint must be ignored when a different position tensor is passed.
    pos_other = torch.tensor([[5]], dtype=torch.long)
    kv2, _, mask2 = cache.update(0, k1, v1, position_ids=pos_other, slot_indices=slot1)
    assert kv2.shape == (1, cfg.n_kv_heads, 6, cfg.head_dim)
    assert mask2 is None
    cache.clear_step_hint()

    # Ragged B=3 contiguous slots path reuses cached mask across layers.
    pos3 = torch.tensor([[1], [3], [2]], dtype=torch.long)
    slot3 = torch.tensor([0, 1, 2], dtype=torch.long)
    k3 = torch.randn(3, cfg.n_kv_heads, 1, cfg.head_dim)
    v3 = torch.randn(3, cfg.n_kv_heads, 1, cfg.head_dim)
    cache.set_step_hint(
        position_ids=pos3,
        slot_indices=slot3,
        max_pos=4,
        is_uniform_end=False,
        is_contiguous_slots=True,
    )
    kv_a, _, mask_a = cache.update(0, k3, v3, position_ids=pos3, slot_indices=slot3)
    kv_b, _, mask_b = cache.update(1, k3, v3, position_ids=pos3, slot_indices=slot3)
    assert mask_a is not None and mask_a is mask_b
    assert kv_a.untyped_storage().data_ptr() == cache.k_cache.untyped_storage().data_ptr()
    assert kv_b.untyped_storage().data_ptr() == cache.k_cache.untyped_storage().data_ptr()
    expected_mask = torch.arange(4).view(1, 1, 1, 4) <= pos3.unsqueeze(1).unsqueeze(-1)
    assert torch.equal(mask_a, expected_mask)
    cache.clear_step_hint()


@pytest.mark.parametrize("r_min", [1, 2, 4])
@pytest.mark.parametrize("tau", [0.0, 0.05])
def test_cdb_coda_probe_reuses_logits_exact_parity(r_min: int, tau: float) -> None:
    torch.manual_seed(21)
    r_max = 6
    cfg = _make_cfg("recycled", r_max=r_max)
    model = PreludeCoreCodaLM(cfg).eval()

    c_cdb = RecycledFinalStateCache(cfg, batch_size=1, max_seq_len=32, device="cpu", dtype=torch.float32)
    c_ref = RecycledFinalStateCache(cfg, batch_size=1, max_seq_len=32, device="cpu", dtype=torch.float32)
    batcher = ContinuousDepthBatcher(
        model,
        max_active_slots=1,
        min_stage_batch=1,
        tau=tau,
        r_min=r_min,
        r_max=r_max,
        halting_probe="coda",
        kv_cache_mode="recycled",
    )

    coda_calls = 0
    orig_run_coda = model.run_coda

    def _counting_run_coda(*args, **kwargs):
        nonlocal coda_calls
        coda_calls += 1
        return orig_run_coda(*args, **kwargs)

    model.run_coda = _counting_run_coda  # type: ignore[method-assign]

    g_cdb = torch.Generator().manual_seed(77)
    g_ref = torch.Generator().manual_seed(77)
    for pos, tok in enumerate([5, 19, 42, 7, 99, 12]):
        coda_calls = 0
        res = batcher.run(
            [CDBRequest(0, tok, position=pos, cache_slot=0)],
            sync_cuda=False,
            kv_cache=c_cdb,
            generator=g_cdb,
        )
        # tau=0.0 must invoke run_coda exactly once (only on forced exit at r_max).
        if tau == 0.0:
            assert coda_calls == 1, f"Expected 1 run_coda call for tau=0.0, got {coda_calls}"

        # Exact reference without CDB batcher or hints.
        model.run_coda = orig_run_coda  # type: ignore[method-assign]
        with torch.no_grad():
            t = torch.tensor([[tok]], dtype=torch.long)
            p = torch.tensor([[pos]], dtype=torch.long)
            sl = torch.tensor([0], dtype=torch.long)
            e = model.run_prelude(t, position_ids=p, kv_cache=c_ref, cache_slot_indices=sl)
            s = model.init_recurrent_state(e, generator=g_ref)
            prev_lp = None
            halt_d = r_max
            for d in range(1, r_max + 1):
                s = model.core_step(s, e, step_idx=0, position_ids=p, kv_cache=c_ref, cache_slot_indices=sl)
                lg = orig_run_coda(s, position_ids=p, kv_cache=c_ref, cache_slot_indices=sl).squeeze(1)
                if tau > 0.0:
                    lp = F.log_softmax(lg.float(), dim=-1)
                    if prev_lp is not None and d >= r_min:
                        kl = (lp.exp() * (lp - prev_lp)).sum(dim=-1).clamp(min=0.0)
                        if float(kl.item()) < tau:
                            halt_d = d
                            break
                    prev_lp = lp
        model.run_coda = _counting_run_coda  # type: ignore[method-assign]

        assert int(res.exit_depths[0]) == halt_d
        assert torch.allclose(res.logits, lg, atol=1.0e-6, rtol=1.0e-6)
        if tau > 0.0:
            # Exactly one run_coda per active step from max(1, r_min-1) through halt_d — NO duplicate flush!
            expected_calls = halt_d - max(1, r_min - 1) + 1
            assert coda_calls == expected_calls, (
                f"Expected {expected_calls} run_coda calls (no duplicate flush), got {coda_calls}"
            )


def test_cdb_copy_on_exit_commits_once_and_matches_reference() -> None:
    torch.manual_seed(33)
    r_max = 4
    cfg = _make_cfg("copy_on_exit", r_max=r_max)
    model = PreludeCoreCodaLM(cfg).eval()

    c_cdb = CopyOnExitCache(cfg, batch_size=2, max_seq_len=32, max_scratch_len=1, device="cpu", dtype=torch.float32)
    c_ref = CopyOnExitCache(cfg, batch_size=2, max_seq_len=32, max_scratch_len=1, device="cpu", dtype=torch.float32)
    batcher = ContinuousDepthBatcher(
        model,
        max_active_slots=2,
        min_stage_batch=1,
        tau=0.0,
        r_min=1,
        r_max=r_max,
        halting_probe="coda",
        kv_cache_mode="copy_on_exit",
    )

    commit_calls = 0
    orig_commit = c_cdb.commit_exit

    def _counting_commit(*args, **kwargs):
        nonlocal commit_calls
        commit_calls += 1
        return orig_commit(*args, **kwargs)

    c_cdb.commit_exit = _counting_commit  # type: ignore[method-assign]

    for pos in range(4):
        commit_calls = 0
        reqs = [
            CDBRequest(0, pos + 1, position=pos, cache_slot=0),
            CDBRequest(1, pos + 10, position=pos, cache_slot=1),
        ]
        res = batcher.run(reqs, sync_cuda=False, kv_cache=c_cdb, generator=torch.Generator().manual_seed(pos))
        assert commit_calls == 1, f"Expected single atomic commit_exit, got {commit_calls}"

        with torch.no_grad():
            t = torch.tensor([[pos + 1], [pos + 10]], dtype=torch.long)
            p = torch.tensor([[pos], [pos]], dtype=torch.long)
            sl = torch.tensor([0, 1], dtype=torch.long)
            e = model.run_prelude(t, position_ids=p, kv_cache=c_ref, cache_slot_indices=sl)
            s = model.init_recurrent_state(e, generator=torch.Generator().manual_seed(pos))
            for _ in range(r_max):
                s = model.core_step(s, e, step_idx=0, position_ids=p, kv_cache=c_ref, cache_slot_indices=sl)
            lg_ref = model.run_coda(s, position_ids=p, kv_cache=c_ref, cache_slot_indices=sl).squeeze(1)
            c_ref.commit_exit(slot_indices=sl, position_ids=p)

        assert torch.allclose(res.logits, lg_ref, atol=1.0e-6, rtol=1.0e-6)
        assert torch.allclose(c_cdb.k_cache, c_ref.k_cache, atol=1.0e-6)
        assert torch.allclose(c_cdb.v_cache, c_ref.v_cache, atol=1.0e-6)


def test_cdb_mixed_batch_staggered_rmin_and_exact_depth_step_emb() -> None:
    torch.manual_seed(9)
    cfg = _make_cfg("exact_depth", r_max=6, use_step_embeddings=True)
    model = PreludeCoreCodaLM(cfg).eval()
    batcher = ContinuousDepthBatcher(
        model,
        max_active_slots=3,
        min_stage_batch=2,
        tau=0.2,
        r_min=3,
        r_max=6,
        halting_probe="coda",
        kv_cache_mode="exact_depth",
    )
    reqs = [CDBRequest(i, (i * 11) % 128, position=0) for i in range(9)]
    res = batcher.run(reqs, sync_cuda=False, generator=torch.Generator().manual_seed(5))
    assert res.logits.shape == (9, 128)
    assert torch.isfinite(res.logits).all()
    assert res.padded_core_slots == 0
    assert all(3 <= d <= 6 for d in res.exit_depths.tolist())


def test_incremental_utf8_streaming_and_sample_next_token(monkeypatch: pytest.MonkeyPatch) -> None:
    import looped_tf.serving as serving_mod

    tok_path = Path(__file__).resolve().parent.parent / "tokenizers" / "looped_50k" / "tokenizer.json"
    tok = LoopedTokenizer(f"hf:{tok_path}")

    cfg = _make_cfg("recycled", vocab_size=tok.vocab_size, r_max=2)
    cfg.max_seq_len = 64
    model = PreludeCoreCodaLM(cfg).eval()
    engine = CDBStreamingEngine(model=model, tokenizer=tok, r_max=2)

    for text in (
        "Hello café naïve 🚀 ∑ 中文日本語!",
        "def f(x):\n    return x * 2\n",
        "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nSure — okay.",
    ):
        ids = tok.encode(text)
        gen: list[int] = []
        prev = ""
        ref_parts: list[str] = []
        for t in ids:
            gen.append(t)
            ft = tok.decode(gen, skip_special_tokens=False)
            if ft.endswith("\ufffd") and len(ft) >= len(prev):
                ref_parts.append("")
            else:
                ref_parts.append(ft[len(prev) :])
                prev = ft

        stream_seq = iter([*ids, tok.eos_id])
        monkeypatch.setattr(serving_mod, "sample_next_token", lambda *a, **kw: next(stream_seq))

        chunks = list(
            engine.stream_token_ids(
                [tok.eos_id],
                max_new_tokens=len(ids) + 4,
                temperature=0.0,
                tau=0.0,
                r_max=2,
            )
        )
        assert [c.token_id for c in chunks] == ids
        assert [c.text for c in chunks] == ref_parts
        assert "".join(c.text for c in chunks) == text

    # Verify sample_next_token greedy & top_p determinism.
    logits = torch.tensor([0.1, 2.5, 0.3, -1.0, 1.2])
    assert sample_next_token(logits, temperature=0.0) == 1
    s1 = sample_next_token(logits, temperature=0.8, top_p=0.9, generator=torch.Generator().manual_seed(7))
    s2 = sample_next_token(logits, temperature=0.8, top_p=0.9, generator=torch.Generator().manual_seed(7))
    assert s1 == s2 and 0 <= s1 < logits.numel()
