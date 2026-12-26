"""Pass 1 Track D regression lock: KV Cache, Halting/CDB, Serving & Eval Harness."""

from __future__ import annotations

import importlib.util
import json
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest
import torch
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
    adaptive_halting_step,
    create_kv_cache,
)
from looped_tf.config import load_yaml_config
from looped_tf.kv_cache import _build_main_causal_mask
from looped_tf.serving import sample_next_token
from looped_tf.synthetic_tasks import make_task_generator
from looped_tf.telemetry import estimate_tbptt_step_flops

REPO_ROOT = Path(__file__).resolve().parent.parent
_SPECIAL_TOKENS = [
    "<|endoftext|>",
    "<|pad|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|think|>",
    "<|/think|>",
]


def _load_script(rel_path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _tiny_cfg(**overrides) -> LoopedTransformerConfig:
    defaults = dict(
        vocab_size=128,
        d_model=32,
        n_heads=4,
        n_kv_heads=2,
        mlp_hidden_dim=64,
        prelude_layers=1,
        core_layers=2,
        coda_layers=1,
        max_seq_len=32,
        r_min=1,
        r_max=6,
        default_r=2,
    )
    defaults.update(overrides)
    return LoopedTransformerConfig(**defaults)


def _make_tiny_hf_tokenizer(out_dir: Path, vocab_size: int = 320) -> LoopedTokenizer:
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=1,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=_SPECIAL_TOKENS,
    )
    tok.train_from_iterator(["hello world user assistant hi ok"] * 4, trainer=trainer)
    tp = out_dir / "tokenizer.json"
    tok.save(str(tp))
    return LoopedTokenizer(f"hf:{tp}")


# ---------------------------------------------------------------------------
# D-H1 + B-H2: CopyOnExitCache commit_exit zeroing & layer-scoped commits
# ---------------------------------------------------------------------------


def test_d_h1_copy_on_exit_zeroes_scratch_len_and_blocks_stale_commit() -> None:
    cfg = _tiny_cfg(prelude_layers=1, core_layers=1, coda_layers=1)
    coe = CopyOnExitCache(cfg, batch_size=2, max_seq_len=16, max_scratch_len=4)
    slot0 = torch.tensor([0], dtype=torch.long)

    # Prefill 3 tokens across Core (layer 1) and Coda (layer 2).
    k_pre = torch.full((1, cfg.n_kv_heads, 3, cfg.head_dim), 7.0)
    v_pre = torch.full((1, cfg.n_kv_heads, 3, cfg.head_dim), 8.0)
    pos_pre = torch.tensor([0, 1, 2], dtype=torch.long)
    coe.update(1, k_pre, v_pre, position_ids=pos_pre, slot_indices=slot0)
    coe.update(2, k_pre, v_pre, position_ids=pos_pre, slot_indices=slot0)
    coe.commit_exit(slot_indices=slot0, position_ids=pos_pre)
    assert coe._last_scratch_len[:, 0].tolist() == [0, 0]

    # Update ONLY Core at pos=3; full commit_exit must reject instead of leaking stale Coda 7.0.
    k_new = torch.full((1, cfg.n_kv_heads, 1, cfg.head_dim), 1.0)
    v_new = torch.full((1, cfg.n_kv_heads, 1, cfg.head_dim), 2.0)
    pos_3 = torch.tensor([3], dtype=torch.long)
    coe.update(1, k_new, v_new, position_ids=pos_3, slot_indices=slot0)
    with pytest.raises(ValueError, match="only holds 0"):
        coe.commit_exit(slot_indices=slot0, position_ids=pos_3)
    assert float(coe.k_cache[2, 0, :, 3, :].abs().max().item()) == 0.0

    # Layer-scoped Core commit succeeds and zeroes only Core scratch length.
    coe.commit_exit(slot_indices=slot0, position_ids=pos_3, layers="core")
    assert float(coe.k_cache[1, 0, :, 3, :].min().item()) == 1.0
    assert coe._last_scratch_len[:, 0].tolist() == [0, 0]

    # Updating Coda and committing layers="coda" commits cleanly.
    k_coda = torch.full((1, cfg.n_kv_heads, 1, cfg.head_dim), 3.0)
    coe.update(2, k_coda, k_coda, position_ids=pos_3, slot_indices=slot0)
    coe.commit_exit(slot_indices=slot0, position_ids=pos_3, layers="coda")
    assert float(coe.k_cache[2, 0, :, 3, :].min().item()) == 3.0
    assert coe._last_scratch_len[:, 0].tolist() == [0, 0]


def test_b_h2_cdb_copy_on_exit_logit_lens_parity() -> None:
    torch.manual_seed(3)
    cfg = _tiny_cfg(kv_cache_mode="copy_on_exit", r_max=4)
    model = PreludeCoreCodaLM(cfg).eval()

    # 1. Internal cache mode (like bench_cdb.py).
    cdb_int = ContinuousDepthBatcher(
        model,
        max_active_slots=2,
        min_stage_batch=2,
        tau=5.0e-4,
        r_min=1,
        r_max=4,
        kv_cache_mode="copy_on_exit",
        halting_probe="logit_lens",
        use_kv_cache=True,
    )
    reqs = [
        CDBRequest(request_id=0, token_id=5, position=0),
        CDBRequest(request_id=1, token_id=6, position=0),
    ]
    res_int = cdb_int.run(reqs, sync_cuda=False, generator=torch.Generator().manual_seed(7))
    assert res_int.logits.shape == (2, cfg.vocab_size)
    assert torch.isfinite(res_int.logits).all()

    # 2. Multi-position external cache parity vs RecycledFinalStateCache with mixed exit depths
    # and deferred _flush_coda (min_stage_batch=2).
    s_fast = torch.zeros(1, cfg.d_model)
    s_slow = torch.randn(1, cfg.d_model) * 6.0
    with torch.no_grad():
        probe = adaptive_halting_step(
            model,
            torch.tensor([[10], [20]], dtype=torch.long),
            tau=0.0,
            r_min=1,
            r_max=4,
            position_ids=torch.tensor([[0], [0]], dtype=torch.long),
            init_state=torch.stack([s_fast, s_slow], dim=0),
            use_logit_lens=True,
        )
    kl0, kl1 = float(probe.kl_history[0][0].item()), float(probe.kl_history[0][1].item())
    assert abs(kl0 - kl1) > 1.0e-6
    tau_mid = 0.5 * (kl0 + kl1)

    c_rec = RecycledFinalStateCache(cfg, batch_size=2, max_seq_len=16)
    c_coe = CopyOnExitCache(cfg, batch_size=2, max_seq_len=16, max_scratch_len=1)
    b_rec = ContinuousDepthBatcher(
        model,
        max_active_slots=2,
        min_stage_batch=2,
        tau=tau_mid,
        r_min=1,
        r_max=4,
        kv_cache_mode="recycled",
        halting_probe="logit_lens",
    )
    b_coe = ContinuousDepthBatcher(
        model,
        max_active_slots=2,
        min_stage_batch=2,
        tau=tau_mid,
        r_min=1,
        r_max=4,
        kv_cache_mode="copy_on_exit",
        halting_probe="logit_lens",
    )
    saw_mixed_depths = False
    for pos in range(4):
        s0 = [s_fast, s_slow] if pos == 0 else [torch.zeros(1, cfg.d_model), torch.randn(1, cfg.d_model) * 6.0]
        r_list = [
            CDBRequest(0, 10 + pos, position=pos, init_state=s0[0], cache_slot=0),
            CDBRequest(1, 20 + pos, position=pos, init_state=s0[1], cache_slot=1),
        ]
        out_rec = b_rec.run(r_list, kv_cache=c_rec, sync_cuda=False)
        out_coe = b_coe.run(r_list, kv_cache=c_coe, sync_cuda=False)
        assert torch.equal(out_coe.exit_depths, out_rec.exit_depths)
        if int(out_coe.exit_depths[0].item()) != int(out_coe.exit_depths[1].item()):
            saw_mixed_depths = True
        assert torch.allclose(out_coe.logits, out_rec.logits, atol=1.0e-5, rtol=1.0e-5)
        assert int(c_coe._last_scratch_len.abs().max().item()) == 0
    assert saw_mixed_depths, "Expected mixed exit_depths[0] != exit_depths[1] with min_stage_batch=2"


def test_d_h1_eval_adapter_copy_on_exit_logit_lens_one_token_and_mixed(tmp_path: Path) -> None:
    pytest.importorskip("lm_eval")
    from lm_eval.api.instance import Instance

    from looped_tf.eval_adapter import LoopedTFHarnessLM

    torch.manual_seed(0)
    cfg = _tiny_cfg(vocab_size=257, r_max=4, default_r=3)
    ckpt = tmp_path / "ckpt"
    PreludeCoreCodaLM(cfg).save_pretrained(ckpt)

    lm_rec = LoopedTFHarnessLM(
        pretrained=ckpt,
        dtype="float32",
        tokenizer="byte",
        halting_mode="cdb",
        tau=5.0e-4,
        r_max=4,
        kv_cache_mode="recycled",
        halting_probe="logit_lens",
        batch_size=3,
        device="cpu",
        seed=42,
    )
    lm_coe = LoopedTFHarnessLM(
        pretrained=ckpt,
        dtype="float32",
        tokenizer="byte",
        halting_mode="cdb",
        tau=5.0e-4,
        r_max=4,
        kv_cache_mode="copy_on_exit",
        halting_probe="logit_lens",
        batch_size=3,
        device="cpu",
        seed=42,
    )
    reqs = [
        Instance("generate_until", {}, ("A", {"until": [], "max_gen_toks": 3}), 0),
        Instance("generate_until", {}, ("Hi there", {"until": [], "max_gen_toks": 3}), 1),
        Instance("generate_until", {}, ("X", {"until": [], "max_gen_toks": 3}), 2),
    ]
    assert lm_coe.generate_until(reqs) == lm_rec.generate_until(reqs)


# ---------------------------------------------------------------------------
# D-H2: Causal mask bypass & dropped keys on non-contiguous / non-monotonic pos
# ---------------------------------------------------------------------------


def test_d_h2_main_mask_and_copy_on_exit_non_contiguous_non_monotonic() -> None:
    cpu = torch.device("cpu")
    assert _build_main_causal_mask(torch.tensor([0, 1, 2]), k_len=3, is_ragged=False, device=cpu) is None

    m_nc = _build_main_causal_mask(torch.tensor([0, 2, 4]), k_len=5, is_ragged=False, device=cpu)
    assert m_nc is not None and m_nc.shape == (1, 1, 3, 5)
    assert m_nc[0, 0, 0].tolist() == [True, False, False, False, False]

    m_nm = _build_main_causal_mask(torch.tensor([0, 2, 1, 3]), k_len=4, is_ragged=False, device=cpu)
    assert m_nm is not None and m_nm[0, 0, 2].tolist() == [True, True, False, False]

    # End-to-end: changing pos=4 must not leak into pos=0 when querying pos=[0, 2, 4].
    torch.manual_seed(0)
    cfg = _tiny_cfg()
    model = PreludeCoreCodaLM(cfg).eval()
    x5 = torch.randint(0, cfg.vocab_size, (1, 5))
    pos5 = torch.arange(5, dtype=torch.long)
    pos_nc = torch.tensor([0, 2, 4], dtype=torch.long)
    with torch.no_grad():
        ca = RecycledFinalStateCache(cfg, batch_size=1, max_seq_len=16)
        cb = RecycledFinalStateCache(cfg, batch_size=1, max_seq_len=16)
        model(x5, num_steps=1, position_ids=pos5, kv_cache=ca)
        model(x5, num_steps=1, position_ids=pos5, kv_cache=cb)
        xa = x5[:, [0, 2, 4]].clone()
        xb = x5[:, [0, 2, 4]].clone()
        xb[:, 2] = (xb[:, 2] + 1) % cfg.vocab_size
        ea = model.run_prelude(xa, position_ids=pos_nc, kv_cache=ca)
        eb = model.run_prelude(xb, position_ids=pos_nc, kv_cache=cb)
        assert float((ea[0, 0] - eb[0, 0]).abs().max().item()) == 0.0

    # CopyOnExitCache uniform pos=[0, 2] retains committed pos=1 and masks pos=0 duplicate.
    coe = CopyOnExitCache(cfg, batch_size=1, max_seq_len=16, max_scratch_len=4)
    slot0 = torch.tensor([0], dtype=torch.long)
    for p_i, val in ((0, 10.0), (1, 20.0), (2, 30.0)):
        k_i = torch.full((1, cfg.n_kv_heads, 1, cfg.head_dim), val)
        for l_idx in range(cfg.prelude_layers, cfg.total_physical_layers):
            coe.update(l_idx, k_i, k_i, position_ids=torch.tensor([p_i]), slot_indices=slot0)
        coe.commit_exit(slot_indices=slot0, position_ids=torch.tensor([p_i]))

    k_q = torch.full((1, cfg.n_kv_heads, 2, cfg.head_dim), 99.0)
    k_all, _, mask = coe.update(cfg.prelude_layers, k_q, k_q, position_ids=torch.tensor([0, 2]), slot_indices=slot0)
    assert k_all.shape[2] == 4
    assert mask is not None
    assert mask[0, 0].tolist() == [[False, False, True, False], [False, True, True, True]]

    # CopyOnExitCache ragged non-monotonic pos=[[2, 1]]: pos=1 must not attend to future pos=2.
    _, _, mask_nm = coe.update(cfg.prelude_layers, k_q, k_q, position_ids=torch.tensor([[2, 1]]), slot_indices=slot0)
    assert mask_nm is not None
    assert mask_nm[0, 0, :, -2:].tolist() == [[True, True], [False, True]]


# ---------------------------------------------------------------------------
# B-H3: Mixed active depths in ContinuousDepthBatcher (step_emb & exact_depth)
# ---------------------------------------------------------------------------


def test_b_h3_cdb_mixed_depths_step_emb_and_exact_depth() -> None:
    # 1. use_step_embeddings=True with mixed active depths after refill.
    torch.manual_seed(1)
    cfg_se = _tiny_cfg(d_model=64, mlp_hidden_dim=128, use_step_embeddings=True, r_max=8)
    model_se = PreludeCoreCodaLM(cfg_se).eval()
    with torch.no_grad():
        assert model_se.step_emb is not None
        model_se.step_emb.weight.copy_(torch.randn_like(model_se.step_emb.weight) * 0.5)

    s_a = torch.zeros(1, 64)
    s_b = torch.randn(1, 64) * 0.5
    with torch.no_grad():
        pr = adaptive_halting_step(
            model_se,
            torch.tensor([[5], [9]]),
            tau=0.0,
            r_min=1,
            r_max=6,
            init_state=torch.stack([s_a, s_b], dim=0),
        )
    k0, k1 = float(pr.kl_history[0][0].item()), float(pr.kl_history[0][1].item())
    if k0 < k1:
        s_fast, s_slow, t_fast, t_slow = s_a, s_b, 5, 9
        tau = 0.5 * (k0 + k1)
    else:
        s_fast, s_slow, t_fast, t_slow = s_b, s_a, 9, 5
        tau = 0.5 * (k1 + k0)

    reqs = [
        CDBRequest(0, t_fast, position=0, init_state=s_fast),
        CDBRequest(1, t_slow, position=0, init_state=s_slow),
        CDBRequest(2, t_fast, position=0, init_state=s_fast),
    ]
    cdb = ContinuousDepthBatcher(
        model_se, max_active_slots=2, min_stage_batch=1, tau=tau, r_min=1, r_max=6, use_kv_cache=False
    )
    res_b = cdb.run(reqs, sync_cuda=False)
    cdb_s = ContinuousDepthBatcher(
        model_se, max_active_slots=1, min_stage_batch=1, tau=tau, r_min=1, r_max=6, use_kv_cache=False
    )
    res_s1 = cdb_s.run([CDBRequest(0, t_slow, position=0, init_state=s_slow)], sync_cuda=False)
    assert res_b.exit_depths[0].item() < res_b.exit_depths[1].item()
    assert res_b.exit_depths[1].item() == res_s1.exit_depths[0].item()
    assert torch.allclose(res_b.logits[1], res_s1.logits[0], atol=1.0e-5, rtol=1.0e-5)

    # 2. ExactDepthCache with mixed active depths after refill.
    torch.manual_seed(2)
    cfg_ed = _tiny_cfg(d_model=64, mlp_hidden_dim=128, kv_cache_mode="exact_depth", r_max=6)
    model_ed = PreludeCoreCodaLM(cfg_ed).eval()
    cache_b = create_kv_cache(cfg_ed, batch_size=3, max_seq_len=16, mode="exact_depth", num_steps=6)
    cache_s = create_kv_cache(cfg_ed, batch_size=1, max_seq_len=16, mode="exact_depth", num_steps=6)
    s_pref = torch.randn(1, 64) * 2.0
    cdb_pref = ContinuousDepthBatcher(
        model_ed, max_active_slots=3, min_stage_batch=1, tau=0.0, r_min=1, r_max=6, kv_cache_mode="exact_depth"
    )
    cdb_pref.run(
        [CDBRequest(i, 3 + i, position=0, init_state=s_pref, cache_slot=i) for i in range(3)],
        kv_cache=cache_b,
        sync_cuda=False,
    )
    cdb_pref_s = ContinuousDepthBatcher(
        model_ed, max_active_slots=1, min_stage_batch=1, tau=0.0, r_min=1, r_max=6, kv_cache_mode="exact_depth"
    )
    cdb_pref_s.run([CDBRequest(0, 4, position=0, init_state=s_pref, cache_slot=0)], kv_cache=cache_s, sync_cuda=False)

    s_x = torch.zeros(1, 64)
    s_y = torch.randn(1, 64) * 2.0
    with torch.no_grad():
        pr_ed = adaptive_halting_step(
            model_ed,
            torch.tensor([[10], [11]]),
            tau=0.0,
            r_min=1,
            r_max=6,
            position_ids=torch.tensor([[1], [1]]),
            init_state=torch.stack([s_x, s_y], dim=0),
        )
    ek0, ek1 = float(pr_ed.kl_history[0][0].item()), float(pr_ed.kl_history[0][1].item())
    if ek0 < ek1:
        sf, ss, tf, ts = s_x, s_y, 10, 11
        tau_ed = 0.5 * (ek0 + ek1)
    else:
        sf, ss, tf, ts = s_y, s_x, 11, 10
        tau_ed = 0.5 * (ek1 + ek0)

    cdb2 = ContinuousDepthBatcher(
        model_ed, max_active_slots=2, min_stage_batch=1, tau=tau_ed, r_min=1, r_max=6, kv_cache_mode="exact_depth"
    )
    res_ed_b = cdb2.run(
        [
            CDBRequest(0, tf, position=1, init_state=sf, cache_slot=0),
            CDBRequest(1, ts, position=1, init_state=ss, cache_slot=1),
            CDBRequest(2, tf, position=1, init_state=sf, cache_slot=2),
        ],
        kv_cache=cache_b,
        sync_cuda=False,
    )
    cdb2_s = ContinuousDepthBatcher(
        model_ed, max_active_slots=1, min_stage_batch=1, tau=tau_ed, r_min=1, r_max=6, kv_cache_mode="exact_depth"
    )
    res_ed_s = cdb2_s.run([CDBRequest(0, ts, position=1, init_state=ss, cache_slot=0)], kv_cache=cache_s, sync_cuda=False)
    assert torch.allclose(res_ed_b.logits[1], res_ed_s.logits[0], atol=1.0e-5, rtol=1.0e-5)
    step0_layer = cfg_ed.prelude_layers
    assert torch.allclose(cache_b.k_cache[step0_layer, 1, :, 1, :], cache_s.k_cache[step0_layer, 0, :, 1, :], atol=1.0e-5)


# ---------------------------------------------------------------------------
# B-H4: adaptive_halting_step early-exit KV isolation & position_ids=None commit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["recycled", "copy_on_exit"])
def test_b_h4_adaptive_halting_step_early_exit_kv_isolation(mode: str) -> None:
    torch.manual_seed(0)
    cfg = _tiny_cfg(d_model=64, mlp_hidden_dim=128, kv_cache_mode=mode)
    model = PreludeCoreCodaLM(cfg).eval()
    x = torch.tensor([[5], [17]], dtype=torch.long)
    pos = torch.tensor([[0], [0]], dtype=torch.long)
    s0 = torch.randn(2, 1, 64)
    s0[1] *= 20.0

    with torch.no_grad():
        probe = adaptive_halting_step(model, x, tau=0.0, r_min=1, r_max=6, position_ids=pos, init_state=s0)
    k0, k1 = float(probe.kl_history[0][0].item()), float(probe.kl_history[0][1].item())
    if k0 >= k1:
        s0, x = s0.flip(0), x.flip(0)
    tau = 0.5 * (k0 + k1)

    c_bat = create_kv_cache(cfg, batch_size=2, max_seq_len=16, mode=mode, max_scratch_len=1)
    c_solo = create_kv_cache(cfg, batch_size=1, max_seq_len=16, mode=mode, max_scratch_len=1)
    with torch.no_grad():
        out_b = adaptive_halting_step(model, x, tau=tau, r_min=1, r_max=6, position_ids=pos, kv_cache=c_bat, init_state=s0)
        out_s = adaptive_halting_step(model, x[:1], tau=tau, r_min=1, r_max=6, position_ids=pos[:1], kv_cache=c_solo, init_state=s0[:1])
    assert out_b.exit_steps[0].item() < out_b.exit_steps[1].item()
    core_l = cfg.prelude_layers
    assert torch.allclose(c_bat.k_cache[core_l, 0, :, 0, :], c_solo.k_cache[core_l, 0, :, 0, :], atol=1.0e-5)

    x_nxt = torch.tensor([[9], [9]], dtype=torch.long)
    pos_nxt = torch.tensor([[1], [1]], dtype=torch.long)
    s1 = torch.zeros(2, 1, 64)
    with torch.no_grad():
        nxt_b = adaptive_halting_step(model, x_nxt, tau=0.0, r_min=1, r_max=2, position_ids=pos_nxt, kv_cache=c_bat, init_state=s1)
        nxt_s = adaptive_halting_step(model, x_nxt[:1], tau=0.0, r_min=1, r_max=2, position_ids=pos_nxt[:1], kv_cache=c_solo, init_state=s1[:1])
    assert torch.allclose(nxt_b.logits[0], nxt_s.logits[0], atol=1.0e-5)


def test_b_h4_adaptive_halting_step_commits_copy_on_exit_when_position_ids_none() -> None:
    torch.manual_seed(0)
    cfg = _tiny_cfg(kv_cache_mode="copy_on_exit")
    model = PreludeCoreCodaLM(cfg).eval()
    x = torch.randint(0, cfg.vocab_size, (1, 4))
    s0 = torch.randn(1, 4, cfg.d_model)

    c_none = create_kv_cache(cfg, batch_size=1, max_seq_len=16, mode="copy_on_exit", max_scratch_len=4)
    c_expl = create_kv_cache(cfg, batch_size=1, max_seq_len=16, mode="copy_on_exit", max_scratch_len=4)
    with torch.no_grad():
        adaptive_halting_step(model, x, tau=0.0, r_min=1, r_max=2, position_ids=None, kv_cache=c_none, init_state=s0)
        adaptive_halting_step(
            model, x, tau=0.0, r_min=1, r_max=2, position_ids=torch.arange(4), kv_cache=c_expl, init_state=s0
        )
    assert float(c_none.k_cache[cfg.prelude_layers :, 0, :, :4, :].abs().max().item()) > 0.0
    assert torch.equal(c_none.k_cache, c_expl.k_cache)
    assert torch.equal(c_none.v_cache, c_expl.v_cache)


# ---------------------------------------------------------------------------
# B-M3: Mixed init_state and non-zero-based request_id in ContinuousDepthBatcher
# ---------------------------------------------------------------------------


def test_b_m3_cdb_mixed_init_state_and_non_zero_request_ids() -> None:
    torch.manual_seed(4)
    cfg = _tiny_cfg(core_layers=1)
    model = PreludeCoreCodaLM(cfg).eval()
    s_custom = torch.ones(1, cfg.d_model) * 3.0

    cdb = ContinuousDepthBatcher(
        model, max_active_slots=2, min_stage_batch=1, tau=0.0, r_min=1, r_max=2, use_kv_cache=False
    )
    ref = cdb.run([CDBRequest(request_id=0, token_id=5, position=0, init_state=s_custom)], sync_cuda=False)
    res_mixed = cdb.run(
        [
            CDBRequest(request_id=0, token_id=5, position=0, init_state=s_custom),
            CDBRequest(request_id=1, token_id=6, position=0, init_state=None),
        ],
        generator=torch.Generator().manual_seed(99),
        sync_cuda=False,
    )
    assert torch.allclose(res_mixed.logits[0], ref.logits[0], atol=1.0e-5)

    # Non-zero-based and duplicate request_ids must index output by positional input order.
    res_ids = cdb.run(
        [
            CDBRequest(request_id=10, token_id=5, position=0, init_state=s_custom),
            CDBRequest(request_id=10, token_id=6, position=0, init_state=s_custom),
        ],
        sync_cuda=False,
    )
    assert res_ids.logits.shape == (2, cfg.vocab_size)
    assert torch.allclose(res_ids.logits[0], ref.logits[0], atol=1.0e-5)


# ---------------------------------------------------------------------------
# D-H3: eval_adapter s_0 RMS, _prefill_cdb_prefix KV freeze, _forward_cdb_sequence
# ---------------------------------------------------------------------------


def test_d_h3_eval_adapter_s0_rms_and_prefill_kv_freeze(tmp_path: Path) -> None:
    pytest.importorskip("lm_eval")
    from lm_eval.api.instance import Instance

    from looped_tf.eval_adapter import LoopedTFHarnessLM

    torch.manual_seed(3)
    cfg = _tiny_cfg(vocab_size=257, d_model=64, mlp_hidden_dim=128, prelude_layers=2, default_r=4, r_max=8)
    model = PreludeCoreCodaLM(cfg)
    with torch.no_grad():
        for blk in model.prelude:
            blk.attn.o_proj.weight.mul_(15.0)
            blk.mlp.down_proj.weight.mul_(15.0)
        model.lm_head.weight[256].zero_()
        model.lm_head.weight[ord("A") : ord("Z") + 1] *= 4.0
    ckpt = tmp_path / "rms_ckpt"
    model.save_pretrained(ckpt)

    lm_fix = LoopedTFHarnessLM(
        pretrained=ckpt, dtype="float32", tokenizer="byte",
        halting_mode="fixed", num_steps=4, kv_cache_mode="recycled",
        batch_size=1, device="cpu", seed=42,
    )
    lm_cdb = LoopedTFHarnessLM(
        pretrained=ckpt, dtype="float32", tokenizer="byte",
        halting_mode="cdb", tau=0.0, r_max=4, kv_cache_mode="recycled",
        halting_probe="coda", batch_size=1, device="cpu", seed=42,
    )
    # 1. Single-token prompt: both fixed and cdb generate from post-Prelude e RMS with identical seed.
    req_gen = [Instance("generate_until", {}, ("H", {"until": [], "max_gen_toks": 4}), 0)]
    assert lm_cdb.generate_until(req_gen) == lm_fix.generate_until(req_gen)

    # 2. _prefill_cdb_prefix freezes Core KV for early-halted prefix tokens (matches true token-by-token CDB at pos=0).
    inp = torch.tensor([[65, 66, 67, 68, 69, 70]], dtype=torch.long)
    with torch.no_grad():
        e = lm_cdb.model.run_prelude(inp)
        s0 = lm_cdb._init_states_batch(e, [inp[0].tolist()])
        ls = lm_cdb.model.init_loop_state(e)
        s1, ls = lm_cdb.model.core_step_stateful(s0, e, loop_state=ls, step_idx=0)
        lg1 = lm_cdb.model.run_coda(s1)
        s2, _ = lm_cdb.model.core_step_stateful(s1, e, loop_state=ls, step_idx=1)
        lg2 = lm_cdb.model.run_coda(s2)
        from looped_tf.halting import compute_step_kl

        kls2 = compute_step_kl(lg2, lg1)[0]
        sorted_kls = torch.sort(kls2).values
        tau_mid = float(0.5 * (sorted_kls[2] + sorted_kls[3]).item())

    lm_mid = LoopedTFHarnessLM(
        pretrained=ckpt, dtype="float32", tokenizer="byte",
        halting_mode="cdb", tau=tau_mid, r_max=6, kv_cache_mode="recycled",
        halting_probe="coda", batch_size=1, device="cpu", seed=42,
    )
    with torch.no_grad():
        c_rec = RecycledFinalStateCache(cfg, batch_size=1, max_seq_len=32)
        c_coe = CopyOnExitCache(cfg, batch_size=1, max_seq_len=32, max_scratch_len=16)
        c_true = RecycledFinalStateCache(cfg, batch_size=1, max_seq_len=32)
        lm_mid._prefill_cdb_prefix(inp[0].tolist(), slot=0, kv_cache=c_rec)
        lm_mid._prefill_cdb_prefix(inp[0].tolist(), slot=0, kv_cache=c_coe)
        b_true = ContinuousDepthBatcher(
            lm_mid.model, max_active_slots=1, min_stage_batch=1, tau=tau_mid, r_min=1, r_max=6,
            kv_cache_mode="recycled", halting_probe="coda",
        )
        for pos_i, tok_i in enumerate(inp[0].tolist()):
            b_true.run(
                [CDBRequest(0, tok_i, position=pos_i, init_state=s0[0, pos_i : pos_i + 1], cache_slot=0)],
                sync_cuda=False,
                kv_cache=c_true,
            )
        core_l = cfg.prelude_layers
        assert torch.allclose(c_rec.k_cache[core_l, 0, :, 0, :], c_true.k_cache[core_l, 0, :, 0, :], atol=1.0e-5)
        assert torch.allclose(c_coe.k_cache[core_l:, 0, :, :6, :], c_rec.k_cache[core_l:, 0, :, :6, :], atol=1.0e-5)
        assert int(c_coe._last_scratch_len.abs().max().item()) == 0

    # 3. _forward_cdb_sequence at tau=0 matches fixed-depth loglikelihood.
    req_ll = [Instance("loglikelihood", {}, ("Hello", " world"), 0)]
    ll_fix = lm_fix.loglikelihood(req_ll)
    ll_cdb = lm_cdb.loglikelihood(req_ll)
    assert ll_cdb[0][0] == pytest.approx(ll_fix[0][0], abs=1.0e-5)
    assert ll_cdb[0][1] == ll_fix[0][1]


# ---------------------------------------------------------------------------
# D-H4: scripts/eval_scaling.py StateLoop parity & depths validation
# ---------------------------------------------------------------------------


def test_d_h4_eval_scaling_stateloop_and_depth_validation() -> None:
    es = _load_script("scripts/eval_scaling.py", "eval_scaling_audit")
    torch.manual_seed(0)
    cfg = _tiny_cfg(use_stateloop=True)
    model = PreludeCoreCodaLM(cfg).eval()
    with torch.no_grad():
        assert model.stateloop is not None
        model.stateloop.out_proj.weight.mul_(20.0)

    rows = es.evaluate_scaling(model, depths=[1, 4, 8], num_batches=2, batch_size=2, seq_len=16, seed=123, device=torch.device("cpu"))
    dg = torch.Generator().manual_seed(123)
    sg = torch.Generator(device=torch.device("cpu")).manual_seed(223)
    true_losses = {1: 0.0, 4: 0.0, 8: 0.0}
    with torch.no_grad():
        for _ in range(2):
            x, y = es._make_val_batch(2, 16, cfg.vocab_size, torch.device("cpu"), dg)
            e = model.run_prelude(x)
            s0 = model.init_recurrent_state(e, generator=sg)
            for r in (1, 4, 8):
                out = model(x, num_steps=r, init_state=s0)
                true_losses[r] += float(
                    torch.nn.functional.cross_entropy(out.logits.reshape(-1, cfg.vocab_size), y.reshape(-1)).item()
                )
    for row in rows:
        assert row["val_loss"] == pytest.approx(true_losses[row["r"]] / 2.0, abs=1.0e-5)

    for bad_depths in ([], [0], [-1, 2]):
        with pytest.raises(ValueError, match="depths"):
            es.evaluate_scaling(model, depths=bad_depths, num_batches=1, batch_size=1, seq_len=8, seed=1, device=torch.device("cpu"))


# ---------------------------------------------------------------------------
# D-H5 & D-M7: scripts/bench_tokenizer.py hygiene & non-digit B/tok
# ---------------------------------------------------------------------------


def test_d_h5_d_m7_bench_tokenizer_hygiene_and_nondigit_bpt(tmp_path: Path) -> None:
    bt = _load_script("scripts/bench_tokenizer.py", "bench_tokenizer_audit")
    tok_path = REPO_ROOT / "tokenizers" / "looped_50k" / "tokenizer.json"
    tok = LoopedTokenizer(f"hf:{tok_path}") if tok_path.is_file() else _make_tiny_hf_tokenizer(tmp_path / "tok")

    hyg = bt.evaluate_hygiene(tok)
    assert hyg["special_tokens_ok"] is True
    assert hyg["hygiene_ok"] is True

    # Non-digit bytes/token & Unicode multi-byte digit byte counting.
    gpt2 = LoopedTokenizer("gpt2")
    comp_uni = bt.evaluate_compression(
        gpt2,
        {
            "english_prose": ["a1 b2 c3 d4"],
            "code": ["x = 100 + 200"],
            "latex_math": ["x² + y³ = 10"],
            "reasoning_traces": bt.BUILTIN_FALLBACK_SLICES["reasoning_traces"],
        },
    )
    assert comp_uni["per_domain"]["latex_math"]["digit_bytes"] == 6  # '²'(2)+'³'(2)+'1'(1)+'0'(1)

    # Verify non_digit_bytes_per_token equals exact byte/token ratio over non-digit tokens only.
    rt_docs = bt.BUILTIN_FALLBACK_SLICES["reasoning_traces"]
    nd_bytes = 0
    nd_toks = 0
    for doc in rt_docs:
        for tid in gpt2.encode(doc):
            piece = gpt2.decode([tid], skip_special_tokens=False)
            if not any(ch.isdigit() for ch in piece):
                nd_bytes += len(piece.encode("utf-8"))
                nd_toks += 1
    assert comp_uni["per_domain"]["reasoning_traces"]["non_digit_bytes_per_token"] == pytest.approx(
        round(nd_bytes / max(1, nd_toks), 4), abs=1.0e-4
    )


# ---------------------------------------------------------------------------
# D-H6: Tiny temperature overflow & top_p=0.0 greedy behavior
# ---------------------------------------------------------------------------


def test_d_h6_sampling_tiny_temperature_and_top_p_zero() -> None:
    logits = torch.tensor([1.0, 2.5, 0.5, -1.0], dtype=torch.float32)
    assert sample_next_token(logits, temperature=1.0e-40, top_p=1.0) == 1
    assert sample_next_token(logits, temperature=1.0e-5, top_p=1.0) == 1

    logits2 = torch.tensor([1.0, 0.9, 0.8, 0.7, 0.6, 0.5], dtype=torch.float32)
    gen = torch.Generator().manual_seed(123)
    samples = [sample_next_token(logits2, temperature=1.0, top_p=0.0, generator=gen) for _ in range(10)]
    assert set(samples) == {0}

    try:
        from looped_tf.eval_adapter import _sample_next_tokens
    except ImportError:
        return
    lg_2d = logits.unsqueeze(0)
    assert int(_sample_next_tokens(lg_2d, do_sample=True, temperature=1.0e-40, top_p=1.0).item()) == 1
    assert int(_sample_next_tokens(lg_2d, do_sample=True, temperature=1.0e-5, top_p=1.0).item()) == 1
    lg2_2d = logits2.unsqueeze(0)
    gen2 = torch.Generator().manual_seed(123)
    s2 = [
        int(_sample_next_tokens(lg2_2d, do_sample=True, temperature=1.0, top_p=0.0, generator=gen2).item())
        for _ in range(10)
    ]
    assert set(s2) == {0}


# ---------------------------------------------------------------------------
# D-M8: scripts/calc_hpc_batch.py delegates aux FLOPs & includes MTP FLOPs
# ---------------------------------------------------------------------------


def test_d_m8_calc_hpc_batch_matches_telemetry_and_includes_mtp() -> None:
    chb = _load_script("scripts/calc_hpc_batch.py", "calc_hpc_batch_audit")
    cfg_no_mtp = _tiny_cfg(use_mtp=False, aux_depth_loss_weight=0.1, r_mean=4.0, k_bptt=2)
    with torch.device("meta"):
        m_no_mtp = PreludeCoreCodaLM(cfg_no_mtp)
    expected_no_mtp = (
        estimate_tbptt_step_flops(m_no_mtp, batch_size=2, seq_len=16, num_steps=4, k_bptt=2, has_aux=True)
        * 3
        * 2
        / 1.0e12
    )
    actual_no_mtp = chb._estimate_step_tflops(cfg_no_mtp, micro_batch_size=2, grad_accum=3, seq_len=16, world_size=2)
    assert actual_no_mtp == pytest.approx(expected_no_mtp, rel=1.0e-9)

    cfg_mtp = _tiny_cfg(use_mtp=True, aux_depth_loss_weight=0.1, r_mean=4.0, k_bptt=2)
    actual_mtp = chb._estimate_step_tflops(cfg_mtp, micro_batch_size=2, grad_accum=3, seq_len=16, world_size=2)
    assert actual_mtp > actual_no_mtp

    for cfg_name in ("pilot_150m.yaml", "prod_1b.yaml"):
        p = REPO_ROOT / "configs" / cfg_name
        if p.is_file():
            m_cfg, t_cfg = load_yaml_config(p)
            sol = chb.analyze_config(p, world_size=3)
            assert sol.est_step_tflops > 0.0
            assert sol.est_3b_hours_at_35pct_mfu > 0.0


# ---------------------------------------------------------------------------
# D-M9 & D-H6 (HTTP): scripts/serve.py hardening
# ---------------------------------------------------------------------------


def test_d_m9_serve_duplicate_cl_slowloris_and_default_validation(tmp_path: Path) -> None:
    serve_mod = _load_script("scripts/serve.py", "serve_audit")
    tok = _make_tiny_hf_tokenizer(tmp_path / "tok")
    cfg = _tiny_cfg(vocab_size=tok.vocab_size, r_max=4)
    engine = CDBStreamingEngine(PreludeCoreCodaLM(cfg).eval(), tok, tau=5.0e-4, r_min=1, r_max=4)

    for bad in (
        {"default_max_new_tokens": 0},
        {"default_temperature": -1.0},
        {"default_temperature": 99.0},
        {"default_top_p": -0.1},
        {"default_top_p": 1.5},
    ):
        with pytest.raises(ValueError):
            serve_mod.create_http_server(engine, host="127.0.0.1", port=0, **bad)

    server = serve_mod.create_http_server(
        engine,
        host="127.0.0.1",
        port=0,
        default_max_new_tokens=2,
        default_temperature=0.0,
        socket_timeout_s=0.25,
    )
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    port = server.server_address[1]
    try:
        # 1. Duplicate Content-Length -> HTTP 400.
        body_b = b'{"messages":[{"role":"user","content":"Hi"}],"max_tokens":1}'
        dup_req = (
            b"POST /v1/chat/completions HTTP/1.1\r\n"
            b"Host: 127.0.0.1\r\n"
            + f"Content-Length: {len(body_b)}\r\n".encode()
            + b"Content-Length: 99999999\r\n"
            b"Connection: close\r\n\r\n"
            + body_b
        )
        with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
            sock.sendall(dup_req)
            resp = b""
            while True:
                d = sock.recv(4096)
                if not d:
                    break
                resp += d
        assert resp.startswith(b"HTTP/1.0 400") or resp.startswith(b"HTTP/1.1 400")

        # 2. Slowloris body dribble exceeding total socket_timeout_s -> cut off (408 / reset) well before 1.2s.
        hdr = (
            f"POST /v1/chat/completions HTTP/1.1\r\n"
            f"Host: 127.0.0.1\r\n"
            f"Content-Length: {len(body_b)}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode()
        t0 = time.monotonic()
        resp_sl = b""
        broken = False
        with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
            sock.sendall(hdr)
            try:
                for i in range(0, len(body_b), 5):
                    sock.sendall(body_b[i : i + 5])
                    time.sleep(0.10)
            except (BrokenPipeError, ConnectionResetError):
                broken = True
            try:
                while True:
                    d = sock.recv(4096)
                    if not d:
                        break
                    resp_sl += d
            except OSError:
                pass
        elapsed = time.monotonic() - t0
        assert broken or b"408" in resp_sl.splitlines()[0]
        assert elapsed < 1.0

        # 3. Tiny temperature=1e-40 succeeds (HTTP 200) for both stream=False and stream=True.
        for stream_flag in (False, True):
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps(
                    {
                        "messages": [{"role": "user", "content": "Hi"}],
                        "max_tokens": 2,
                        "temperature": 1.0e-40,
                        "stream": stream_flag,
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as r:
                assert r.status == 200
    finally:
        server.shutdown()
        server.server_close()
        th.join(timeout=5)


# ---------------------------------------------------------------------------
# D-M10 & D-L3: scripts/bench_reasoning_depth.py LR preservation & report header
# ---------------------------------------------------------------------------


def test_d_m10_d_l3_bench_reasoning_depth_lr_and_header() -> None:
    brd = _load_script("scripts/bench_reasoning_depth.py", "bench_reasoning_depth_audit")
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
    _, summary = brd.train_reasoning_model(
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
    assert summary["lr"] == pytest.approx(1.0e-4)
    assert summary["muon_lr"] is None

    dummy = {
        "training": summary,
        "extrapolation": {"eval_ks": [2], "eval_rs": [2], "matrix": {"2": {"2": 0.5}}, "contraction_norms": {}},
        "kv_audit": {},
        "cdb": {},
    }
    header_line = brd.render_markdown_report([dummy]).splitlines()[2]
    assert "`1-1-1`" in header_line
    assert 'optimizer="adamw"' in header_line
    assert "`float32`" in header_line
    assert "`2-4-2`" not in header_line


# ---------------------------------------------------------------------------
# D-M11: scripts/bench_cdb.py _run_fixed_depth honors kv_cache_mode
# ---------------------------------------------------------------------------


def test_d_m11_bench_cdb_fixed_depth_honors_kv_cache_mode() -> None:
    b_cdb = _load_script("scripts/bench_cdb.py", "bench_cdb_audit")
    torch.manual_seed(0)
    cfg = _tiny_cfg(r_max=3)
    model = PreludeCoreCodaLM(cfg).eval()
    reqs = [
        CDBRequest(i, 5 + i, position=i % 2, init_state=torch.randn(1, cfg.d_model))
        for i in range(4)
    ]
    orig_create = b_cdb.create_kv_cache
    created_modes: list[tuple[str | None, type]] = []
    commit_calls = 0

    def _spy_create(*args: Any, **kwargs: Any) -> Any:
        nonlocal commit_calls
        cache = orig_create(*args, **kwargs)
        created_modes.append((kwargs.get("mode"), type(cache)))
        if isinstance(cache, CopyOnExitCache):
            orig_commit = cache.commit_exit

            def _counting_commit(*c_args: Any, **c_kwargs: Any) -> Any:
                nonlocal commit_calls
                commit_calls += 1
                return orig_commit(*c_args, **c_kwargs)

            cache.commit_exit = _counting_commit  # type: ignore[method-assign]
        return cache

    b_cdb.create_kv_cache = _spy_create
    try:
        lg_rec, _ = b_cdb._run_fixed_depth(
            model, reqs, batch_size=2, r_max=3, device=torch.device("cpu"), dtype=torch.float32, kv_cache_mode="recycled"
        )
        lg_coe, _ = b_cdb._run_fixed_depth(
            model, reqs, batch_size=2, r_max=3, device=torch.device("cpu"), dtype=torch.float32, kv_cache_mode="copy_on_exit"
        )
    finally:
        b_cdb.create_kv_cache = orig_create

    assert any(mode == "recycled" and cls is RecycledFinalStateCache for mode, cls in created_modes)
    assert any(mode == "copy_on_exit" and cls is CopyOnExitCache for mode, cls in created_modes)
    assert commit_calls >= 2
    assert torch.allclose(lg_coe, lg_rec, atol=1.0e-5, rtol=1.0e-5)


# ---------------------------------------------------------------------------
# D-L1: kv_cache negative-index validation
# ---------------------------------------------------------------------------


def test_d_l1_kv_cache_negative_index_validation() -> None:
    cfg = _tiny_cfg()
    k1 = torch.randn(1, cfg.n_kv_heads, 1, cfg.head_dim)
    v1 = torch.randn(1, cfg.n_kv_heads, 1, cfg.head_dim)

    rec = RecycledFinalStateCache(cfg, batch_size=2, max_seq_len=16)
    with pytest.raises(ValueError, match="position_ids"):
        rec.update(0, k1, v1, position_ids=torch.tensor([[-1]]), slot_indices=torch.tensor([0]))
    with pytest.raises(ValueError, match="slot_indices"):
        rec.update(0, k1, v1, position_ids=torch.tensor([[0]]), slot_indices=torch.tensor([-1]))

    coe = CopyOnExitCache(cfg, batch_size=2, max_seq_len=16, max_scratch_len=4)
    with pytest.raises(ValueError, match="position_ids"):
        coe.update(1, k1, v1, position_ids=torch.tensor([-1]), slot_indices=torch.tensor([0]))
    with pytest.raises(ValueError, match="slot_indices"):
        coe.update(1, k1, v1, position_ids=torch.tensor([0]), slot_indices=torch.tensor([-1]))

    ed = ExactDepthCache(cfg, batch_size=1, num_steps=4, max_seq_len=16)
    with pytest.raises(ValueError, match="step_idx"):
        ed._slot_idx(layer_idx=1, step_idx=-1, is_core=True)


# ---------------------------------------------------------------------------
# D-L2: serving.py max_seq_len=1, trailing UTF-8 flush, tau/r_max validation
# ---------------------------------------------------------------------------


def test_d_l2_serving_edge_cases() -> None:
    tok_byte = LoopedTokenizer("byte")
    cfg_m1 = _tiny_cfg(vocab_size=257, max_seq_len=1, r_min=1, r_max=2, default_r=1)
    eng1 = CDBStreamingEngine(PreludeCoreCodaLM(cfg_m1).eval(), tok_byte, tau=5.0e-4, r_min=1, r_max=2)
    chunks_m1 = list(eng1.stream_token_ids([65, 66, 67], max_new_tokens=2, temperature=0.0))
    assert len(chunks_m1) <= 1

    with pytest.raises(ValueError, match="r_max"):
        list(eng1.stream_token_ids([65], max_new_tokens=1, r_max=0))
    with pytest.raises(ValueError, match="tau"):
        list(eng1.stream_token_ids([65], max_new_tokens=1, tau=-1.0))

    # Trailing incomplete UTF-8 byte (0xE2) must be flushed on loop exit without duplicating chunks.
    cfg_utf = _tiny_cfg(vocab_size=257, max_seq_len=16, r_min=1, r_max=2, default_r=1)
    m_utf = PreludeCoreCodaLM(cfg_utf).eval()
    orig_coda = m_utf.run_coda

    def _force_partial_utf8(*args, **kwargs):
        lg = orig_coda(*args, **kwargs)
        out = torch.full_like(lg, -1.0e4)
        out[..., 0xE2] = 1.0e4
        return out

    m_utf.run_coda = _force_partial_utf8  # type: ignore[method-assign]
    eng_utf = CDBStreamingEngine(m_utf, tok_byte, tau=0.0, r_min=1, r_max=1)
    chunks_utf = list(eng_utf.stream_token_ids([65], max_new_tokens=1, temperature=0.0))
    assert len(chunks_utf) == 1
    assert chunks_utf[0].token_id == 0xE2
    assert chunks_utf[0].text == "\ufffd"
    assert eng_utf.last_stats is not None and eng_utf.last_stats.completion_tokens == 1
