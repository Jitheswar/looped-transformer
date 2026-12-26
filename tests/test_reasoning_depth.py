"""Unit and end-to-end smoke tests for synthetic reasoning tasks & depth benchmark."""

from __future__ import annotations

import importlib.util
import random
from pathlib import Path

import pytest
import torch

from looped_tf import LoopedTransformerConfig, PreludeCoreCodaLM
from looped_tf.synthetic_tasks import (
    ALL_OP_IDS,
    ANS_ID,
    ARROW_ID,
    COMPACT_OP_IDS,
    HOP_ID,
    HOPS_ID,
    IGNORE_INDEX,
    NODE_OFFSET,
    PAD_ID,
    START_ID,
    VOCAB_SIZE,
    ModularChainGenerator,
    PointerChasingGenerator,
    apply_op,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_bench_module():
    path = REPO_ROOT / "scripts" / "bench_reasoning_depth.py"
    spec = importlib.util.spec_from_file_location("bench_reasoning_depth", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_pointer_chasing_generator_determinism_and_truth() -> None:
    gen = PointerChasingGenerator(num_nodes=32, loss_mode="answer_only")
    id_tokens: set[int] = set()
    ood_tokens: set[int] = set()

    for k in (2, 4, 8, 12, 16, 24, 32):
        s1 = gen.generate_sample(k, random.Random(100 + k))
        s2 = gen.generate_sample(k, random.Random(100 + k))
        assert s1 == s2

        seq, labels, ans_pos, ans_tgt, prefix_len, traj = s1
        assert len(seq) == gen.sequence_length(k)
        assert ans_pos == len(seq) - 1
        assert seq[ans_pos] == ANS_ID
        assert prefix_len == 3 * 32
        assert len(traj) == k + 1
        assert all(0 <= tok < VOCAB_SIZE for tok in seq)

        # Reconstruct edge map from serialized prefix and verify derangement + exact k-hop walk.
        edges: dict[int, int] = {}
        for i in range(0, prefix_len, 3):
            u = seq[i] - NODE_OFFSET
            assert seq[i + 1] == ARROW_ID
            v = seq[i + 2] - NODE_OFFSET
            assert u != v, "Derangement must have zero self-loops"
            assert u not in edges
            edges[u] = v
        assert len(edges) == 32
        assert set(edges.values()) == set(range(32))

        curr = seq[prefix_len + 1] - NODE_OFFSET
        assert curr == traj[0]
        assert seq[prefix_len + 3 : ans_pos] == [HOP_ID] * k
        for t in range(1, k + 1):
            curr = edges[curr]
            assert curr == traj[t]
        assert ans_tgt == NODE_OFFSET + curr
        assert labels[ans_pos] == ans_tgt

        if k <= 12:
            id_tokens.update(seq)
        else:
            ood_tokens.update(seq)

    # Every OOD token ID must appear in ID vocabulary (unary HOP encoding).
    assert ood_tokens.issubset(id_tokens)

    # Ensure random derangements are not locked into Sattolo's single N-cycle shortcut at k=N.
    n_same = 0
    rng = random.Random(7)
    for _ in range(40):
        _, _, _, _, _, traj = gen.generate_sample(32, rng)
        if traj[-1] == traj[0]:
            n_same += 1
    assert n_same < 35

    # Verify progressive 1-hop induction warmup batch format and ground truth.
    wx, wy = gen.sample_induction_warmup_batch(
        batch_size=4, n_active_nodes=8, rng=random.Random(31), max_queries=6
    )
    assert wx.shape == (4, 3 * 8 + 5 * 6)
    assert wy.shape == wx.shape
    for i in range(4):
        seq_i = wx[i].tolist()
        lbl_i = wy[i].tolist()
        edges_i: dict[int, int] = {}
        for j in range(0, 24, 3):
            u = seq_i[j] - NODE_OFFSET
            assert seq_i[j + 1] == ARROW_ID
            edges_i[u] = seq_i[j + 2] - NODE_OFFSET
        for q_off in range(24, len(seq_i), 5):
            assert seq_i[q_off] == START_ID
            assert seq_i[q_off + 2] == HOPS_ID
            assert seq_i[q_off + 3] == HOP_ID
            assert seq_i[q_off + 4] == ANS_ID
            u = seq_i[q_off + 1] - NODE_OFFSET
            expected = NODE_OFFSET + edges_i[u]
            assert lbl_i[q_off : q_off + 3] == [IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX]
            assert lbl_i[q_off + 3] == expected
            assert lbl_i[q_off + 4] == expected


def test_modular_chain_generator_determinism_and_truth() -> None:
    # Verify every op is a bijection over Z_16.
    for op_id in ALL_OP_IDS:
        assert 0 <= op_id < VOCAB_SIZE
        outputs = {apply_op(x, op_id, modulus=16) for x in range(16)}
        assert outputs == set(range(16))

    # Verify non-commutativity exists in the compact 8-op set (default for ModularChainGenerator).
    assert len(COMPACT_OP_IDS) == 8
    assert set(COMPACT_OP_IDS).issubset(set(ALL_OP_IDS))
    non_comm = False
    for a in COMPACT_OP_IDS:
        for b in COMPACT_OP_IDS:
            if apply_op(apply_op(1, a), b) != apply_op(apply_op(1, b), a):
                non_comm = True
                break
        if non_comm:
            break
    assert non_comm

    gen = ModularChainGenerator(modulus=16, loss_mode="answer_only")
    id_tokens: set[int] = set()
    ood_tokens: set[int] = set()

    id_batch = gen.sample_batch(batch_size=256, k_min=2, k_max=12, rng=random.Random(199))
    id_tokens.update(int(t) for t in id_batch.input_ids.unique().tolist() if int(t) != PAD_ID)

    for k in (2, 4, 8, 12, 16, 24, 32):
        s1 = gen.generate_sample(k, random.Random(200 + k))
        s2 = gen.generate_sample(k, random.Random(200 + k))
        assert s1 == s2

        seq, labels, ans_pos, ans_tgt, prefix_len, traj = s1
        assert len(seq) == gen.sequence_length(k)
        assert prefix_len == 3
        assert ans_pos == len(seq) - 1
        assert seq[ans_pos] == ANS_ID
        assert all(0 <= tok < VOCAB_SIZE for tok in seq)

        x = seq[1] - NODE_OFFSET
        assert x == traj[0]
        for t, op_id in enumerate(seq[prefix_len:ans_pos], start=1):
            x = apply_op(x, op_id, modulus=16)
            assert x == traj[t]
        assert ans_tgt == NODE_OFFSET + x
        assert labels[ans_pos] == ans_tgt

        if k > 12:
            ood_tokens.update(seq)

    assert ood_tokens.issubset(id_tokens)


def test_answer_masking_and_causal_padding_exactness() -> None:
    # 1. answer_only masks every non-ANS position to IGNORE_INDEX.
    ptr_ao = PointerChasingGenerator(num_nodes=8, loss_mode="answer_only")
    batch = ptr_ao.sample_batch(batch_size=8, k_min=2, k_max=6, rng=random.Random(123))
    for i in range(8):
        pos = int(batch.answer_positions[i].item())
        tgt = int(batch.answer_targets[i].item())
        row_lbl = batch.labels[i]
        valid_idx = torch.nonzero(row_lbl != IGNORE_INDEX, as_tuple=False).squeeze(-1).tolist()
        assert valid_idx == [pos]
        assert int(row_lbl[pos].item()) == tgt
        # Right padding beyond ans_pos is PAD_ID.
        if pos + 1 < batch.input_ids.shape[1]:
            assert torch.all(batch.input_ids[i, pos + 1 :] == PAD_ID)

    # 2. trace mode supervises intermediate HOP positions without leaking answers into input_ids.
    ptr_tr = PointerChasingGenerator(num_nodes=8, loss_mode="trace")
    seq, labels, ans_pos, ans_tgt, prefix_len, traj = ptr_tr.generate_sample(5, random.Random(99))
    assert seq[prefix_len + 3 : ans_pos] == [HOP_ID] * 5
    for t in range(1, 6):
        assert labels[prefix_len + 3 + (t - 1)] == NODE_OFFSET + traj[t]
    assert labels[ans_pos] == ans_tgt
    assert all(x == IGNORE_INDEX for x in labels[: prefix_len + 3])

    mod_tr = ModularChainGenerator(modulus=16, loss_mode="trace")
    mseq, mlabels, mans_pos, mans_tgt, mpre, mtraj = mod_tr.generate_sample(5, random.Random(88))
    assert all(op in ALL_OP_IDS for op in mseq[mpre:mans_pos])
    for t in range(1, 6):
        assert mlabels[mpre + (t - 1)] == NODE_OFFSET + mtraj[t]
    assert mlabels[mans_pos] == mans_tgt
    assert all(x == IGNORE_INDEX for x in mlabels[:mpre])

    # 3. Causal right-padding produces identical logits at answer_positions vs unpadded forward.
    torch.manual_seed(0)
    cfg = LoopedTransformerConfig(
        vocab_size=VOCAB_SIZE,
        d_model=32,
        n_heads=2,
        n_kv_heads=1,
        mlp_hidden_dim=64,
        prelude_layers=1,
        core_layers=2,
        coda_layers=1,
        max_seq_len=64,
        use_qk_norm=True,
        use_gated_attn=True,
    )
    model = PreludeCoreCodaLM(cfg).eval()
    padded = ptr_ao.sample_batch(batch_size=1, k_min=3, k_max=3, rng=random.Random(5), max_len=40)
    ans_pos = int(padded.answer_positions[0].item())
    unpadded_ids = padded.input_ids[:, : ans_pos + 1]
    with torch.no_grad():
        e_pad = model.run_prelude(padded.input_ids)
        s0_pad = model.init_recurrent_state(e_pad, generator=torch.Generator().manual_seed(77))
        lg_pad = model(padded.input_ids, num_steps=4, init_state=s0_pad).logits[0, ans_pos]
        lg_unpad = model(
            unpadded_ids, num_steps=4, init_state=s0_pad[:, : ans_pos + 1, :]
        ).logits[0, ans_pos]
    assert torch.allclose(lg_pad, lg_unpad, atol=1.0e-5, rtol=1.0e-5)


def test_bench_reasoning_depth_end_to_end_smoke(tmp_path: Path) -> None:
    bench = _load_bench_module()
    cfg = bench.build_default_model_config(
        max_seq_len=64,
        d_model=32,
        n_heads=2,
        n_kv_heads=1,
        mlp_hidden_dim=64,
        prelude_layers=1,
        core_layers=2,
        coda_layers=1,
        r_min=2,
        r_max=4,
        r_mean=3.0,
        k_bptt=2,
    )
    res = bench.run_task_benchmark(
        task="pointer",
        num_nodes=8,
        loss_mode="answer_only",
        max_steps=2,
        min_steps_before_early_stop=100,
        eval_interval=2,
        id_eval_samples=4,
        batch_size=4,
        lr=1.0e-3,
        optimizer_name="muon",
        compile_model=False,
        eval_samples=4,
        kv_eval_samples=4,
        kv_batch_size=2,
        cdb_samples=4,
        cdb_tau=5.0e-4,
        seed=11,
        out_dir=tmp_path / "runs",
        ckpt_dir=None,
        device=torch.device("cpu"),
        model_cfg=cfg,
        eval_ks=(2, 4),
        eval_rs=(2, 4),
        kv_audit_ks=(2, 4),
        kv_audit_rs=(2, 4),
        cdb_easy_k=2,
        cdb_hard_k=4,
        cdb_r_max=6,
    )

    assert res["training"]["steps_run"] == 2
    assert set(res["extrapolation"]["matrix"].keys()) == {"2", "4"}
    assert len(res["kv_audit"]["rows"]) == 4
    for row in res["kv_audit"]["rows"]:
        assert "uncached_acc" in row
        assert "exact_depth_acc" in row
        assert "recycled_acc" in row
        assert "copy_on_exit_acc" in row
        assert row["delta_recycled_vs_exact"] == pytest.approx(
            row["recycled_acc"] - row["exact_depth_acc"]
        )

    report_md = bench.render_markdown_report([res])
    assert "Task 1 (Primary): k-Hop Pointer Chasing" in report_md
    assert "ExactDepth" in report_md
    assert "Recycled" in report_md
    assert "CopyOnExit" in report_md

    # Verify KV_CACHE_DEGRADATION_WARNING surfaces when > 2.0% drop occurs.
    res["kv_audit"]["kv_cache_degradation_warning"] = True
    res["kv_audit"]["warnings"] = ["KV_CACHE_DEGRADATION_WARNING: synthetic test trigger"]
    res["kv_audit"]["rows"][0]["warning"] = True
    warn_md = bench.render_markdown_report([res])
    assert "KV_CACHE_DEGRADATION_WARNING" in warn_md


def test_halting_probe_coda_default(tmp_path: Path) -> None:
    import inspect
    import subprocess
    import sys

    from looped_tf.halting import ContinuousDepthBatcher

    cfg = LoopedTransformerConfig(
        vocab_size=256,
        d_model=32,
        n_heads=2,
        n_kv_heads=1,
        mlp_hidden_dim=64,
        prelude_layers=1,
        core_layers=2,
        coda_layers=1,
        max_seq_len=32,
        default_r=2,
        r_max=8,
    )
    model = PreludeCoreCodaLM(cfg).eval()

    # ContinuousDepthBatcher defaults to "coda", keeps "logit_lens" opt-in.
    cdb_default = ContinuousDepthBatcher(model, max_active_slots=2)
    assert cdb_default.halting_probe == "coda"
    cdb_ll = ContinuousDepthBatcher(model, max_active_slots=2, halting_probe="logit_lens")
    assert cdb_ll.halting_probe == "logit_lens"

    # CLI bench_cdb.py exposes --halting-probe defaulting to "coda" with "logit_lens" opt-in.
    bench_src = (REPO_ROOT / "scripts" / "bench_cdb.py").read_text(encoding="utf-8")
    assert '"--halting-probe"' in bench_src
    bench_help = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "bench_cdb.py"), "--help"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert "--halting-probe" in bench_help
    assert "logit_lens" in bench_help

    # Guard optional lm-eval harness and eval_sweep.py checks.
    pytest.importorskip("lm_eval")
    from looped_tf.eval_adapter import LoopedTFHarnessLM

    # LoopedTFHarnessLM defaults to "coda", keeps "logit_lens" opt-in.
    sig = inspect.signature(LoopedTFHarnessLM.__init__)
    assert sig.parameters["halting_probe"].default == "coda"

    ckpt_dir = tmp_path / "coda_probe_ckpt"
    model.save_pretrained(ckpt_dir)
    lm_default = LoopedTFHarnessLM(
        pretrained=ckpt_dir,
        dtype="float32",
        tokenizer="byte",
        halting_mode="cdb",
        r_max=4,
        batch_size=1,
        device="cpu",
    )
    assert lm_default.halting_probe == "coda"
    assert lm_default.get_eval_stats()["halting_probe"] == "coda"

    lm_ll = LoopedTFHarnessLM(
        pretrained=ckpt_dir,
        dtype="float32",
        tokenizer="byte",
        halting_mode="cdb",
        halting_probe="logit_lens",
        r_max=4,
        batch_size=1,
        device="cpu",
    )
    assert lm_ll.halting_probe == "logit_lens"
    assert lm_ll.get_eval_stats()["halting_probe"] == "logit_lens"

    # CLI eval_sweep.py exposes --halting-probe defaulting to "coda" with "logit_lens" opt-in.
    eval_src = (REPO_ROOT / "scripts" / "eval_sweep.py").read_text(encoding="utf-8")
    assert '"--halting-probe"' in eval_src
    eval_help = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "eval_sweep.py"), "--help"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert "--halting-probe" in eval_help
    assert "logit_lens" in eval_help


def test_core_norm_post_init_and_lr_mult_knobs() -> None:
    import math

    from looped_tf import HybridMuonAdamW, TrainConfig, build_optimizer, load_yaml_config
    from looped_tf.optim import _clean_param_name, _is_core_norm_post_param

    # 1. core_norm_post_init_scale controls SandwichNorm norm_post initialization.
    cfg_init = LoopedTransformerConfig(
        vocab_size=128,
        d_model=32,
        n_heads=2,
        n_kv_heads=1,
        mlp_hidden_dim=64,
        prelude_layers=2,
        core_layers=6,
        coda_layers=2,
        max_seq_len=32,
        core_norm_post_init_scale=0.05,
    )
    m_init = PreludeCoreCodaLM(cfg_init)
    expected_val = 0.05 / math.sqrt(2.0 * 6)
    for blk in m_init.core:
        assert torch.allclose(
            blk.attn_block.norm_post.weight,
            torch.full((32,), expected_val),
            atol=1.0e-6,
        )
        assert torch.allclose(
            blk.mlp_block.norm_post.weight,
            torch.full((32,), expected_val),
            atol=1.0e-6,
        )

    # 2. FSDP-prefixed name cleaning routes core.*.norm_post.weight accurately.
    assert _is_core_norm_post_param(
        _clean_param_name("_fsdp_wrapped_module.core.0._fsdp_wrapped_module.attn_block.norm_post.weight")
    )
    assert not _is_core_norm_post_param(
        _clean_param_name("module.core.0.attn_block.norm_pre.weight")
    )

    # 3. Default lr_mult=1.0 preserves exact group counts; lr_mult=4.0 splits core norm_post.
    cfg = LoopedTransformerConfig(
        vocab_size=128,
        d_model=32,
        n_heads=2,
        n_kv_heads=1,
        mlp_hidden_dim=64,
        prelude_layers=1,
        core_layers=2,
        coda_layers=1,
        max_seq_len=32,
    )
    for opt_name, base_groups in (("muon", 3), ("adamw", 2)):
        m = PreludeCoreCodaLM(cfg).train()
        opt_base = build_optimizer(m, TrainConfig(optimizer=opt_name, lr=1.0e-3))
        assert len(opt_base.param_groups) == base_groups

        opt_mult = build_optimizer(
            m, TrainConfig(optimizer=opt_name, lr=1.0e-3, core_norm_post_lr_mult=4.0)
        )
        if opt_name == "muon":
            assert isinstance(opt_mult, HybridMuonAdamW)
        assert len(opt_mult.param_groups) == base_groups + 1
        np_group = opt_mult.param_groups[-1]
        assert np_group["lr"] == pytest.approx(4.0e-3)
        assert np_group["weight_decay"] == 0.0
        expected_ids = {
            id(t)
            for b in m.core
            for t in (b.attn_block.norm_post.weight, b.mlp_block.norm_post.weight)
        }
        assert {id(p) for p in np_group["params"]} == expected_ids

        before = m.core[0].attn_block.norm_post.weight.detach().clone()
        x = torch.randint(0, cfg.vocab_size, (2, 8))
        out = m(x, num_steps=2, labels=x)
        assert out.loss_main is not None
        opt_mult.zero_grad(set_to_none=True)
        out.loss_main.backward()
        opt_mult.step()
        after = m.core[0].attn_block.norm_post.weight.detach()
        assert torch.isfinite(after).all()
        assert not torch.equal(before, after)

    # 4. Production configs keep proven non-regressing baseline values.
    pilot_mc, pilot_tc = load_yaml_config(REPO_ROOT / "configs" / "pilot_150m.yaml")
    prod_mc, prod_tc = load_yaml_config(REPO_ROOT / "configs" / "prod_1b.yaml")
    for mc, tc in ((pilot_mc, pilot_tc), (prod_mc, prod_tc)):
        assert mc.core_norm_post_init_scale == pytest.approx(0.02)
        assert tc.core_norm_post_lr_mult == pytest.approx(1.0)
    with torch.device("meta"):
        pilot_meta = PreludeCoreCodaLM(pilot_mc)
    assert 140_000_000 <= pilot_meta.num_parameters(unique_only=False) <= 165_000_000


def test_render_report_skip_kv_cdb() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "bench_reasoning_depth",
        REPO_ROOT / "scripts" / "bench_reasoning_depth.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    dummy_result = {
        "training": {
            "task": "pointer",
            "num_nodes": 32,
            "params": 1000,
            "loss_mode": "answer_only",
            "steps_run": 100,
            "max_steps": 100,
            "early_stopped": False,
            "batch_size": 8,
            "lr": 1.0e-3,
            "muon_lr": None,
            "optimizer": "muon",
            "wall_time_sec": 1.0,
            "peak_vram_mb": 10.0,
            "recompiles": 0,
            "final_train_loss": 0.1,
            "eval_r_for_id": 8,
            "final_id_mean_acc": 0.95,
            "final_id_accs": {"2": 0.95},
            "k_train_range": [2, 12],
            "r_train_cfg": {"r_mean": 8, "k_bptt": 8},
        },
        "extrapolation": {
            "eval_ks": [2, 16],
            "eval_rs": [8, 32],
            "matrix": {"2": {"8": 0.9, "32": 0.95}, "16": {"8": 0.5, "32": 0.7}},
            "contraction_norms": {},
        },
        "kv_audit": {},
        "cdb": {},
    }
    report = mod.render_markdown_report([dummy_result])
    assert "Skipped (`--skip-kv-cdb`)" in report
    assert "### 3. Multi-Hop KV-Cache Accuracy Audit" in report
    assert "### 4. Adaptive Halting / CDB Check" in report
