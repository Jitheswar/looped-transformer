"""Stage 1 Gate: lm-eval-harness adapter (fixed & CDB modes, KV caches, telemetry, stop rules)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

pytest.importorskip("lm_eval")
from lm_eval.api.instance import Instance
from lm_eval.api.registry import get_model

from looped_tf.config import LoopedTransformerConfig
from looped_tf.eval_adapter import LoopedTFHarnessLM
from looped_tf.model import PreludeCoreCodaLM

TINY_CKPT = Path(__file__).resolve().parent.parent / "checkpoints" / "tiny_debug"


def _make_inst(request_type: str, arguments: tuple, idx: int = 0) -> Instance:
    return Instance(request_type=request_type, doc={}, arguments=arguments, idx=idx)


def _ensure_tiny_ckpt(tmp_path: Path) -> Path:
    if (TINY_CKPT / "model.safetensors").is_file() and (TINY_CKPT / "config.json").is_file():
        return TINY_CKPT
    ckpt_dir = tmp_path / "tiny_ckpt"
    cfg = LoopedTransformerConfig(
        vocab_size=2048,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        mlp_hidden_dim=176,
        prelude_layers=1,
        core_layers=2,
        coda_layers=1,
        max_seq_len=128,
        default_r=4,
        r_max=16,
    )
    torch.manual_seed(0)
    PreludeCoreCodaLM(cfg).save_pretrained(ckpt_dir)
    return ckpt_dir


@pytest.mark.parametrize("halting_mode", ["fixed", "cdb"])
@pytest.mark.parametrize("kv_cache_mode", ["recycled", "copy_on_exit"])
def test_eval_adapter_all_methods(
    tmp_path: Path,
    halting_mode: str,
    kv_cache_mode: str,
) -> None:
    ckpt_dir = _ensure_tiny_ckpt(tmp_path)
    dtype = "bfloat16" if torch.cuda.is_available() else "float32"

    lm = LoopedTFHarnessLM(
        pretrained=ckpt_dir,
        dtype=dtype,
        tokenizer="gpt2",
        halting_mode=halting_mode,
        num_steps=4,
        tau=5.0e-4,
        r_max=8,
        kv_cache_mode=kv_cache_mode,
        batch_size=2,
        seed=42,
    )
    assert lm.model.training is False

    # 1. loglikelihood
    ll_reqs = [
        _make_inst("loglikelihood", ("The capital of France is", " Paris"), idx=0),
        _make_inst("loglikelihood", ("Hello", " world!"), idx=1),
        _make_inst("loglikelihood", ("", "Start"), idx=2),
    ]
    ll_out = lm.loglikelihood(ll_reqs)
    assert len(ll_out) == len(ll_reqs)
    for lp, is_greedy in ll_out:
        assert isinstance(lp, float) and math.isfinite(lp) and lp <= 0.0
        assert isinstance(is_greedy, bool)
    assert lm.model.training is False

    # 2. loglikelihood_rolling
    roll_reqs = [
        _make_inst("loglikelihood_rolling", ("Once upon a time in a small town.",), idx=0),
        _make_inst("loglikelihood_rolling", ("Testing rolling likelihood windows.",), idx=1),
    ]
    roll_out = lm.loglikelihood_rolling(roll_reqs)
    assert len(roll_out) == len(roll_reqs)
    for lp in roll_out:
        assert isinstance(lp, float) and math.isfinite(lp) and lp <= 0.0
    assert lm.model.training is False

    # 3. generate_until with max_gen_toks
    gen_reqs = [
        _make_inst("generate_until", ("Write a number:", {"until": [], "max_gen_toks": 6}), idx=0),
        _make_inst("generate_until", ("Hello there", {"until": ["\n"], "max_gen_toks": 8}), idx=1),
    ]
    gen_out = lm.generate_until(gen_reqs)
    assert len(gen_out) == len(gen_reqs)
    for text, req in zip(gen_out, gen_reqs):
        assert isinstance(text, str)
        max_new = int(req.args[1]["max_gen_toks"])
        enc_ids = lm._tokenizer.encode(text)
        assert len(enc_ids) <= max_new, f"Generated {len(enc_ids)} tokens > max_gen_toks={max_new}"
    assert "\n" not in gen_out[1]
    assert lm.model.training is False

    stats = lm.get_eval_stats()
    assert stats["halting_mode"] == halting_mode
    assert stats["kv_cache_mode"] == kv_cache_mode
    assert stats["total_tokens"] > 0
    assert stats["elapsed_s"] > 0.0
    assert stats["tok_per_s"] > 0.0
    if halting_mode == "fixed":
        assert stats["mean_depth"] == pytest.approx(4.0, abs=1e-6)
    else:
        assert 1.0 <= stats["mean_depth"] <= 8.0


@pytest.mark.parametrize("halting_mode", ["fixed", "cdb"])
def test_generate_until_respects_stop_string_and_byte_tokenizer(
    tmp_path: Path,
    halting_mode: str,
) -> None:
    # Build a tiny checkpoint with an exact byte vocabulary (256 bytes + EOT=256).
    ckpt_dir = tmp_path / f"byte_ckpt_{halting_mode}"
    cfg = LoopedTransformerConfig(
        vocab_size=257,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        mlp_hidden_dim=176,
        prelude_layers=1,
        core_layers=2,
        coda_layers=1,
        max_seq_len=64,
        default_r=4,
        r_max=16,
    )
    torch.manual_seed(7)
    model = PreludeCoreCodaLM(cfg)
    # Bias final readout away from EOT so greedy decoding produces multi-byte output reliably.
    with torch.no_grad():
        model.lm_head.weight[256].zero_()
        # Scale ASCII letters/digits so decoded text contains clean printable characters.
        model.lm_head.weight[ord("A") : ord("Z") + 1] *= 3.0
    model.save_pretrained(ckpt_dir)

    lm = LoopedTFHarnessLM(
        pretrained=ckpt_dir,
        dtype="float32",
        tokenizer="byte",
        halting_mode=halting_mode,
        num_steps=4,
        tau=5.0e-4,
        r_max=8,
        kv_cache_mode="recycled",
        batch_size=2,
        seed=123,
    )

    # First run without stop sequences to obtain a deterministic generated substring.
    raw_out = lm.generate_until(
        [_make_inst("generate_until", ("abc", {"until": [], "max_gen_toks": 12}), idx=0)]
    )[0]
    assert len(raw_out) >= 2

    # Choose a stop substring strictly inside the generated text.
    stop_idx = max(1, len(raw_out) // 2)
    stop_str = raw_out[stop_idx : stop_idx + 1]
    expected_prefix = raw_out[: raw_out.find(stop_str)]

    stopped_out = lm.generate_until(
        [_make_inst("generate_until", ("abc", {"until": [stop_str], "max_gen_toks": 12}), idx=0)]
    )[0]
    assert stop_str not in stopped_out
    assert stopped_out == expected_prefix

    stats = lm.get_eval_stats()
    assert stats["mean_depth"] > 0.0
    assert stats["tok_per_s"] > 0.0


def test_registry_create_from_arg_string(tmp_path: Path) -> None:
    ckpt_dir = _ensure_tiny_ckpt(tmp_path)
    model_cls = get_model("looped_tf")
    arg_str = (
        f"pretrained={ckpt_dir},dtype=float32,tokenizer=gpt2,"
        "halting_mode=fixed,num_steps=2,kv_cache_mode=recycled,batch_size=4"
    )
    lm = model_cls.create_from_arg_string(arg_str)
    assert isinstance(lm, LoopedTFHarnessLM)
    assert lm.num_steps == 2
    assert lm.batch_size == 4
    out = lm.loglikelihood([_make_inst("loglikelihood", ("Test", " case"), idx=0)])
    assert len(out) == 1 and math.isfinite(out[0][0]) and out[0][0] <= 0.0
    assert lm.get_eval_stats()["mean_depth"] == pytest.approx(2.0, abs=1e-6)


def test_eval_adapter_cdb_generate_mixed_lengths(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "mixed_len_ckpt"
    torch.manual_seed(0)
    cfg = LoopedTransformerConfig(
        vocab_size=320,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        mlp_hidden_dim=128,
        prelude_layers=1,
        core_layers=2,
        coda_layers=1,
        max_seq_len=128,
        r_max=8,
        default_r=4,
    )
    PreludeCoreCodaLM(cfg).save_pretrained(ckpt_dir)

    prompts = ["Hi", "Write a number:", "The quick brown fox jumps", "Q: 2+2=?"]
    for tau in (5e-4, 1e-3, 1e-2):
        lm = LoopedTFHarnessLM(
            pretrained=ckpt_dir,
            dtype="float32",
            tokenizer="byte",
            halting_mode="cdb",
            tau=tau,
            r_max=8,
            kv_cache_mode="recycled",
            batch_size=4,
            device="cpu",
            seed=42,
        )
        reqs = [
            _make_inst("generate_until", (p, {"until": [], "max_gen_toks": 6}), idx=i)
            for i, p in enumerate(prompts)
        ]
        out = lm.generate_until(reqs)
        assert len(out) == len(prompts)


@pytest.mark.parametrize("halting_mode", ["fixed", "cdb"])
def test_eval_adapter_batch_independent_scores_and_gen(
    tmp_path: Path,
    halting_mode: str,
) -> None:
    ckpt_dir = _ensure_tiny_ckpt(tmp_path)
    items = [
        ("The capital of France is", " Paris"),
        ("Hello", " world!"),
        ("A much longer context string with several extra words in it", " end"),
    ]
    reqs_all = [_make_inst("loglikelihood", pair, idx=i) for i, pair in enumerate(items)]

    lm_b1 = LoopedTFHarnessLM(
        pretrained=ckpt_dir,
        dtype="float32",
        tokenizer="gpt2",
        halting_mode=halting_mode,
        num_steps=3,
        tau=1e-2,
        r_max=6,
        batch_size=1,
        device="cpu",
        seed=42,
    )
    lm_b4 = LoopedTFHarnessLM(
        pretrained=ckpt_dir,
        dtype="float32",
        tokenizer="gpt2",
        halting_mode=halting_mode,
        num_steps=3,
        tau=1e-2,
        r_max=6,
        batch_size=4,
        device="cpu",
        seed=42,
    )
    out_b1 = lm_b1.loglikelihood(reqs_all)
    out_b4 = lm_b4.loglikelihood(reqs_all)
    out_rev = lm_b4.loglikelihood(list(reversed(reqs_all)))
    out_rev.reverse()
    for (lp1, g1), (lp4, g4), (lpr, gr) in zip(out_b1, out_b4, out_rev):
        assert lp1 == pytest.approx(lp4, abs=1e-4)
        assert lp1 == pytest.approx(lpr, abs=1e-4)
        assert g1 == g4 == gr

    gen_items = ["Hi", "A much longer prompt for generation"]
    gen_reqs = [_make_inst("generate_until", (p, {"until": [], "max_gen_toks": 4}), idx=i) for i, p in enumerate(gen_items)]
    assert lm_b1.generate_until(gen_reqs) == lm_b4.generate_until(gen_reqs)


def test_eval_adapter_stateloop_persists_across_cdb_steps(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "stateloop_ckpt"
    torch.manual_seed(5)
    cfg = LoopedTransformerConfig(
        vocab_size=320,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        mlp_hidden_dim=128,
        prelude_layers=1,
        core_layers=2,
        coda_layers=1,
        max_seq_len=64,
        default_r=4,
        r_max=8,
        use_stateloop=True,
    )
    model = PreludeCoreCodaLM(cfg)
    # Amplify StateLoop output so resetting memory every step produces an unmistakable diff.
    with torch.no_grad():
        assert model.stateloop is not None
        model.stateloop.out_proj.weight.mul_(20.0)
    model.save_pretrained(ckpt_dir)

    lm_fixed = LoopedTFHarnessLM(
        pretrained=ckpt_dir,
        dtype="float32",
        tokenizer="byte",
        halting_mode="fixed",
        num_steps=4,
        batch_size=2,
        device="cpu",
        seed=42,
    )
    lm_cdb = LoopedTFHarnessLM(
        pretrained=ckpt_dir,
        dtype="float32",
        tokenizer="byte",
        halting_mode="cdb",
        tau=0.0,
        r_max=4,
        batch_size=2,
        device="cpu",
        seed=42,
    )
    reqs = [
        _make_inst("loglikelihood", ("Hello", " world"), idx=0),
        _make_inst("loglikelihood", ("Test", " case"), idx=1),
    ]
    out_fixed = lm_fixed.loglikelihood(reqs)
    out_cdb = lm_cdb.loglikelihood(reqs)
    for (lp_f, g_f), (lp_c, g_c) in zip(out_fixed, out_cdb):
        assert lp_c == pytest.approx(lp_f, abs=1e-4)
        assert g_c == g_f


def test_eval_adapter_cdb_reports_exit_and_executed_steps(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "cdb_stats_ckpt"
    torch.manual_seed(11)
    cfg = LoopedTransformerConfig(
        vocab_size=320,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        mlp_hidden_dim=128,
        prelude_layers=1,
        core_layers=2,
        coda_layers=1,
        max_seq_len=64,
        default_r=4,
        r_max=6,
    )
    PreludeCoreCodaLM(cfg).save_pretrained(ckpt_dir)

    lm = LoopedTFHarnessLM(
        pretrained=ckpt_dir,
        dtype="float32",
        tokenizer="byte",
        halting_mode="cdb",
        tau=1e-2,
        r_max=6,
        batch_size=4,
        device="cpu",
        seed=42,
    )
    reqs = [
        _make_inst("loglikelihood", ("Hi", " there!"), idx=0),
        _make_inst("loglikelihood", ("A longer prompt sentence", " yes"), idx=1),
    ]
    lm.loglikelihood(reqs)
    stats = lm.get_eval_stats()
    assert stats["mean_depth"] == pytest.approx(stats["mean_exit_depth"], abs=1e-9)
    assert stats["mean_executed_steps"] >= stats["mean_exit_depth"]
    assert stats["total_executed_steps"] >= stats["mean_exit_depth"] * stats["total_tokens"] - 1e-6
    assert stats["total_batch_executed_steps"] >= stats["total_executed_steps"]
