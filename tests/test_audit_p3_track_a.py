"""Pass 3 Track A regression tests (A3-M1, A3-M2, C3-L1)."""

from __future__ import annotations

import math
import os
import shutil
import signal
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from looped_tf import (
    LoopedTransformerConfig,
    PreludeCoreCodaLM,
    PreemptionSignalHandler,
    evaluate_contraction_and_depths,
    find_latest_checkpoint,
    load_training_checkpoint,
    save_training_checkpoint,
)
from looped_tf.checkpoint import _is_valid_checkpoint_dir

REPO_ROOT = Path(__file__).resolve().parent.parent


def _tiny_cfg(**overrides: Any) -> LoopedTransformerConfig:
    base: dict[str, Any] = dict(
        vocab_size=96,
        d_model=32,
        n_heads=2,
        n_kv_heads=1,
        mlp_hidden_dim=64,
        prelude_layers=1,
        core_layers=1,
        coda_layers=1,
        max_seq_len=32,
        r_min=2,
        r_max=2,
        r_mean=2.0,
        r_sigma=0.1,
        default_r=2,
        k_bptt=2,
        aux_depth_loss_weight=0.0,
        use_qk_norm=True,
        use_gated_attn=True,
        use_mtp=False,
    )
    base.update(overrides)
    return LoopedTransformerConfig(**base)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _dcp_save_worker(rank: int, world_size: int, port: int, root_str: str) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    try:
        torch.manual_seed(0)
        model = PreludeCoreCodaLM(_tiny_cfg())
        ddp_model = torch.nn.parallel.DistributedDataParallel(model)
        opt = torch.optim.AdamW(ddp_model.parameters(), lr=1e-3)
        root = Path(root_str)
        save_training_checkpoint(root, step=1, model=ddp_model, optimizer=opt, keep_last_n=5)
        save_training_checkpoint(root, step=2, model=ddp_model, optimizer=opt, keep_last_n=5)
    finally:
        dist.destroy_process_group()


def _dcp_resume_worker(
    rank: int, world_size: int, port: int, root_str: str, out_q: Any
) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    try:
        torch.manual_seed(0)
        model = PreludeCoreCodaLM(_tiny_cfg())
        ddp_model = torch.nn.parallel.DistributedDataParallel(model)
        opt = torch.optim.AdamW(ddp_model.parameters(), lr=1e-3)
        root = Path(root_str)
        chosen: list[str | None] = [
            str(find_latest_checkpoint(root)) if rank == 0 else None
        ]
        dist.broadcast_object_list(chosen, src=0)
        assert chosen[0] is not None
        step = load_training_checkpoint(chosen[0], model=ddp_model, optimizer=opt)
        out_q.put((rank, Path(chosen[0]).name, step))
    finally:
        dist.destroy_process_group()


# ---------------------------------------------------------------------------
# A3-M1: _is_valid_checkpoint_dir validates ALL numeric rank_*_state.pt files
# ---------------------------------------------------------------------------


def test_a3_m1_is_valid_checkpoint_dir_validates_all_rank_states(tmp_path: Path) -> None:
    cfg = _tiny_cfg()
    model = PreludeCoreCodaLM(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    base_root = tmp_path / "base"
    save_training_checkpoint(base_root, step=1, model=model, optimizer=opt, keep_last_n=5)
    save_training_checkpoint(base_root, step=2, model=model, optimizer=opt, keep_last_n=5)

    step2 = base_root / "step_00000002"
    shutil.copy2(step2 / "rank_0_state.pt", step2 / "rank_1_state.pt")
    shutil.copy2(step2 / "rank_0_state.pt", step2 / "rank_12_state.pt")

    # Control: intact rank_0, rank_1, rank_12 state files are valid.
    assert _is_valid_checkpoint_dir(step2)
    latest_ok = find_latest_checkpoint(base_root)
    assert latest_ok is not None and latest_ok.name == "step_00000002"

    # Non-numeric rank_*_state.pt suffix is ignored.
    r_nonnum = tmp_path / "non_numeric"
    shutil.copytree(base_root, r_nonnum)
    (r_nonnum / "step_00000002" / "rank_extra_state.pt").write_bytes(b"not_a_pt")
    assert _is_valid_checkpoint_dir(r_nonnum / "step_00000002")

    # Corrupt bytes in rank_1_state.pt -> invalid, falls back to step 1.
    r_corrupt = tmp_path / "corrupt_r1"
    shutil.copytree(base_root, r_corrupt)
    (r_corrupt / "step_00000002" / "rank_1_state.pt").write_bytes(b"corrupt_rank1")
    assert not _is_valid_checkpoint_dir(r_corrupt / "step_00000002")
    found = find_latest_checkpoint(r_corrupt)
    assert found is not None and found.name == "step_00000001"

    # Empty rank_1_state.pt -> invalid, falls back to step 1.
    r_empty = tmp_path / "empty_r1"
    shutil.copytree(base_root, r_empty)
    (r_empty / "step_00000002" / "rank_1_state.pt").write_bytes(b"")
    assert not _is_valid_checkpoint_dir(r_empty / "step_00000002")
    found = find_latest_checkpoint(r_empty)
    assert found is not None and found.name == "step_00000001"

    # Non-dict valid torch payload in rank_12_state.pt -> invalid, falls back to step 1.
    r_nondict = tmp_path / "nondict_r12"
    shutil.copytree(base_root, r_nondict)
    torch.save([1, 2, 3], r_nondict / "step_00000002" / "rank_12_state.pt")
    assert not _is_valid_checkpoint_dir(r_nondict / "step_00000002")
    found = find_latest_checkpoint(r_nondict)
    assert found is not None and found.name == "step_00000001"

    # Directory in place of rank_1_state.pt -> invalid, falls back to step 1.
    r_dir = tmp_path / "dir_r1"
    shutil.copytree(base_root, r_dir)
    (r_dir / "step_00000002" / "rank_1_state.pt").unlink()
    (r_dir / "step_00000002" / "rank_1_state.pt").mkdir()
    assert not _is_valid_checkpoint_dir(r_dir / "step_00000002")
    found = find_latest_checkpoint(r_dir)
    assert found is not None and found.name == "step_00000001"


def test_a3_m1_multirank_dcp_resume_falls_back_on_corrupt_rank1(tmp_path: Path) -> None:
    dcp_root = tmp_path / "dcp_ckpts"
    port_save = _find_free_port()
    mp.spawn(_dcp_save_worker, args=(2, port_save, str(dcp_root)), nprocs=2, join=True)

    assert _is_valid_checkpoint_dir(dcp_root / "step_00000002")
    assert (dcp_root / "step_00000002" / "rank_1_state.pt").is_file()

    # Corrupt rank_1_state.pt on latest step; rank 0 must reject it and both ranks fall back to step 1.
    bad_root = tmp_path / "dcp_corrupt_r1"
    shutil.copytree(dcp_root, bad_root)
    (bad_root / "step_00000002" / "rank_1_state.pt").write_bytes(b"truncated_rank1")
    assert not _is_valid_checkpoint_dir(bad_root / "step_00000002")
    latest = find_latest_checkpoint(bad_root)
    assert latest is not None and latest.name == "step_00000001"

    ctx = mp.get_context("spawn")
    out_q = ctx.Queue()
    port_load = _find_free_port()
    mp.spawn(
        _dcp_resume_worker,
        args=(2, port_load, str(bad_root), out_q),
        nprocs=2,
        join=True,
    )
    results = sorted(out_q.get(timeout=10) for _ in range(2))
    assert results == [(0, "step_00000001", 1), (1, "step_00000001", 1)]


# ---------------------------------------------------------------------------
# C3-L1: PreemptionSignalHandler.__enter__ preserves inherited signal.SIG_IGN
# ---------------------------------------------------------------------------


def test_c3_l1_preemption_handler_preserves_sig_ign() -> None:
    orig_term = signal.getsignal(signal.SIGTERM)
    orig_usr1 = signal.getsignal(signal.SIGUSR1) if hasattr(signal, "SIGUSR1") else None
    try:
        # Case 1: SIGTERM=SIG_IGN, SIGUSR1=SIG_DFL -> preserve SIGTERM=SIG_IGN, hook SIGUSR1.
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        if hasattr(signal, "SIGUSR1"):
            signal.signal(signal.SIGUSR1, signal.SIG_DFL)

        with PreemptionSignalHandler() as handler:
            assert signal.getsignal(signal.SIGTERM) == signal.SIG_IGN
            if hasattr(signal, "SIGUSR1"):
                assert signal.getsignal(signal.SIGUSR1) != signal.SIG_DFL
                assert signal.getsignal(signal.SIGUSR1) != signal.SIG_IGN
                os.kill(os.getpid(), signal.SIGUSR1)
                assert handler.preempted is True
                assert handler.received_signal == int(signal.SIGUSR1)

        assert signal.getsignal(signal.SIGTERM) == signal.SIG_IGN
        if hasattr(signal, "SIGUSR1"):
            assert signal.getsignal(signal.SIGUSR1) == signal.SIG_DFL

        # Case 2: Both SIGTERM and SIGUSR1 set to SIG_IGN -> neither overwritten.
        if hasattr(signal, "SIGUSR1"):
            signal.signal(signal.SIGUSR1, signal.SIG_IGN)
        with PreemptionSignalHandler() as handler2:
            assert signal.getsignal(signal.SIGTERM) == signal.SIG_IGN
            if hasattr(signal, "SIGUSR1"):
                assert signal.getsignal(signal.SIGUSR1) == signal.SIG_IGN
            assert handler2._prev_handlers == {}
        assert signal.getsignal(signal.SIGTERM) == signal.SIG_IGN
        if hasattr(signal, "SIGUSR1"):
            assert signal.getsignal(signal.SIGUSR1) == signal.SIG_IGN
    finally:
        signal.signal(signal.SIGTERM, orig_term)
        if orig_usr1 is not None and hasattr(signal, "SIGUSR1"):
            signal.signal(signal.SIGUSR1, orig_usr1)

    # Subprocess verification: sending SIGTERM with inherited SIG_IGN does not trigger preemption.
    script = (
        "import os, signal\n"
        "from looped_tf.checkpoint import PreemptionSignalHandler\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "with PreemptionSignalHandler() as h:\n"
        "    assert signal.getsignal(signal.SIGTERM) == signal.SIG_IGN\n"
        "    os.kill(os.getpid(), signal.SIGTERM)\n"
        "    assert not h.preempted\n"
        "assert signal.getsignal(signal.SIGTERM) == signal.SIG_IGN\n"
        "print('SIG_IGN_OK')\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(REPO_ROOT),
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert res.returncode == 0, f"Subprocess SIG_IGN check failed:\n{res.stderr}\n{res.stdout}"
    assert "SIG_IGN_OK" in res.stdout


# ---------------------------------------------------------------------------
# A3-M2: evaluate_contraction_and_depths propagates +inf into val_ppl
# ---------------------------------------------------------------------------


def test_a3_m2_eval_val_ppl_propagates_pos_inf() -> None:
    cfg = _tiny_cfg()
    torch.manual_seed(0)
    x = torch.randint(0, cfg.vocab_size, (2, 8))
    y = torch.randint(0, cfg.vocab_size, (2, 8))

    # Case 1: Finite weights scaled to 1e38 overflow logits/loss to +inf -> val_ppl must be +inf.
    model_inf = PreludeCoreCodaLM(cfg).eval()
    with torch.no_grad():
        model_inf.lm_head.weight.mul_(1e38)
    res_inf = evaluate_contraction_and_depths(model_inf, [(x, y)], depths=(1, 2), max_diag_steps=2)
    for r in (1, 2):
        assert math.isinf(res_inf[f"val_loss_r{r}"]) and res_inf[f"val_loss_r{r}"] > 0
        assert math.isinf(res_inf[f"val_ppl_r{r}"]) and res_inf[f"val_ppl_r{r}"] > 0

    # Control A: Finite large loss (> 20, < inf) still caps at exp(20.0).
    model_big = PreludeCoreCodaLM(cfg).eval()
    with torch.no_grad():
        model_big.lm_head.weight.mul_(100.0)
    res_big = evaluate_contraction_and_depths(model_big, [(x, y)], depths=(1,), max_diag_steps=1)
    assert math.isfinite(res_big["val_loss_r1"]) and res_big["val_loss_r1"] > 20.0
    assert res_big["val_ppl_r1"] == pytest.approx(math.exp(20.0), rel=1e-12)

    # Control B: NaN loss still yields NaN val_ppl.
    y_masked = torch.full((2, 8), -100, dtype=torch.long)
    res_nan = evaluate_contraction_and_depths(model_big, [(x, y_masked)], depths=(1,), max_diag_steps=1)
    assert math.isnan(res_nan["val_loss_r1"])
    assert math.isnan(res_nan["val_ppl_r1"])

    # Control C: Normal finite loss yields exp(val_loss).
    model_ok = PreludeCoreCodaLM(cfg).eval()
    res_ok = evaluate_contraction_and_depths(model_ok, [(x, y)], depths=(1,), max_diag_steps=1)
    assert math.isfinite(res_ok["val_loss_r1"])
    assert res_ok["val_ppl_r1"] == pytest.approx(math.exp(res_ok["val_loss_r1"]), rel=1e-12)
