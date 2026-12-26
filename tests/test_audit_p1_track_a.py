"""Pass 1 Track A regression tests (A-H1..A-H7, A-M1..A-M2, A-L1..A-L2, E-M2)."""

from __future__ import annotations

import gc
import importlib.util
import io
import json
import os
import signal
import socket
import stat
import subprocess
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
import yaml
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, MixedPrecision
from torch.distributed.fsdp.wrap import ModuleWrapPolicy
from torch.nn.parallel import DistributedDataParallel as DDP

from looped_tf import (
    LoopedTransformerConfig,
    PreludeCoreCodaLM,
    TelemetryLogger,
    TrainConfig,
    TransformerBlock,
    evaluate_contraction_and_depths,
    find_latest_checkpoint,
    load_training_checkpoint,
    save_training_checkpoint,
)
from looped_tf.checkpoint import _is_valid_checkpoint_dir
from looped_tf.halting import compute_step_kl
from looped_tf.optim import build_optimizer
from looped_tf.train_step import tbptt_forward_and_loss

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAIN_SCRIPT = REPO_ROOT / "scripts" / "train.py"
LAUNCH_HPC = REPO_ROOT / "scripts" / "launch_hpc.sh"
LAUNCH_PILOT = REPO_ROOT / "scripts" / "launch_pilot.sh"
VERIFY_FSDP = REPO_ROOT / "scripts" / "verify_multigpu_fsdp.sh"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _tiny_cfg(**overrides: Any) -> LoopedTransformerConfig:
    base: dict[str, Any] = dict(
        vocab_size=96,
        d_model=48,
        n_heads=4,
        n_kv_heads=2,
        mlp_hidden_dim=80,
        prelude_layers=1,
        core_layers=2,
        coda_layers=1,
        max_seq_len=32,
        r_min=2,
        r_max=8,
        r_mean=4.0,
        r_sigma=0.3,
        default_r=4,
        k_bptt=3,
        aux_depth_loss_weight=0.1,
        use_qk_norm=True,
        use_gated_attn=True,
        use_mtp=True,
    )
    base.update(overrides)
    return LoopedTransformerConfig(**base)


def _write_shards(data_dir: Path, vocab_size: int = 128, n_tokens: int = 16384) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(77)
    arr = rng.integers(0, vocab_size, size=n_tokens, dtype=np.uint16)
    arr.tofile(data_dir / "train_0000.bin")
    meta = {
        "dtype": "uint16",
        "vocab_size": vocab_size,
        "eos_id": 0,
        "train_shards": [{"file": "train_0000.bin", "num_tokens": int(arr.size)}],
        "val_shards": [],
        "total_train_tokens": int(arr.size),
        "total_val_tokens": 0,
    }
    (data_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")


def _write_tiny_yaml(
    cfg_path: Path,
    data_dir: Path,
    *,
    max_steps: int = 6,
    strategy: str = "single",
    vocab_size: int = 128,
    checkpoint_interval: int = 0,
) -> None:
    cfg = {
        "model": {
            "vocab_size": vocab_size,
            "d_model": 48,
            "n_heads": 4,
            "n_kv_heads": 2,
            "mlp_hidden_dim": 80,
            "prelude_layers": 1,
            "core_layers": 2,
            "coda_layers": 1,
            "max_seq_len": 32,
            "r_min": 2,
            "r_max": 4,
            "r_mean": 3.0,
            "r_sigma": 0.2,
            "default_r": 3,
            "k_bptt": 2,
            "aux_depth_loss_weight": 0.1,
        },
        "train": {
            "micro_batch_size": 2,
            "grad_accum": 2,
            "seq_len": 16,
            "lr": 1.0e-2,
            "min_lr_ratio": 0.1,
            "optimizer": "muon",
            "warmup_steps": 2,
            "total_steps": max_steps,
            "dtype": "float32",
            "distributed_strategy": strategy,
            "compile_model": False,
            "activation_checkpointing": False,
            "data_dir": str(data_dir),
            "eval_interval": 0,
            "checkpoint_interval": checkpoint_interval,
            "keep_last_n": 3,
            "log_interval": 1,
            "seed": 42,
        },
    }
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")


def _read_train_records(out_dir: Path) -> list[dict[str, Any]]:
    metrics_path = out_dir / "metrics.jsonl"
    if not metrics_path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for line in metrics_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get("type") == "train":
            out.append(rec)
    return out


# ---------------------------------------------------------------------------
# Multiprocessing worker functions (top-level for spawn pickling)
# ---------------------------------------------------------------------------


def _worker_a_h1_fsdp_compile_eval(
    rank: int, world_size: int, port: int, out_file: str
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    try:
        cfg = _tiny_cfg()
        tcfg = TrainConfig(
            optimizer="muon",
            lr=1e-2,
            weight_decay=0.1,
            dtype="bfloat16",
            activation_checkpointing=True,
            compile_model=True,
        )
        torch.manual_seed(7)
        torch.cuda.manual_seed_all(7)
        base = PreludeCoreCodaLM(cfg).to(device).float().train()
        orig_shapes = {n: tuple(p.shape) for n, p in base.named_parameters()}
        base.set_activation_checkpointing(True)
        base.compile_modules(mode="default")
        mp_policy = MixedPrecision(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.bfloat16,
            buffer_dtype=torch.float32,
        )
        model = FSDP(
            base,
            auto_wrap_policy=ModuleWrapPolicy({TransformerBlock}),
            mixed_precision=mp_policy,
            device_id=device,
            use_orig_params=True,
        )
        opt = build_optimizer(model, tcfg, orig_shapes=orig_shapes)
        g = torch.Generator().manual_seed(123 + rank)
        x = torch.randint(0, cfg.vocab_size, (2, 16), generator=g).to(device)
        y = torch.randint(0, cfg.vocab_size, (2, 16), generator=g).to(device)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True):
            out = tbptt_forward_and_loss(
                model, x, y, cfg, num_steps=4, aux_step_idx=1, k_bptt=3
            )
        out.loss.backward()
        model.clip_grad_norm_(1.0)
        opt.step()

        vb = [(x.cpu(), y.cpu())]
        # Both stale-grad (exact train.py call site) and post-zero_grad must succeed.
        m_stale = evaluate_contraction_and_depths(
            model,
            vb,
            depths=(2, 4),
            device=device,
            amp_dtype=torch.bfloat16,
            use_amp=True,
            world_size=world_size,
            max_diag_steps=4,
        )
        opt.zero_grad(set_to_none=True)
        m_zero = evaluate_contraction_and_depths(
            model,
            vb,
            depths=(2, 4),
            device=device,
            amp_dtype=torch.bfloat16,
            use_amp=True,
            world_size=world_size,
            max_diag_steps=4,
        )
        if rank == 0:
            torch.save({"stale": m_stale, "zero": m_zero}, out_file)
        dist.barrier()
    finally:
        gc.collect()
        if dist.is_initialized():
            dist.destroy_process_group()
        gc.collect()


def _worker_a_h4_torch_to_ddp(
    rank: int, world_size: int, port: int, ckpt_root_s: str, opt_name: str, out_file: str
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    device = torch.device("cpu")
    try:
        cfg = _tiny_cfg()
        tcfg = TrainConfig(
            optimizer=opt_name,
            lr=1e-2 if opt_name == "muon" else 1e-3,
            weight_decay=0.1,
            dtype="float32",
        )
        torch.manual_seed(999)
        base = PreludeCoreCodaLM(cfg).to(device).float().train()
        orig_shapes = {n: tuple(p.shape) for n, p in base.named_parameters()}
        model = DDP(base)
        opt = build_optimizer(model, tcfg, orig_shapes=orig_shapes)
        step = load_training_checkpoint(Path(ckpt_root_s), model=model, optimizer=opt)
        assert step == 1

        losses: list[float] = []
        for st in (1, 2):
            g = torch.Generator().manual_seed(200 + st)
            x = torch.randint(0, cfg.vocab_size, (4, 16), generator=g)
            y = torch.randint(0, cfg.vocab_size, (4, 16), generator=g)
            s0 = torch.randn(4, 16, cfg.d_model, generator=g)
            sl = slice(rank * 2, (rank + 1) * 2)
            opt.zero_grad(set_to_none=True)
            out = tbptt_forward_and_loss(
                model, x[sl], y[sl], cfg, num_steps=4, aux_step_idx=1, k_bptt=3, init_state=s0[sl]
            )
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(base.parameters(), 1.0)
            opt.step()

            loss_t = out.loss.detach().float().clone()
            dist.all_reduce(loss_t, op=dist.ReduceOp.SUM)
            loss_t.div_(world_size)
            losses.append(float(loss_t.item()))

        if rank == 0:
            torch.save({"step": step, "losses": losses}, out_file)
        dist.barrier()
    finally:
        gc.collect()
        if dist.is_initialized():
            dist.destroy_process_group()
        gc.collect()


def _worker_a_h4_torch_to_fsdp(
    rank: int, world_size: int, port: int, ckpt_root_s: str, opt_name: str, out_file: str
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    try:
        cfg = _tiny_cfg()
        tcfg = TrainConfig(
            optimizer=opt_name,
            lr=1e-2 if opt_name == "muon" else 1e-3,
            weight_decay=0.1,
            dtype="float32",
        )
        torch.manual_seed(999)
        torch.cuda.manual_seed_all(999)
        base = PreludeCoreCodaLM(cfg).to(device).float().train()
        orig_shapes = {n: tuple(p.shape) for n, p in base.named_parameters()}
        model = FSDP(
            base,
            auto_wrap_policy=ModuleWrapPolicy({TransformerBlock}),
            device_id=device,
            use_orig_params=True,
        )
        opt = build_optimizer(model, tcfg, orig_shapes=orig_shapes)
        step = load_training_checkpoint(Path(ckpt_root_s), model=model, optimizer=opt)
        assert step == 1

        losses: list[float] = []
        for st in (1, 2):
            g = torch.Generator().manual_seed(200 + st)
            x = torch.randint(0, cfg.vocab_size, (4, 16), generator=g).to(device)
            y = torch.randint(0, cfg.vocab_size, (4, 16), generator=g).to(device)
            s0 = torch.randn(4, 16, cfg.d_model, generator=g).to(device)
            sl = slice(rank * 2, (rank + 1) * 2)
            opt.zero_grad(set_to_none=True)
            out = tbptt_forward_and_loss(
                model, x[sl], y[sl], cfg, num_steps=4, aux_step_idx=1, k_bptt=3, init_state=s0[sl]
            )
            out.loss.backward()
            model.clip_grad_norm_(1.0)
            opt.step()
            loss_t = out.loss.detach().float().cpu().clone()
            dist.all_reduce(loss_t, op=dist.ReduceOp.SUM)
            loss_t.div_(world_size)
            losses.append(float(loss_t.item()))

        if rank == 0:
            torch.save({"step": step, "losses": losses}, out_file)
        dist.barrier()
    finally:
        gc.collect()
        if dist.is_initialized():
            dist.destroy_process_group()
        gc.collect()


def _worker_a_l2_resume_latest_broadcast(
    rank: int, world_size: int, port: int, out_dir_s: str, data_dir_s: str
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = "0"
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    torch.cuda.is_available = lambda: False  # type: ignore[assignment]

    spec = importlib.util.spec_from_file_location("train_a_l2", TRAIN_SCRIPT)
    assert spec is not None and spec.loader is not None
    train_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train_mod)

    orig_find = train_mod.find_latest_checkpoint

    def _rank0_only_find(root: str | Path) -> Path | None:
        if rank != 0:
            raise AssertionError("Rank != 0 must not call find_latest_checkpoint for --resume latest")
        return orig_find(root)

    train_mod.find_latest_checkpoint = _rank0_only_find

    cfg = _tiny_cfg(vocab_size=128)
    tcfg = TrainConfig(
        batch_size=2,
        grad_accum=1,
        seq_len=16,
        lr=1e-3,
        max_steps=3,
        warmup_steps=1,
        dtype="float32",
        distributed_strategy="ddp",
        data_dir=data_dir_s,
        eval_interval=0,
        checkpoint_interval=0,
        log_interval=1,
        optimizer="adamw",
        seed=42,
    )
    train_mod.run_training(cfg, tcfg, output_dir=Path(out_dir_s), resume_from="latest")


# ---------------------------------------------------------------------------
# A-H1: evaluate_contraction_and_depths under FSDP + bf16 + compile + actckpt
# ---------------------------------------------------------------------------


def test_a_h1_eval_contraction_under_fsdp_bf16_compile_actckpt_muon(tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for FSDP MixedPrecision(bf16) + compile regression test")
    out_file = tmp_path / "a_h1_out.pt"
    port = _free_port()
    mp.spawn(
        _worker_a_h1_fsdp_compile_eval,
        args=(2, port, str(out_file)),
        nprocs=2,
        join=True,
    )
    res = torch.load(out_file, map_location="cpu", weights_only=True)
    for key in ("stale", "zero"):
        metrics = res[key]
        assert np.isfinite(metrics["val_loss_r4"]) and metrics["val_loss_r4"] > 0.0
        assert len(metrics["contraction_norms"]) == 4
        assert len(metrics["adj_kl"]) == 4
        assert all(np.isfinite(v) for v in metrics["contraction_norms"])
        assert all(np.isfinite(v) for v in metrics["adj_kl"])


# ---------------------------------------------------------------------------
# A-H2: Chunked eval math parity + bounded VRAM (no [B, T, V] fp32 blowup)
# ---------------------------------------------------------------------------


def test_a_h2_eval_contraction_chunked_exact_parity() -> None:
    cfg = _tiny_cfg(vocab_size=128, d_model=48, max_seq_len=32, use_mtp=False)
    torch.manual_seed(11)
    model = PreludeCoreCodaLM(cfg).float().eval()

    g = torch.Generator().manual_seed(99)
    x = torch.randint(0, cfg.vocab_size, (3, 20), generator=g)
    y = torch.randint(0, cfg.vocab_size, (3, 20), generator=g)
    # Include ignore_index=-100 tokens to verify valid-token normalization across chunks.
    y[0, :5] = -100
    y[2, -3:] = -100

    # Reference unchunked calculation using full logits.
    with torch.no_grad():
        st_gen = torch.Generator(device="cpu").manual_seed(1234)
        e = model.run_prelude(x)
        s_prev = model.init_recurrent_state(e, generator=st_gen)
        loop_state = model.init_loop_state(e)
        prev_logits = model.run_coda(s_prev)
        ref_deltas = []
        ref_kls = []
        ref_losses = {}
        for step_idx in range(4):
            r = step_idx + 1
            s_curr, loop_state = model.core_step_stateful(s_prev, e, loop_state=loop_state, step_idx=step_idx)
            ref_deltas.append(float((s_curr.float() - s_prev.float()).norm(dim=-1).mean().item()))
            logits_curr = model.run_coda(s_curr)
            ref_kls.append(float(compute_step_kl(logits_curr, prev_logits).mean().item()))
            if r in (2, 4):
                ref_losses[r] = float(
                    F.cross_entropy(logits_curr.float().reshape(-1, cfg.vocab_size), y.reshape(-1), ignore_index=-100).item()
                )
            s_prev = s_curr
            prev_logits = logits_curr

    # Chunked evaluation with deliberately small non-dividing chunk_size=13 (60 tokens -> 5 chunks).
    chunked = evaluate_contraction_and_depths(
        model,
        [(x, y)],
        depths=(2, 4),
        device="cpu",
        seed=1234,
        max_diag_steps=4,
        eval_chunk_size=13,
    )
    for r in (2, 4):
        assert abs(chunked[f"val_loss_r{r}"] - ref_losses[r]) <= 1.0e-5
    for c_d, r_d in zip(chunked["contraction_norms"], ref_deltas):
        assert abs(c_d - r_d) <= 1.0e-6
    for c_k, r_k in zip(chunked["adj_kl"], ref_kls):
        assert abs(c_k - r_k) <= 1.0e-5


def test_a_h2_eval_contraction_vram_bounded_on_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for eval VRAM spike regression test")
    cfg = LoopedTransformerConfig(
        vocab_size=50304,
        d_model=256,
        n_heads=4,
        n_kv_heads=2,
        mlp_hidden_dim=512,
        prelude_layers=1,
        core_layers=2,
        coda_layers=1,
        max_seq_len=512,
        r_min=4,
        r_max=4,
        r_mean=4.0,
        default_r=4,
        k_bptt=4,
        aux_depth_loss_weight=0.0,
        use_mtp=False,
    )
    device = torch.device("cuda", 0)
    m = PreludeCoreCodaLM(cfg).to(device).float().train()

    def _measure_eval_delta_mb(bsz: int) -> float:
        x = torch.randint(0, cfg.vocab_size, (bsz, 512))
        y = torch.randint(0, cfg.vocab_size, (bsz, 512))
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        base_mem = torch.cuda.memory_allocated(device)
        evaluate_contraction_and_depths(
            m,
            [(x, y)],
            depths=(4,),
            device=device,
            amp_dtype=torch.bfloat16,
            use_amp=True,
            max_diag_steps=4,
            eval_chunk_size=512,
        )
        return (torch.cuda.max_memory_allocated(device) - base_mem) / (1024.0**2)

    delta_b4 = _measure_eval_delta_mb(4)
    delta_b8 = _measure_eval_delta_mb(8)
    # Previously B=4, T=512 spiked 2398 MB (and B=8 would spike ~4800 MB).
    assert delta_b4 < 1200.0, f"Eval VRAM delta at B=4 too high: {delta_b4:.1f} MB"
    assert delta_b8 < 1400.0, f"Eval VRAM delta at B=8 scaled with B*T*V: {delta_b8:.1f} MB"


# ---------------------------------------------------------------------------
# A-H3: Early & late SIGUSR1 handling in train.py + launch_hpc.sh
# ---------------------------------------------------------------------------


def test_a_h3_early_sigusr1_during_launch_hpc_startup(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    _write_shards(data_dir)
    cfg_path = tmp_path / "cfg.yaml"
    _write_tiny_yaml(cfg_path, data_dir, max_steps=10, strategy="ddp")
    out_dir = tmp_path / "out_early"

    env = dict(os.environ)
    env["NPROC_PER_NODE"] = "2"
    env["CUDA_VISIBLE_DEVICES"] = ""

    cmd = [
        str(LAUNCH_HPC),
        "pilot",
        "--data-dir",
        str(data_dir),
        "--output-dir",
        str(out_dir),
        "--config",
        str(cfg_path),
    ]
    proc = subprocess.Popen(
        cmd,
        cwd=str(REPO_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    sent = False
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            break
        ps = subprocess.run(["ps", "-eo", "pid=,args="], capture_output=True, text=True, check=True)
        workers = [
            l
            for l in ps.stdout.splitlines()
            if str(out_dir) in l and "scripts/train.py" in l and "torchrun" not in l
        ]
        if len(workers) >= 2 and not (out_dir / "metrics.jsonl").exists():
            os.kill(proc.pid, signal.SIGUSR1)
            sent = True
            break
        time.sleep(0.02)

    stdout, stderr = proc.communicate(timeout=45)
    assert sent, "Failed to catch workers during startup before metrics.jsonl appeared"
    assert proc.returncode == 0, f"Early SIGUSR1 failed (rc={proc.returncode}):\n{stderr}\n{stdout}"

    time.sleep(0.3)
    ps = subprocess.run(["ps", "-eo", "pid=,args="], capture_output=True, text=True, check=True)
    orphans = [l for l in ps.stdout.splitlines() if str(out_dir) in l and "scripts/train.py" in l]
    assert not orphans, f"Orphan workers remained: {orphans}"


def test_a_h3_late_sigusr1_during_save_pretrained_completes_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = importlib.util.spec_from_file_location("train_late_sig", TRAIN_SCRIPT)
    assert spec is not None and spec.loader is not None
    train_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train_mod)

    data_dir = tmp_path / "data"
    _write_shards(data_dir)
    out_dir = tmp_path / "out_late"
    done_file = tmp_path / "done"
    monkeypatch.setenv("LOOPED_TF_PREEMPT_DONE_FILE", str(done_file))

    orig_save_pretrained = PreludeCoreCodaLM.save_pretrained
    signaled = {"hit": False}

    def _sig_during_save(self: PreludeCoreCodaLM, *args: Any, **kwargs: Any) -> Any:
        if not signaled["hit"]:
            signaled["hit"] = True
            os.kill(os.getpid(), signal.SIGUSR1)
        return orig_save_pretrained(self, *args, **kwargs)

    monkeypatch.setattr(PreludeCoreCodaLM, "save_pretrained", _sig_during_save)

    cfg = _tiny_cfg(vocab_size=128)
    tcfg = TrainConfig(
        batch_size=2,
        seq_len=16,
        max_steps=2,
        warmup_steps=1,
        dtype="float32",
        distributed_strategy="single",
        data_dir=str(data_dir),
        eval_interval=0,
        checkpoint_interval=0,
        log_interval=1,
        optimizer="adamw",
        seed=42,
    )
    train_mod.run_training(cfg, tcfg, output_dir=out_dir)
    assert signaled["hit"]
    assert (out_dir / "model.safetensors").is_file()
    assert (out_dir / "config.json").is_file()
    assert done_file.is_file()


# ---------------------------------------------------------------------------
# A-H4: Single-device backend="torch" checkpoint loads into DDP and FSDP
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("opt_name", ["muon", "adamw"])
def test_a_h4_torch_checkpoint_loads_into_ddp(tmp_path: Path, opt_name: str) -> None:
    cfg = _tiny_cfg()
    tcfg = TrainConfig(
        optimizer=opt_name,
        lr=1e-2 if opt_name == "muon" else 1e-3,
        weight_decay=0.1,
        dtype="float32",
    )
    torch.manual_seed(7)
    m = PreludeCoreCodaLM(cfg).float().train()
    opt = build_optimizer(m, tcfg)

    g0 = torch.Generator().manual_seed(100)
    x0 = torch.randint(0, cfg.vocab_size, (4, 16), generator=g0)
    y0 = torch.randint(0, cfg.vocab_size, (4, 16), generator=g0)
    s0 = torch.randn(4, 16, cfg.d_model, generator=g0)
    out0 = tbptt_forward_and_loss(m, x0, y0, cfg, num_steps=4, aux_step_idx=1, k_bptt=3, init_state=s0)
    out0.loss.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    opt.step()

    ckpt_root = tmp_path / f"torch_ckpt_{opt_name}"
    save_training_checkpoint(ckpt_root, step=1, model=m, optimizer=opt)

    # Uninterrupted reference steps 1 and 2 on single-device (proves optimizer state restoration parity).
    ref_losses: list[float] = []
    for st in (1, 2):
        g = torch.Generator().manual_seed(200 + st)
        x = torch.randint(0, cfg.vocab_size, (4, 16), generator=g)
        y = torch.randint(0, cfg.vocab_size, (4, 16), generator=g)
        s = torch.randn(4, 16, cfg.d_model, generator=g)
        opt.zero_grad(set_to_none=True)
        out_ref = tbptt_forward_and_loss(m, x, y, cfg, num_steps=4, aux_step_idx=1, k_bptt=3, init_state=s)
        out_ref.loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        ref_losses.append(float(out_ref.loss.item()))

    out_file = tmp_path / f"ddp_{opt_name}.pt"
    port = _free_port()
    mp.spawn(
        _worker_a_h4_torch_to_ddp,
        args=(2, port, str(ckpt_root), opt_name, str(out_file)),
        nprocs=2,
        join=True,
    )
    res = torch.load(out_file, map_location="cpu", weights_only=True)
    assert res["step"] == 1
    assert len(res["losses"]) == 2
    for idx, (l_ref, l_ddp) in enumerate(zip(ref_losses, res["losses"]), start=1):
        assert abs(l_ref - l_ddp) <= 1.0e-5, (
            f"torch->DDP ({opt_name}) step {idx} mismatch: ref={l_ref:.6f} vs ddp={l_ddp:.6f}"
        )


@pytest.mark.parametrize("opt_name", ["muon", "adamw"])
def test_a_h4_torch_checkpoint_loads_into_fsdp_and_steps(tmp_path: Path, opt_name: str) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for FSDP torch-checkpoint load regression test")
    device = torch.device("cuda", 0)
    cfg = _tiny_cfg()
    tcfg = TrainConfig(
        optimizer=opt_name,
        lr=1e-2 if opt_name == "muon" else 1e-3,
        weight_decay=0.1,
        dtype="float32",
    )
    torch.manual_seed(7)
    torch.cuda.manual_seed_all(7)
    m = PreludeCoreCodaLM(cfg).to(device).float().train()
    opt = build_optimizer(m, tcfg)

    g0 = torch.Generator().manual_seed(100)
    x0 = torch.randint(0, cfg.vocab_size, (4, 16), generator=g0).to(device)
    y0 = torch.randint(0, cfg.vocab_size, (4, 16), generator=g0).to(device)
    s0 = torch.randn(4, 16, cfg.d_model, generator=g0).to(device)
    out0 = tbptt_forward_and_loss(m, x0, y0, cfg, num_steps=4, aux_step_idx=1, k_bptt=3, init_state=s0)
    out0.loss.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    opt.step()

    ckpt_root = tmp_path / f"torch_fsdp_{opt_name}"
    save_training_checkpoint(ckpt_root, step=1, model=m, optimizer=opt)

    # Uninterrupted reference steps 1 and 2 on single GPU (proves optimizer state sharding parity!).
    ref_losses: list[float] = []
    for st in (1, 2):
        g = torch.Generator().manual_seed(200 + st)
        x = torch.randint(0, cfg.vocab_size, (4, 16), generator=g).to(device)
        y = torch.randint(0, cfg.vocab_size, (4, 16), generator=g).to(device)
        s = torch.randn(4, 16, cfg.d_model, generator=g).to(device)
        opt.zero_grad(set_to_none=True)
        out = tbptt_forward_and_loss(m, x, y, cfg, num_steps=4, aux_step_idx=1, k_bptt=3, init_state=s)
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        ref_losses.append(float(out.loss.item()))
    del m, opt
    torch.cuda.empty_cache()

    out_file = tmp_path / f"fsdp_{opt_name}.pt"
    port = _free_port()
    mp.spawn(
        _worker_a_h4_torch_to_fsdp,
        args=(2, port, str(ckpt_root), opt_name, str(out_file)),
        nprocs=2,
        join=True,
    )
    res = torch.load(out_file, map_location="cpu", weights_only=True)
    assert res["step"] == 1
    for idx, (l_ref, l_fsdp) in enumerate(zip(ref_losses, res["losses"]), start=1):
        assert abs(l_ref - l_fsdp) <= 5.0e-4, (
            f"torch->FSDP ({opt_name}) step {idx} mismatch: ref={l_ref:.6f} vs fsdp={l_fsdp:.6f}"
        )


# ---------------------------------------------------------------------------
# A-H5: Extending --max-steps on resume recomputes current LR at last_epoch
# ---------------------------------------------------------------------------


def test_a_h5_resume_extending_max_steps_recomputes_lr(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    _write_shards(data_dir)
    cfg_path = tmp_path / "lr_cfg.yaml"
    _write_tiny_yaml(cfg_path, data_dir, max_steps=6, strategy="single", checkpoint_interval=3)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}

    ref_dir = tmp_path / "ref"
    subprocess.run(
        [sys.executable, str(TRAIN_SCRIPT), "--config", str(cfg_path), "--output-dir", str(ref_dir), "--max-steps", "6"],
        cwd=str(REPO_ROOT),
        env=env,
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )

    ext_dir = tmp_path / "ext"
    subprocess.run(
        [sys.executable, str(TRAIN_SCRIPT), "--config", str(cfg_path), "--output-dir", str(ext_dir), "--max-steps", "3"],
        cwd=str(REPO_ROOT),
        env=env,
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    subprocess.run(
        [
            sys.executable,
            str(TRAIN_SCRIPT),
            "--config",
            str(cfg_path),
            "--output-dir",
            str(ext_dir),
            "--max-steps",
            "6",
            "--resume",
            "auto",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )

    ref_r = _read_train_records(ref_dir)
    ext_r = _read_train_records(ext_dir)
    assert [r["step"] for r in ref_r] == [1, 2, 3, 4, 5, 6]
    assert [r["step"] for r in ext_r] == [1, 2, 3, 4, 5, 6]
    # Step 4 (index 3) must use recomputed cosine LR for max_steps=6, NOT stale min_lr=0.001!
    assert abs(ref_r[3]["lr"] - ext_r[3]["lr"]) < 1.0e-12, (
        f"Stale min_lr on resumed step 4: ref={ref_r[3]['lr']} vs ext={ext_r[3]['lr']}"
    )
    assert abs(ref_r[5]["loss"] - ext_r[5]["loss"]) < 1.0e-5


# ---------------------------------------------------------------------------
# A-H6: Structural validation in _is_valid_checkpoint_dir & fallback/pruning
# ---------------------------------------------------------------------------


def test_a_h6_corrupt_checkpoint_fallback_and_pruning(tmp_path: Path) -> None:
    cfg = _tiny_cfg(vocab_size=64, d_model=32, n_heads=2, n_kv_heads=1, mlp_hidden_dim=64, core_layers=1)
    m = PreludeCoreCodaLM(cfg)
    o = torch.optim.AdamW(m.parameters(), lr=1e-3)

    # Case 1: Non-empty corrupt trainer_state.pt + model_optim.pt must NOT shadow valid step_2.
    r1 = tmp_path / "case1"
    save_training_checkpoint(r1, step=2, model=m, optimizer=o, keep_last_n=3)
    corrupt = r1 / "step_00000099"
    corrupt.mkdir()
    (corrupt / "trainer_state.pt").write_bytes(b"corrupt_truncated_bytes")
    (corrupt / "model_optim.pt").write_bytes(b"corrupt_truncated_bytes")
    (r1 / "latest.txt").write_text("step_00000099\n", encoding="utf-8")
    assert not _is_valid_checkpoint_dir(corrupt)
    found = find_latest_checkpoint(r1)
    assert found is not None and found.name == "step_00000002"
    assert load_training_checkpoint(r1, model=m, optimizer=o) == 2

    # Case 2: Valid trainer_state.pt with corrupt non-empty model_optim.pt must be rejected.
    corrupt_mo = r1 / "step_00000098"
    corrupt_mo.mkdir()
    torch.save({"step": 98, "backend": "torch"}, corrupt_mo / "trainer_state.pt")
    (corrupt_mo / "model_optim.pt").write_bytes(b"not_a_zip_archive")
    assert not _is_valid_checkpoint_dir(corrupt_mo)

    # Case 3: Corrupt non-empty dir must NOT count toward keep_last_n and evict valid ancestors.
    r2 = tmp_path / "case2"
    save_training_checkpoint(r2, step=1, model=m, optimizer=o, keep_last_n=2)
    save_training_checkpoint(r2, step=2, model=m, optimizer=o, keep_last_n=2)
    corrupt2 = r2 / "step_00000099"
    corrupt2.mkdir()
    (corrupt2 / "trainer_state.pt").write_bytes(b"garbage")
    (corrupt2 / "model_optim.pt").write_bytes(b"garbage")
    save_training_checkpoint(r2, step=3, model=m, optimizer=o, keep_last_n=2)
    assert (r2 / "step_00000002").is_dir() and (r2 / "step_00000003").is_dir()
    assert not (r2 / "step_00000001").exists()

    # Case 4: DCP dir with corrupt .metadata or missing .distcp shards must be rejected.
    r3 = tmp_path / "case3"
    save_training_checkpoint(r3, step=2, model=m, optimizer=o, keep_last_n=3)
    bad_dcp = r3 / "step_00000050"
    (bad_dcp / "dcp").mkdir(parents=True)
    torch.save({"step": 50, "backend": "dcp"}, bad_dcp / "trainer_state.pt")
    (bad_dcp / "dcp" / ".metadata").write_bytes(b"x" * 32)
    assert not _is_valid_checkpoint_dir(bad_dcp)
    found3 = find_latest_checkpoint(r3)
    assert found3 is not None and found3.name == "step_00000002"


# ---------------------------------------------------------------------------
# A-H7: launch_pilot.sh uses --resume auto and USR1/TERM preemption protocol
# ---------------------------------------------------------------------------


def test_a_h7_launch_pilot_corrupt_resume_and_sigusr1(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    _write_shards(data_dir)
    cfg_path = tmp_path / "cfg_pilot.yaml"
    _write_tiny_yaml(cfg_path, data_dir, max_steps=4, strategy="single")

    out_a = tmp_path / "pilot_corrupt"
    ckpt_root = out_a / "checkpoints"
    env1 = {**os.environ, "NUM_GPUS": "1", "CUDA_VISIBLE_DEVICES": ""}

    r0 = subprocess.run(
        ["bash", str(LAUNCH_PILOT), "--config", str(cfg_path), "--output-dir", str(out_a), "--max-steps", "2", "--no-resume"],
        cwd=str(REPO_ROOT),
        env=env1,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r0.returncode == 0, f"Initial pilot run failed:\n{r0.stderr}"

    # (a) Corrupt latest.txt + partial highest step_00000099 without trainer_state.pt -> must resume at step 2!
    (ckpt_root / "latest.txt").write_text("garbage\n", encoding="utf-8")
    (ckpt_root / "step_00000099").mkdir()
    (ckpt_root / "step_00000099" / "model_optim.pt").write_bytes(b"partial")

    r1 = subprocess.run(
        ["bash", str(LAUNCH_PILOT), "--config", str(cfg_path), "--output-dir", str(out_a), "--max-steps", "4"],
        cwd=str(REPO_ROOT),
        env=env1,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r1.returncode == 0, f"Resume after corrupt highest dir failed:\n{r1.stderr}"
    steps = [int(r["step"]) for r in _read_train_records(out_a)]
    assert steps == [1, 2, 3, 4], f"launch_pilot restarted from 0 instead of resuming: {steps}"

    # (b) latest.txt -> partial trainer_state.pt only -> must fall back via --resume auto and exit 0!
    (ckpt_root / "step_00000099" / "trainer_state.pt").write_bytes(b"partial")
    (ckpt_root / "step_00000099" / "model_optim.pt").unlink()
    (ckpt_root / "latest.txt").write_text("step_00000099\n", encoding="utf-8")
    r2 = subprocess.run(
        ["bash", str(LAUNCH_PILOT), "--config", str(cfg_path), "--output-dir", str(out_a), "--max-steps", "5"],
        cwd=str(REPO_ROOT),
        env=env1,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r2.returncode == 0, f"Resume with partial trainer_state.pt failed:\n{r2.stderr}"
    assert [int(r["step"]) for r in _read_train_records(out_a)] == [1, 2, 3, 4, 5]

    # (c) SIGUSR1 on active 2-rank launch_pilot.sh -> graceful save, exit 0, 0 orphans!
    out_sig = tmp_path / "pilot_sigusr1"
    cfg_sig = tmp_path / "cfg_pilot_sig.yaml"
    _write_tiny_yaml(cfg_sig, data_dir, max_steps=20, strategy="ddp")
    env2 = {**os.environ, "NUM_GPUS": "2", "CUDA_VISIBLE_DEVICES": ""}
    proc = subprocess.Popen(
        ["bash", str(LAUNCH_PILOT), "--config", str(cfg_sig), "--output-dir", str(out_sig), "--no-resume"],
        cwd=str(REPO_ROOT),
        env=env2,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    sent = False
    deadline = time.monotonic() + 60.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            break
        recs = _read_train_records(out_sig)
        if recs and int(recs[-1]["step"]) >= 2:
            os.kill(proc.pid, signal.SIGUSR1)
            sent = True
            break
        time.sleep(0.02)
    stdout, stderr = proc.communicate(timeout=60)
    assert sent, "launch_pilot finished before step >= 2 could be signaled"
    assert proc.returncode == 0, f"launch_pilot SIGUSR1 failed (rc={proc.returncode}):\n{stderr}\n{stdout}"
    latest = find_latest_checkpoint(out_sig / "checkpoints")
    assert latest is not None

    time.sleep(0.3)
    ps = subprocess.run(["ps", "-eo", "pid=,args="], capture_output=True, text=True, check=True)
    orphans = [l for l in ps.stdout.splitlines() if str(out_sig) in l and "scripts/train.py" in l]
    assert not orphans, f"Orphan workers remained after launch_pilot SIGUSR1: {orphans}"


# ---------------------------------------------------------------------------
# A-M1: NonFiniteCheckpointError during preemption exits non-zero
# ---------------------------------------------------------------------------


def test_a_m1_nonfinite_preemption_save_exits_nonzero(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    _write_shards(data_dir)
    cfg_path = tmp_path / "cfg_nfp.yaml"
    _write_tiny_yaml(cfg_path, data_dir, max_steps=10, strategy="single")
    out_dir = tmp_path / "out_nfp"
    done_file = tmp_path / "preempt_done"

    driver = f"""
import importlib.util, os, sys, torch
spec = importlib.util.spec_from_file_location('tr', {str(TRAIN_SCRIPT)!r})
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
orig_save = m.save_training_checkpoint
def bad_save(*a, **kw):
    with torch.no_grad():
        next(kw['model'].parameters()).fill_(float('nan'))
    return orig_save(*a, **kw)
m.save_training_checkpoint = bad_save
orig_check = m.PreemptionSignalHandler.check_preempted
calls = [0]
def trig(self, *a, **kw):
    calls[0] += 1
    # Call 1 = post-init, Call 2 = pre-loop, Call 3 = after step 1 completes.
    if calls[0] >= 3:
        self.preempted = True
        self.received_signal = 10
        return True
    return orig_check(self, *a, **kw)
m.PreemptionSignalHandler.check_preempted = trig
os.environ['LOOPED_TF_PREEMPT_DONE_FILE'] = {str(done_file)!r}
sys.argv = ['train.py', '--config', {str(cfg_path)!r}, '--output-dir', {str(out_dir)!r}, '--checkpoint-interval', '0']
m.main()
"""
    res = subprocess.run(
        [sys.executable, "-c", driver],
        cwd=str(REPO_ROOT),
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res.returncode != 0, f"Expected non-zero exit when preemption save rejected:\n{res.stdout}\n{res.stderr}"
    assert not done_file.exists(), "LOOPED_TF_PREEMPT_DONE_FILE must not be written on failed preemption save"
    alerts = [
        json.loads(l)
        for l in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip() and json.loads(l).get("kind") == "NONFINITE_CHECKPOINT_SKIPPED"
    ]
    assert alerts, "Expected NONFINITE_CHECKPOINT_SKIPPED alert in metrics.jsonl"


# ---------------------------------------------------------------------------
# A-M2: verify_multigpu_fsdp.sh gracefully skips when nvidia-smi fails
# ---------------------------------------------------------------------------


def test_a_m2_verify_multigpu_fsdp_nvidia_smi_failure(tmp_path: Path) -> None:
    def _run_with_fake_smi(name: str, script: str, extra_env: dict[str, str | None]) -> subprocess.CompletedProcess[str]:
        fake_bin = tmp_path / f"bin_{name}"
        fake_bin.mkdir()
        fake_smi = fake_bin / "nvidia-smi"
        fake_smi.write_text(script, encoding="utf-8")
        fake_smi.chmod(fake_smi.stat().st_mode | stat.S_IXUSR)
        env = dict(os.environ)
        env["PATH"] = f"{fake_bin}:{env.get('PATH', '')}"
        for k, v in extra_env.items():
            if v is None:
                env.pop(k, None)
            else:
                env[k] = v
        return subprocess.run(
            ["bash", str(VERIFY_FSDP)],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
        )

    # (a) Silent exit 1 from nvidia-smi (unset CUDA_VISIBLE_DEVICES to test nvidia-smi path directly)
    res_silent = _run_with_fake_smi("silent", "#!/usr/bin/env bash\nexit 1\n", {"CUDA_VISIBLE_DEVICES": None})
    assert res_silent.returncode == 0, f"verify_multigpu_fsdp.sh crashed:\n{res_silent.stderr}\n{res_silent.stdout}"
    assert "[SKIP] Detected 0 GPU(s)" in res_silent.stdout
    assert "arithmetic syntax error" not in res_silent.stderr

    # (b) Real-world nvidia-smi driver error: 2 error lines on stdout + exit 9
    res_stdout_err = _run_with_fake_smi(
        "stdout_err",
        "#!/usr/bin/env bash\n"
        'echo "NVIDIA-SMI has failed because it could not communicate with the NVIDIA driver."\n'
        'echo "Make sure that the latest NVIDIA driver is installed and running."\n'
        "exit 9\n",
        {"CUDA_VISIBLE_DEVICES": None},
    )
    assert res_stdout_err.returncode == 0, f"Failed on stdout-on-error nvidia-smi:\n{res_stdout_err.stderr}\n{res_stdout_err.stdout}"
    assert "[SKIP] Detected 0 GPU(s)" in res_stdout_err.stdout

    # (c) 2 physical GPUs masked to 0 via CUDA_VISIBLE_DEVICES=""
    two_gpu_smi = "#!/usr/bin/env bash\necho 'NVIDIA A100'\necho 'NVIDIA A100'\nexit 0\n"
    res_cvd_empty = _run_with_fake_smi("cvd_empty", two_gpu_smi, {"CUDA_VISIBLE_DEVICES": ""})
    assert res_cvd_empty.returncode == 0, f"Failed with CUDA_VISIBLE_DEVICES='':\n{res_cvd_empty.stderr}\n{res_cvd_empty.stdout}"
    assert "[SKIP] Detected 0 GPU(s)" in res_cvd_empty.stdout

    # (d) 2 physical GPUs masked to 1 via CUDA_VISIBLE_DEVICES="0"
    res_cvd_one = _run_with_fake_smi("cvd_one", two_gpu_smi, {"CUDA_VISIBLE_DEVICES": "0"})
    assert res_cvd_one.returncode == 0, f"Failed with CUDA_VISIBLE_DEVICES='0':\n{res_cvd_one.stderr}\n{res_cvd_one.stdout}"
    assert "[SKIP] Detected 1 GPU(s)" in res_cvd_one.stdout


# ---------------------------------------------------------------------------
# A-L1: TelemetryLogger.log_eval formatting (no rr4=, no duplicate midpoint)
# ---------------------------------------------------------------------------


def test_a_l1_log_eval_console_formatting(tmp_path: Path) -> None:
    def _capture(norms: list[float]) -> str:
        buf = io.StringIO()
        with redirect_stdout(buf):
            with TelemetryLogger(tmp_path / f"tel_{len(norms)}", is_main=True, console=True) as tl:
                tl.log_eval(
                    step=10,
                    eval_metrics={
                        "val_ppl_r4": 12.34,
                        "val_ppl_r8": 11.11,
                        "contraction_norms": norms,
                        "warnings": [],
                    },
                )
        return buf.getvalue().strip()

    out2 = _capture([0.5, 0.2])
    assert "r4=12.34, r8=11.11" in out2
    assert "rr4=" not in out2
    assert "||ds|| k1=5.000e-01, k2=2.000e-01" in out2
    assert out2.count("k2=") == 1

    out1 = _capture([0.5])
    assert out1.endswith("||ds|| k1=5.000e-01")

    out16 = _capture([0.1 * (i + 1) for i in range(16)])
    assert out16.count("k16=") == 1

    out32 = _capture([0.1 * (i + 1) for i in range(32)])
    assert "k1=" in out32 and "k16=" in out32 and "k32=" in out32


# ---------------------------------------------------------------------------
# A-L2 & E-M2: --resume latest rank-0 broadcast & seq_len <= max_seq_len
# ---------------------------------------------------------------------------


def test_a_l2_resume_latest_broadcasts_from_rank0(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    _write_shards(data_dir)
    out_dir = tmp_path / "run_latest"
    cfg = _tiny_cfg(vocab_size=128)
    tcfg = TrainConfig(optimizer="adamw", lr=1e-3, dtype="float32")
    m = PreludeCoreCodaLM(cfg).float()
    o = build_optimizer(m, tcfg)
    save_training_checkpoint(out_dir / "checkpoints", step=1, model=m, optimizer=o)

    port = _free_port()
    mp.spawn(
        _worker_a_l2_resume_latest_broadcast,
        args=(2, port, str(out_dir), str(data_dir)),
        nprocs=2,
        join=True,
    )
    recs = _read_train_records(out_dir)
    assert [int(r["step"]) for r in recs] == [2, 3]


def test_e_m2_cli_and_api_reject_seq_len_exceeding_max_seq_len(tmp_path: Path) -> None:
    cfg_path = REPO_ROOT / "configs" / "tiny_debug.yaml"
    res = subprocess.run(
        [
            sys.executable,
            str(TRAIN_SCRIPT),
            "--config",
            str(cfg_path),
            "--output-dir",
            str(tmp_path / "bad_seq"),
            "--seq-len",
            "99999",
            "--max-steps",
            "1",
        ],
        cwd=str(REPO_ROOT),
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode != 0
    assert "max_seq_len" in res.stderr
