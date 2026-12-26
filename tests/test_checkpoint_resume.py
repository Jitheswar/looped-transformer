"""Stage 4 Gate: Resumable DCP/single-device checkpoint parity, RNG sync, retention, and pilot config."""

from __future__ import annotations

import gc
import json
import math
import os
import random
import socket
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp.wrap import ModuleWrapPolicy

from looped_tf import (
    LoopedTransformerConfig,
    MemmapShardDataset,
    PreludeCoreCodaLM,
    TrainConfig,
    TransformerBlock,
    find_latest_checkpoint,
    load_training_checkpoint,
    load_yaml_config,
    save_training_checkpoint,
)
from looped_tf.optim import build_optimizer
from looped_tf.sampling import sample_depth_distributed
from looped_tf.train_step import tbptt_forward_and_loss


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _small_config(*, with_upgrades: bool = False) -> LoopedTransformerConfig:
    return LoopedTransformerConfig(
        vocab_size=96 if with_upgrades else 256,
        d_model=48 if with_upgrades else 64,
        n_heads=4,
        n_kv_heads=2,
        mlp_hidden_dim=80 if with_upgrades else 176,
        prelude_layers=1,
        core_layers=2,
        coda_layers=1,
        max_seq_len=32 if with_upgrades else 64,
        r_min=2,
        r_max=12,
        r_mean=6.0,
        r_sigma=0.5,
        default_r=6,
        k_bptt=4,
        aux_depth_loss_weight=0.1,
        use_qk_norm=with_upgrades,
        use_gated_attn=with_upgrades,
        use_mtp=with_upgrades,
    )


def _write_synthetic_shards(data_dir: Path, vocab_size: int = 256) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(123)
    arr = rng.integers(0, vocab_size, size=4096, dtype=np.uint16)
    arr.tofile(data_dir / "train_0000.bin")
    meta = {
        "dtype": "uint16",
        "vocab_size": vocab_size,
        "eos_id": vocab_size - 1,
        "train_shards": [{"file": "train_0000.bin", "num_tokens": int(arr.size)}],
        "val_shards": [],
        "total_train_tokens": int(arr.size),
        "total_val_tokens": 0,
    }
    (data_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")


def _make_scheduler(opt: torch.optim.Optimizer, total_steps: int = 10) -> torch.optim.lr_scheduler.LambdaLR:
    def _lam(step: int) -> float:
        if step < 2:
            return float(step + 1) / 2.0
        prog = min(1.0, max(0.0, float(step - 2) / max(1, total_steps - 2)))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    return torch.optim.lr_scheduler.LambdaLR(opt, _lam)


def _deterministic_global_batch(step: int, cfg: LoopedTransformerConfig, global_bsz: int = 6):
    g = torch.Generator().manual_seed(1000 + step)
    x = torch.randint(0, cfg.vocab_size, (global_bsz, 16), generator=g)
    y = torch.randint(0, cfg.vocab_size, (global_bsz, 16), generator=g)
    s0 = torch.randn(global_bsz, 16, cfg.d_model, generator=g)
    return x, y, s0


def _build_fsdp_model_and_opt(
    seed: int,
    cfg: LoopedTransformerConfig,
    optimizer_name: str,
    device: torch.device,
) -> tuple[FSDP, torch.optim.Optimizer]:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    base = PreludeCoreCodaLM(cfg).to(device=device).float().train()
    orig_shapes = {n: tuple(p.shape) for n, p in base.named_parameters()}
    fsdp_kwargs: dict[str, Any] = {
        "auto_wrap_policy": ModuleWrapPolicy({TransformerBlock}),
        "use_orig_params": True,
    }
    if device.type == "cuda":
        fsdp_kwargs["device_id"] = device
    fsdp_model = FSDP(base, **fsdp_kwargs)
    lr = 2.0e-2 if optimizer_name == "muon" else 2.0e-3
    opt = build_optimizer(
        fsdp_model,
        TrainConfig(optimizer=optimizer_name, lr=lr, weight_decay=0.1),
        orig_shapes=orig_shapes,
    )
    return fsdp_model, opt


def _run_fsdp_deterministic_steps(
    model: FSDP,
    opt: torch.optim.Optimizer,
    cfg: LoopedTransformerConfig,
    steps: range,
    *,
    rank: int,
    world_size: int,
    device: torch.device,
    global_bsz: int = 6,
    sched: torch.optim.lr_scheduler.LRScheduler | None = None,
) -> list[float]:
    losses: list[float] = []
    local_bsz = global_bsz // world_size
    for st in steps:
        x, y, s0 = _deterministic_global_batch(st, cfg, global_bsz=global_bsz)
        sl = slice(rank * local_bsz, (rank + 1) * local_bsz)
        opt.zero_grad(set_to_none=True)
        out = tbptt_forward_and_loss(
            model,
            x[sl].to(device),
            y[sl].to(device),
            cfg,
            num_steps=4,
            aux_step_idx=1,
            k_bptt=4,
            init_state=s0[sl].to(device),
        )
        out.loss.backward()
        model.clip_grad_norm_(1.0)
        opt.step()
        if sched is not None:
            sched.step()
        loss_t = out.loss.detach().float().cpu().clone()
        dist.all_reduce(loss_t, op=dist.ReduceOp.SUM)
        loss_t.div_(world_size)
        losses.append(float(loss_t.item()))
    return losses


def _fsdp_resume_body(
    rank: int,
    world_size: int,
    optimizer_name: str,
    ckpt_root_str: str,
    out_file: str,
    device: torch.device,
) -> None:
    cfg = _small_config(with_upgrades=True)
    ckpt_root = Path(ckpt_root_str)

    # Reference 4-step run.
    m_ref, o_ref = _build_fsdp_model_and_opt(7, cfg, optimizer_name, device)
    s_ref = _make_scheduler(o_ref, total_steps=6)
    ref_losses = _run_fsdp_deterministic_steps(
        m_ref, o_ref, cfg, range(4), rank=rank, world_size=world_size, device=device, sched=s_ref
    )
    del m_ref, o_ref, s_ref

    # Save after 2 steps, tear down, recreate with a different seed, load, run steps 2..3.
    m_run, o_run = _build_fsdp_model_and_opt(7, cfg, optimizer_name, device)
    s_run = _make_scheduler(o_run, total_steps=6)
    _run_fsdp_deterministic_steps(
        m_run, o_run, cfg, range(2), rank=rank, world_size=world_size, device=device, sched=s_run
    )
    ckpt_dir = save_training_checkpoint(
        checkpoint_root=ckpt_root,
        step=2,
        model=m_run,
        optimizer=o_run,
        scheduler=s_run,
        keep_last_n=3,
    )
    del m_run, o_run, s_run

    m_res, o_res = _build_fsdp_model_and_opt(5555, cfg, optimizer_name, device)
    s_res = _make_scheduler(o_res, total_steps=6)
    loaded_step = load_training_checkpoint(
        checkpoint_path=ckpt_root,
        model=m_res,
        optimizer=o_res,
        scheduler=s_res,
    )
    res_losses = _run_fsdp_deterministic_steps(
        m_res, o_res, cfg, range(2, 4), rank=rank, world_size=world_size, device=device, sched=s_res
    )
    del m_res, o_res, s_res

    nomom_losses: list[float] | None = None
    if optimizer_name == "muon":
        # Sensitivity control: zero Muon momentum after load to prove momentum restoration matters.
        m_ctl, o_ctl = _build_fsdp_model_and_opt(5555, cfg, optimizer_name, device)
        s_ctl = _make_scheduler(o_ctl, total_steps=6)
        load_training_checkpoint(ckpt_root, model=m_ctl, optimizer=o_ctl, scheduler=s_ctl)
        for g in o_ctl.param_groups:
            if g.get("is_muon"):
                for p in g["params"]:
                    if "momentum_buffer" in o_ctl.state.get(p, {}):
                        o_ctl.state[p]["momentum_buffer"].zero_()
        nomom_losses = _run_fsdp_deterministic_steps(
            m_ctl, o_ctl, cfg, range(2, 4), rank=rank, world_size=world_size, device=device, sched=s_ctl
        )
        del m_ctl, o_ctl, s_ctl

    if rank == 0:
        torch.save(
            {
                "ckpt_dir": str(ckpt_dir),
                "loaded_step": loaded_step,
                "ref_losses": ref_losses,
                "res_losses": res_losses,
                "nomom_losses": nomom_losses,
            },
            out_file,
        )


def _fsdp_resume_worker(
    rank: int,
    world_size: int,
    port: int,
    optimizer_name: str,
    ckpt_root_str: str,
    out_file: str,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    try:
        _fsdp_resume_body(rank, world_size, optimizer_name, ckpt_root_str, out_file, device)
        dist.barrier()
    finally:
        # Drop FSDP ProcessGroup refs before destroy_process_group() so pt_gloo_runloop joins cleanly.
        gc.collect()
        dist.destroy_process_group()
        gc.collect()


def _fsdp_reshard_body(
    rank: int,
    world_size: int,
    phase: str,
    optimizer_name: str,
    ckpt_root_str: str,
    out_file: str,
    device: torch.device,
) -> None:
    cfg = _small_config(with_upgrades=True)
    ckpt_root = Path(ckpt_root_str)
    if phase == "ref":
        m, opt = _build_fsdp_model_and_opt(7, cfg, optimizer_name, device)
        losses = _run_fsdp_deterministic_steps(
            m, opt, cfg, range(4), rank=rank, world_size=world_size, device=device
        )
        res: dict[str, Any] = {"losses": losses}
    elif phase == "save":
        m, opt = _build_fsdp_model_and_opt(7, cfg, optimizer_name, device)
        losses = _run_fsdp_deterministic_steps(
            m, opt, cfg, range(2), rank=rank, world_size=world_size, device=device
        )
        save_training_checkpoint(ckpt_root, step=2, model=m, optimizer=opt, keep_last_n=3)
        res = {"losses": losses}
    elif phase == "load":
        m, opt = _build_fsdp_model_and_opt(999, cfg, optimizer_name, device)
        loaded_step = load_training_checkpoint(ckpt_root, model=m, optimizer=opt)
        losses = _run_fsdp_deterministic_steps(
            m, opt, cfg, range(2, 4), rank=rank, world_size=world_size, device=device
        )
        res = {"step": loaded_step, "losses": losses}
    else:
        raise ValueError(f"Unknown phase: {phase!r}")
    if rank == 0:
        torch.save(res, out_file)


def _fsdp_reshard_worker(
    rank: int,
    world_size: int,
    port: int,
    phase: str,
    optimizer_name: str,
    ckpt_root_str: str,
    out_file: str,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    try:
        _fsdp_reshard_body(rank, world_size, phase, optimizer_name, ckpt_root_str, out_file, device)
        dist.barrier()
    finally:
        # Drop FSDP ProcessGroup refs before destroy_process_group() so pt_gloo_runloop joins cleanly.
        gc.collect()
        dist.destroy_process_group()
        gc.collect()


def _spawn_reshard_phase(
    world_size: int,
    phase: str,
    optimizer_name: str,
    ckpt_root: Path,
    out_file: Path,
) -> dict[str, Any]:
    port = _find_free_port()
    mp.spawn(
        _fsdp_reshard_worker,
        args=(world_size, port, phase, optimizer_name, str(ckpt_root), str(out_file)),
        nprocs=world_size,
        join=True,
    )
    return torch.load(out_file, map_location="cpu", weights_only=True)


@pytest.mark.parametrize("dtype_name,tol", [("float32", 1.0e-5), ("bfloat16", 1.0e-3)])
def test_checkpoint_resume_exact_fp32_and_bf16(
    tmp_path: Path, dtype_name: str, tol: float
) -> None:
    if dtype_name == "bfloat16":
        if not torch.cuda.is_available():
            pytest.skip("CUDA required for bfloat16 checkpoint resume parity")
        device = torch.device("cuda")
        dtype = torch.bfloat16
    else:
        device = torch.device("cpu")
        dtype = torch.float32

    data_dir = tmp_path / "data"
    ckpt_root = tmp_path / f"ckpts_{dtype_name}"
    _write_synthetic_shards(data_dir)
    cfg = _small_config()

    def _build_state(seed: int):
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        model = PreludeCoreCodaLM(cfg).to(device=device, dtype=dtype).train()
        opt = torch.optim.AdamW(model.parameters(), lr=1.0e-3, weight_decay=0.01)
        sched = _make_scheduler(opt, total_steps=6)
        loader = MemmapShardDataset(
            data_dir, split="train", batch_size=2, seq_len=16, rank=0, world_size=1, pin_memory=False
        )
        depth_gen = torch.Generator().manual_seed(seed + 777)
        return model, opt, sched, loader, depth_gen

    def _run_step(model, opt, sched, loader, depth_gen):
        x, y = loader.next_batch(device=device)
        r, aux_j = sample_depth_distributed(cfg, generator=depth_gen, device=device)
        opt.zero_grad(set_to_none=True)
        out = tbptt_forward_and_loss(
            model, x, y, cfg, num_steps=r, aux_step_idx=aux_j, k_bptt=cfg.k_bptt
        )
        out.loss.backward()
        opt.step()
        sched.step()
        return (r, aux_j), float(out.loss.item())

    # Uninterrupted 6-step run.
    m_ref, o_ref, s_ref, l_ref, dg_ref = _build_state(seed=42)
    ref_depths = []
    ref_losses = []
    for _ in range(6):
        d, loss_val = _run_step(m_ref, o_ref, s_ref, l_ref, dg_ref)
        ref_depths.append(d)
        ref_losses.append(loss_val)
    ref_sd = {k: v.detach().cpu().clone() for k, v in m_ref.state_dict().items()}

    # Interrupted run: steps 1..3 -> save -> tear down -> recreate -> load -> steps 4..6.
    m_run, o_run, s_run, l_run, dg_run = _build_state(seed=42)
    run_depths = []
    for _ in range(3):
        d, _ = _run_step(m_run, o_run, s_run, l_run, dg_run)
        run_depths.append(d)

    ckpt_dir = save_training_checkpoint(
        checkpoint_root=ckpt_root,
        step=3,
        model=m_run,
        optimizer=o_run,
        scheduler=s_run,
        dataloader=l_run,
        extra_generators={"depth_gen": dg_run},
        keep_last_n=3,
    )
    assert ckpt_dir.is_dir()
    del m_run, o_run, s_run, l_run, dg_run

    # Recreate with a deliberately DIFFERENT seed before loading checkpoint.
    m_res, o_res, s_res, l_res, dg_res = _build_state(seed=9999)
    loaded_step = load_training_checkpoint(
        checkpoint_path=ckpt_root,
        model=m_res,
        optimizer=o_res,
        scheduler=s_res,
        dataloader=l_res,
        extra_generators={"depth_gen": dg_res},
    )
    assert loaded_step == 3

    res_losses = []
    for _ in range(3):
        d, loss_val = _run_step(m_res, o_res, s_res, l_res, dg_res)
        run_depths.append(d)
        res_losses.append(loss_val)

    assert run_depths == ref_depths, f"Depth sequence desynced: {run_depths} != {ref_depths}"
    loss_diff = abs(res_losses[-1] - ref_losses[-1])
    assert loss_diff <= tol, (
        f"Step-6 loss mismatch ({dtype_name}): ref={ref_losses[-1]:.8f}, "
        f"res={res_losses[-1]:.8f}, diff={loss_diff:.3e} > {tol}"
    )

    for name, ref_t in ref_sd.items():
        res_t = m_res.state_dict()[name].detach().cpu()
        max_diff = float((ref_t.float() - res_t.float()).abs().max().item())
        assert max_diff <= tol, f"Param {name} ({dtype_name}) diff={max_diff:.3e} > {tol}"


@pytest.mark.parametrize("optimizer_name", ["adamw", "muon"])
def test_fsdp_dcp_checkpoint_resume(tmp_path: Path, optimizer_name: str) -> None:
    """Real multi-rank FSDP + DCP checkpoint resume for both AdamW and HybridMuonAdamW.

    Under `torchrun` (`WORLD_SIZE > 1`), runs directly on NCCL across the launched ranks.
    Under normal `pytest` (`WORLD_SIZE == 1`), spawns 2 real gloo processes (sharing GPU 0)
    so FSDP sharding + mixed Muon/AdamW state keys are genuinely exercised.
    """
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for FSDP")
    env_world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if env_world_size > 1:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = env_world_size
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
        created_pg = False
        if not dist.is_initialized():
            dist.init_process_group(backend="nccl", init_method="env://")
            created_pg = True
        try:
            root_holder = [str(tmp_path) if rank == 0 else ""]
            dist.broadcast_object_list(root_holder, src=0)
            shared_root = Path(root_holder[0])
            ckpt_root = shared_root / f"fsdp_ckpts_{optimizer_name}"
            cfg = _small_config(with_upgrades=True)
            global_bsz = world_size * 2

            m_ref, o_ref = _build_fsdp_model_and_opt(7, cfg, optimizer_name, device)
            s_ref = _make_scheduler(o_ref, total_steps=6)
            ref_losses = _run_fsdp_deterministic_steps(
                m_ref, o_ref, cfg, range(4), rank=rank, world_size=world_size,
                device=device, global_bsz=global_bsz, sched=s_ref,
            )
            del m_ref, o_ref, s_ref

            m_run, o_run = _build_fsdp_model_and_opt(7, cfg, optimizer_name, device)
            s_run = _make_scheduler(o_run, total_steps=6)
            _run_fsdp_deterministic_steps(
                m_run, o_run, cfg, range(2), rank=rank, world_size=world_size,
                device=device, global_bsz=global_bsz, sched=s_run,
            )
            save_training_checkpoint(
                ckpt_root, step=2, model=m_run, optimizer=o_run, scheduler=s_run, keep_last_n=3
            )
            assert (ckpt_root / "step_00000002" / "dcp" / ".metadata").is_file()
            del m_run, o_run, s_run

            m_res, o_res = _build_fsdp_model_and_opt(5555, cfg, optimizer_name, device)
            s_res = _make_scheduler(o_res, total_steps=6)
            assert load_training_checkpoint(ckpt_root, model=m_res, optimizer=o_res, scheduler=s_res) == 2
            res_losses = _run_fsdp_deterministic_steps(
                m_res, o_res, cfg, range(2, 4), rank=rank, world_size=world_size,
                device=device, global_bsz=global_bsz, sched=s_res,
            )
            for idx, (l_ref, l_res) in enumerate(zip(ref_losses[2:], res_losses), start=2):
                assert abs(l_ref - l_res) <= 1.0e-5, (
                    f"FSDP DCP ({optimizer_name}) step {idx} mismatch: ref={l_ref:.8f}, res={l_res:.8f}"
                )
            del m_res, o_res, s_res
            dist.barrier()
        finally:
            gc.collect()
            if created_pg and dist.is_initialized():
                dist.destroy_process_group()
                gc.collect()
        return

    ckpt_root = tmp_path / f"fsdp_ckpts_{optimizer_name}"
    out_file = tmp_path / f"fsdp_resume_{optimizer_name}.pt"
    port = _find_free_port()
    mp.spawn(
        _fsdp_resume_worker,
        args=(2, port, optimizer_name, str(ckpt_root), str(out_file)),
        nprocs=2,
        join=True,
    )

    res = torch.load(out_file, map_location="cpu", weights_only=True)
    ckpt_dir = Path(res["ckpt_dir"])
    assert (ckpt_dir / "dcp" / ".metadata").is_file()
    assert res["loaded_step"] == 2

    # Every .pt artifact in the DCP checkpoint must load cleanly with weights_only=True.
    for pt_file in sorted(ckpt_dir.glob("*.pt")):
        torch.load(pt_file, map_location="cpu", weights_only=True)

    ref_losses = res["ref_losses"]
    res_losses = res["res_losses"]
    for idx, (l_ref, l_res) in enumerate(zip(ref_losses[2:], res_losses), start=2):
        assert abs(l_ref - l_res) <= 1.0e-5, (
            f"2-rank FSDP DCP ({optimizer_name}) step {idx} mismatch: ref={l_ref:.8f}, res={l_res:.8f}"
        )

    if optimizer_name == "muon":
        nomom_losses = res["nomom_losses"]
        assert abs(nomom_losses[-1] - ref_losses[-1]) > 1.0e-3, (
            f"Expected zeroing Muon momentum to perturb step-4 loss, got "
            f"ref={ref_losses[-1]:.6f}, nomom={nomom_losses[-1]:.6f}"
        )


@pytest.mark.parametrize("optimizer_name", ["muon", "adamw"])
def test_fsdp_dcp_world_size_reshard_2_to_3_and_1(tmp_path: Path, optimizer_name: str) -> None:
    """Save FSDP+DCP checkpoint on 2 ranks, then load cleanly on 3 ranks, 1 rank, and non-dist."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for FSDP")
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        pytest.skip("Spawns its own 2/3/1-rank process groups; skip when launched under torchrun")

    ckpt_root = tmp_path / f"reshard_{optimizer_name}"
    ref = _spawn_reshard_phase(2, "ref", optimizer_name, ckpt_root, tmp_path / f"ref_{optimizer_name}.pt")
    save = _spawn_reshard_phase(2, "save", optimizer_name, ckpt_root, tmp_path / f"save_{optimizer_name}.pt")
    assert len(save["losses"]) == 2
    assert (ckpt_root / "step_00000002" / "dcp" / ".metadata").is_file()

    for load_ws in (2, 3, 1):
        loaded = _spawn_reshard_phase(
            load_ws, "load", optimizer_name, ckpt_root, tmp_path / f"load_{optimizer_name}_{load_ws}.pt"
        )
        assert loaded["step"] == 2
        for idx, (l_ref, l_res) in enumerate(zip(ref["losses"][2:], loaded["losses"]), start=2):
            assert abs(l_ref - l_res) <= 2.0e-4, (
                f"FSDP DCP ({optimizer_name}) 2->{load_ws} step {idx} mismatch: "
                f"ref={l_ref:.8f}, res={l_res:.8f}"
            )

    # Also verify non-distributed single-device load (`no_dist=True`) of the 2-rank DCP checkpoint.
    device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    cfg = _small_config(with_upgrades=True)
    torch.manual_seed(999)
    m_single = PreludeCoreCodaLM(cfg).to(device=device).float().train()
    lr = 2.0e-2 if optimizer_name == "muon" else 2.0e-3
    o_single = build_optimizer(
        m_single,
        TrainConfig(optimizer=optimizer_name, lr=lr, weight_decay=0.1),
    )
    assert load_training_checkpoint(ckpt_root, model=m_single, optimizer=o_single) == 2
    assert len(o_single.state) > 0
    x, y, s0 = _deterministic_global_batch(2, cfg, global_bsz=6)
    with torch.no_grad():
        out = tbptt_forward_and_loss(
            m_single, x.to(device), y.to(device), cfg, num_steps=4, aux_step_idx=1, k_bptt=4, init_state=s0.to(device)
        )
    assert abs(float(out.loss.item()) - ref["losses"][2]) <= 2.0e-4


def test_rolling_checkpoint_retention(tmp_path: Path) -> None:
    cfg = _small_config()
    model = PreludeCoreCodaLM(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ckpt_root = tmp_path / "rolling"

    for step in (1, 2, 3, 4, 5):
        save_training_checkpoint(
            checkpoint_root=ckpt_root,
            step=step,
            model=model,
            optimizer=opt,
            keep_last_n=3,
        )

    remaining = sorted(p.name for p in ckpt_root.iterdir() if p.is_dir() and p.name.startswith("step_"))
    assert remaining == ["step_00000003", "step_00000004", "step_00000005"]
    latest = find_latest_checkpoint(ckpt_root)
    assert latest is not None and latest.name == "step_00000005"


def test_rollback_checkpoint_retention_and_corrupt_latest(tmp_path: Path) -> None:
    """Rolling back to an earlier step must evict superseded future checkpoints, not active ancestors."""
    cfg = _small_config()
    model = PreludeCoreCodaLM(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ckpt_root = tmp_path / "rollback"

    def _step_dirs() -> list[str]:
        return sorted(p.name for p in ckpt_root.iterdir() if p.is_dir() and p.name.startswith("step_"))

    for step in (100, 200, 300):
        save_training_checkpoint(ckpt_root, step=step, model=model, optimizer=opt, keep_last_n=3)
    assert _step_dirs() == ["step_00000100", "step_00000200", "step_00000300"]

    # Operator rolls back to step_100 and resumes saving at 125 -> evicts 300, preserves 100 & 125.
    save_training_checkpoint(ckpt_root, step=125, model=model, optimizer=opt, keep_last_n=3)
    assert _step_dirs() == ["step_00000100", "step_00000125", "step_00000200"]

    # Even if latest.txt is corrupted while step_200 still sits on disk, fallback picks step_125.
    (ckpt_root / "latest.txt").write_text("garbage\n", encoding="utf-8")
    latest_after_125 = find_latest_checkpoint(ckpt_root)
    assert latest_after_125 is not None and latest_after_125.name == "step_00000125"

    # Next save at 150 evicts remaining superseded future step_200, preserving 100, 125, 150.
    save_training_checkpoint(ckpt_root, step=150, model=model, optimizer=opt, keep_last_n=3)
    assert _step_dirs() == ["step_00000100", "step_00000125", "step_00000150"]
    (ckpt_root / "latest.txt").write_text("garbage\n", encoding="utf-8")
    latest_after_150 = find_latest_checkpoint(ckpt_root)
    assert latest_after_150 is not None and latest_after_150.name == "step_00000150"

    # Once past superseded checkpoints, normal oldest-first eviction resumes.
    save_training_checkpoint(ckpt_root, step=175, model=model, optimizer=opt, keep_last_n=3)
    assert _step_dirs() == ["step_00000125", "step_00000150", "step_00000175"]


def test_checkpoint_files_load_with_weights_only_true_and_rng_parity(tmp_path: Path) -> None:
    """All persisted .pt files load under weights_only=True and restore exact Python/NumPy/Torch RNG."""
    ckpt_src = (Path(__file__).resolve().parent.parent / "src" / "looped_tf" / "checkpoint.py").read_text(
        encoding="utf-8"
    )
    assert "weights_only=False" not in ckpt_src

    cfg = _small_config()
    model = PreludeCoreCodaLM(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sched = _make_scheduler(opt, total_steps=6)
    data_dir = tmp_path / "data"
    _write_synthetic_shards(data_dir)
    loader = MemmapShardDataset(
        data_dir, split="train", batch_size=2, seq_len=16, rank=0, world_size=1, pin_memory=False
    )
    extra_gen = torch.Generator().manual_seed(31415)

    random.seed(1234)
    np.random.seed(5678)
    torch.manual_seed(9012)
    # Advance each RNG once before saving.
    _ = random.random(), np.random.rand(), torch.rand(2)

    ckpt_dir = save_training_checkpoint(
        tmp_path / "wo_ckpts",
        step=4,
        model=model,
        optimizer=opt,
        scheduler=sched,
        dataloader=loader,
        extra_generators={"depth_gen": extra_gen},
        keep_last_n=2,
    )

    for fname in ("trainer_state.pt", "model_optim.pt", "rank_0_state.pt"):
        loaded = torch.load(ckpt_dir / fname, map_location="cpu", weights_only=True)
        assert isinstance(loaded, dict)

    expected_py = [random.random() for _ in range(5)]
    expected_np = np.random.rand(5).tolist()
    expected_th = torch.rand(5).tolist()
    expected_gen = torch.rand(5, generator=extra_gen).tolist()

    # Scramble all RNGs, then reload and verify bit-exact restoration.
    random.seed(99999)
    np.random.seed(88888)
    torch.manual_seed(77777)
    extra_gen_res = torch.Generator().manual_seed(11111)

    m2 = PreludeCoreCodaLM(cfg)
    o2 = torch.optim.AdamW(m2.parameters(), lr=1e-3)
    s2 = _make_scheduler(o2, total_steps=6)
    l2 = MemmapShardDataset(
        data_dir, split="train", batch_size=2, seq_len=16, rank=0, world_size=1, pin_memory=False
    )
    assert load_training_checkpoint(
        ckpt_dir, model=m2, optimizer=o2, scheduler=s2, dataloader=l2, extra_generators={"depth_gen": extra_gen_res}
    ) == 4

    assert [random.random() for _ in range(5)] == expected_py
    assert np.random.rand(5).tolist() == expected_np
    assert torch.rand(5).tolist() == expected_th
    assert torch.rand(5, generator=extra_gen_res).tolist() == expected_gen


def test_pilot_150m_config_valid() -> None:
    cfg_path = Path(__file__).resolve().parent.parent / "configs" / "pilot_150m.yaml"
    model_cfg, train_cfg = load_yaml_config(cfg_path)
    assert train_cfg.compile_model is True
    assert train_cfg.activation_checkpointing is True
    assert train_cfg.distributed_strategy == "fsdp"
    assert model_cfg.k_bptt == 8
    assert model_cfg.r_mean == 16.0
    assert model_cfg.d_model == 768
    assert model_cfg.prelude_layers == 2
    assert model_cfg.core_layers == 6
    assert model_cfg.coda_layers == 2

    # On `meta` device all tensors share data_ptr()==0, so unique_only=False gives exact count
    # when tie_word_embeddings is False.
    assert model_cfg.tie_word_embeddings is False
    with torch.device("meta"):
        meta_model = PreludeCoreCodaLM(model_cfg)
    n_params = meta_model.num_parameters(unique_only=False)
    assert 140_000_000 <= n_params <= 165_000_000, f"Unexpected pilot_150m param count: {n_params:,}"
