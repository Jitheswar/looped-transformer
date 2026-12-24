"""Stage 4 Gate: Resumable DCP/single-device checkpoint parity, RNG sync, retention, and pilot config."""

from __future__ import annotations

import json
import math
import os
import socket
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp.wrap import ModuleWrapPolicy

from looped_tf import (
    LoopedTransformerConfig,
    MemmapShardDataset,
    PreludeCoreCodaLM,
    TransformerBlock,
    find_latest_checkpoint,
    load_training_checkpoint,
    load_yaml_config,
    save_training_checkpoint,
)
from looped_tf.sampling import sample_depth_distributed
from looped_tf.train_step import tbptt_forward_and_loss


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _small_config() -> LoopedTransformerConfig:
    return LoopedTransformerConfig(
        vocab_size=256,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        mlp_hidden_dim=176,
        prelude_layers=1,
        core_layers=2,
        coda_layers=1,
        max_seq_len=64,
        r_min=2,
        r_max=12,
        r_mean=6.0,
        r_sigma=0.5,
        default_r=6,
        k_bptt=4,
        aux_depth_loss_weight=0.1,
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


def test_fsdp_dcp_checkpoint_resume(tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for FSDP DCP checkpoint resume test")

    env_world_size = int(os.environ.get("WORLD_SIZE", "1"))
    created_pg = False
    if env_world_size > 1:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = env_world_size
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
        if not dist.is_initialized():
            dist.init_process_group(backend="nccl", init_method="env://")
            created_pg = True
        root_holder = [str(tmp_path) if rank == 0 else ""]
        dist.broadcast_object_list(root_holder, src=0)
        shared_root = Path(root_holder[0])
        data_dir = shared_root / "data"
        ckpt_root = shared_root / "fsdp_ckpts"
        if rank == 0:
            _write_synthetic_shards(data_dir)
        dist.barrier()
    else:
        rank = 0
        world_size = 1
        device = torch.device("cuda", 0)
        torch.cuda.set_device(device)
        data_dir = tmp_path / "data"
        ckpt_root = tmp_path / "fsdp_ckpts"
        _write_synthetic_shards(data_dir)
        port = _find_free_port()
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(port)
        dist.init_process_group(backend="gloo", rank=0, world_size=1)
        created_pg = True

    try:
        cfg = _small_config()

        def _build(seed: int):
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            base = PreludeCoreCodaLM(cfg).to(device=device).float().train()
            fsdp = FSDP(
                base,
                auto_wrap_policy=ModuleWrapPolicy({TransformerBlock}),
                device_id=device,
                use_orig_params=True,
            )
            opt = torch.optim.AdamW(fsdp.parameters(), lr=1.0e-3, weight_decay=0.01)
            sched = _make_scheduler(opt, total_steps=6)
            loader = MemmapShardDataset(
                data_dir,
                split="train",
                batch_size=2,
                seq_len=16,
                rank=rank,
                world_size=world_size,
                pin_memory=False,
            )
            depth_gen = torch.Generator().manual_seed(seed + 777)
            return fsdp, opt, sched, loader, depth_gen

        def _step(model, opt, sched, loader, depth_gen):
            x, y = loader.next_batch(device=device)
            r, aux_j = sample_depth_distributed(cfg, generator=depth_gen, device=device)
            opt.zero_grad(set_to_none=True)
            out = tbptt_forward_and_loss(
                model, x, y, cfg, num_steps=r, aux_step_idx=aux_j, k_bptt=cfg.k_bptt
            )
            out.loss.backward()
            model.clip_grad_norm_(1.0)
            opt.step()
            sched.step()
            return (r, aux_j), float(out.loss.item())

        # Reference 6-step run.
        m_ref, o_ref, s_ref, l_ref, dg_ref = _build(seed=7)
        ref_depths = []
        ref_losses = []
        for _ in range(6):
            d, lv = _step(m_ref, o_ref, s_ref, l_ref, dg_ref)
            ref_depths.append(d)
            ref_losses.append(lv)
        ref_loss6 = ref_losses[-1]
        ref_sd = {k: v.detach().cpu().clone() for k, v in m_ref.state_dict().items()}
        del m_ref, o_ref, s_ref, l_ref, dg_ref

        # Interrupted run: 3 steps -> DCP save -> tear down -> recreate -> DCP load -> 3 steps.
        m_run, o_run, s_run, l_run, dg_run = _build(seed=7)
        run_depths = []
        for _ in range(3):
            d, _ = _step(m_run, o_run, s_run, l_run, dg_run)
            run_depths.append(d)

        save_training_checkpoint(
            checkpoint_root=ckpt_root,
            step=3,
            model=m_run,
            optimizer=o_run,
            scheduler=s_run,
            dataloader=l_run,
            extra_generators={"depth_gen": dg_run},
            keep_last_n=3,
        )
        assert (ckpt_root / "step_00000003" / "dcp").is_dir()
        del m_run, o_run, s_run, l_run, dg_run

        m_res, o_res, s_res, l_res, dg_res = _build(seed=5555)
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
            d, lv = _step(m_res, o_res, s_res, l_res, dg_res)
            run_depths.append(d)
            res_losses.append(lv)

        assert run_depths == ref_depths, f"Depth desync: {run_depths} != {ref_depths}"
        assert abs(ref_loss6 - res_losses[-1]) <= 1.0e-5, (
            f"FSDP DCP resume loss mismatch: ref={ref_loss6:.8f}, res={res_losses[-1]:.8f}"
        )
        for name, ref_t in ref_sd.items():
            res_t = m_res.state_dict()[name].detach().cpu()
            max_diff = float((ref_t.float() - res_t.float()).abs().max().item())
            assert max_diff <= 1.0e-5, f"FSDP DCP param {name} diff={max_diff:.3e} > 1e-5"
    finally:
        if created_pg and dist.is_initialized():
            dist.destroy_process_group()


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
