"""Gate 5: Distributed rank-0 depth broadcast, 1-vs-2-rank DDP determinism, and safetensors contract."""

from __future__ import annotations

import json
import os
import socket
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

from looped_tf import LoopedTransformerConfig, PreludeCoreCodaLM
from looped_tf.sampling import sample_depth_distributed
from looped_tf.train_step import tbptt_forward_and_loss


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _small_config(aux_weight: float = 0.1) -> LoopedTransformerConfig:
    return LoopedTransformerConfig(
        vocab_size=128,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        mlp_hidden_dim=176,
        prelude_layers=1,
        core_layers=2,
        coda_layers=1,
        max_seq_len=32,
        r_min=1,
        r_max=16,
        r_mean=6.0,
        r_sigma=0.5,
        default_r=6,
        k_bptt=4,
        aux_depth_loss_weight=aux_weight,
        kv_cache_mode="recycled",
    )


def _broadcast_worker(rank: int, world_size: int, port: int, results: list) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        cfg = _small_config(aux_weight=0.1)
        # Deliberately distinct local RNG seeds per rank.
        gen = torch.Generator().manual_seed(1000 + rank * 999)
        drawn = [sample_depth_distributed(cfg, generator=gen) for _ in range(20)]
        results.append((rank, drawn))
    finally:
        dist.destroy_process_group()


def test_rank0_depth_broadcast_consistency() -> None:
    port = _find_free_port()
    ctx = mp.get_context("spawn")
    mgr = ctx.Manager()
    results = mgr.list()

    mp.spawn(_broadcast_worker, args=(2, port, results), nprocs=2, join=True)
    by_rank = dict(results)
    assert len(by_rank) == 2
    assert by_rank[0] == by_rank[1], f"Rank mismatch: {by_rank[0]} != {by_rank[1]}"

    # Compare directly against standalone rank-0 RNG sequence.
    cfg = _small_config(aux_weight=0.1)
    ref_gen = torch.Generator().manual_seed(1000)
    expected = [sample_depth_distributed(cfg, generator=ref_gen) for _ in range(20)]
    assert by_rank[0] == expected


def _ddp_worker(
    rank: int,
    world_size: int,
    port: int,
    init_state_dict: dict[str, torch.Tensor],
    global_ids: torch.Tensor,
    global_labels: torch.Tensor,
    global_s0: torch.Tensor,
    out_file: str,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        cfg = _small_config(aux_weight=0.1)
        base_model = PreludeCoreCodaLM(cfg).float()
        base_model.load_state_dict(init_state_dict, strict=True)
        model = DDP(base_model)
        opt = torch.optim.SGD(model.parameters(), lr=0.05)
        depth_gen = torch.Generator().manual_seed(4242 + rank * 123)

        local_bsz = global_ids.shape[0] // world_size
        sl = slice(rank * local_bsz, (rank + 1) * local_bsz)
        x_local = global_ids[sl]
        y_local = global_labels[sl]
        s0_local = global_s0[sl]

        losses: list[float] = []
        for _ in range(3):
            r, aux_j = sample_depth_distributed(cfg, generator=depth_gen)
            opt.zero_grad(set_to_none=True)
            out = tbptt_forward_and_loss(
                model=model.module,
                input_ids=x_local,
                labels=y_local,
                config=cfg,
                num_steps=r,
                aux_step_idx=aux_j,
                k_bptt=cfg.k_bptt,
                init_state=s0_local,
            )
            out.loss.backward()
            # Trigger DDP gradient all-reduce on base_model parameters.
            for p in model.module.parameters():
                if p.grad is not None:
                    dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                    p.grad.div_(world_size)
            opt.step()

            loss_mean = out.loss.detach().clone()
            dist.all_reduce(loss_mean, op=dist.ReduceOp.SUM)
            loss_mean.div_(world_size)
            losses.append(float(loss_mean.item()))

        if rank == 0:
            final_sd = {k: v.detach().cpu().clone() for k, v in model.module.state_dict().items()}
            torch.save((losses, final_sd), out_file)
    finally:
        dist.destroy_process_group()


def test_single_vs_multi_rank_ddp_loss_determinism(tmp_path: Path) -> None:
    torch.manual_seed(7)
    cfg = _small_config(aux_weight=0.1)
    ref_model = PreludeCoreCodaLM(cfg).float()
    init_sd = {k: v.detach().cpu().clone() for k, v in ref_model.state_dict().items()}

    global_ids = torch.randint(0, cfg.vocab_size, (4, 16))
    global_labels = torch.randint(0, cfg.vocab_size, (4, 16))
    with torch.no_grad():
        e_ref = ref_model.run_prelude(global_ids)
        s_gen = torch.Generator().manual_seed(555)
        global_s0 = ref_model.init_recurrent_state(e_ref, generator=s_gen)

    # Single-rank reference run.
    opt_ref = torch.optim.SGD(ref_model.parameters(), lr=0.05)
    depth_gen_ref = torch.Generator().manual_seed(4242)
    ref_losses: list[float] = []
    for _ in range(3):
        r, aux_j = sample_depth_distributed(cfg, generator=depth_gen_ref)
        opt_ref.zero_grad(set_to_none=True)
        out = tbptt_forward_and_loss(
            model=ref_model,
            input_ids=global_ids,
            labels=global_labels,
            config=cfg,
            num_steps=r,
            aux_step_idx=aux_j,
            k_bptt=cfg.k_bptt,
            init_state=global_s0,
        )
        out.loss.backward()
        opt_ref.step()
        ref_losses.append(float(out.loss.detach().item()))

    # Two-rank DDP run.
    port = _find_free_port()
    out_file = str(tmp_path / "ddp_result.pt")
    mp.spawn(
        _ddp_worker,
        args=(2, port, init_sd, global_ids, global_labels, global_s0, out_file),
        nprocs=2,
        join=True,
    )
    ddp_losses, ddp_sd = torch.load(out_file, map_location="cpu", weights_only=False)

    for step_idx, (l_ref, l_ddp) in enumerate(zip(ref_losses, ddp_losses)):
        assert abs(l_ref - l_ddp) <= 1.0e-5, (
            f"Loss mismatch at step {step_idx}: single={l_ref:.8f}, ddp={l_ddp:.8f}"
        )

    for name, ref_param in ref_model.state_dict().items():
        diff = float((ref_param.cpu() - ddp_sd[name]).abs().max().item())
        assert diff <= 1.0e-5, f"Param {name} diverged: max_diff={diff:.8e}"


def test_safetensors_checkpoint_contract(tmp_path: Path) -> None:
    torch.manual_seed(9)
    cfg = _small_config(aux_weight=0.1)
    model = PreludeCoreCodaLM(cfg).eval()
    ckpt_dir = tmp_path / "ckpt"
    model.save_pretrained(ckpt_dir)

    assert (ckpt_dir / "model.safetensors").is_file()
    cfg_path = ckpt_dir / "config.json"
    assert cfg_path.is_file()

    with cfg_path.open("r", encoding="utf-8") as f:
        saved_cfg = json.load(f)

    for required_key in (
        "prelude_layers",
        "core_layers",
        "coda_layers",
        "default_r",
        "kv_cache_mode",
    ):
        assert required_key in saved_cfg, f"Missing required key {required_key!r} in config.json"

    assert saved_cfg["prelude_layers"] == cfg.prelude_layers
    assert saved_cfg["core_layers"] == cfg.core_layers
    assert saved_cfg["coda_layers"] == cfg.coda_layers
    assert saved_cfg["default_r"] == cfg.default_r
    assert saved_cfg["kv_cache_mode"] == cfg.kv_cache_mode

    reloaded = PreludeCoreCodaLM.from_pretrained(ckpt_dir).eval()
    ids = torch.randint(0, cfg.vocab_size, (2, 12))
    with torch.no_grad():
        e = model.run_prelude(ids)
        s0 = model.init_recurrent_state(e, generator=torch.Generator().manual_seed(7))
        out1 = model(ids, num_steps=4, init_state=s0).logits
        out2 = reloaded(ids, num_steps=4, init_state=s0).logits
    assert torch.equal(out1, out2), "Reloaded safetensors checkpoint did not produce exact parity"
