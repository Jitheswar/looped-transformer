"""Systems & correctness gates for frontier research upgrades (opt-in flags)."""

from __future__ import annotations

import gc
import os
import socket
from pathlib import Path

import pytest
import torch
import torch._dynamo
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import MixedPrecision
from torch.distributed.fsdp.wrap import ModuleWrapPolicy

from looped_tf import (
    CDBRequest,
    ContinuousDepthBatcher,
    HybridMuonAdamW,
    LoopedTransformerConfig,
    PreludeCoreCodaLM,
    TrainConfig,
    TransformerBlock,
    build_optimizer,
    create_kv_cache,
    load_training_checkpoint,
    save_training_checkpoint,
)
from looped_tf.train_step import tbptt_forward_and_loss


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _base_cfg(**overrides) -> LoopedTransformerConfig:
    kwargs = dict(
        vocab_size=256,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        mlp_hidden_dim=176,
        prelude_layers=2,
        core_layers=2,
        coda_layers=2,
        max_seq_len=64,
        r_min=1,
        r_max=32,
        r_mean=8.0,
        r_sigma=0.5,
        default_r=8,
        k_bptt=4,
        aux_depth_loss_weight=0.1,
    )
    kwargs.update(overrides)
    return LoopedTransformerConfig(**kwargs)


def _assert_zero_recompiles(cfg: LoopedTransformerConfig) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    use_amp = device.type == "cuda"

    torch.manual_seed(0)
    model = PreludeCoreCodaLM(cfg).to(device=device, dtype=dtype).train()
    model.compile_modules(mode="default")

    input_ids = torch.randint(0, cfg.vocab_size, (2, 32), device=device)
    labels = torch.randint(0, cfg.vocab_size, (2, 32), device=device)

    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()

    # Warmup both r > k_bptt and r <= k_bptt paths.
    for w_r, w_aux in ((10, 8), (3, 1)):
        with torch.amp.autocast(device.type, dtype=dtype, enabled=use_amp):
            out = tbptt_forward_and_loss(
                model, input_ids, labels, cfg, num_steps=w_r, aux_step_idx=w_aux, k_bptt=cfg.k_bptt
            )
        out.loss.backward()
        model.zero_grad(set_to_none=True)

    torch._dynamo.utils.counters.clear()

    for r in (4, 12, 8, 24, 6, 10, 16, 3, 20, 5):
        aux_idx = (r - 2) if r > 2 else None
        with torch.amp.autocast(device.type, dtype=dtype, enabled=use_amp):
            out = tbptt_forward_and_loss(
                model, input_ids, labels, cfg, num_steps=r, aux_step_idx=aux_idx, k_bptt=cfg.k_bptt
            )
        assert torch.isfinite(out.loss), f"Non-finite loss at r={r}"
        out.loss.backward()
        model.zero_grad(set_to_none=True)

    recompiles = sum(torch._dynamo.utils.counters["recompiles"].values())
    assert recompiles == 0, f"Unexpected recompiles: {dict(torch._dynamo.utils.counters['recompiles'])}"


def _assert_kv_parity_fp32(cfg: LoopedTransformerConfig, mode: str = "recycled", r: int = 1) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    model = PreludeCoreCodaLM(cfg).to(device=device, dtype=torch.float32).eval()
    input_ids = torch.randint(0, cfg.vocab_size, (2, 16), device=device)
    with torch.no_grad():
        e = model.run_prelude(input_ids)
        s0 = model.init_recurrent_state(e, generator=torch.Generator(device=device).manual_seed(99))
        uncached = model(input_ids, num_steps=r, init_state=s0).logits

    cache = create_kv_cache(cfg, batch_size=2, max_seq_len=64, device=device, dtype=torch.float32, num_steps=r, mode=mode)
    chunks = []
    with torch.no_grad():
        for t in range(input_ids.shape[1]):
            pos = torch.tensor([t], device=device, dtype=torch.long)
            out = model(
                input_ids[:, t : t + 1],
                num_steps=r,
                position_ids=pos,
                kv_cache=cache,
                init_state=s0[:, t : t + 1, :],
            )
            cache.commit_exit(position_ids=pos)
            chunks.append(out.logits)
    cached = torch.cat(chunks, dim=1)
    max_diff = float((uncached - cached).abs().max().item())
    assert max_diff <= 1.0e-4, f"KV parity failed ({mode}, r={r}): max_diff={max_diff:.6e}"


def _assert_recycled_vs_copy_on_exit_parity(cfg: LoopedTransformerConfig, r: int = 4) -> None:
    """Verify RecycledFinalStateCache and CopyOnExitCache match at r > 1 (Core K/V overwrite)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    model = PreludeCoreCodaLM(cfg).to(device=device, dtype=torch.float32).eval()
    input_ids = torch.randint(0, cfg.vocab_size, (2, 16), device=device)
    with torch.no_grad():
        e = model.run_prelude(input_ids)
        s0 = model.init_recurrent_state(e, generator=torch.Generator(device=device).manual_seed(99))

    outs = {}
    for mode in ("recycled", "copy_on_exit"):
        cache = create_kv_cache(cfg, batch_size=2, max_seq_len=64, device=device, dtype=torch.float32, num_steps=r, mode=mode)
        chunks = []
        with torch.no_grad():
            for t in range(input_ids.shape[1]):
                pos = torch.tensor([t], device=device, dtype=torch.long)
                out = model(
                    input_ids[:, t : t + 1],
                    num_steps=r,
                    position_ids=pos,
                    kv_cache=cache,
                    init_state=s0[:, t : t + 1, :],
                )
                cache.commit_exit(position_ids=pos)
                chunks.append(out.logits)
        outs[mode] = torch.cat(chunks, dim=1)

    max_diff = float((outs["recycled"] - outs["copy_on_exit"]).abs().max().item())
    assert max_diff <= 1.0e-4, f"recycled vs copy_on_exit mismatch at r={r}: max_diff={max_diff:.6e}"


def _assert_flat_tbptt_vram(cfg: LoopedTransformerConfig) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for flat VRAM test")
    torch.manual_seed(0)
    device = torch.device("cuda")
    model = PreludeCoreCodaLM(cfg).to(device=device, dtype=torch.bfloat16).train()
    x = torch.randint(0, cfg.vocab_size, (8, 64), device=device)
    y = torch.randint(0, cfg.vocab_size, (8, 64), device=device)

    def _peak(r: int) -> int:
        model.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = tbptt_forward_and_loss(model, x, y, cfg, num_steps=r, aux_step_idx=max(0, r - 3), k_bptt=cfg.k_bptt)
        out.loss.backward()
        torch.cuda.synchronize()
        p = int(torch.cuda.max_memory_allocated())
        model.zero_grad(set_to_none=True)
        return p

    _ = _peak(8)
    peaks = {r: _peak(r) for r in (8, 32, 64)}
    spread = (max(peaks.values()) - min(peaks.values())) / min(peaks.values())
    assert spread <= 0.05, f"Peak VRAM spread exceeded 5%: {peaks} (spread={spread:.4f})"


def _fsdp_step_worker(rank: int, world_size: int, port: int, cfg: LoopedTransformerConfig) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        device = torch.device("cuda", 0)
        torch.cuda.set_device(device)
        base = PreludeCoreCodaLM(cfg).to(device=device).train()
        base.compile_modules(mode="default")
        fsdp = FSDP(
            base,
            auto_wrap_policy=ModuleWrapPolicy({TransformerBlock}),
            mixed_precision=MixedPrecision(
                param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16, buffer_dtype=torch.float32
            ),
            device_id=device,
            use_orig_params=True,
        )
        opt = torch.optim.AdamW(fsdp.parameters(), lr=1e-3)
        x = torch.randint(0, cfg.vocab_size, (2, 16), device=device)
        y = torch.randint(0, cfg.vocab_size, (2, 16), device=device)

        torch._dynamo.reset()
        torch._dynamo.utils.counters.clear()

        for i, r in enumerate((4, 8, 6)):
            if i == 1:
                torch._dynamo.utils.counters.clear()
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = tbptt_forward_and_loss(fsdp, x, y, cfg, num_steps=r, aux_step_idx=r - 1, k_bptt=2)  # type: ignore[arg-type]
            assert torch.isfinite(out.loss)
            out.loss.backward()
            assert torch.isfinite(fsdp.clip_grad_norm_(1.0))
            opt.step()

        recompiles = sum(torch._dynamo.utils.counters["recompiles"].values())
        assert recompiles == 0, (
            f"Unexpected FSDP+compile recompiles on rank {rank}: "
            f"{dict(torch._dynamo.utils.counters['recompiles'])}"
        )
        dist.barrier()
    finally:
        gc.collect()
        dist.destroy_process_group()
        gc.collect()


def _assert_fsdp_step(cfg: LoopedTransformerConfig) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for FSDP test")
    port = _find_free_port()
    mp.spawn(_fsdp_step_worker, args=(2, port, cfg), nprocs=2, join=True)


def _assert_safetensors_roundtrip(cfg: LoopedTransformerConfig, tmp_path: Path) -> None:
    torch.manual_seed(11)
    model = PreludeCoreCodaLM(cfg).eval()
    ckpt = tmp_path / "ckpt"
    model.save_pretrained(ckpt)
    reloaded = PreludeCoreCodaLM.from_pretrained(ckpt).eval()
    x = torch.randint(0, cfg.vocab_size, (2, 12))
    with torch.no_grad():
        e = model.run_prelude(x)
        s0 = model.init_recurrent_state(e, generator=torch.Generator().manual_seed(3))
        assert torch.equal(model(x, num_steps=4, init_state=s0).logits, reloaded(x, num_steps=4, init_state=s0).logits)


# ---- Upgrade 1: QK-Norm ----

def test_qk_norm_compile_kv_fsdp_roundtrip(tmp_path: Path) -> None:
    cfg = _base_cfg(use_qk_norm=True)
    model = PreludeCoreCodaLM(cfg)
    for blk in list(model.prelude) + list(model.core) + list(model.coda):
        assert blk.attn.q_norm is not None and blk.attn.k_norm is not None
    assert PreludeCoreCodaLM(_base_cfg()).core[0].attn.q_norm is None

    _assert_zero_recompiles(cfg)
    _assert_kv_parity_fp32(cfg, mode="recycled", r=1)
    _assert_kv_parity_fp32(cfg, mode="copy_on_exit", r=1)
    _assert_recycled_vs_copy_on_exit_parity(cfg, r=4)
    _assert_kv_parity_fp32(cfg, mode="exact_depth", r=4)
    _assert_safetensors_roundtrip(cfg, tmp_path)
    _assert_flat_tbptt_vram(_base_cfg(use_qk_norm=True, r_max=64, k_bptt=4))
    _assert_fsdp_step(cfg)


# ---- Upgrade 2: Qwen Headwise Post-SDPA Gated Attention ----

def test_gated_attn_compile_kv_fsdp_roundtrip(tmp_path: Path) -> None:
    cfg = _base_cfg(use_gated_attn=True)
    model = PreludeCoreCodaLM(cfg)
    for blk in list(model.prelude) + list(model.core) + list(model.coda):
        assert blk.attn.attn_gate is not None
    default_model = PreludeCoreCodaLM(_base_cfg())
    assert default_model.core[0].attn.attn_gate is None
    assert model.estimate_flops(1, 16, 4) > default_model.estimate_flops(1, 16, 4)

    _assert_zero_recompiles(cfg)
    _assert_kv_parity_fp32(cfg, mode="recycled", r=1)
    _assert_kv_parity_fp32(cfg, mode="copy_on_exit", r=1)
    _assert_recycled_vs_copy_on_exit_parity(cfg, r=4)
    _assert_kv_parity_fp32(cfg, mode="exact_depth", r=4)
    _assert_safetensors_roundtrip(cfg, tmp_path)
    _assert_flat_tbptt_vram(_base_cfg(use_gated_attn=True, r_max=64, k_bptt=4))
    _assert_fsdp_step(cfg)


# ---- Upgrade 3: StateLoop Selective-SSM Persistent Loop State ----

def test_stateloop_compile_kv_cdb_fsdp_roundtrip(tmp_path: Path) -> None:
    cfg = _base_cfg(use_stateloop=True, stateloop_dim_ratio=0.5)
    model = PreludeCoreCodaLM(cfg)
    assert model.stateloop is not None and model.stateloop.state_dim == 32
    default_model = PreludeCoreCodaLM(_base_cfg())
    assert default_model.stateloop is None
    assert model.estimate_flops(1, 16, 4) > default_model.estimate_flops(1, 16, 4)

    x = torch.randint(0, cfg.vocab_size, (2, 16))
    y = torch.randint(0, cfg.vocab_size, (2, 16))
    out = tbptt_forward_and_loss(model, x, y, cfg, num_steps=8, aux_step_idx=6, k_bptt=4)
    out.loss.backward()
    for name, p in model.stateloop.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on stateloop.{name}"
        assert p.grad.abs().sum().item() > 0.0, f"Zero grad on stateloop.{name}"

    model.eval()
    cdb = ContinuousDepthBatcher(model, max_active_slots=4, min_stage_batch=2, tau=1e-2, r_min=2, r_max=6)
    reqs = [CDBRequest(request_id=i, token_id=i + 1, position=0) for i in range(6)]
    res = cdb.run(reqs, sync_cuda=False)
    assert res.logits.shape == (6, cfg.vocab_size) and torch.isfinite(res.logits).all()

    _assert_zero_recompiles(cfg)
    _assert_kv_parity_fp32(cfg, mode="recycled", r=1)
    _assert_kv_parity_fp32(cfg, mode="copy_on_exit", r=1)
    _assert_recycled_vs_copy_on_exit_parity(cfg, r=4)
    _assert_kv_parity_fp32(cfg, mode="exact_depth", r=4)
    _assert_safetensors_roundtrip(cfg, tmp_path)
    _assert_flat_tbptt_vram(_base_cfg(use_stateloop=True, r_max=64, k_bptt=4))
    _assert_fsdp_step(cfg)


# ---- Upgrade 4: DeepSeek-V3 Shared-Head Multi-Token Prediction ----

def test_mtp_compile_kv_fsdp_roundtrip(tmp_path: Path) -> None:
    cfg = _base_cfg(use_mtp=True, mtp_loss_weight=0.3)
    model = PreludeCoreCodaLM(cfg)
    assert model.mtp_head is not None and isinstance(model.mtp_head.block, TransformerBlock)
    assert PreludeCoreCodaLM(_base_cfg()).mtp_head is None

    x = torch.randint(0, cfg.vocab_size, (2, 16))
    y = torch.randint(0, cfg.vocab_size, (2, 16))
    out = tbptt_forward_and_loss(model, x, y, cfg, num_steps=8, aux_step_idx=6, k_bptt=4)
    assert out.loss_mtp is not None and torch.isfinite(out.loss_mtp)
    out.loss.backward()
    for name, p in model.mtp_head.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on mtp_head.{name}"
        assert p.grad.abs().sum().item() > 0.0, f"Zero grad on mtp_head.{name}"

    with torch.no_grad():
        assert model(x, num_steps=4).mtp_logits is None

    _assert_zero_recompiles(cfg)
    _assert_kv_parity_fp32(cfg, mode="recycled", r=1)
    _assert_kv_parity_fp32(cfg, mode="copy_on_exit", r=1)
    _assert_recycled_vs_copy_on_exit_parity(cfg, r=4)
    _assert_kv_parity_fp32(cfg, mode="exact_depth", r=4)
    _assert_safetensors_roundtrip(cfg, tmp_path)
    _assert_flat_tbptt_vram(_base_cfg(use_mtp=True, r_max=64, k_bptt=4))
    _assert_fsdp_step(cfg)


# ---- Upgrade 5: Hybrid Muon + AdamW Optimizer ----

def test_muon_param_routing_and_step() -> None:
    cfg = _base_cfg(use_gated_attn=True, use_mtp=True)
    model = PreludeCoreCodaLM(cfg).train()
    opt = build_optimizer(model, TrainConfig(optimizer="muon", lr=3.0e-4, weight_decay=0.1))
    assert isinstance(opt, HybridMuonAdamW)

    muon_set = {id(p) for p in opt.param_groups[0]["params"]}
    assert id(model.tok_emb.weight) not in muon_set
    assert id(model.lm_head.weight) not in muon_set
    assert id(model.adapter.weight) in muon_set
    assert id(model.core[0].attn.q_proj.weight) in muon_set
    assert model.core[0].attn.attn_gate is not None
    assert id(model.core[0].attn.attn_gate.weight) in muon_set
    assert model.mtp_head is not None
    assert id(model.mtp_head.proj.weight) in muon_set

    x = torch.randint(0, cfg.vocab_size, (2, 16))
    y = torch.randint(0, cfg.vocab_size, (2, 16))
    w_before = model.core[0].attn.q_proj.weight.detach().clone()
    out = tbptt_forward_and_loss(model, x, y, cfg, num_steps=4, k_bptt=4)
    out.loss.backward()
    opt.step()
    assert torch.isfinite(model.core[0].attn.q_proj.weight).all()
    assert not torch.equal(w_before, model.core[0].attn.q_proj.weight)


def _muon_fsdp_worker(
    rank: int,
    world_size: int,
    port: int,
    init_sd: dict[str, torch.Tensor],
    global_ids: torch.Tensor,
    global_labels: torch.Tensor,
    global_s0: torch.Tensor,
    out_file: str,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
        if device.type == "cuda":
            torch.cuda.set_device(device)
        cfg = _base_cfg(use_gated_attn=True, use_mtp=True, aux_depth_loss_weight=0.0)
        base = PreludeCoreCodaLM(cfg).float().train()
        base.load_state_dict(init_sd, strict=True)
        base = base.to(device=device)
        orig_shapes = {n: tuple(p.shape) for n, p in base.named_parameters()}
        fsdp = FSDP(
            base,
            auto_wrap_policy=ModuleWrapPolicy({TransformerBlock}),
            device_id=device if device.type == "cuda" else None,
            use_orig_params=True,
        )
        opt = build_optimizer(fsdp, TrainConfig(optimizer="muon", lr=1.0e-3, weight_decay=0.1), orig_shapes=orig_shapes)

        local_bsz = global_ids.shape[0] // world_size
        sl = slice(rank * local_bsz, (rank + 1) * local_bsz)
        x_l = global_ids[sl].to(device=device)
        y_l = global_labels[sl].to(device=device)
        s0_l = global_s0[sl].to(device=device)

        losses: list[float] = []
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            out = tbptt_forward_and_loss(
                fsdp, x_l, y_l, cfg, num_steps=4, k_bptt=4, init_state=s0_l  # type: ignore[arg-type]
            )
            out.loss.backward()
            opt.step()
            l_mean = out.loss.detach().cpu().clone()
            dist.all_reduce(l_mean, op=dist.ReduceOp.SUM)
            l_mean.div_(world_size)
            losses.append(float(l_mean.item()))

        if rank == 0:
            torch.save(losses, out_file)
    finally:
        dist.destroy_process_group()


def test_muon_fsdp_2rank_vs_single_rank_parity(tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for FSDP")
    torch.manual_seed(17)
    device = torch.device("cuda", 0)
    cfg = _base_cfg(use_gated_attn=True, use_mtp=True, aux_depth_loss_weight=0.0)
    ref = PreludeCoreCodaLM(cfg).float().train().to(device=device)
    init_sd = {k: v.detach().cpu().clone() for k, v in ref.state_dict().items()}

    global_ids = torch.randint(0, cfg.vocab_size, (4, 16))
    global_labels = torch.randint(0, cfg.vocab_size, (4, 16))
    with torch.no_grad():
        e = ref.run_prelude(global_ids.to(device=device))
        s0 = ref.init_recurrent_state(e, generator=torch.Generator(device=device).manual_seed(88)).cpu()

    opt_ref = build_optimizer(ref, TrainConfig(optimizer="muon", lr=1.0e-3, weight_decay=0.1))
    ref_losses: list[float] = []
    for _ in range(3):
        opt_ref.zero_grad(set_to_none=True)
        out = tbptt_forward_and_loss(
            ref,
            global_ids.to(device=device),
            global_labels.to(device=device),
            cfg,
            num_steps=4,
            k_bptt=4,
            init_state=s0.to(device=device),
        )
        out.loss.backward()
        opt_ref.step()
        ref_losses.append(float(out.loss.detach().item()))

    port = _find_free_port()
    out_file = str(tmp_path / "muon_fsdp.pt")
    ctx = mp.get_context("spawn")
    procs = [
        ctx.Process(
            target=_muon_fsdp_worker,
            args=(r, 2, port, init_sd, global_ids, global_labels, s0, out_file),
        )
        for r in range(2)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    assert all(p.exitcode == 0 for p in procs), f"Worker failed: {[p.exitcode for p in procs]}"

    fsdp_losses = torch.load(out_file, map_location="cpu", weights_only=False)
    for i, (lr_, lf_) in enumerate(zip(ref_losses, fsdp_losses)):
        assert abs(lr_ - lf_) <= 1.0e-4, f"Step {i} mismatch: single={lr_:.6f}, fsdp={lf_:.6f}"


def _muon_fsdp_dcp_worker(
    rank: int,
    world_size: int,
    port: int,
    ckpt_root_str: str,
    out_file: str,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        device = torch.device("cuda", 0)
        torch.cuda.set_device(device)
        cfg = _base_cfg(use_gated_attn=True, use_mtp=True)
        train_cfg = TrainConfig(optimizer="muon", lr=1.0e-3, weight_decay=0.1)
        global_bsz = 4
        local_bsz = global_bsz // world_size
        sl = slice(rank * local_bsz, (rank + 1) * local_bsz)

        def _batch(step: int):
            g = torch.Generator().manual_seed(300 + step)
            x = torch.randint(0, cfg.vocab_size, (global_bsz, 16), generator=g)
            y = torch.randint(0, cfg.vocab_size, (global_bsz, 16), generator=g)
            s0 = torch.randn(global_bsz, 16, cfg.d_model, generator=g)
            return x[sl].to(device), y[sl].to(device), s0[sl].to(device)

        def _build(seed: int):
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            base = PreludeCoreCodaLM(cfg).to(device=device).float().train()
            orig_shapes = {n: tuple(p.shape) for n, p in base.named_parameters()}
            fsdp = FSDP(
                base,
                auto_wrap_policy=ModuleWrapPolicy({TransformerBlock}),
                device_id=device,
                use_orig_params=True,
            )
            opt = build_optimizer(fsdp, train_cfg, orig_shapes=orig_shapes)
            return fsdp, opt

        def _run_steps(m, o, steps: range) -> list[float]:
            losses: list[float] = []
            for s in steps:
                x_l, y_l, s0_l = _batch(s)
                o.zero_grad(set_to_none=True)
                out = tbptt_forward_and_loss(m, x_l, y_l, cfg, num_steps=4, k_bptt=4, init_state=s0_l)
                out.loss.backward()
                o.step()
                l_mean = out.loss.detach().float().cpu().clone()
                dist.all_reduce(l_mean, op=dist.ReduceOp.SUM)
                l_mean.div_(world_size)
                losses.append(float(l_mean.item()))
            return losses

        m_ref, o_ref = _build(21)
        ref_losses = _run_steps(m_ref, o_ref, range(4))
        del m_ref, o_ref

        m_run, o_run = _build(21)
        _run_steps(m_run, o_run, range(2))
        ckpt_root = Path(ckpt_root_str)
        save_training_checkpoint(ckpt_root, step=2, model=m_run, optimizer=o_run, keep_last_n=2)
        del m_run, o_run

        m_res, o_res = _build(999)
        loaded_step = load_training_checkpoint(ckpt_root, model=m_res, optimizer=o_res)
        res_losses = _run_steps(m_res, o_res, range(2, 4))
        del m_res, o_res

        if rank == 0:
            torch.save({"loaded_step": loaded_step, "ref_losses": ref_losses, "res_losses": res_losses}, out_file)
        dist.barrier()
    finally:
        gc.collect()
        dist.destroy_process_group()
        gc.collect()


def test_muon_fsdp_dcp_checkpoint_resume(tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for FSDP")

    port = _find_free_port()
    ckpt_root = tmp_path / "muon_dcp"
    out_file = tmp_path / "muon_dcp_res.pt"
    mp.spawn(
        _muon_fsdp_dcp_worker,
        args=(2, port, str(ckpt_root), str(out_file)),
        nprocs=2,
        join=True,
    )
    res = torch.load(out_file, map_location="cpu", weights_only=True)
    assert res["loaded_step"] == 2
    assert (ckpt_root / "step_00000002" / "dcp" / ".metadata").is_file()
    ref_losses = res["ref_losses"]
    res_losses = res["res_losses"]
    assert abs(res_losses[-1] - ref_losses[-1]) <= 1.0e-4, (
        f"Muon 2-rank FSDP DCP resume mismatch: ref={ref_losses[-1]:.6f}, res={res_losses[-1]:.6f}"
    )


# ---- Combined Winning Stack Smoke Test ----

def test_combined_promoted_stack_compile_kv_fsdp_roundtrip(tmp_path: Path) -> None:
    cfg = _base_cfg(use_qk_norm=True, use_gated_attn=True, use_mtp=True, mtp_loss_weight=0.3)
    _assert_zero_recompiles(cfg)
    _assert_kv_parity_fp32(cfg, mode="recycled", r=1)
    _assert_kv_parity_fp32(cfg, mode="copy_on_exit", r=1)
    _assert_recycled_vs_copy_on_exit_parity(cfg, r=4)
    _assert_kv_parity_fp32(cfg, mode="exact_depth", r=4)
    _assert_safetensors_roundtrip(cfg, tmp_path)

    from looped_tf import load_yaml_config
    for rel in ("configs/pilot_150m.yaml", "configs/prod_1b.yaml"):
        mc, tc = load_yaml_config(Path(__file__).resolve().parent.parent / rel)
        assert mc.use_qk_norm is True
        assert mc.use_gated_attn is True
        assert mc.use_mtp is True
        assert mc.use_stateloop is False
        assert tc.optimizer == "muon"

    _assert_flat_tbptt_vram(_base_cfg(use_qk_norm=True, use_gated_attn=True, use_mtp=True, r_max=64, k_bptt=4))
    _assert_fsdp_step(cfg)


@pytest.mark.parametrize("tie_word_embeddings", [True, False])
def test_chunked_linear_cross_entropy_parity(tie_word_embeddings: bool) -> None:
    import torch.nn.functional as F
    from looped_tf.model import chunked_linear_cross_entropy

    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))

    for device in devices:
        torch.manual_seed(7)
        # 1. Direct kernel parity with ignore_index=-100 and uneven chunk size.
        h_ref = torch.randn(3, 11, 32, device=device, dtype=torch.float32, requires_grad=True)
        w_ref = torch.randn(64, 32, device=device, dtype=torch.float32, requires_grad=True)
        labels = torch.randint(0, 64, (3, 11), device=device)
        labels[0, :4] = -100
        labels[2, -2:] = -100

        loss_ref = F.cross_entropy(
            F.linear(h_ref, w_ref).reshape(-1, 64), labels.reshape(-1), ignore_index=-100
        )
        loss_ref.backward()

        h_chk = h_ref.detach().clone().requires_grad_(True)
        w_chk = w_ref.detach().clone().requires_grad_(True)
        loss_chk = chunked_linear_cross_entropy(h_chk, w_chk, labels, chunk_size=8, ignore_index=-100)
        loss_chk.backward()

        assert torch.allclose(loss_chk, loss_ref, atol=1.0e-5, rtol=1.0e-5), f"{device}: loss mismatch"
        assert torch.allclose(h_chk.grad, h_ref.grad, atol=1.0e-5, rtol=1.0e-5), f"{device}: gh mismatch"
        assert torch.allclose(w_chk.grad, w_ref.grad, atol=1.0e-5, rtol=1.0e-5), f"{device}: gw mismatch"

        # 2. All-ignored batch produces exact finite zero loss and zero gradients.
        h_ign = h_ref.detach().clone().requires_grad_(True)
        w_ign = w_ref.detach().clone().requires_grad_(True)
        y_ign = torch.full_like(labels, -100)
        loss_ign = chunked_linear_cross_entropy(h_ign, w_ign, y_ign, chunk_size=8, ignore_index=-100)
        loss_ign.backward()
        assert torch.isfinite(loss_ign) and float(loss_ign.item()) == 0.0
        assert torch.equal(h_ign.grad, torch.zeros_like(h_ign.grad))
        assert torch.equal(w_ign.grad, torch.zeros_like(w_ign.grad))

        # 3. Full model forward(labels=...) vs forward(labels=None) parity for tied & untied embeddings.
        cfg = _base_cfg(
            use_qk_norm=True,
            use_gated_attn=True,
            use_mtp=True,
            mtp_loss_weight=0.3,
            aux_depth_loss_weight=0.1,
            tie_word_embeddings=tie_word_embeddings,
        )
        x = torch.randint(0, cfg.vocab_size, (2, 16), device=device)
        y = torch.randint(0, cfg.vocab_size, (2, 16), device=device)
        y[0, -3:] = -100
        s0 = torch.randn(2, 16, cfg.d_model, device=device)

        torch.manual_seed(42)
        m_ref = PreludeCoreCodaLM(cfg).to(device=device, dtype=torch.float32).train()
        torch.manual_seed(42)
        m_chk = PreludeCoreCodaLM(cfg).to(device=device, dtype=torch.float32).train()

        out_ref = m_ref(
            x, num_steps=4, aux_step_idx=2, init_state=s0, tbptt_k=4, mtp_next_tokens=y[:, :-1].clamp(min=0)
        )
        l_main_ref = F.cross_entropy(out_ref.logits.reshape(-1, cfg.vocab_size), y.reshape(-1), ignore_index=-100)
        l_aux_ref = F.cross_entropy(out_ref.aux_logits.reshape(-1, cfg.vocab_size), y.reshape(-1), ignore_index=-100)
        l_mtp_ref = F.cross_entropy(out_ref.mtp_logits.reshape(-1, cfg.vocab_size), y[:, 1:].reshape(-1), ignore_index=-100)
        (l_main_ref + 0.1 * l_aux_ref + 0.3 * l_mtp_ref).backward()

        out_chk = m_chk(
            x,
            num_steps=4,
            aux_step_idx=2,
            init_state=s0,
            tbptt_k=4,
            mtp_next_tokens=y[:, :-1].clamp(min=0),
            labels=y,
            ce_chunk_size=7,
        )
        assert out_chk.loss_main is not None and out_chk.loss_aux is not None and out_chk.loss_mtp is not None
        (out_chk.loss_main + 0.1 * out_chk.loss_aux + 0.3 * out_chk.loss_mtp).backward()

        assert torch.allclose(out_chk.loss_main, l_main_ref, atol=1.0e-5, rtol=1.0e-5)
        assert torch.allclose(out_chk.loss_aux, l_aux_ref, atol=1.0e-5, rtol=1.0e-5)
        assert torch.allclose(out_chk.loss_mtp, l_mtp_ref, atol=1.0e-5, rtol=1.0e-5)
        assert torch.allclose(m_chk.lm_head.weight.grad, m_ref.lm_head.weight.grad, atol=1.0e-5, rtol=1.0e-5)
        assert torch.allclose(m_chk.tok_emb.weight.grad, m_ref.tok_emb.weight.grad, atol=1.0e-5, rtol=1.0e-5)


def _all_gather_empty_shard_worker(rank: int, world_size: int, port: int, out_file: str) -> None:
    from looped_tf.optim import _all_gather_1d_shards

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        dev = torch.device("cpu")
        shard = (
            torch.tensor([1.0, 2.0], dtype=torch.bfloat16)
            if rank == 0
            else torch.empty(0, dtype=torch.bfloat16)
        )
        full_1, off_1, len_1, lens_1 = _all_gather_1d_shards(shard, device=dev)
        full_2, off_2, len_2, lens_2 = _all_gather_1d_shards(shard, device=dev, cached_lens=lens_1)
        assert lens_1 == [2, 0] and lens_2 == [2, 0]
        assert full_1.dtype == torch.bfloat16 and full_2.dtype == torch.bfloat16
        assert torch.equal(full_1, torch.tensor([1.0, 2.0], dtype=torch.bfloat16))
        assert torch.equal(full_2, full_1)
        assert (off_1, len_1) == (off_2, len_2)
        if rank == 0:
            torch.save({"ok": True, "lens": lens_1}, out_file)
    finally:
        dist.destroy_process_group()


def test_all_gather_1d_shards_empty_bf16_and_cached_lens(tmp_path: Path) -> None:
    port = _find_free_port()
    out_file = str(tmp_path / "ag_shards.pt")
    ctx = mp.get_context("spawn")
    procs = [
        ctx.Process(target=_all_gather_empty_shard_worker, args=(r, 2, port, out_file))
        for r in range(2)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    assert all(p.exitcode == 0 for p in procs), f"Worker failed: {[p.exitcode for p in procs]}"
    res = torch.load(out_file, map_location="cpu", weights_only=False)
    assert res["ok"] is True and res["lens"] == [2, 0]


# ---- Dory 2.0: Adaptive-Delta loop update + zero-init loop conditioning ----

_DORY_FLAGS = dict(use_adaptive_delta=True, use_loop_conditioning=True, loop_cond_rank=8)


def _randomize_dory_params(model: PreludeCoreCodaLM, seed: int = 5) -> None:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.startswith(("delta_gate.", "loop_cond.")):
                p.add_(0.05 * torch.randn(p.shape, generator=g).to(device=p.device, dtype=p.dtype))


def test_dory_flags_default_off_and_state_dict_unchanged() -> None:
    cfg = _base_cfg()
    assert cfg.use_adaptive_delta is False and cfg.use_loop_conditioning is False
    model = PreludeCoreCodaLM(cfg)
    assert model.delta_gate is None and model.loop_cond is None
    assert not any(k.startswith(("delta_gate", "loop_cond")) for k in model.state_dict())
    dory = PreludeCoreCodaLM(_base_cfg(**_DORY_FLAGS))
    extra = set(dory.state_dict()) - set(model.state_dict())
    assert extra == {"delta_gate.weight", "delta_gate.bias", "loop_cond.down.weight", "loop_cond.down.bias", "loop_cond.up.weight"}
    # Feature table is a non-persistent buffer (never checkpointed).
    assert "loop_cond.feat_table" not in dory.state_dict()


def test_dory_flags_do_not_perturb_shared_init_or_rng_stream() -> None:
    kw = dict(use_mtp=True, use_qk_norm=True, use_gated_attn=True)
    torch.manual_seed(0)
    base = PreludeCoreCodaLM(_base_cfg(**kw))
    after_base = torch.rand(4)
    torch.manual_seed(0)
    dory = PreludeCoreCodaLM(_base_cfg(**kw, **_DORY_FLAGS))
    after_dory = torch.rand(4)
    sd_b, sd_d = base.state_dict(), dory.state_dict()
    assert [k for k in sd_b if not torch.equal(sd_b[k], sd_d[k])] == []
    assert torch.equal(after_base, after_dory)


@pytest.mark.parametrize("r", [1, 4, 9])
def test_loop_conditioning_zero_init_is_exact_identity(r: int) -> None:
    torch.manual_seed(0)
    base = PreludeCoreCodaLM(_base_cfg()).eval()
    cond = PreludeCoreCodaLM(_base_cfg(use_loop_conditioning=True, loop_cond_rank=8)).eval()
    missing, unexpected = cond.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected and set(missing) == {"loop_cond.down.weight", "loop_cond.down.bias", "loop_cond.up.weight"}
    assert torch.count_nonzero(cond.loop_cond.up.weight) == 0
    x = torch.randint(0, 256, (2, 12))
    with torch.no_grad():
        e = base.run_prelude(x)
        s0 = base.init_recurrent_state(e, generator=torch.Generator().manual_seed(1))
        assert torch.equal(base(x, num_steps=r, init_state=s0).logits, cond(x, num_steps=r, init_state=s0).logits)


def test_adaptive_delta_saturated_gate_recovers_plain_update() -> None:
    torch.manual_seed(0)
    base = PreludeCoreCodaLM(_base_cfg()).eval()
    ad = PreludeCoreCodaLM(_base_cfg(use_adaptive_delta=True, adaptive_delta_init_bias=40.0)).eval()
    ad.load_state_dict(base.state_dict(), strict=False)
    x = torch.randint(0, 256, (2, 12))
    with torch.no_grad():
        e = base.run_prelude(x)
        s0 = base.init_recurrent_state(e, generator=torch.Generator().manual_seed(1))
        ref = base(x, num_steps=6, init_state=s0).logits
        got = ad(x, num_steps=6, init_state=s0).logits
    assert torch.allclose(ref, got, atol=1.0e-5, rtol=0.0)


def test_adaptive_delta_beta_init_and_stats() -> None:
    cfg = _base_cfg(**_DORY_FLAGS)
    model = PreludeCoreCodaLM(cfg).eval()
    model._delta_stats = []
    x = torch.randint(0, 256, (2, 12))
    with torch.no_grad():
        model(x, num_steps=5)
    model_stats = [float(v) for v in model._delta_stats]
    model._delta_stats = None
    assert len(model_stats) == 5
    expected = float(torch.sigmoid(torch.tensor(cfg.adaptive_delta_init_bias)))
    assert all(abs(b - expected) < 1.0e-6 for b in model_stats)


def test_dory_gradient_flow_through_beta_and_conditioning() -> None:
    torch.manual_seed(0)
    cfg = _base_cfg(**_DORY_FLAGS)
    model = PreludeCoreCodaLM(cfg).train()
    opt = build_optimizer(model, TrainConfig(optimizer="muon", lr=1.0e-3, weight_decay=0.1))
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    y = torch.randint(0, cfg.vocab_size, (2, 16))

    def _grad(name: str) -> torch.Tensor:
        g = dict(model.named_parameters())[name].grad
        assert g is not None, f"no grad for {name}"
        assert torch.isfinite(g).all(), f"non-finite grad for {name}"
        return g

    out = tbptt_forward_and_loss(model, x, y, cfg, num_steps=6, k_bptt=4)
    out.loss.backward()
    for name in ("delta_gate.weight", "delta_gate.bias", "loop_cond.up.weight"):
        assert _grad(name).abs().sum() > 0, f"zero grad for {name}"
    # Zero-init `up` blocks the gradient into `down` at step 0 only.
    assert _grad("loop_cond.down.weight").abs().sum() == 0
    opt.step()
    opt.zero_grad(set_to_none=True)
    out = tbptt_forward_and_loss(model, x, y, cfg, num_steps=6, k_bptt=4)
    out.loss.backward()
    assert _grad("loop_cond.down.weight").abs().sum() > 0
    assert torch.count_nonzero(model.loop_cond.up.weight) > 0


def test_dory_params_route_to_adamw_not_muon() -> None:
    model = PreludeCoreCodaLM(_base_cfg(**_DORY_FLAGS)).train()
    opt = build_optimizer(model, TrainConfig(optimizer="muon", lr=3.0e-4, weight_decay=0.1))
    assert isinstance(opt, HybridMuonAdamW)
    muon_ids = {id(p) for p in opt.param_groups[0]["params"]}
    by_id = {id(p): n for n, p in model.named_parameters()}
    dory = {n: p for n, p in model.named_parameters() if n.startswith(("delta_gate.", "loop_cond."))}
    assert dory and not any(id(p) in muon_ids for p in dory.values())
    for group in opt.param_groups[1:]:
        for p in group["params"]:
            name = by_id[id(p)]
            if name in dory and p.ndim == 1:
                assert group["weight_decay"] == 0.0, f"1D {name} must not be decayed"
    # Existing 2D hidden projections still use Muon.
    assert id(model.adapter.weight) in muon_ids
    assert id(model.core[0].attn.q_proj.weight) in muon_ids


def test_dory_compile_zero_recompiles_and_graph_breaks() -> None:
    cfg = _base_cfg(**_DORY_FLAGS, use_qk_norm=True, use_gated_attn=True, use_mtp=True)
    _assert_zero_recompiles(cfg)
    breaks = sum(torch._dynamo.utils.counters["graph_break"].values())
    assert breaks == 0, f"Unexpected graph breaks: {dict(torch._dynamo.utils.counters['graph_break'])}"


def _dory_cached_logits(model, x, s0, r: int, mode: str) -> torch.Tensor:
    cfg = model.config
    device = x.device
    cache = create_kv_cache(cfg, batch_size=x.shape[0], max_seq_len=64, device=device, dtype=torch.float32, num_steps=r, mode=mode)
    chunks = []
    for t in range(x.shape[1]):
        pos = torch.tensor([t], device=device, dtype=torch.long)
        out = model(x[:, t : t + 1], num_steps=r, position_ids=pos, kv_cache=cache, init_state=s0[:, t : t + 1, :])
        cache.commit_exit(position_ids=pos)
        chunks.append(out.logits)
    return torch.cat(chunks, dim=1)


@pytest.mark.parametrize(
    ("mode", "r", "ref_mode"),
    [("recycled", 1, None), ("exact_depth", 4, None), ("copy_on_exit", 4, "recycled")],
)
def test_dory_kv_cache_parity_fp32(mode: str, r: int, ref_mode: str | None) -> None:
    """Same parity contracts as the baseline: uncached == recycled (r=1) == exact_depth (any r),
    and recycled == copy_on_exit at r > 1."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = _base_cfg(**_DORY_FLAGS)
    torch.manual_seed(42)
    model = PreludeCoreCodaLM(cfg).eval()
    _randomize_dory_params(model)
    model = model.to(device=device, dtype=torch.float32)
    x = torch.randint(0, cfg.vocab_size, (2, 12), device=device)
    with torch.no_grad():
        e = model.run_prelude(x)
        s0 = model.init_recurrent_state(e, generator=torch.Generator(device=device).manual_seed(9))
        if ref_mode is None:
            ref = model(x, num_steps=r, init_state=s0).logits
        else:
            ref = _dory_cached_logits(model, x, s0, r, ref_mode)
        got = _dory_cached_logits(model, x, s0, r, mode)
    max_diff = float((ref - got).abs().max())
    assert max_diff <= 1.0e-4, f"{mode} vs {ref_mode or 'uncached'} parity failed at r={r}: {max_diff:.3e}"


def test_dory_cdb_ragged_depths_and_safetensors(tmp_path: Path) -> None:
    cfg = _base_cfg(**_DORY_FLAGS)
    torch.manual_seed(3)
    model = PreludeCoreCodaLM(cfg).eval()
    _randomize_dory_params(model)
    _assert_safetensors_roundtrip_model(model, tmp_path)

    tokens = torch.randint(0, cfg.vocab_size, (6,)).tolist()

    def _run(slots: int):
        reqs = [
            CDBRequest(request_id=i, token_id=t, init_generator=torch.Generator().manual_seed(100 + i))
            for i, t in enumerate(tokens)
        ]
        batcher = ContinuousDepthBatcher(model, max_active_slots=slots, min_stage_batch=1, tau=1.0e-3, r_min=1, r_max=8)
        return batcher.run(reqs)

    # Staggered refills put rows at different loop depths in the same Core batch (per-row
    # loop-conditioning indices); results must match strictly sequential single-slot CDB.
    ragged = _run(3)
    single = _run(1)
    assert ragged.padded_core_slots == 0
    assert torch.isfinite(ragged.logits).all()
    assert torch.equal(ragged.exit_depths.cpu(), single.exit_depths.cpu())
    assert torch.allclose(ragged.logits, single.logits, atol=1.0e-4, rtol=0.0)


def _assert_safetensors_roundtrip_model(model: PreludeCoreCodaLM, tmp_path: Path) -> None:
    ckpt = tmp_path / "dory_ckpt"
    model.save_pretrained(ckpt)
    reloaded = PreludeCoreCodaLM.from_pretrained(ckpt).eval()
    assert reloaded.config.use_adaptive_delta and reloaded.config.use_loop_conditioning
    x = torch.randint(0, model.config.vocab_size, (2, 12))
    with torch.no_grad():
        e = model.run_prelude(x)
        s0 = model.init_recurrent_state(e, generator=torch.Generator().manual_seed(3))
        assert torch.equal(model(x, num_steps=5, init_state=s0).logits, reloaded(x, num_steps=5, init_state=s0).logits)


def _dory_fsdp_dcp_worker(rank: int, world_size: int, port: int, ckpt_root_str: str, out_file: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        device = torch.device("cuda", 0)
        torch.cuda.set_device(device)
        cfg = _base_cfg(use_gated_attn=True, use_mtp=True, **_DORY_FLAGS)
        train_cfg = TrainConfig(optimizer="muon", lr=1.0e-3, weight_decay=0.1)
        global_bsz = 4
        local_bsz = global_bsz // world_size
        sl = slice(rank * local_bsz, (rank + 1) * local_bsz)

        def _batch(step: int):
            g = torch.Generator().manual_seed(500 + step)
            x = torch.randint(0, cfg.vocab_size, (global_bsz, 16), generator=g)
            y = torch.randint(0, cfg.vocab_size, (global_bsz, 16), generator=g)
            s0 = torch.randn(global_bsz, 16, cfg.d_model, generator=g)
            return x[sl].to(device), y[sl].to(device), s0[sl].to(device)

        def _build(seed: int):
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            base = PreludeCoreCodaLM(cfg).to(device=device).float().train()
            orig_shapes = {n: tuple(p.shape) for n, p in base.named_parameters()}
            fsdp = FSDP(
                base,
                auto_wrap_policy=ModuleWrapPolicy({TransformerBlock}),
                device_id=device,
                use_orig_params=True,
            )
            opt = build_optimizer(fsdp, train_cfg, orig_shapes=orig_shapes)
            return fsdp, opt

        def _run_steps(m, o, steps: range) -> list[float]:
            losses: list[float] = []
            for s in steps:
                x_l, y_l, s0_l = _batch(s)
                o.zero_grad(set_to_none=True)
                out = tbptt_forward_and_loss(m, x_l, y_l, cfg, num_steps=5, k_bptt=4, init_state=s0_l)
                out.loss.backward()
                o.step()
                l_mean = out.loss.detach().float().cpu().clone()
                dist.all_reduce(l_mean, op=dist.ReduceOp.SUM)
                l_mean.div_(world_size)
                losses.append(float(l_mean.item()))
            return losses

        m_ref, o_ref = _build(21)
        ref_losses = _run_steps(m_ref, o_ref, range(4))
        del m_ref, o_ref

        m_run, o_run = _build(21)
        _run_steps(m_run, o_run, range(2))
        ckpt_root = Path(ckpt_root_str)
        save_training_checkpoint(ckpt_root, step=2, model=m_run, optimizer=o_run, keep_last_n=2)
        del m_run, o_run

        m_res, o_res = _build(999)
        loaded_step = load_training_checkpoint(ckpt_root, model=m_res, optimizer=o_res)
        res_losses = _run_steps(m_res, o_res, range(2, 4))
        del m_res, o_res

        if rank == 0:
            torch.save({"loaded_step": loaded_step, "ref_losses": ref_losses, "res_losses": res_losses}, out_file)
        dist.barrier()
    finally:
        gc.collect()
        dist.destroy_process_group()
        gc.collect()


def test_dory_muon_fsdp_dcp_checkpoint_resume(tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for FSDP")
    port = _find_free_port()
    ckpt_root = tmp_path / "dory_dcp"
    out_file = tmp_path / "dory_dcp_res.pt"
    mp.spawn(_dory_fsdp_dcp_worker, args=(2, port, str(ckpt_root), str(out_file)), nprocs=2, join=True)
    res = torch.load(out_file, map_location="cpu", weights_only=True)
    assert res["loaded_step"] == 2
    assert (ckpt_root / "step_00000002" / "dcp" / ".metadata").is_file()
    assert abs(res["res_losses"][-1] - res["ref_losses"][-1]) <= 1.0e-4, res


def test_dory_fsdp_compile_step_zero_recompiles() -> None:
    _assert_fsdp_step(_base_cfg(**_DORY_FLAGS))
