"""Stage 1 Gate: Module-level torch.compile zero-recompilation, bf16 parity, and FSDP compat."""

from __future__ import annotations

import gc
import os
import socket

import pytest
import torch
import torch._dynamo
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import MixedPrecision
from torch.distributed.fsdp.wrap import ModuleWrapPolicy

from looped_tf import LoopedTransformerConfig, PreludeCoreCodaLM, TransformerBlock
from looped_tf.train_step import tbptt_forward_and_loss


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _small_config(k_bptt: int = 4, aux_weight: float = 0.1) -> LoopedTransformerConfig:
    return LoopedTransformerConfig(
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
        k_bptt=k_bptt,
        aux_depth_loss_weight=aux_weight,
    )


def _global_grad_norm(model: torch.nn.Module) -> float:
    total_sq = 0.0
    for p in model.parameters():
        if p.grad is not None:
            g = p.grad.detach().float()
            total_sq += float(g.pow(2).sum().item())
    return total_sq ** 0.5


def test_compile_zero_recompiles_varying_depth() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    use_amp = device.type == "cuda"

    torch.manual_seed(0)
    cfg = _small_config(k_bptt=4, aux_weight=0.1)
    model = PreludeCoreCodaLM(cfg).to(device=device, dtype=dtype).train()
    model.compile_modules(mode="default")
    assert model._compiled_mode == "default"

    input_ids = torch.randint(0, cfg.vocab_size, (2, 32), device=device)
    labels = torch.randint(0, cfg.vocab_size, (2, 32), device=device)

    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()

    # Initial warmup with r > k_bptt traces both no_grad warmup and autograd tail paths.
    with torch.amp.autocast(device.type, dtype=dtype, enabled=use_amp):
        out = tbptt_forward_and_loss(
            model, input_ids, labels, cfg, num_steps=10, aux_step_idx=8, k_bptt=4
        )
    out.loss.backward()
    model.zero_grad(set_to_none=True)

    # Clear dynamo counters so we strictly measure post-warmup recompilations.
    torch._dynamo.utils.counters.clear()

    depths = [4, 12, 8, 24, 6, 10, 16, 3, 20, 5]
    for r in depths:
        aux_idx = (r - 2) if r > 2 else None
        with torch.amp.autocast(device.type, dtype=dtype, enabled=use_amp):
            step_out = tbptt_forward_and_loss(
                model, input_ids, labels, cfg, num_steps=r, aux_step_idx=aux_idx, k_bptt=4
            )
        assert torch.isfinite(step_out.loss), f"Non-finite loss at r={r}"
        step_out.loss.backward()
        model.zero_grad(set_to_none=True)

    recompiles = sum(torch._dynamo.utils.counters["recompiles"].values())
    unique_graphs = torch._dynamo.utils.counters["stats"].get("unique_graphs", 0)
    assert recompiles == 0, f"Expected 0 recompilations, got {dict(torch._dynamo.utils.counters['recompiles'])}"
    assert unique_graphs == 0, f"Expected 0 new graphs after warmup, got {unique_graphs}"


def test_compile_vs_eager_bf16_parity() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for bf16 compile vs eager parity test")

    device = torch.device("cuda")
    torch.manual_seed(7)
    cfg = _small_config(k_bptt=4, aux_weight=0.1)

    eager = PreludeCoreCodaLM(cfg).to(device=device, dtype=torch.bfloat16).train()
    compiled = PreludeCoreCodaLM(cfg).to(device=device, dtype=torch.bfloat16).train()
    compiled.load_state_dict(eager.state_dict(), strict=True)
    # Compile preserves clean parameter names without `_orig_mod.` prefix.
    compiled.compile_modules(mode="default")
    assert set(compiled.state_dict().keys()) == set(eager.state_dict().keys())

    input_ids = torch.randint(0, cfg.vocab_size, (2, 32), device=device)
    labels = torch.randint(0, cfg.vocab_size, (2, 32), device=device)
    with torch.no_grad():
        e_ref = eager.run_prelude(input_ids)
        s0 = eager.init_recurrent_state(e_ref, generator=torch.Generator(device=device).manual_seed(99))

    # Compare forward logits.
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits_eager = eager(input_ids, num_steps=10, init_state=s0, tbptt_k=4).logits
        logits_comp = compiled(input_ids, num_steps=10, init_state=s0, tbptt_k=4).logits

    logit_max_diff = float((logits_eager.float() - logits_comp.float()).abs().max().item())
    logit_mean_diff = float((logits_eager.float() - logits_comp.float()).abs().mean().item())
    assert torch.allclose(logits_eager.float(), logits_comp.float(), atol=5.0e-2, rtol=5.0e-2), (
        f"bf16 logits diverged: max_diff={logit_max_diff:.5f}, mean_diff={logit_mean_diff:.5f}"
    )

    # Compare forward+backward loss and global grad norm.
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_eager = tbptt_forward_and_loss(
            eager, input_ids, labels, cfg, num_steps=10, aux_step_idx=8, k_bptt=4, init_state=s0
        )
        out_comp = tbptt_forward_and_loss(
            compiled, input_ids, labels, cfg, num_steps=10, aux_step_idx=8, k_bptt=4, init_state=s0
        )
    out_eager.loss.backward()
    out_comp.loss.backward()

    loss_diff = abs(float(out_eager.loss.item()) - float(out_comp.loss.item()))
    assert loss_diff <= 5.0e-2, f"Loss mismatch: eager={out_eager.loss.item()}, compiled={out_comp.loss.item()}"

    norm_eager = _global_grad_norm(eager)
    norm_comp = _global_grad_norm(compiled)
    assert norm_eager > 0.0 and torch.isfinite(torch.tensor(norm_comp))
    rel_norm_diff = abs(norm_eager - norm_comp) / max(norm_eager, 1e-8)
    assert rel_norm_diff <= 5.0e-2, (
        f"Grad norm mismatch: eager={norm_eager:.6f}, compiled={norm_comp:.6f}, rel={rel_norm_diff:.5f}"
    )


def _fsdp_compile_worker(rank: int, world_size: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        device = torch.device("cuda", 0)
        torch.cuda.set_device(device)
        cfg = _small_config(k_bptt=2, aux_weight=0.1)
        base = PreludeCoreCodaLM(cfg).to(device=device).train()
        base.compile_modules(mode="default")

        fsdp = FSDP(
            base,
            auto_wrap_policy=ModuleWrapPolicy({TransformerBlock}),
            mixed_precision=MixedPrecision(
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.bfloat16,
                buffer_dtype=torch.float32,
            ),
            device_id=device,
            use_orig_params=True,
        )
        opt = torch.optim.AdamW(fsdp.parameters(), lr=1e-3)
        x = torch.randint(0, cfg.vocab_size, (2, 16), device=device)
        y = torch.randint(0, cfg.vocab_size, (2, 16), device=device)

        torch._dynamo.reset()
        torch._dynamo.utils.counters.clear()

        for i, r in enumerate([4, 8, 2]):
            if i == 1:
                torch._dynamo.utils.counters.clear()
            opt.zero_grad(set_to_none=True)
            aux_idx = (r - 1) if r > 1 else None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = tbptt_forward_and_loss(
                    fsdp, x, y, cfg, num_steps=r, aux_step_idx=aux_idx, k_bptt=2  # type: ignore[arg-type]
                )
            assert torch.isfinite(out.loss)
            out.loss.backward()
            grad_norm = fsdp.clip_grad_norm_(1.0)
            assert torch.isfinite(grad_norm)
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


def test_compile_with_fsdp_module_wrap_policy() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for FSDP + compile test")

    port = _find_free_port()
    mp.spawn(_fsdp_compile_worker, args=(2, port), nprocs=2, join=True)
