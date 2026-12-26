#!/usr/bin/env python3
"""Test-time compute scaling evaluator across r = 1, 2, 4, 8, 16, 32, 64 with contraction logs."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from looped_tf import LoopedTransformerConfig, PreludeCoreCodaLM, compute_step_kl


def _make_val_batch(
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    device: torch.device,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    half = seq_len // 2
    prefix = torch.randint(0, vocab_size, (batch_size, half), generator=generator)
    repeat_tail = (prefix + 1) % vocab_size
    buf = torch.cat([prefix, repeat_tail, prefix[:, :1]], dim=1)
    if buf.shape[1] < seq_len + 1:
        pad = torch.randint(
            0, vocab_size, (batch_size, seq_len + 1 - buf.shape[1]), generator=generator
        )
        buf = torch.cat([buf, pad], dim=1)
    buf = buf[:, : seq_len + 1].to(device=device, dtype=torch.long)
    return buf[:, :-1], buf[:, 1:]


@torch.no_grad()
def evaluate_scaling(
    model: PreludeCoreCodaLM,
    depths: list[int],
    num_batches: int,
    batch_size: int,
    seq_len: int,
    seed: int,
    device: torch.device,
) -> list[dict[str, float | int]]:
    model.eval()
    if not depths or any(isinstance(d, bool) or not isinstance(d, int) or d < 1 for d in depths):
        raise ValueError(f"depths must be a non-empty sequence of integers >= 1, got {depths!r}")
    if isinstance(num_batches, bool) or not isinstance(num_batches, int) or num_batches < 1:
        raise ValueError(f"num_batches must be an integer >= 1, got {num_batches!r}")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError(f"batch_size must be an integer >= 1, got {batch_size!r}")
    if isinstance(seq_len, bool) or not isinstance(seq_len, int) or seq_len < 1:
        raise ValueError(f"seq_len must be an integer >= 1, got {seq_len!r}")
    sorted_depths = sorted(set(int(d) for d in depths))
    max_r = sorted_depths[-1]
    depth_set = set(sorted_depths)
    vocab_size = model.config.vocab_size

    loss_sums: dict[int, float] = {r: 0.0 for r in sorted_depths}
    delta_sums: dict[int, float] = {r: 0.0 for r in sorted_depths}
    kl_sums: dict[int, float] = {r: 0.0 for r in sorted_depths}

    data_gen = torch.Generator().manual_seed(seed)
    state_gen = torch.Generator(device=device).manual_seed(seed + 100)

    for _ in range(num_batches):
        input_ids, labels = _make_val_batch(
            batch_size=batch_size,
            seq_len=seq_len,
            vocab_size=vocab_size,
            device=device,
            generator=data_gen,
        )
        e = model.run_prelude(input_ids)
        s = model.init_recurrent_state(e, generator=state_gen)
        loop_state = model.init_loop_state(e)
        prev_logits: torch.Tensor | None = model.run_coda(s) if 1 in depth_set else None

        for step_idx in range(max_r):
            r = step_idx + 1
            s_prev = s
            s, loop_state = model.core_step_stateful(
                s, e, loop_state=loop_state, step_idx=step_idx
            )

            need_prev_logits = (r + 1) in depth_set
            need_eval = r in depth_set

            if need_eval:
                delta_l2 = float((s.float() - s_prev.float()).norm(dim=-1).mean().item())
                logits_r = model.run_coda(s)
                loss_r = float(
                    F.cross_entropy(
                        logits_r.float().reshape(-1, vocab_size),
                        labels.reshape(-1),
                    ).item()
                )
                if prev_logits is None:
                    prev_logits = model.run_coda(s_prev)
                kl_r = float(compute_step_kl(logits_r, prev_logits).mean().item())

                loss_sums[r] += loss_r
                delta_sums[r] += delta_l2
                kl_sums[r] += kl_r
                prev_logits = logits_r if need_prev_logits else None
            elif need_prev_logits:
                prev_logits = model.run_coda(s)
            else:
                prev_logits = None

    rows: list[dict[str, float | int]] = []
    for r in sorted_depths:
        val_loss = loss_sums[r] / num_batches
        val_ppl = math.exp(min(20.0, val_loss))
        rows.append(
            {
                "r": r,
                "d_eff": r * model.config.core_layers,
                "val_loss": val_loss,
                "val_perplexity": val_ppl,
                "state_delta_l2": delta_sums[r] / num_batches,
                "adj_kl": kl_sums[r] / num_batches,
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate test-time compute scaling across depth r.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--checkpoint", type=str, help="Checkpoint dir containing model.safetensors + config.json.")
    group.add_argument("--config", type=str, help="YAML config path (evaluates freshly initialized model).")
    parser.add_argument("--depths", type=str, default="1,2,4,8,16,32,64")
    parser.add_argument("--num-batches", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--output-json", type=str, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    depths = [int(x.strip()) for x in args.depths.split(",") if x.strip()]

    if args.checkpoint:
        model = PreludeCoreCodaLM.from_pretrained(args.checkpoint, device=device, dtype=dtype)
        source = args.checkpoint
    else:
        cfg = LoopedTransformerConfig.from_yaml(args.config)
        torch.manual_seed(args.seed)
        model = PreludeCoreCodaLM(cfg).to(device=device, dtype=dtype)
        source = args.config

    rows = evaluate_scaling(
        model=model,
        depths=depths,
        num_batches=args.num_batches,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        seed=args.seed,
        device=device,
    )

    print(f"=== Test-Time Compute Scaling Report ({source}) ===")
    print(f"Architecture: {model.config.prelude_layers}-{model.config.core_layers}-{model.config.coda_layers} | D={model.config.d_model} | device={device} | dtype={dtype}")
    print("|   r | D_eff | Val Loss | Val Perplexity | ||s_k - s_{k-1}||_2 | KL(p_k || p_{k-1}) |")
    print("|----:|------:|---------:|---------------:|--------------------:|-------------------:|")
    for row in rows:
        print(
            f"| {row['r']:3d} | {row['d_eff']:5d} | {row['val_loss']:8.4f} | "
            f"{row['val_perplexity']:14.2f} | {row['state_delta_l2']:19.6f} | {row['adj_kl']:18.6e} |"
        )

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump({"source": source, "config": model.config.to_dict(), "rows": rows}, f, indent=2)
        print(f"Saved JSON scaling report to {out_path}")


if __name__ == "__main__":
    main()
