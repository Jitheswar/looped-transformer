#!/usr/bin/env python3
"""Test-time compute sweep runner comparing fixed-depth `r` vs. CDB adaptive halting.

Writes:
  - `<output-dir>/sweep_results.json`: full raw `lm-eval` metrics + `get_eval_stats()` per run.
  - `<output-dir>/pareto_report.md`: Markdown comparison table across depth, throughput, and tasks.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lm_eval
import torch
from lm_eval.utils import handle_non_serializable

from looped_tf.eval_adapter import LoopedTFHarnessLM

_PREFERRED_METRICS: tuple[str, ...] = (
    "acc_norm,none",
    "acc,none",
    "exact_match,flexible-extract",
    "exact_match,strict-match",
    "exact_match,none",
    "word_perplexity,none",
    "perplexity,none",
)


@dataclass(frozen=True)
class SweepRunSpec:
    label: str
    mode: str
    num_steps: int | None
    tau: float | None
    tau_str: str | None
    r_max: int | None


def _parse_limit(raw: str | None) -> int | float | None:
    if raw is None or raw.strip() == "":
        return None
    val = raw.strip()
    try:
        parsed: int | float = int(val)
    except ValueError:
        parsed = float(val)
    if not math.isfinite(parsed) or parsed <= 0:
        raise ValueError(f"limit must be a positive finite number, got {raw!r}")
    return parsed


def _pick_primary_metric(task_metrics: dict[str, Any]) -> tuple[str, float | None]:
    for key in _PREFERRED_METRICS:
        val = task_metrics.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return key, float(val)
    for key, val in task_metrics.items():
        if "stderr" in key or key == "alias":
            continue
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return key, float(val)
    return "n/a", None


def _short_metric_name(metric_key: str) -> str:
    return metric_key.split(",", 1)[0]


def _render_pareto_report(
    checkpoint: str,
    tasks: list[str],
    limit: int | float | None,
    dtype: str,
    kv_cache_mode: str,
    halting_probe: str,
    runs: list[dict[str, Any]],
) -> str:
    # Determine consistent primary metric column per task across all runs.
    task_metric_keys: dict[str, str] = {}
    for task in tasks:
        chosen = "n/a"
        for run in runs:
            task_res = (run.get("results") or {}).get(task)
            if isinstance(task_res, dict):
                key, val = _pick_primary_metric(task_res)
                if val is not None:
                    chosen = key
                    break
        task_metric_keys[task] = chosen

    task_headers = [
        f"{task} ({_short_metric_name(task_metric_keys[task])})"
        if task_metric_keys[task] != "n/a"
        else task
        for task in tasks
    ]
    headers = ["Mode", "r / tau", "Mean Depth", "Tok/s", *task_headers]
    sep = ["---", "---", "---:", "---:", *["---:" for _ in tasks]]

    lines = [
        "# Test-Time Compute Sweep & Pareto Report",
        "",
        f"- **Checkpoint**: `{checkpoint}`",
        f"- **Tasks**: `{', '.join(tasks)}`",
        f"- **Limit**: `{limit}`",
        f"- **Dtype**: `{dtype}`",
        f"- **KV Cache Mode**: `{kv_cache_mode}`",
        f"- **Halting Probe**: `{halting_probe}`",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(sep) + " |",
    ]

    for run in runs:
        stats = run.get("eval_stats") or {}
        mean_depth = float(stats.get("mean_depth", 0.0))
        tok_per_s = float(stats.get("tok_per_s", 0.0))
        row_cells = [
            str(run["mode"]),
            str(run["label"]),
            f"{mean_depth:.2f}",
            f"{tok_per_s:.1f}",
        ]
        results = run.get("results") or {}
        for task in tasks:
            task_res = results.get(task)
            metric_key = task_metric_keys[task]
            val = task_res.get(metric_key) if isinstance(task_res, dict) else None
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                row_cells.append(f"{float(val):.4f}")
            else:
                row_cells.append("n/a")
        lines.append("| " + " | ".join(row_cells) + " |")

    lines.append("")
    return "\n".join(lines)


def build_run_matrix(
    depths_raw: str,
    include_cdb: bool,
    cdb_taus_raw: str,
    r_max: int,
) -> list[SweepRunSpec]:
    if isinstance(r_max, bool) or not isinstance(r_max, int) or r_max < 1:
        raise ValueError(f"r_max must be an integer >= 1, got {r_max!r}")
    runs: list[SweepRunSpec] = []
    for item in depths_raw.split(","):
        tok = item.strip()
        if not tok:
            continue
        r = int(tok)
        if r < 1:
            raise ValueError(f"depth r must be >= 1, got {r}")
        runs.append(
            SweepRunSpec(
                label=f"r={r}",
                mode="fixed",
                num_steps=r,
                tau=None,
                tau_str=None,
                r_max=None,
            )
        )

    if include_cdb:
        for item in cdb_taus_raw.split(","):
            tau_str = item.strip()
            if not tau_str:
                continue
            tau_val = float(tau_str)
            if not math.isfinite(tau_val) or tau_val < 0.0:
                raise ValueError(f"tau must be a finite number >= 0.0, got {tau_str!r}")
            runs.append(
                SweepRunSpec(
                    label=f"cdb (tau={tau_str})",
                    mode="cdb",
                    num_steps=None,
                    tau=tau_val,
                    tau_str=tau_str,
                    r_max=int(r_max),
                )
            )
    if not runs:
        raise ValueError("No sweep runs configured. Provide --depths and/or --include-cdb.")
    return runs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sweep fixed-depth `r` and CDB halting over lm-eval tasks."
    )
    parser.add_argument("--checkpoint", type=str, required=True, help="Pretrained checkpoint dir.")
    parser.add_argument(
        "--tasks",
        type=str,
        default="arc_challenge,hellaswag,gsm8k",
        help="Comma-separated lm-eval task names.",
    )
    parser.add_argument(
        "--depths",
        type=str,
        default="4,8,16,32",
        help="Comma-separated fixed r values (empty string to skip fixed runs).",
    )
    parser.add_argument(
        "--include-cdb",
        action="store_true",
        help="Include CDB adaptive halting runs across --cdb-taus.",
    )
    parser.add_argument(
        "--cdb-taus",
        type=str,
        default="5e-4,1e-3",
        help="Comma-separated KL divergence thresholds for CDB runs.",
    )
    parser.add_argument("--r-max", type=int, default=32, help="Max depth cap for CDB runs.")
    parser.add_argument(
        "--limit",
        type=str,
        default=None,
        help="Optional per-task example limit (int count or float fraction).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="eval_results",
        help="Output directory for sweep_results.json and pareto_report.md.",
    )
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float32"])
    parser.add_argument(
        "--tokenizer",
        type=str,
        default="gpt2",
        help="Tokenizer spec: 'hf:/path/to/tokenizer.json', tiktoken encoding (e.g. 'gpt2'), or 'byte'.",
    )
    parser.add_argument(
        "--kv-cache-mode",
        type=str,
        default="recycled",
        choices=["recycled", "copy_on_exit"],
    )
    parser.add_argument(
        "--halting-probe",
        type=str,
        default="coda",
        choices=["coda", "logit_lens"],
        help="Halting probe used in CDB adaptive halting mode.",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--num-fewshot", type=int, default=None)
    args = parser.parse_args()

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    if not tasks:
        raise ValueError("At least one task must be specified via --tasks.")
    limit_val = _parse_limit(args.limit)
    run_specs = build_run_matrix(
        depths_raw=args.depths,
        include_cdb=args.include_cdb,
        cdb_taus_raw=args.cdb_taus,
        r_max=args.r_max,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    run_records: list[dict[str, Any]] = []
    for spec in run_specs:
        print(f"=== Running eval sweep: {spec.label} (mode={spec.mode}) ===")
        lm = LoopedTFHarnessLM(
            pretrained=args.checkpoint,
            dtype=args.dtype,
            tokenizer=args.tokenizer,
            halting_mode=spec.mode,
            num_steps=spec.num_steps,
            tau=spec.tau if spec.tau is not None else 5.0e-4,
            r_max=spec.r_max if spec.r_max is not None else args.r_max,
            kv_cache_mode=args.kv_cache_mode,
            halting_probe=args.halting_probe,
            batch_size=args.batch_size,
            device=args.device,
        )
        eval_out = lm_eval.simple_evaluate(
            model=lm,
            tasks=tasks,
            num_fewshot=args.num_fewshot,
            limit=limit_val,
            log_samples=False,
        )
        stats = lm.get_eval_stats()
        results_dict = (eval_out or {}).get("results", {})
        run_records.append(
            {
                "label": spec.label,
                "mode": spec.mode,
                "num_steps": spec.num_steps,
                "tau": spec.tau,
                "tau_str": spec.tau_str,
                "r_max": spec.r_max,
                "eval_stats": stats,
                "results": results_dict,
                "raw_eval_meta": {
                    k: v
                    for k, v in (eval_out or {}).items()
                    if k in {"n-shot", "configs", "versions", "groups"}
                },
            }
        )
        print(
            f"Finished {spec.label}: mean_depth={stats['mean_depth']:.2f}, "
            f"tok/s={stats['tok_per_s']:.1f}, tokens={stats['total_tokens']}"
        )
        del lm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    payload = {
        "checkpoint": str(args.checkpoint),
        "tasks": tasks,
        "limit": limit_val,
        "dtype": args.dtype,
        "tokenizer": args.tokenizer,
        "kv_cache_mode": args.kv_cache_mode,
        "halting_probe": args.halting_probe,
        "runs": run_records,
    }
    json_path = out_dir / "sweep_results.json"
    json_path.write_text(
        json.dumps(payload, indent=2, default=handle_non_serializable),
        encoding="utf-8",
    )

    report_md = _render_pareto_report(
        checkpoint=str(args.checkpoint),
        tasks=tasks,
        limit=limit_val,
        dtype=args.dtype,
        kv_cache_mode=args.kv_cache_mode,
        halting_probe=args.halting_probe,
        runs=run_records,
    )
    md_path = out_dir / "pareto_report.md"
    md_path.write_text(report_md, encoding="utf-8")

    print(f"\nWrote {json_path} and {md_path}\n")
    print(report_md)


if __name__ == "__main__":
    main()
