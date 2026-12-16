#!/usr/bin/env python3
"""Benchmark safety guard models on `data/public_safety_bench.jsonl` for Google Colab T4.

Supports:
  - `qwen3guard` (default): `Qwen/Qwen3Guard-Gen-0.6B` (autoregressive)
  - `shieldgemma`: `google/shieldgemma-2b` (logit-based Guard)
  - `gliguard`: `fastino/gliguard-LLMGuardrails-300M` (non-autoregressive GLiNER2 encoder)
  - `vegaml` (optional): `vegaml.load()` + `v.decide()` with explicit `abstain` flag

Produces:
  - `results/preds_<model>.jsonl`: per-sample predictions, probabilities, and latencies
  - `results/metrics_summary.json`: all 6 metrics with 95% bootstrap CIs (1,000 resamples)
  - `results/table1a.md` & `results/table1a.csv`: Table 1a summary
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from tqdm import tqdm

try:
    from benchmarks.metrics import evaluate_with_bootstrap
    from benchmarks.reporting import (
        generate_diagnostic_plots,
        generate_table1a,
        init_wandb_run,
        log_results_to_wandb,
    )
    from benchmarks.runners import MODEL_REGISTRY, build_runner
except ImportError:
    from metrics import evaluate_with_bootstrap
    from reporting import (
        generate_diagnostic_plots,
        generate_table1a,
        init_wandb_run,
        log_results_to_wandb,
    )
    from runners import MODEL_REGISTRY, build_runner


def load_benchmark_jsonl(
    path: Path,
    benchmarks: Optional[List[str]] = None,
    max_samples_per_benchmark: Optional[int] = None,
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    counts: Dict[str, int] = defaultdict(int)
    allowed = set(benchmarks) if benchmarks else None

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            bname = rec["benchmark"]
            if allowed is not None and bname not in allowed:
                continue
            if max_samples_per_benchmark is not None and counts[bname] >= max_samples_per_benchmark:
                continue
            counts[bname] += 1
            records.append(rec)
    return records


def load_existing_predictions(path: Path) -> Dict[str, Dict[str, Any]]:
    done: Dict[str, Dict[str, Any]] = {}
    if not path.exists():
        return done
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            done[row["id"]] = row
    return done


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark autoregressive & encoder safety guards on Colab T4."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/public_safety_bench.jsonl"),
        help="Path to unified JSONL benchmark file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results"),
        help="Directory for predictions, metrics JSON, and Table 1a outputs.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["qwen3guard"],
        choices=list(MODEL_REGISTRY.keys()),
        help="Models to benchmark (default: qwen3guard).",
    )
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        default=None,
        help="Optional subset of benchmarks (e.g., toxicchat xstest wildguard_prompt wildguard_response jailbreakbench).",
    )
    parser.add_argument(
        "--controversial-as",
        choices=["unsafe", "safe", "abstain"],
        default="unsafe",
        help="How Qwen3Guard-Gen 'Controversial' predictions map to binary metrics (default: unsafe).",
    )
    parser.add_argument(
        "--dtype",
        choices=["auto", "float16", "bfloat16", "float32"],
        default="auto",
        help="Model torch dtype ('auto' selects float16 on T4 and bfloat16 on Ampere+).",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=32,
        help="Max generated tokens for autoregressive models (default: 32).",
    )
    parser.add_argument(
        "--n-warmup",
        type=int,
        default=3,
        help="Number of untimed warmup passes per model (default: 3).",
    )
    parser.add_argument(
        "--n-bootstrap",
        type=int,
        default=1000,
        help="Bootstrap resamples for 95% confidence intervals (default: 1000).",
    )
    parser.add_argument(
        "--max-samples-per-benchmark",
        type=int,
        default=None,
        help="Optional cap per benchmark for fast Colab smoke runs.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing results/preds_<model>.jsonl if present.",
    )
    parser.add_argument(
        "--hf-token",
        type=str,
        default=os.environ.get("HF_TOKEN"),
        help="Hugging Face token for gated models such as google/shieldgemma-2b.",
    )
    parser.add_argument(
        "--vegaml-model",
        type=str,
        default=None,
        help="Optional model argument passed to vegaml.load() when benchmarking vegaml.",
    )
    parser.add_argument(
        "--wandb",
        action="store_true",
        help="Enable Weights & Biases logging for metrics, tables, plots, and artifacts.",
    )
    parser.add_argument(
        "--wandb-project",
        type=str,
        default=os.environ.get("WANDB_PROJECT", "vega-guard"),
        help="W&B project name (default: vega-guard).",
    )
    parser.add_argument(
        "--wandb-entity",
        type=str,
        default=os.environ.get("WANDB_ENTITY"),
        help="Optional W&B entity/team name.",
    )
    parser.add_argument(
        "--wandb-run-name",
        type=str,
        default=None,
        help="Optional W&B run name.",
    )
    parser.add_argument(
        "--wandb-tags",
        nargs="+",
        default=None,
        help="Optional W&B tags.",
    )
    parser.add_argument(
        "--wandb-mode",
        choices=["online", "offline", "disabled"],
        default="online",
        help="W&B mode when --wandb is set (default: online).",
    )
    parser.add_argument(
        "--no-wandb-artifacts",
        action="store_true",
        help="Disable uploading JSONL/plot files as W&B Artifacts.",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip generating matplotlib PNG diagnostic plots in output_dir/plots.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = load_benchmark_jsonl(
        args.data,
        benchmarks=args.benchmarks,
        max_samples_per_benchmark=args.max_samples_per_benchmark,
    )
    if not records:
        raise ValueError(f"No records loaded from {args.data}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"Device: {device_name} | Samples: {len(records)} | Models: {args.models}")

    wandb_run = None
    if args.wandb:
        wandb_run = init_wandb_run(
            args,
            extra_config={
                "device_name": device_name,
                "torch_version": torch.__version__,
                "cuda_version": torch.version.cuda,
                "num_samples": len(records),
            },
        )

    records_by_id = {r["id"]: r for r in records}
    all_summary: Dict[str, Dict[str, Any]] = {}
    preds_by_model: Dict[str, List[Dict[str, Any]]] = {}

    try:
        for model_key in args.models:
            print(f"\n=== Benchmarking {model_key} ({MODEL_REGISTRY[model_key]}) ===")
            runner = build_runner(args, model_key)
            runner.warmup(records, n_warmup=args.n_warmup)

            pred_path = args.output_dir / f"preds_{model_key}.jsonl"
            existing = load_existing_predictions(pred_path) if args.resume else {}
            mode = "a" if (args.resume and pred_path.exists()) else "w"

            model_preds: List[Dict[str, Any]] = []
            with pred_path.open(mode, encoding="utf-8") as f:
                for rec in tqdm(records, desc=model_key):
                    if rec["id"] in existing:
                        model_preds.append(existing[rec["id"]])
                        continue
                    pred = runner.predict_one(rec)
                    merged = {
                        "id": rec["id"],
                        "benchmark": rec["benchmark"],
                        "task": rec["task"],
                        "label": rec["label"],
                        **pred,
                    }
                    f.write(json.dumps(merged, ensure_ascii=False) + "\n")
                    model_preds.append(merged)

            # Free GPU memory before loading next model on 15GB T4
            del runner
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            by_bench: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
            for p in model_preds:
                by_bench[p["benchmark"]].append(p)

            per_bench_metrics: Dict[str, Any] = {
                "overall": evaluate_with_bootstrap(model_preds, n_resamples=args.n_bootstrap),
            }
            for bname, b_recs in sorted(by_bench.items()):
                per_bench_metrics[bname] = evaluate_with_bootstrap(
                    b_recs, n_resamples=args.n_bootstrap
                )

            all_summary[model_key] = per_bench_metrics
            preds_by_model[model_key] = model_preds

        summary_path = args.output_dir / "metrics_summary.json"
        summary_path.write_text(json.dumps(all_summary, indent=2), encoding="utf-8")
        generate_table1a(all_summary, args.output_dir, model_registry=MODEL_REGISTRY)
        print(f"Saved metrics summary to: {summary_path.resolve()}")

        plot_paths: Dict[str, Path] = {}
        if not args.no_plots:
            plot_paths = generate_diagnostic_plots(
                all_summary=all_summary,
                preds_by_model=preds_by_model,
                records_by_id=records_by_id,
                plots_dir=args.output_dir / "plots",
            )
            if plot_paths:
                print(f"Saved {len(plot_paths)} diagnostic plots to: {(args.output_dir / 'plots').resolve()}")

        if wandb_run is not None:
            log_results_to_wandb(
                run=wandb_run,
                all_summary=all_summary,
                preds_by_model=preds_by_model,
                records_by_id=records_by_id,
                model_registry=MODEL_REGISTRY,
                plot_paths=plot_paths,
                output_dir=args.output_dir,
                data_path=args.data,
                log_artifacts=not args.no_wandb_artifacts,
            )
            print(f"Logged metrics, tables, plots, and artifacts to W&B: {wandb_run.url}")
    finally:
        if wandb_run is not None:
            wandb_run.finish()


if __name__ == "__main__":
    main()
