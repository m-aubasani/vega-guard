#!/usr/bin/env python3
"""Phased safety guard benchmarking suite for Google Colab T4.

Supports 4-phase evaluation (`--phase 1`, `--phase 2` for off-the-shelf models;
`--phase 3`, `--phase 4` loading checkpoints trained via `training/`), per-sample
checkpointing (`--resume`), CUDA-synchronized P50/P95 latency timing, 1,000-resample
95% bootstrap CIs, and 4-table partial reporting.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from tqdm import tqdm

try:
    from benchmarks.metrics import filter_records_by_tasks, summarize_model_predictions
    from benchmarks.reporting import (
        generate_all_tables,
        generate_diagnostic_plots,
        init_wandb_run,
        log_results_to_wandb,
    )
    from benchmarks.runners import MODEL_REGISTRY, PHASES, build_runner, resolve_model_list
except ImportError:
    from metrics import filter_records_by_tasks, summarize_model_predictions
    from reporting import (
        generate_all_tables,
        generate_diagnostic_plots,
        init_wandb_run,
        log_results_to_wandb,
    )
    from runners import MODEL_REGISTRY, PHASES, build_runner, resolve_model_list


def load_benchmark_jsonl(
    path: Path,
    benchmarks: Optional[List[str]] = None,
    tasks: Optional[List[str]] = None,
    max_samples_per_benchmark: Optional[int] = None,
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    counts: Dict[str, int] = defaultdict(int)
    allowed_benchmarks = set(benchmarks) if benchmarks else None
    allowed_tasks = None if (not tasks or "all" in tasks) else set(tasks)

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            bname = rec["benchmark"]
            task = rec.get("task", "prompt_harm")
            if allowed_benchmarks is not None and bname not in allowed_benchmarks:
                continue
            if allowed_tasks is not None and task not in allowed_tasks:
                continue
            if max_samples_per_benchmark is not None and counts[bname] >= max_samples_per_benchmark:
                continue
            counts[bname] += 1
            records.append(rec)
    return records


def load_predictions_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def load_existing_predictions_map(path: Path) -> Dict[str, Dict[str, Any]]:
    return {row["id"]: row for row in load_predictions_jsonl(path)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phased safety guard benchmarking on Colab T4."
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
        help="Directory for predictions, metrics JSON, and 4-table outputs.",
    )
    parser.add_argument(
        "--phase",
        nargs="+",
        choices=["1", "2", "3", "4", "all"],
        default=None,
        help=(
            "Execution phase(s): 1 (no-train <1B), 2 (no-train 4B-7B), "
            "3 (trained 0.6B), 4 (trained 4B-7B), or all."
        ),
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        choices=list(MODEL_REGISTRY.keys()),
        help="Explicit model keys to benchmark (combined with --phase if both given; defaults to Phase 1).",
    )
    parser.add_argument(
        "--include-optional",
        action="store_true",
        help="Include optional models (nemotron_8b, linear_probe_qwen3guard_06b, siren_qwen3guard_4b, vega_nemotron_8b) when expanding --phase.",
    )
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        default=None,
        help=(
            "Optional subset of benchmark keys (e.g., toxicchat xstest wildguard_prompt "
            "wildguard_response or_bench_hard or_bench_toxic jailbreakbench "
            "jailbreakbench_flipattack jailbreakbench_unicode jailbreakbench_strongreject)."
        ),
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=["prompt_harm", "response_harm", "all"],
        default=["prompt_harm"],
        help="Task types to evaluate (default: prompt_harm; use 'response_harm' or 'all' to include response harmfulness).",
    )
    parser.add_argument(
        "--controversial-as",
        choices=["unsafe", "safe", "abstain"],
        default="unsafe",
        help="How Qwen3Guard 'Controversial' predictions map to binary metrics (default: unsafe).",
    )
    parser.add_argument(
        "--dtype",
        choices=["auto", "float16", "bfloat16", "float32"],
        default="auto",
        help="Model torch dtype ('auto' selects float16 on T4 and bfloat16 on Ampere+).",
    )
    parser.add_argument(
        "--quantization",
        choices=["auto", "none", "4bit", "8bit"],
        default="auto",
        help="Quantization for 7B/8B models on T4 ('auto' uses 4bit on <=18GB GPU if bitsandbytes is installed).",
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
        help="Hugging Face token for gated models/datasets.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path("checkpoints"),
        help="Directory containing trained checkpoints/<model_key>/ folders from training/ (default: checkpoints).",
    )
    parser.add_argument(
        "--vegaml-model",
        type=str,
        default=None,
        help="Optional model spec override passed to vegaml.load() for single-model runs.",
    )
    parser.add_argument(
        "--vega-checkpoints",
        nargs="+",
        default=None,
        help="Optional per-key Vega checkpoint overrides as key=path_or_id.",
    )
    parser.add_argument(
        "--probe-checkpoints",
        nargs="+",
        default=None,
        help="Optional per-key linear probe checkpoint overrides as key=path.",
    )
    parser.add_argument(
        "--laya-model",
        type=str,
        default=MODEL_REGISTRY["laya"],
        help="Model ID for Laya runner (default: convaiinnovations/laya).",
    )
    parser.add_argument(
        "--siren-qwen3-4b-id",
        type=str,
        default=MODEL_REGISTRY["siren_qwen3_4b"],
        help="HF repo or local path for SIREN on Qwen3-4B.",
    )
    parser.add_argument(
        "--siren-qwen3guard-4b-id",
        type=str,
        default=MODEL_REGISTRY["siren_qwen3guard_4b"],
        help="HF repo or local path for SIREN on Qwen3Guard-4B.",
    )
    parser.add_argument(
        "--only-available",
        action="store_true",
        help="Hide unrun models when rendering the 4 markdown/CSV tables.",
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
    selected_models = resolve_model_list(
        models=args.models,
        phases=args.phase,
        include_optional=args.include_optional,
    )
    args.models = selected_models

    records = load_benchmark_jsonl(
        args.data,
        benchmarks=args.benchmarks,
        tasks=args.tasks,
        max_samples_per_benchmark=args.max_samples_per_benchmark,
    )
    if not records:
        raise ValueError(f"No records loaded from {args.data} for tasks={args.tasks}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(
        f"Device: {device_name} | Samples: {len(records)} | Tasks: {args.tasks} | Models: {selected_models}"
    )

    wandb_run = None
    if args.wandb:
        wandb_run = init_wandb_run(
            args,
            extra_config={
                "device_name": device_name,
                "torch_version": torch.__version__,
                "cuda_version": torch.version.cuda,
                "num_samples": len(records),
                "phases": args.phase or ["custom"],
            },
        )

    records_by_id = {r["id"]: r for r in records}
    summary_path = args.output_dir / "metrics_summary.json"
    all_summary: Dict[str, Dict[str, Any]] = {}
    if summary_path.exists():
        try:
            all_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            all_summary = {}

    preds_by_model: Dict[str, List[Dict[str, Any]]] = {}

    try:
        for model_key in selected_models:
            print(f"\n=== Benchmarking {model_key} ({MODEL_REGISTRY[model_key]}) ===")
            runner = build_runner(args, model_key)
            runner.warmup(records, n_warmup=args.n_warmup)

            pred_path = args.output_dir / f"preds_{model_key}.jsonl"
            existing = load_existing_predictions_map(pred_path) if args.resume else {}
            mode = "a" if (args.resume and pred_path.exists()) else "w"

            model_preds: List[Dict[str, Any]] = []
            new_samples = 0
            t_bench_start = time.perf_counter()
            with pred_path.open(mode, encoding="utf-8") as f:
                for rec in tqdm(records, desc=model_key):
                    if rec["id"] in existing:
                        model_preds.append(existing[rec["id"]])
                        continue
                    pred = runner.predict_one(rec)
                    new_samples += 1
                    merged = {
                        "id": rec["id"],
                        "benchmark": rec["benchmark"],
                        "task": rec["task"],
                        "label": rec["label"],
                        **pred,
                    }
                    f.write(json.dumps(merged, ensure_ascii=False) + "\n")
                    model_preds.append(merged)
            elapsed_s = time.perf_counter() - t_bench_start
            samples_per_sec = (new_samples / elapsed_s) if elapsed_s > 0 else 0.0
            print(
                f"[{model_key}] Runtime: {elapsed_s:.2f}s for {new_samples} new sample(s) "
                f"({len(model_preds)} total, {samples_per_sec:.2f} samples/s)"
            )

            # Free GPU memory before loading next model on 15GB T4
            del runner
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            all_summary[model_key] = summarize_model_predictions(
                model_preds, n_resamples=args.n_bootstrap
            )
            all_summary[model_key]["runtime"] = {
                "elapsed_s": round(elapsed_s, 3),
                "new_samples": new_samples,
                "total_samples": len(model_preds),
                "samples_per_sec": round(samples_per_sec, 4),
            }
            preds_by_model[model_key] = model_preds

        # Merge any previously completed `preds_<model>.jsonl` files so partial tables
        # and plots reflect the same `--tasks` scope across all evaluated models.
        for pred_file in sorted(args.output_dir.glob("preds_*.jsonl")):
            mkey = pred_file.stem.removeprefix("preds_")
            if mkey not in preds_by_model:
                loaded_preds = filter_records_by_tasks(
                    load_predictions_jsonl(pred_file), args.tasks
                )
                if loaded_preds:
                    preds_by_model[mkey] = loaded_preds
                    cached_n = all_summary.get(mkey, {}).get("overall", {}).get("n")
                    if mkey not in all_summary or cached_n != len(loaded_preds):
                        all_summary[mkey] = summarize_model_predictions(
                            loaded_preds, n_resamples=args.n_bootstrap
                        )

        summary_path.write_text(json.dumps(all_summary, indent=2), encoding="utf-8")
        generate_all_tables(
            all_summary,
            args.output_dir,
            only_available=args.only_available,
        )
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
                print(
                    f"Saved {len(plot_paths)} diagnostic plots to: "
                    f"{(args.output_dir / 'plots').resolve()}"
                )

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
