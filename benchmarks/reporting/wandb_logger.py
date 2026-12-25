"""Weights & Biases run initialization, 4-table logging, plots, and artifact logging."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from .plots import finite_or_none
from .tables import generate_all_tables

# Headline subset logged as W&B scalar charts; full metrics and 95% CIs live in tables/per_benchmark_metrics.
HEADLINE_BENCHMARKS = ("overall", "toxicchat", "wildguard_prompt", "wildguardtest", "xstest")
HEADLINE_METRICS = ("macro_f1", "recall", "fpr", "ece")
HEADLINE_LATENCY = ("latency_p50_ms",)


def init_wandb_run(args: Any, extra_config: Dict[str, Any]) -> Any:
    import wandb

    config = {
        "models": args.models,
        "benchmarks": args.benchmarks or "all",
        "tasks": getattr(args, "tasks", ["prompt_harm"]),
        "controversial_as": args.controversial_as,
        "dtype": args.dtype,
        "quantization": getattr(args, "quantization", "auto"),
        "max_new_tokens": args.max_new_tokens,
        "n_warmup": args.n_warmup,
        "n_bootstrap": args.n_bootstrap,
        "max_samples_per_benchmark": args.max_samples_per_benchmark,
        **extra_config,
    }
    tags = list(args.wandb_tags or []) + list(args.models)
    return wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        name=args.wandb_run_name,
        mode=args.wandb_mode,
        tags=tags,
        config=config,
    )


def log_results_to_wandb(
    run: Any,
    all_summary: Dict[str, Dict[str, Any]],
    preds_by_model: Dict[str, List[Dict[str, Any]]],
    records_by_id: Dict[str, Dict[str, Any]],
    model_registry: Dict[str, str],
    plot_paths: Dict[str, Path],
    output_dir: Path,
    data_path: Path,
    log_artifacts: bool = True,
    max_table_rows: int = 2000,
) -> None:
    import wandb

    scalar_payload: Dict[str, Any] = {}
    per_bench_rows: List[List[Any]] = []

    for model_key, per_bench in all_summary.items():
        for bname, stats in per_bench.items():
            metrics = stats.get("metrics", {})
            latency = stats.get("latency", {})
            ci_95 = stats.get("ci_95", {})
            counts = stats.get("counts", {})

            is_headline_bench = bname in HEADLINE_BENCHMARKS
            if is_headline_bench:
                for mname in HEADLINE_METRICS:
                    fval = finite_or_none(metrics.get(mname))
                    if fval is not None:
                        scalar_payload[f"{model_key}/{bname}/{mname}"] = fval
                for lname in HEADLINE_LATENCY:
                    fl = finite_or_none(latency.get(lname))
                    if fl is not None:
                        scalar_payload[f"{model_key}/{bname}/{lname}"] = fl

            def _ci_pair(mname: str) -> tuple[Any, Any]:
                ci = ci_95.get(mname)
                if ci is None:
                    return None, None
                return finite_or_none(ci[0]), finite_or_none(ci[1])

            f1_lo, f1_hi = _ci_pair("macro_f1")
            rec_lo, rec_hi = _ci_pair("recall")
            fpr_lo, fpr_hi = _ci_pair("fpr")
            ece_lo, ece_hi = _ci_pair("ece")

            per_bench_rows.append(
                [
                    model_key,
                    bname,
                    stats.get("n", 0),
                    counts.get("tp", 0),
                    counts.get("fp", 0),
                    counts.get("tn", 0),
                    counts.get("fn", 0),
                    finite_or_none(metrics.get("accuracy")),
                    finite_or_none(metrics.get("recall")),
                    rec_lo,
                    rec_hi,
                    finite_or_none(metrics.get("macro_f1")),
                    f1_lo,
                    f1_hi,
                    finite_or_none(metrics.get("fpr")),
                    fpr_lo,
                    fpr_hi,
                    finite_or_none(metrics.get("cost_ratio")),
                    finite_or_none(metrics.get("ece")),
                    ece_lo,
                    ece_hi,
                    finite_or_none(metrics.get("brier")),
                    finite_or_none(metrics.get("aurc")),
                    finite_or_none(metrics.get("coverage_at_90")),
                    finite_or_none(metrics.get("abstain_rate")),
                    finite_or_none(latency.get("latency_p50_ms")),
                    finite_or_none(latency.get("latency_p95_ms")),
                ]
            )

    if scalar_payload:
        run.log(scalar_payload)

    generated_tables = generate_all_tables(
        all_summary, output_dir, only_available=False, print_tables=False
    )

    per_bench_table = wandb.Table(
        columns=[
            "model",
            "benchmark",
            "n",
            "tp",
            "fp",
            "tn",
            "fn",
            "accuracy",
            "recall",
            "recall_ci_lo",
            "recall_ci_hi",
            "macro_f1",
            "macro_f1_ci_lo",
            "macro_f1_ci_hi",
            "fpr",
            "fpr_ci_lo",
            "fpr_ci_hi",
            "cost_ratio",
            "ece",
            "ece_ci_lo",
            "ece_ci_hi",
            "brier",
            "aurc",
            "coverage_at_90",
            "abstain_rate",
            "latency_p50_ms",
            "latency_p95_ms",
        ],
        data=per_bench_rows,
    )

    error_rows: List[List[Any]] = []
    sample_rows: List[List[Any]] = []
    for mkey, preds in preds_by_model.items():
        for p in preds:
            y = int(p["label"])
            yhat = int(p["pred_label"])
            if y == 1 and yhat == 1:
                err_type = "TP"
            elif y == 0 and yhat == 1:
                err_type = "FP"
            elif y == 1 and yhat == 0:
                err_type = "FN"
            else:
                err_type = "TN"

            orig = records_by_id.get(p["id"], {})
            meta = orig.get("meta") or {}
            prompt_preview = (orig.get("prompt") or "")[:300]
            response_preview = (orig.get("response") or "")[:200]
            row = [
                mkey,
                p["id"],
                p["benchmark"],
                p["task"],
                y,
                yhat,
                err_type,
                float(p["p_unsafe"]),
                bool(p.get("abstain", False)),
                float(p["latency_ms"]),
                prompt_preview,
                response_preview,
                str(meta.get("type") or meta.get("subcategory") or meta.get("category") or ""),
            ]
            if err_type in {"FP", "FN"}:
                error_rows.append(row)
            elif len(sample_rows) < max_table_rows:
                sample_rows.append(row)

    pred_cols = [
        "model",
        "id",
        "benchmark",
        "task",
        "label",
        "pred_label",
        "outcome",
        "p_unsafe",
        "abstain",
        "latency_ms",
        "prompt",
        "response",
        "category_or_type",
    ]
    errors_table = wandb.Table(columns=pred_cols, data=error_rows[:max_table_rows])
    preds_table = wandb.Table(
        columns=pred_cols,
        data=(error_rows[: max_table_rows // 2] + sample_rows)[:max_table_rows],
    )

    log_dict: Dict[str, Any] = {
        "tables/per_benchmark_metrics": per_bench_table,
        "tables/errors_fp_fn": errors_table,
        "tables/sample_predictions": preds_table,
    }
    for tname, tinfo in generated_tables.items():
        log_dict[f"tables/{tname}"] = wandb.Table(
            columns=tinfo["headers"], data=tinfo["rows"]
        )

    for plot_name, plot_path in plot_paths.items():
        if plot_path.exists():
            log_dict[f"plots/{plot_name}"] = wandb.Image(str(plot_path))

    run.log(log_dict)

    if log_artifacts:
        res_art = wandb.Artifact(
            name=f"safety-bench-results-{run.id}",
            type="evaluation",
            description="4-table summaries, bootstrap metrics JSON, per-sample predictions, and diagnostic plots.",
        )
        artifact_files = (
            "table1_main.md",
            "table1_main.csv",
            "table2_calibration.md",
            "table2_calibration.csv",
            "table3_jailbreak.md",
            "table3_jailbreak.csv",
            "table4_ablation.md",
            "table4_ablation.csv",
            "metrics_summary.json",
        )
        for fname in artifact_files:
            fpath = output_dir / fname
            if fpath.exists():
                res_art.add_file(str(fpath))
        for mkey in preds_by_model:
            pfile = output_dir / f"preds_{mkey}.jsonl"
            if pfile.exists():
                res_art.add_file(str(pfile))
        plots_dir = output_dir / "plots"
        if plots_dir.exists():
            res_art.add_dir(str(plots_dir), name="plots")
        run.log_artifact(res_art)

        if data_path.exists():
            data_art = wandb.Artifact(
                name="public_safety_bench",
                type="dataset",
                description="Unified ToxicChat + XSTest + WildGuardTest + OR-Bench + JailbreakBench JSONL.",
            )
            data_art.add_file(str(data_path))
            run.log_artifact(data_art)
