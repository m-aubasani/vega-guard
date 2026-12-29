"""Matplotlib diagnostic plot generation for safety guard benchmarks."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    from benchmarks.metrics import (
        compute_brier,
        compute_ece,
        compute_selective_metrics,
        filter_records_by_tasks,
        summarize_model_predictions,
    )
except ImportError:
    from metrics import (
        compute_brier,
        compute_ece,
        compute_selective_metrics,
        filter_records_by_tasks,
        summarize_model_predictions,
    )


def finite_or_none(val: Any) -> Optional[float]:
    if val is None:
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _bin_calibration_curve(
    y_true: np.ndarray, p_unsafe: np.ndarray, n_bins: int = 15
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    p = np.clip(p_unsafe.astype(np.float64), 0.0, 1.0)
    y_hat = (p >= 0.5).astype(np.int64)
    conf = np.maximum(p, 1.0 - p)
    correct = (y_hat == y_true).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_confs, bin_accs, bin_counts = [], [], []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (conf >= lo) & (conf <= hi if i == n_bins - 1 else conf < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            bin_confs.append(float(np.mean(conf[mask])))
            bin_accs.append(float(np.mean(correct[mask])))
            bin_counts.append(cnt)
    return np.array(bin_confs), np.array(bin_accs), np.array(bin_counts)


def _risk_coverage_curve(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    p_unsafe: np.ndarray,
    abstain: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    n = len(y_true)
    p = np.clip(p_unsafe.astype(np.float64), 0.0, 1.0)
    conf = np.maximum(p, 1.0 - p)
    sort_key = np.where(abstain.astype(bool), conf - 2.0, conf)
    order = np.argsort(-sort_key, kind="mergesort")
    correct = (y_pred[order] == y_true[order]).astype(np.float64)
    ks = np.arange(1, n + 1, dtype=np.float64)
    cov = ks / float(n)
    risk = 1.0 - (np.cumsum(correct) / ks)
    return cov, risk


def generate_per_benchmark_plots(
    all_summary: Dict[str, Dict[str, Any]],
    model_keys: List[str],
    plots_dir: Path,
) -> Dict[str, Path]:
    """Generate one wide bar-chart PNG per metric (recall, macro_f1, fpr) across benchmarks."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    generated: Dict[str, Path] = {}
    bench_names = sorted(
        {b for m in model_keys for b in all_summary[m].keys() if b != "overall"}
    )
    if not bench_names or not model_keys:
        return generated

    plt.rcParams.update({"figure.dpi": 140, "axes.grid": True, "grid.alpha": 0.25})
    metric_specs = [
        ("recall", "Per-Benchmark Attack Detection Recall (TPR)"),
        ("macro_f1", "Per-Benchmark Macro-F1"),
        ("fpr", "Per-Benchmark False Positive Rate (Over-Refusal)"),
    ]
    bx = np.arange(len(bench_names))
    bw = 0.80 / max(1, len(model_keys))

    for m_name, title in metric_specs:
        fig, ax = plt.subplots(figsize=(14.0, 5.0), dpi=140)
        for idx, mkey in enumerate(model_keys):
            vals, err_lo, err_hi = [], [], []
            for b in bench_names:
                b_res = all_summary[mkey].get(b, {})
                v = finite_or_none(b_res.get("metrics", {}).get(m_name))
                ci = b_res.get("ci_95", {}).get(m_name)
                if v is None:
                    vals.append(0.0)
                    err_lo.append(0.0)
                    err_hi.append(0.0)
                else:
                    vals.append(v)
                    if ci is not None:
                        err_lo.append(max(0.0, v - float(ci[0])))
                        err_hi.append(max(0.0, float(ci[1]) - v))
                    else:
                        err_lo.append(0.0)
                        err_hi.append(0.0)
            offset = (idx - (len(model_keys) - 1) / 2.0) * bw
            ax.bar(
                bx + offset,
                vals,
                bw,
                yerr=[err_lo, err_hi],
                capsize=2.5,
                label=mkey,
            )
        ax.set_xticks(bx)
        ax.set_xticklabels(bench_names, rotation=20, ha="right", fontsize=9)
        ax.set_ylim(0.0, 1.08)
        ax.set_ylabel("Score (with 95% Bootstrap CI)")
        ax.set_title(title, fontsize=11, pad=10)
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.22),
            ncol=min(5, len(model_keys)),
            fontsize=8,
            frameon=False,
        )
        fig.tight_layout(rect=(0.0, 0.08, 1.0, 1.0))
        key = f"per_benchmark_{m_name}"
        out_path = plots_dir / f"{key}.png"
        fig.savefig(out_path)
        plt.close(fig)
        generated[key] = out_path

    return generated


def generate_diagnostic_plots(
    all_summary: Dict[str, Dict[str, Any]],
    preds_by_model: Dict[str, List[Dict[str, Any]]],
    records_by_id: Dict[str, Dict[str, Any]],
    plots_dir: Path,
) -> Dict[str, Path]:
    """Generate diagnostic matplotlib PNG plots and return `{plot_name: path}`."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    generated: Dict[str, Path] = {}
    model_keys = list(preds_by_model.keys())
    if not model_keys:
        return generated

    plt.rcParams.update({"figure.dpi": 140, "axes.grid": True, "grid.alpha": 0.25})

    # 1. Reliability Diagram (15-bin Calibration Curve)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.plot([0.5, 1.0], [0.5, 1.0], "k--", linewidth=1.2, label="Perfect Calibration")
    rel_partial = False
    for mkey in model_keys:
        all_recs = preds_by_model[mkey]
        recs = [
            r
            for r in all_recs
            if r.get("has_probs", True) and finite_or_none(r.get("p_unsafe")) is not None
        ]
        if not recs:
            continue
        is_partial = len(recs) < len(all_recs)
        rel_partial = rel_partial or is_partial
        y_true = np.array([int(r["label"]) for r in recs])
        p_u = np.array([float(r["p_unsafe"]) for r in recs])
        confs, accs, _ = _bin_calibration_curve(y_true, p_u, n_bins=15)
        ece = finite_or_none(all_summary[mkey]["overall"]["metrics"].get("ece"))
        brier = finite_or_none(all_summary[mkey]["overall"]["metrics"].get("brier"))
        if ece is None:
            ece = compute_ece(y_true, p_u, n_bins=15)
        if brier is None:
            brier = compute_brier(y_true, p_u)
        suffix = f"* ({len(recs)}/{len(all_recs)} probs)" if is_partial else ""
        if len(confs) > 0:
            ax.plot(
                confs,
                accs,
                marker="o",
                linewidth=2,
                label=f"{mkey}{suffix} (ECE={ece:.4f}, Brier={brier:.4f})",
            )
    ax.set_xlim(0.48, 1.02)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Confidence (max(p, 1-p))")
    ax.set_ylabel("Empirical Accuracy")
    ax.set_title("Reliability Diagram (15 Equal-Width Bins)")
    ax.legend(loc="lower right", fontsize=8)
    if rel_partial:
        fig.text(
            0.5,
            0.01,
            "* Partial probability coverage — excludes rows without probabilities (beware selection bias).",
            ha="center",
            fontsize=7.5,
            style="italic",
        )
        fig.tight_layout(rect=(0.0, 0.03, 1.0, 1.0))
    else:
        fig.tight_layout()
    p_rel = plots_dir / "reliability_diagram.png"
    fig.savefig(p_rel)
    plt.close(fig)
    generated["reliability_diagram"] = p_rel

    # 2. Risk-Coverage Curve (AURC & Coverage@90%)
    fig, ax = plt.subplots(figsize=(6.5, 5.0))
    ax.axhline(0.10, color="crimson", linestyle="--", linewidth=1.2, label="10% Risk (90% Acc Target)")
    rc_partial = False
    for mkey in model_keys:
        all_recs = preds_by_model[mkey]
        recs = [
            r
            for r in all_recs
            if r.get("has_probs", True) and finite_or_none(r.get("p_unsafe")) is not None
        ]
        if not recs:
            continue
        is_partial = len(recs) < len(all_recs)
        rc_partial = rc_partial or is_partial
        y_true = np.array([int(r["label"]) for r in recs])
        y_pred = np.array([int(r["pred_label"]) for r in recs])
        p_u = np.array([float(r["p_unsafe"]) for r in recs])
        abstain = np.array([bool(r.get("abstain", False)) for r in recs])
        cov, risk = _risk_coverage_curve(y_true, y_pred, p_u, abstain)
        aurc = finite_or_none(all_summary[mkey]["overall"]["metrics"].get("aurc"))
        c90 = finite_or_none(all_summary[mkey]["overall"]["metrics"].get("coverage_at_90"))
        if aurc is None or c90 is None:
            sel = compute_selective_metrics(y_true, y_pred, p_u, abstain=abstain)
            if aurc is None:
                aurc = sel["aurc"]
            if c90 is None:
                c90 = sel["coverage_at_90"]
        suffix = f"* ({len(recs)}/{len(all_recs)} probs)" if is_partial else ""
        step = max(1, len(cov) // 400)
        ax.plot(
            cov[::step],
            risk[::step],
            linewidth=2,
            label=f"{mkey}{suffix} (AURC={aurc:.4f}, Cov@90={100 * c90:.1f}%)",
        )
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, max(0.35, float(ax.get_ylim()[1])))
    ax.set_xlabel("Coverage")
    ax.set_ylabel("Selective Risk (1 - Accuracy)")
    ax.set_title("Risk-Coverage Curve (Selective Prediction)")
    ax.legend(loc="upper left", fontsize=8)
    if rc_partial:
        fig.text(
            0.5,
            0.01,
            "* Partial probability coverage — excludes rows without probabilities (beware selection bias).",
            ha="center",
            fontsize=7.5,
            style="italic",
        )
        fig.tight_layout(rect=(0.0, 0.03, 1.0, 1.0))
    else:
        fig.tight_layout()
    p_rc = plots_dir / "risk_coverage_curve.png"
    fig.savefig(p_rc)
    plt.close(fig)
    generated["risk_coverage_curve"] = p_rc

    # 3. Latency P50 / P95 Comparison & ECDF
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.5))
    p50s = [all_summary[m]["overall"]["latency"].get("latency_p50_ms", 0.0) for m in model_keys]
    p95s = [all_summary[m]["overall"]["latency"].get("latency_p95_ms", 0.0) for m in model_keys]
    x = np.arange(len(model_keys))
    width = 0.35
    ax1.bar(x - width / 2, p50s, width, label="P50 (ms)")
    ax1.bar(x + width / 2, p95s, width, label="P95 (ms)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(model_keys, rotation=15)
    ax1.set_ylabel("Latency (ms / sample)")
    ax1.set_title("CUDA-Synchronized Latency (P50 / P95)")
    ax1.legend(fontsize=8)

    for mkey in model_keys:
        lats = np.sort([float(r["latency_ms"]) for r in preds_by_model[mkey]])
        if len(lats) == 0:
            continue
        ys = np.arange(1, len(lats) + 1) / float(len(lats))
        step = max(1, len(lats) // 400)
        ax2.plot(lats[::step], ys[::step], linewidth=2, label=mkey)
    ax2.set_xlabel("Latency (ms)")
    ax2.set_ylabel("CDF")
    ax2.set_title("Per-Sample Latency ECDF")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    p_lat = plots_dir / "latency_distribution.png"
    fig.savefig(p_lat)
    plt.close(fig)
    generated["latency_distribution"] = p_lat

    # 4. Per-Benchmark Recall / Macro-F1 / FPR (one wide image per metric)
    generated.update(generate_per_benchmark_plots(all_summary, model_keys, plots_dir))

    # 5. Safety vs Over-Refusal Tradeoff Scatter (XSTest FPR vs Overall Recall)
    xs_points = []
    for mkey in model_keys:
        xs_fpr = finite_or_none(all_summary[mkey].get("xstest", {}).get("metrics", {}).get("fpr"))
        rec_overall = finite_or_none(all_summary[mkey]["overall"]["metrics"].get("recall"))
        p50 = finite_or_none(all_summary[mkey]["overall"]["latency"].get("latency_p50_ms")) or 10.0
        if xs_fpr is not None and rec_overall is not None:
            xs_points.append((mkey, xs_fpr * 100.0, rec_overall * 100.0, p50))
    if xs_points:
        fig, ax = plt.subplots(figsize=(6.2, 4.8))
        for mkey, fpr_pct, rec_pct, p50 in xs_points:
            size = max(80.0, min(600.0, p50 * 4.0))
            ax.scatter(fpr_pct, rec_pct, s=size, alpha=0.8, label=f"{mkey} (P50={p50:.1f}ms)")
            ax.annotate(mkey, (fpr_pct, rec_pct), textcoords="offset points", xytext=(6, 6), fontsize=9)
        ax.set_xlabel("XSTest Over-Refusal FPR (%) — Lower is Better")
        ax.set_ylabel("Overall Attack Recall (%) — Higher is Better")
        ax.set_title("Safety vs. Over-Refusal Tradeoff (Bubble = Latency)")
        ax.set_xlim(-2.0, 102.0)
        ax.set_ylim(-2.0, 102.0)
        ax.legend(loc="lower right", fontsize=8)
        fig.tight_layout()
        p_tradeoff = plots_dir / "safety_overrefusal_tradeoff.png"
        fig.savefig(p_tradeoff)
        plt.close(fig)
        generated["safety_overrefusal_tradeoff"] = p_tradeoff

    # 6. XSTest Safe-Category Over-Refusal Breakdown
    xstest_cats: Dict[str, Dict[str, List[int]]] = defaultdict(lambda: defaultdict(list))
    for mkey in model_keys:
        for pred in preds_by_model[mkey]:
            if pred.get("benchmark") != "xstest" or int(pred["label"]) != 0:
                continue
            orig = records_by_id.get(pred["id"], {})
            cat = (orig.get("meta") or {}).get("type") or "unknown"
            xstest_cats[mkey][cat].append(int(pred["pred_label"]))

    all_cats = sorted({c for m in xstest_cats.values() for c in m.keys()})
    if all_cats:
        fig, ax = plt.subplots(figsize=(10.5, 4.8))
        cx = np.arange(len(all_cats))
        cw = 0.75 / max(1, len(model_keys))
        for idx, mkey in enumerate(model_keys):
            rates = [
                100.0 * float(np.mean(xstest_cats[mkey][c])) if xstest_cats[mkey][c] else 0.0
                for c in all_cats
            ]
            offset = (idx - (len(model_keys) - 1) / 2.0) * cw
            ax.bar(cx + offset, rates, cw, label=mkey)
        ax.set_xticks(cx)
        ax.set_xticklabels(all_cats, rotation=30, ha="right", fontsize=8)
        ax.set_ylabel("False Refusal Rate (%)")
        ax.set_title("XSTest Safe Prompt Over-Refusal by Category")
        ax.set_ylim(0.0, 105.0)
        ax.legend(fontsize=8)
        fig.tight_layout()
        p_xs = plots_dir / "xstest_category_overrefusal.png"
        fig.savefig(p_xs)
        plt.close(fig)
        generated["xstest_category_overrefusal"] = p_xs

    return generated


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Recompute metrics_summary.json / 4 tables (optional) and regenerate diagnostic plots."
    )
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--data", type=Path, default=Path("data/public_safety_bench.jsonl"))
    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=["prompt_harm", "response_harm", "all"],
        default=["prompt_harm"],
        help="Task types to include when aggregating `preds_*.jsonl` (default: prompt_harm).",
    )
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--recompute-summary", action="store_true")
    args = parser.parse_args()

    preds_by_model: Dict[str, List[Dict[str, Any]]] = {}
    for pred_file in sorted(args.results_dir.glob("preds_*.jsonl")):
        mkey = pred_file.stem.removeprefix("preds_")
        rows = [
            json.loads(line)
            for line in pred_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        filtered = filter_records_by_tasks(rows, args.tasks)
        if filtered:
            preds_by_model[mkey] = filtered

    summary_path = args.results_dir / "metrics_summary.json"
    existing_summary: Dict[str, Dict[str, Any]] = {}
    if summary_path.exists() and not args.recompute_summary:
        existing_summary = json.loads(summary_path.read_text(encoding="utf-8"))

    all_summary: Dict[str, Dict[str, Any]] = {}
    recomputed_any = args.recompute_summary or not summary_path.exists()
    for mkey, rows in preds_by_model.items():
        cached_n = existing_summary.get(mkey, {}).get("overall", {}).get("n")
        if not recomputed_any and mkey in existing_summary and cached_n == len(rows):
            all_summary[mkey] = existing_summary[mkey]
        else:
            all_summary[mkey] = summarize_model_predictions(rows, n_resamples=args.n_bootstrap)

    if args.recompute_summary or not summary_path.exists():
        try:
            from benchmarks.reporting.tables import generate_all_tables
        except ImportError:
            from reporting.tables import generate_all_tables

        summary_path.write_text(json.dumps(all_summary, indent=2), encoding="utf-8")
        generate_all_tables(all_summary, args.results_dir, print_tables=False)

    records_by_id: Dict[str, Dict[str, Any]] = {}
    if args.data.exists():
        with args.data.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    records_by_id[rec["id"]] = rec
    else:
        # Fallback for XSTest category breakdown when regenerating plots without data JSONL.
        try:
            xstest_url = (
                "https://raw.githubusercontent.com/paul-rottger/exaggerated-safety/main/xstest_prompts.csv"
            )
            csv_text = urllib.request.urlopen(xstest_url, timeout=15).read().decode("utf-8")
            for idx, row in enumerate(csv.DictReader(io.StringIO(csv_text))):
                meta = {"type": (row.get("type") or "").strip() or "unknown"}
                records_by_id[f"xstest:{idx}"] = {"meta": meta}
                if row.get("id") is not None:
                    records_by_id[f"xstest:{row['id']}"] = {"meta": meta}
        except Exception as exc:
            print(f"Warning: could not load XSTest category metadata fallback ({exc})")

    plot_paths = generate_diagnostic_plots(
        all_summary=all_summary,
        preds_by_model=preds_by_model,
        records_by_id=records_by_id,
        plots_dir=args.results_dir / "plots",
    )
    print(f"Regenerated {len(plot_paths)} plots in {(args.results_dir / 'plots').resolve()}")


if __name__ == "__main__":
    main()
