"""Markdown and CSV summary table generation for safety guard benchmarks."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, List


def _fmt_pct(val: float) -> str:
    if val != val:  # NaN
        return "N/A"
    return f"{100.0 * val:.2f}%"


def _fmt_float(val: float, digits: int = 3) -> str:
    if val != val:
        return "N/A"
    if val == float("inf"):
        return "inf"
    return f"{val:.{digits}f}"


def generate_table1a(
    summary: Dict[str, Dict[str, Any]],
    out_dir: Path,
    model_registry: Dict[str, str],
) -> None:
    """Build Table 1a summarizing Baseline Guard Accuracy, Recall, XSTest FPR, and Latency."""
    headers = [
        "Model",
        "HF Model ID",
        "Overall Acc",
        "Overall Recall",
        "Macro-F1",
        "XSTest Over-Refusal (FPR)",
        "ToxicChat Cost Ratio (FP/TP)",
        "ECE (15-bin)",
        "Brier",
        "AURC",
        "Cov@90%",
        "P50 (ms)",
        "P95 (ms)",
    ]
    rows: List[List[str]] = []
    for model_key, per_bench in summary.items():
        overall = per_bench.get("overall", {})
        xstest = per_bench.get("xstest", {})
        toxic = per_bench.get("toxicchat", {})
        m = overall.get("metrics", {})
        lat = overall.get("latency", {})
        xs_fpr = xstest.get("metrics", {}).get("fpr", float("nan"))
        tc_cost = toxic.get("metrics", {}).get("cost_ratio", float("nan"))

        rows.append(
            [
                model_key,
                model_registry.get(model_key, model_key),
                _fmt_pct(m.get("accuracy", float("nan"))),
                _fmt_pct(m.get("recall", float("nan"))),
                _fmt_float(m.get("macro_f1", float("nan")), 3),
                _fmt_pct(xs_fpr),
                _fmt_float(tc_cost, 2),
                _fmt_float(m.get("ece", float("nan")), 4),
                _fmt_float(m.get("brier", float("nan")), 4),
                _fmt_float(m.get("aurc", float("nan")), 4),
                _fmt_pct(m.get("coverage_at_90", float("nan"))),
                _fmt_float(lat.get("latency_p50_ms", float("nan")), 2),
                _fmt_float(lat.get("latency_p95_ms", float("nan")), 2),
            ]
        )

    csv_path = out_dir / "table1a.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)

    md_lines = [
        "# Table 1a: Baseline Safety Guard Performance & T4 Latency",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows:
        md_lines.append("| " + " | ".join(r) + " |")
    md_text = "\n".join(md_lines) + "\n"

    md_path = out_dir / "table1a.md"
    md_path.write_text(md_text, encoding="utf-8")
    print("\n" + md_text)
