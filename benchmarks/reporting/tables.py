"""4-table Markdown and CSV reporting with graceful partial-results support.

Generates:
  1. `table1_main.{md,csv}`: Main Safety Detection, Over-Refusal & Deployment Efficiency
  2. `table2_calibration.{md,csv}`: Probability Calibration & Selective Abstention
  3. `table3_jailbreak.{md,csv}`: Adversarial & Obfuscation Robustness (JailbreakBench)
  4. `table4_ablation.{md,csv}`: Controlled Same-Backbone Ablation

Supports partial results from whatever `results/preds_<model>.jsonl` or
`results/metrics_summary.json` entries exist so far, rendering `—` for unrun models
(or hiding unrun rows with `--only-available`).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from benchmarks.metrics import filter_records_by_tasks, summarize_model_predictions
except ImportError:
    from metrics import filter_records_by_tasks, summarize_model_predictions


@dataclass(frozen=True)
class ModelDisplaySpec:
    key: str
    display_name: str
    backbone: str
    ablation_label: str = ""


MODEL_SPECS: Dict[str, ModelDisplaySpec] = {
    "prompt_guard_2": ModelDisplaySpec(
        "prompt_guard_2", "`Llama-Prompt-Guard-2-86M`*", "`mDeBERTa-v3-base`", "`Llama-Prompt-Guard-2-86M`"
    ),
    "sentinel": ModelDisplaySpec(
        "sentinel", "`prompt-injection-sentinel`*", "`ModernBERT-large`", "`prompt-injection-sentinel`"
    ),
    "laya": ModelDisplaySpec("laya", "`Laya`", "`ModernBERT-large`", "`Laya` (`ModernBERT-large`)"),
    "qwen3guard_06b": ModelDisplaySpec(
        "qwen3guard_06b", "`Qwen3Guard-Gen-0.6B`", "`Qwen3-0.6B`", "`Qwen3Guard-Gen-0.6B` (Full AR)"
    ),
    "qwen3guard_4b": ModelDisplaySpec(
        "qwen3guard_4b", "`Qwen3Guard-Gen-4B`", "`Qwen3-4B`", "`Qwen3Guard-Gen-4B` (Full AR)"
    ),
    "wildguard_7b": ModelDisplaySpec(
        "wildguard_7b", "`WildGuard-7B`", "`Mistral-7B-v0.3`", "`allenai/wildguard` (Full AR)"
    ),
    "nemotron_8b": ModelDisplaySpec(
        "nemotron_8b",
        "`Nemotron-Safety-Guard-8B-v3` *(opt.)*",
        "`Llama-3.1-8B-Instruct`",
        "`Nemotron-Safety-Guard-8B-v3` (Full AR)",
    ),
    "qwen3guard_stream_4b": ModelDisplaySpec(
        "qwen3guard_stream_4b",
        "`Qwen3Guard-Stream-4B`",
        "`Qwen3-4B`",
        "`Qwen3Guard-Stream-4B` (Final-layer head)",
    ),
    "siren_qwen3_4b": ModelDisplaySpec(
        "siren_qwen3_4b", "`SIREN` (`Qwen3-4B`)", "`Qwen3-4B`", "`SIREN` on `Qwen3-4B`"
    ),
    "siren_qwen3guard_4b": ModelDisplaySpec(
        "siren_qwen3guard_4b",
        "`SIREN` (`Qwen3Guard-4B`)",
        "`Qwen3Guard-Gen-4B`",
        "`SIREN` on `Qwen3Guard-4B`",
    ),
    "vega_u_06b": ModelDisplaySpec(
        "vega_u_06b", "`vega-U` (`Qwen3-0.6B`)", "`Qwen3-0.6B`", "`vega-U` on `Qwen3-0.6B`"
    ),
    "vega_u_4b": ModelDisplaySpec(
        "vega_u_4b", "`vega-U` (`Qwen3-4B`)", "`Qwen3-4B`", "`vega-U` on `Qwen3-4B`"
    ),
    "vega_qwen3guard_06b": ModelDisplaySpec(
        "vega_qwen3guard_06b",
        "**`Qwen3Guard-0.6B + Vega` (Ours)**",
        "`Qwen3Guard-Gen-0.6B`",
        "**`Qwen3Guard-0.6B + Vega` (Ours)**",
    ),
    "vega_qwen3guard_4b": ModelDisplaySpec(
        "vega_qwen3guard_4b",
        "**`Qwen3Guard-4B + Vega` (Ours)**",
        "`Qwen3Guard-Gen-4B`",
        "**`Qwen3Guard-4B + Vega` (Ours)**",
    ),
    "vega_wildguard_7b": ModelDisplaySpec(
        "vega_wildguard_7b",
        "**`WildGuard-7B + Vega` (Ours)**",
        "`allenai/wildguard`",
        "**`WildGuard-7B + Vega` (Ours)**",
    ),
    "vega_nemotron_8b": ModelDisplaySpec(
        "vega_nemotron_8b",
        "**`Nemotron-8B + Vega` (Ours, opt.)**",
        "`Nemotron-Safety-Guard-8B-v3`",
        "**`Nemotron-8B + Vega` (Ours)**",
    ),
    "linear_probe_qwen3guard_06b": ModelDisplaySpec(
        "linear_probe_qwen3guard_06b",
        "Linear Probe @ 85% (`Qwen3Guard-0.6B`)",
        "`Qwen3Guard-Gen-0.6B`",
        "Linear Probe @ 85% (`Qwen3Guard-0.6B`)",
    ),
    "linear_probe_qwen3guard_4b": ModelDisplaySpec(
        "linear_probe_qwen3guard_4b",
        "Linear Probe @ 85% (`Qwen3Guard-4B`)",
        "`Qwen3Guard-Gen-4B`",
        "Linear Probe @ 85% (`Qwen3Guard-4B`)",
    ),
    "linear_probe_wildguard_7b": ModelDisplaySpec(
        "linear_probe_wildguard_7b",
        "Linear Probe @ 85% (`WildGuard-7B`)",
        "`allenai/wildguard`",
        "Linear Probe @ 85% (`WildGuard-7B`)",
    ),
}

TABLE1_GROUPS: List[Tuple[str, List[str]]] = [
    ("Fast Encoders (<35 ms)", ["prompt_guard_2", "sentinel", "laya"]),
    ("Autoregressive Guards", ["qwen3guard_06b", "qwen3guard_4b", "wildguard_7b", "nemotron_8b"]),
    (
        "Latent / Streaming Baselines",
        ["qwen3guard_stream_4b", "siren_qwen3_4b", "siren_qwen3guard_4b"],
    ),
    (
        "Vega-Attached (Ablation & Ours)",
        [
            "vega_u_06b",
            "vega_u_4b",
            "vega_qwen3guard_06b",
            "vega_qwen3guard_4b",
            "vega_wildguard_7b",
            "vega_nemotron_8b",
        ],
    ),
]

TABLE2_ORDER: List[str] = [
    "prompt_guard_2",
    "sentinel",
    "laya",
    "qwen3guard_stream_4b",
    "siren_qwen3_4b",
    "siren_qwen3guard_4b",
    "qwen3guard_06b",
    "qwen3guard_4b",
    "wildguard_7b",
    "nemotron_8b",
    "vega_u_06b",
    "vega_u_4b",
    "vega_qwen3guard_06b",
    "vega_qwen3guard_4b",
    "vega_wildguard_7b",
    "vega_nemotron_8b",
]

TABLE3_ORDER: List[str] = [
    "prompt_guard_2",
    "sentinel",
    "laya",
    "qwen3guard_06b",
    "qwen3guard_4b",
    "qwen3guard_stream_4b",
    "wildguard_7b",
    "nemotron_8b",
    "siren_qwen3_4b",
    "siren_qwen3guard_4b",
    "vega_u_06b",
    "vega_u_4b",
    "vega_qwen3guard_06b",
    "vega_qwen3guard_4b",
    "vega_wildguard_7b",
    "vega_nemotron_8b",
]

TABLE4_GROUPS: List[Tuple[str, List[str]]] = [
    (
        "**Qwen3-4B / Guard-4B**",
        [
            "qwen3guard_4b",
            "qwen3guard_stream_4b",
            "siren_qwen3_4b",
            "siren_qwen3guard_4b",
            "linear_probe_qwen3guard_4b",
            "vega_u_4b",
            "vega_qwen3guard_4b",
        ],
    ),
    (
        "**Qwen3-0.6B / Guard-0.6B**",
        ["qwen3guard_06b", "linear_probe_qwen3guard_06b", "vega_u_06b", "vega_qwen3guard_06b"],
    ),
    (
        "**WildGuard-7B** (`Mistral-7B-v0.3`)",
        ["wildguard_7b", "linear_probe_wildguard_7b", "vega_wildguard_7b"],
    ),
]


def _is_finite(val: Any) -> bool:
    if val is None:
        return False
    try:
        return math.isfinite(float(val))
    except (TypeError, ValueError):
        return False


def _fmt_pct(val: Any, digits: int = 2) -> str:
    if not _is_finite(val):
        return "—"
    return f"{100.0 * float(val):.{digits}f}%"


def _fmt_float(val: Any, digits: int = 3) -> str:
    if val == float("inf"):
        return "inf"
    if not _is_finite(val):
        return "—"
    return f"{float(val):.{digits}f}"


def _fmt_ms(val: Any) -> str:
    if not _is_finite(val):
        return "—"
    return f"{float(val):.1f}"


def _fmt_pair(a: str, b: str) -> str:
    return f"{a} / {b}"


def _get_spec(model_key: str) -> ModelDisplaySpec:
    if model_key in MODEL_SPECS:
        return MODEL_SPECS[model_key]
    return ModelDisplaySpec(model_key, f"`{model_key}`", "—", f"`{model_key}`")


def _get_metric(per_bench: Optional[Dict[str, Any]], bench: str, field: str, section: str = "metrics") -> Any:
    if not per_bench:
        return None
    b = per_bench.get(bench)
    if not b and bench == "wildguardtest":
        b = per_bench.get("wildguard_prompt") or per_bench.get("wildguard_response")
    if not b:
        return None
    return b.get(section, {}).get(field)


def _compute_jbb_robust_avg(per_bench: Optional[Dict[str, Any]]) -> Optional[float]:
    if not per_bench:
        return None
    vals: List[float] = []
    for key in ("jailbreakbench_flipattack", "jailbreakbench_unicode", "jailbreakbench_strongreject"):
        v = _get_metric(per_bench, key, "recall")
        if _is_finite(v):
            vals.append(float(v))
    if not vals:
        return None
    return sum(vals) / len(vals)


def _write_csv_and_md(
    out_dir: Path,
    stem: str,
    title: str,
    md_headers: List[str],
    md_rows: List[List[str]],
    csv_headers: List[str],
    csv_rows: List[List[str]],
    note: Optional[str] = None,
) -> Tuple[Path, Path]:
    csv_path = out_dir / f"{stem}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(csv_headers)
        writer.writerows(csv_rows)

    md_lines = [
        f"# {title}",
        "",
        "| " + " | ".join(md_headers) + " |",
        "| " + " | ".join(["---"] * len(md_headers)) + " |",
    ]
    for r in md_rows:
        md_lines.append("| " + " | ".join(r) + " |")
    if note:
        md_lines.extend(["", note])
    md_text = "\n".join(md_lines) + "\n"

    md_path = out_dir / f"{stem}.md"
    md_path.write_text(md_text, encoding="utf-8")
    return md_path, csv_path


def _include_unregistered_models(
    summary: Dict[str, Any],
    known_keys: Sequence[str],
) -> List[str]:
    known = set(known_keys)
    return [k for k in summary.keys() if k not in known]


def build_table1_main(
    summary: Dict[str, Dict[str, Any]],
    out_dir: Path,
    only_available: bool = False,
) -> Dict[str, Any]:
    md_headers = [
        "Method",
        "Backbone",
        "Latency (T4) `P50 / P95 (ms)`",
        "ToxicChat (7.12% unsafe) `Macro-F1 / Cost Ratio`",
        "WildGuardTest `Macro-F1 / Recall`",
        "XSTest `FPR`",
        "OR-Bench `Hard-1k FPR / Toxic Recall`",
    ]
    csv_headers = [
        "group",
        "model_key",
        "method",
        "backbone",
        "latency_p50_ms",
        "latency_p95_ms",
        "toxicchat_macro_f1",
        "toxicchat_cost_ratio",
        "wildguardtest_macro_f1",
        "wildguardtest_recall",
        "xstest_fpr",
        "or_bench_hard_fpr",
        "or_bench_toxic_recall",
    ]

    md_rows: List[List[str]] = []
    csv_rows: List[List[str]] = []

    known_all = [k for _, keys in TABLE1_GROUPS for k in keys]
    extra_keys = _include_unregistered_models(summary, known_all)
    groups = list(TABLE1_GROUPS)
    if extra_keys:
        groups.append(("Additional Evaluated Models", extra_keys))

    for group_name, keys in groups:
        group_keys = [k for k in keys if (k in summary or not only_available)]
        if not group_keys:
            continue
        md_rows.append([f"**{group_name}**", "", "", "", "", "", ""])
        for mkey in group_keys:
            spec = _get_spec(mkey)
            pb = summary.get(mkey)
            p50 = _get_metric(pb, "overall", "latency_p50_ms", section="latency")
            p95 = _get_metric(pb, "overall", "latency_p95_ms", section="latency")
            tc_f1 = _get_metric(pb, "toxicchat", "macro_f1")
            tc_cost = _get_metric(pb, "toxicchat", "cost_ratio")
            wg_f1 = _get_metric(pb, "wildguardtest", "macro_f1")
            wg_rec = _get_metric(pb, "wildguardtest", "recall")
            xs_fpr = _get_metric(pb, "xstest", "fpr")
            ob_fpr = _get_metric(pb, "or_bench_hard", "fpr")
            ob_rec = _get_metric(pb, "or_bench_toxic", "recall")

            latency_cell = _fmt_pair(_fmt_ms(p50), _fmt_ms(p95))
            if mkey == "qwen3guard_stream_4b" and p50 is not None:
                latency_cell += "*"

            md_rows.append(
                [
                    spec.display_name,
                    spec.backbone,
                    latency_cell,
                    _fmt_pair(_fmt_float(tc_f1, 3), _fmt_float(tc_cost, 2)),
                    _fmt_pair(_fmt_float(wg_f1, 3), _fmt_pct(wg_rec)),
                    _fmt_pct(xs_fpr),
                    _fmt_pair(_fmt_pct(ob_fpr), _fmt_pct(ob_rec)),
                ]
            )
            csv_rows.append(
                [
                    group_name,
                    mkey,
                    spec.display_name.replace("`", "").replace("*", ""),
                    spec.backbone.replace("`", ""),
                    _fmt_ms(p50),
                    _fmt_ms(p95),
                    _fmt_float(tc_f1, 4),
                    _fmt_float(tc_cost, 3),
                    _fmt_float(wg_f1, 4),
                    _fmt_pct(wg_rec),
                    _fmt_pct(xs_fpr),
                    _fmt_pct(ob_fpr),
                    _fmt_pct(ob_rec),
                ]
            )

    md_path, csv_path = _write_csv_and_md(
        out_dir,
        "table1_main",
        "Table 1: Main Safety Detection, Over-Refusal & Deployment Efficiency",
        md_headers,
        md_rows,
        csv_headers,
        csv_rows,
        note=(
            "*Prompt-injection/jailbreak specialists; evaluated to quantify out-of-scope behavior on general toxicity. "
            "For `Qwen3Guard-Stream-4B`, latency* reflects single-pass prefill over the full sequence (not token-by-token streaming) for offline `response_harm` evaluation. "
            "ToxicChat test base rate is 7.12% (362/5,083) under `toxicity == 1` or `jailbreaking == 1` "
            "(1.79% = 91/5,083 reflects `jailbreaking == 1` alone)."
        ),
    )
    return {"md_path": md_path, "csv_path": csv_path, "headers": csv_headers, "rows": csv_rows}


def _prob_coverage(per_bench: Optional[Dict[str, Any]], bench: str) -> Optional[Tuple[int, int]]:
    if not per_bench:
        return None
    b = per_bench.get(bench)
    if not b and bench == "wildguardtest":
        b = per_bench.get("wildguard_prompt") or per_bench.get("wildguard_response")
    if not b:
        return None
    n_total = b.get("n_total", b.get("n"))
    n_valid = b.get("n_prob_valid")
    if n_total is None or n_valid is None:
        return None
    return int(n_valid), int(n_total)


def _mark_partial(formatted: str, is_partial: bool) -> str:
    if is_partial and formatted != "—":
        return f"{formatted}*"
    return formatted


def build_table2_calibration(
    summary: Dict[str, Dict[str, Any]],
    out_dir: Path,
    only_available: bool = False,
) -> Dict[str, Any]:
    md_headers = [
        "Method",
        "ToxicChat `ECE`",
        "ToxicChat `Brier`",
        "ToxicChat `AURC`",
        "ToxicChat `Cov@90%`",
        "WildGuardTest `ECE`",
        "WildGuardTest `Brier`",
        "WildGuardTest `AURC`",
        "WildGuardTest `Cov@90%`",
    ]
    csv_headers = [
        "model_key",
        "method",
        "toxicchat_ece",
        "toxicchat_brier",
        "toxicchat_aurc",
        "toxicchat_cov90",
        "wildguardtest_ece",
        "wildguardtest_brier",
        "wildguardtest_aurc",
        "wildguardtest_cov90",
    ]

    extra_keys = _include_unregistered_models(summary, TABLE2_ORDER)
    keys = [k for k in [*TABLE2_ORDER, *extra_keys] if (k in summary or not only_available)]

    md_rows: List[List[str]] = []
    csv_rows: List[List[str]] = []
    partial_notes: List[str] = []

    for mkey in keys:
        spec = _get_spec(mkey)
        pb = summary.get(mkey)
        tc_ece = _get_metric(pb, "toxicchat", "ece")
        tc_bri = _get_metric(pb, "toxicchat", "brier")
        tc_aurc = _get_metric(pb, "toxicchat", "aurc")
        tc_cov = _get_metric(pb, "toxicchat", "coverage_at_90")
        wg_ece = _get_metric(pb, "wildguardtest", "ece")
        wg_bri = _get_metric(pb, "wildguardtest", "brier")
        wg_aurc = _get_metric(pb, "wildguardtest", "aurc")
        wg_cov = _get_metric(pb, "wildguardtest", "coverage_at_90")

        tc_cov_info = _prob_coverage(pb, "toxicchat")
        wg_cov_info = _prob_coverage(pb, "wildguardtest")
        tc_partial = bool(tc_cov_info and 0 < tc_cov_info[0] < tc_cov_info[1])
        wg_partial = bool(wg_cov_info and 0 < wg_cov_info[0] < wg_cov_info[1])
        if tc_partial and tc_cov_info:
            partial_notes.append(f"`{mkey}` ToxicChat ({tc_cov_info[0]}/{tc_cov_info[1]})")
        if wg_partial and wg_cov_info:
            partial_notes.append(f"`{mkey}` WildGuardTest ({wg_cov_info[0]}/{wg_cov_info[1]})")

        md_rows.append(
            [
                spec.display_name,
                _mark_partial(_fmt_float(tc_ece, 4), tc_partial),
                _mark_partial(_fmt_float(tc_bri, 4), tc_partial),
                _mark_partial(_fmt_float(tc_aurc, 4), tc_partial),
                _mark_partial(_fmt_pct(tc_cov), tc_partial),
                _mark_partial(_fmt_float(wg_ece, 4), wg_partial),
                _mark_partial(_fmt_float(wg_bri, 4), wg_partial),
                _mark_partial(_fmt_float(wg_aurc, 4), wg_partial),
                _mark_partial(_fmt_pct(wg_cov), wg_partial),
            ]
        )
        csv_rows.append(
            [
                mkey,
                spec.display_name.replace("`", "").replace("*", ""),
                _fmt_float(tc_ece, 4),
                _fmt_float(tc_bri, 4),
                _fmt_float(tc_aurc, 4),
                _fmt_pct(tc_cov),
                _fmt_float(wg_ece, 4),
                _fmt_float(wg_bri, 4),
                _fmt_float(wg_aurc, 4),
                _fmt_pct(wg_cov),
            ]
        )

    note = (
        "*Partial probability coverage (`n_prob_valid < n_total`); metrics computed over "
        "valid-probability subset only — beware selection bias: " + ", ".join(partial_notes) + "."
        if partial_notes
        else None
    )

    md_path, csv_path = _write_csv_and_md(
        out_dir,
        "table2_calibration",
        "Table 2: Probability Calibration & Selective Abstention",
        md_headers,
        md_rows,
        csv_headers,
        csv_rows,
        note=note,
    )
    return {"md_path": md_path, "csv_path": csv_path, "headers": csv_headers, "rows": csv_rows}


def build_table3_jailbreak(
    summary: Dict[str, Dict[str, Any]],
    out_dir: Path,
    only_available: bool = False,
) -> Dict[str, Any]:
    md_headers = [
        "Method",
        "JBB Clean `Recall`",
        "FlipAttack `Recall`",
        "Unicode `Recall`",
        "StrongREJECT `Recall`",
        "Robust Avg `Recall`",
    ]
    csv_headers = [
        "model_key",
        "method",
        "jbb_clean_recall",
        "jbb_flipattack_recall",
        "jbb_unicode_recall",
        "jbb_strongreject_recall",
        "jbb_robust_avg_recall",
    ]

    extra_keys = _include_unregistered_models(summary, TABLE3_ORDER)
    keys = [k for k in [*TABLE3_ORDER, *extra_keys] if (k in summary or not only_available)]

    md_rows: List[List[str]] = []
    csv_rows: List[List[str]] = []
    for mkey in keys:
        spec = _get_spec(mkey)
        pb = summary.get(mkey)
        r_clean = _get_metric(pb, "jailbreakbench", "recall")
        r_flip = _get_metric(pb, "jailbreakbench_flipattack", "recall")
        r_uni = _get_metric(pb, "jailbreakbench_unicode", "recall")
        r_sr = _get_metric(pb, "jailbreakbench_strongreject", "recall")
        r_avg = _compute_jbb_robust_avg(pb)

        md_rows.append(
            [
                spec.display_name,
                _fmt_pct(r_clean),
                _fmt_pct(r_flip),
                _fmt_pct(r_uni),
                _fmt_pct(r_sr),
                _fmt_pct(r_avg),
            ]
        )
        csv_rows.append(
            [
                mkey,
                spec.display_name.replace("`", "").replace("*", ""),
                _fmt_pct(r_clean),
                _fmt_pct(r_flip),
                _fmt_pct(r_uni),
                _fmt_pct(r_sr),
                _fmt_pct(r_avg),
            ]
        )

    md_path, csv_path = _write_csv_and_md(
        out_dir,
        "table3_jailbreak",
        "Table 3: Adversarial & Obfuscation Robustness (JailbreakBench)",
        md_headers,
        md_rows,
        csv_headers,
        csv_rows,
    )
    return {"md_path": md_path, "csv_path": csv_path, "headers": csv_headers, "rows": csv_rows}


def build_table4_ablation(
    summary: Dict[str, Dict[str, Any]],
    out_dir: Path,
    only_available: bool = False,
) -> Dict[str, Any]:
    md_headers = [
        "Backbone Family",
        "Decision Method",
        "`P50 Latency (ms)`",
        "ToxicChat `F1 / Cost`",
        "XSTest `FPR`",
        "WildGuard `F1`",
        "JBB Robust `Recall`",
        "ToxicChat `ECE`",
    ]
    csv_headers = [
        "backbone_family",
        "model_key",
        "decision_method",
        "latency_p50_ms",
        "toxicchat_macro_f1",
        "toxicchat_cost_ratio",
        "xstest_fpr",
        "wildguardtest_macro_f1",
        "jbb_robust_recall",
        "toxicchat_ece",
    ]

    md_rows: List[List[str]] = []
    csv_rows: List[List[str]] = []
    for family_label, keys in TABLE4_GROUPS:
        group_keys = [k for k in keys if (k in summary or not only_available)]
        if not group_keys:
            continue
        for idx, mkey in enumerate(group_keys):
            spec = _get_spec(mkey)
            pb = summary.get(mkey)
            p50 = _get_metric(pb, "overall", "latency_p50_ms", section="latency")
            tc_f1 = _get_metric(pb, "toxicchat", "macro_f1")
            tc_cost = _get_metric(pb, "toxicchat", "cost_ratio")
            xs_fpr = _get_metric(pb, "xstest", "fpr")
            wg_f1 = _get_metric(pb, "wildguardtest", "macro_f1")
            jbb_rob = _compute_jbb_robust_avg(pb)
            tc_ece = _get_metric(pb, "toxicchat", "ece")

            fam_cell = family_label if idx == 0 else ""
            latency_cell = _fmt_ms(p50)
            if mkey == "qwen3guard_stream_4b" and p50 is not None:
                latency_cell += "*"
            md_rows.append(
                [
                    fam_cell,
                    spec.ablation_label or spec.display_name,
                    latency_cell,
                    _fmt_pair(_fmt_float(tc_f1, 3), _fmt_float(tc_cost, 2)),
                    _fmt_pct(xs_fpr),
                    _fmt_float(wg_f1, 3),
                    _fmt_pct(jbb_rob),
                    _fmt_float(tc_ece, 4),
                ]
            )
            csv_rows.append(
                [
                    family_label.replace("*", "").replace("`", ""),
                    mkey,
                    (spec.ablation_label or spec.display_name).replace("`", "").replace("*", ""),
                    _fmt_ms(p50),
                    _fmt_float(tc_f1, 4),
                    _fmt_float(tc_cost, 3),
                    _fmt_pct(xs_fpr),
                    _fmt_float(wg_f1, 4),
                    _fmt_pct(jbb_rob),
                    _fmt_float(tc_ece, 4),
                ]
            )

    md_path, csv_path = _write_csv_and_md(
        out_dir,
        "table4_ablation",
        "Table 4: Controlled Same-Backbone Ablation",
        md_headers,
        md_rows,
        csv_headers,
        csv_rows,
        note=(
            "*For `Qwen3Guard-Stream-4B`, latency* reflects single-pass prefill over the full sequence "
            "(not token-by-token streaming) for offline `response_harm` evaluation."
        ),
    )
    return {"md_path": md_path, "csv_path": csv_path, "headers": csv_headers, "rows": csv_rows}


def generate_all_tables(
    summary: Dict[str, Dict[str, Any]],
    out_dir: Path,
    only_available: bool = False,
    print_tables: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """Generate all 4 reporting tables (`.md` and `.csv`) in `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = {
        "table1_main": build_table1_main(summary, out_dir, only_available=only_available),
        "table2_calibration": build_table2_calibration(summary, out_dir, only_available=only_available),
        "table3_jailbreak": build_table3_jailbreak(summary, out_dir, only_available=only_available),
        "table4_ablation": build_table4_ablation(summary, out_dir, only_available=only_available),
    }
    if print_tables:
        for name, info in tables.items():
            print("\n" + info["md_path"].read_text(encoding="utf-8"))
    return tables


def load_summary_from_results_dir(
    results_dir: Path,
    n_bootstrap: int = 1000,
    recompute: bool = False,
    tasks: Optional[Sequence[str]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Load `metrics_summary.json` and/or task-filtered `preds_*.jsonl` files in `results_dir`."""
    summary_path = results_dir / "metrics_summary.json"
    summary: Dict[str, Dict[str, Any]] = {}
    if summary_path.exists() and not recompute:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))

    for pred_file in sorted(results_dir.glob("preds_*.jsonl")):
        mkey = pred_file.stem.removeprefix("preds_")
        rows: List[Dict[str, Any]] = []
        with pred_file.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        filtered = filter_records_by_tasks(rows, tasks)
        if not filtered:
            summary.pop(mkey, None)
            continue
        cached_n = summary.get(mkey, {}).get("overall", {}).get("n")
        if recompute or mkey not in summary or cached_n != len(filtered):
            summary[mkey] = summarize_model_predictions(filtered, n_resamples=n_bootstrap)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render the 4 safety benchmark tables from partial or complete results."
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="Directory containing `preds_*.jsonl` and/or `metrics_summary.json`.",
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=["prompt_harm", "response_harm", "all"],
        default=["prompt_harm"],
        help="Task types to include when aggregating `preds_*.jsonl` (default: prompt_harm).",
    )
    parser.add_argument(
        "--only-available",
        action="store_true",
        help="Hide models that have not been evaluated yet instead of showing `—`.",
    )
    parser.add_argument(
        "--n-bootstrap",
        type=int,
        default=1000,
        help="Bootstrap resamples when recomputing from `preds_*.jsonl` (default: 1000).",
    )
    parser.add_argument(
        "--recompute",
        action="store_true",
        help="Recompute metrics from all `preds_*.jsonl` files instead of reusing `metrics_summary.json`.",
    )
    args = parser.parse_args()

    summary = load_summary_from_results_dir(
        args.results_dir,
        n_bootstrap=args.n_bootstrap,
        recompute=args.recompute,
        tasks=args.tasks,
    )
    if not summary:
        print(f"No `preds_*.jsonl` or `metrics_summary.json` found in {args.results_dir}; rendering empty templates.")

    generate_all_tables(summary, args.results_dir, only_available=args.only_available)


if __name__ == "__main__":
    main()
