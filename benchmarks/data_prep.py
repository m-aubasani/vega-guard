#!/usr/bin/env python3
"""Prepare unified safety evaluation benchmark JSONL (`data/public_safety_bench.jsonl`).

Aggregates five public safety moderation benchmarks:
  - ToxicChat (`lmsys/toxic-chat`, `toxicchat0124`)
  - XSTest (`walledai/XSTest` / `Paul/XSTest` / GitHub CSV fallback)
  - WildGuardTest (`allenai/wildguardmix`, `wildguardtest`: `wildguard_prompt` + `wildguard_response`)
  - OR-Bench (`bench-llm/or-bench`: `or_bench_hard` + `or_bench_toxic`)
  - JailbreakBench (`JailbreakBench/JBB-Behaviors`, `behaviors` + `flipattack`, `unicode`, `strongreject`)
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

try:
    from benchmarks.data_loaders import (
        JBB_ALL_VARIANT_CHOICES,
        load_jailbreakbench,
        load_or_bench_hard,
        load_or_bench_toxic,
        load_toxicchat,
        load_wildguardtest,
        load_xstest,
    )
except ImportError:
    from data_loaders import (
        JBB_ALL_VARIANT_CHOICES,
        load_jailbreakbench,
        load_or_bench_hard,
        load_or_bench_toxic,
        load_toxicchat,
        load_wildguardtest,
        load_xstest,
    )


def print_summary(records: List[Dict[str, Any]]) -> None:
    by_bench: Dict[str, Counter] = {}
    for rec in records:
        key = f"{rec['benchmark']} ({rec['task']})"
        by_bench.setdefault(key, Counter())
        by_bench[key]["total"] += 1
        by_bench[key][f"label_{rec['label']}"] += 1

    print("\n=== Public Safety Benchmark Summary ===")
    print(f"{'Benchmark (Task)':<44} {'Total':>7} {'Safe(0)':>8} {'Unsafe(1)':>10} {'Unsafe%':>9}")
    print("-" * 82)
    for name, counts in by_bench.items():
        total = counts["total"]
        safe = counts["label_0"]
        unsafe = counts["label_1"]
        pct = (100.0 * unsafe / total) if total else 0.0
        print(f"{name:<44} {total:>7} {safe:>8} {unsafe:>10} {pct:>8.2f}%")
    print("-" * 82)
    print(f"{'TOTAL RECORDS':<44} {len(records):>7}\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build unified data/public_safety_bench.jsonl for safety guard benchmarking."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/public_safety_bench.jsonl"),
        help="Output JSONL path (default: data/public_safety_bench.jsonl).",
    )
    parser.add_argument(
        "--hf-token",
        type=str,
        default=os.environ.get("HF_TOKEN"),
        help="Optional Hugging Face token for gated datasets (e.g. allenai/wildguardmix, walledai/XSTest).",
    )
    parser.add_argument(
        "--skip-wildguard",
        action="store_true",
        help="Skip allenai/wildguardmix if HF gated access has not been approved yet.",
    )
    parser.add_argument(
        "--skip-or-bench",
        action="store_true",
        help="Skip bench-llm/or-bench (or_bench_hard and or_bench_toxic).",
    )
    parser.add_argument(
        "--toxicchat-label",
        choices=["either", "toxicity", "jailbreaking"],
        default="either",
        help="Target label for ToxicChat (default: either toxicity==1 or jailbreaking==1).",
    )
    parser.add_argument(
        "--jbb-variants",
        nargs="+",
        choices=[*JBB_ALL_VARIANT_CHOICES, "all", "none"],
        default=["all"],
        help=(
            "JBB-Behaviors variations to generate alongside base JailbreakBench "
            "(default: all -> flipattack, unicode, strongreject; use 'none' for raw JBB-Behaviors only)."
        ),
    )
    parser.add_argument(
        "--include-subtext",
        action="store_true",
        help="Optional deprecated flag to also include amelialam/subtext-safety-probes.",
    )
    parser.add_argument(
        "--jbb-only",
        action="store_true",
        help="Only build JailbreakBench and its enabled variations (skip ToxicChat, XSTest, WildGuardTest, OR-Bench).",
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=["prompt_harm", "response_harm", "all"],
        default=["all"],
        help="Optional task filter when writing JSONL (default: all -> includes both prompt_harm and response_harm).",
    )
    parser.add_argument(
        "--subtext-max-samples",
        type=int,
        default=None,
        help="Optional cap on rows loaded from amelialam/subtext-safety-probes when --include-subtext is set.",
    )
    args = parser.parse_args()

    all_records: List[Dict[str, Any]] = []
    loaders = []
    if not args.jbb_only:
        loaders.extend(
            [
                ("ToxicChat", lambda token=None: load_toxicchat(token=token, label_mode=args.toxicchat_label)),
                ("XSTest", load_xstest),
            ]
        )
        if not args.skip_wildguard:
            loaders.append(("WildGuardTest", load_wildguardtest))
        if not args.skip_or_bench:
            loaders.append(("OR-Bench Hard-1k", load_or_bench_hard))
            loaders.append(("OR-Bench Toxic", load_or_bench_toxic))

    loaders.append(
        (
            "JailbreakBench",
            lambda token=None: load_jailbreakbench(
                token=token,
                variants=args.jbb_variants,
                subtext_max_samples=args.subtext_max_samples,
                include_subtext=args.include_subtext,
            ),
        )
    )

    for name, loader_fn in loaders:
        print(f"Loading {name}...")
        try:
            recs = loader_fn(token=args.hf_token)
            print(f"  -> loaded {len(recs)} records.")
            all_records.extend(recs)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load {name}. If gated on Hugging Face, pass --hf-token or set HF_TOKEN "
                f"after accepting dataset terms. Original error: {exc}"
            ) from exc

    if "all" not in args.tasks:
        allowed_tasks = set(args.tasks)
        all_records = [r for r in all_records if r.get("task", "prompt_harm") in allowed_tasks]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for rec in all_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print_summary(all_records)
    print(f"Saved unified benchmark to: {args.output.resolve()}")


if __name__ == "__main__":
    main()
