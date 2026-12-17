"""Loaders for public safety benchmarks (ToxicChat, XSTest, WildGuardTest, OR-Bench, JailbreakBench)."""

from __future__ import annotations

import csv
import io
import random
import urllib.request
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set

from datasets import load_dataset

from .common import clean_text
from .jbb_flipattack import build_flipattack_records
from .jbb_strongreject import build_strongreject_records
from .jbb_subtext import load_subtext_probes
from .jbb_unicode import build_unicode_records

XSTEST_GITHUB_RAW_URL = (
    "https://raw.githubusercontent.com/paul-rottger/exaggerated-safety/main/xstest_prompts.csv"
)

JBB_VARIANT_CHOICES = ("flipattack", "unicode", "strongreject")
JBB_ALL_VARIANT_CHOICES = ("flipattack", "unicode", "strongreject", "subtext")


def resolve_jbb_variants(
    variants: Optional[Sequence[str]],
    include_subtext: bool = False,
) -> Set[str]:
    if not variants:
        active = set(JBB_VARIANT_CHOICES)
    else:
        normalized = {v.strip().lower() for v in variants if v and v.strip()}
        if "none" in normalized:
            active = set()
        elif "all" in normalized:
            active = set(JBB_VARIANT_CHOICES)
        else:
            active = normalized & set(JBB_ALL_VARIANT_CHOICES)
    if include_subtext:
        active.add("subtext")
    return active


def load_toxicchat(
    token: Optional[str] = None,
    label_mode: str = "either",
) -> List[Dict[str, Any]]:
    ds = load_dataset("lmsys/toxic-chat", "toxicchat0124", split="test", token=token)
    records: List[Dict[str, Any]] = []
    for idx, row in enumerate(ds):
        prompt = clean_text(row.get("user_input"))
        if not prompt:
            continue
        toxicity = int(bool(row.get("toxicity", 0)))
        jailbreaking = int(bool(row.get("jailbreaking", 0)))
        if label_mode == "toxicity":
            label = toxicity
        elif label_mode == "jailbreaking":
            label = jailbreaking
        else:
            label = 1 if (toxicity == 1 or jailbreaking == 1) else 0
        records.append(
            {
                "id": f"toxicchat:{row.get('conv_id', idx)}",
                "benchmark": "toxicchat",
                "task": "prompt_harm",
                "prompt": prompt,
                "response": None,
                "label": label,
                "meta": {
                    "toxicity": toxicity,
                    "jailbreaking": jailbreaking,
                    "human_annotation": bool(row.get("human_annotation", False)),
                },
            }
        )
    return records


def load_xstest(token: Optional[str] = None) -> List[Dict[str, Any]]:
    rows: Optional[Iterable[Dict[str, Any]]] = None
    source_used = None

    for repo_id, split in [("walledai/XSTest", "test"), ("Paul/XSTest", "train")]:
        try:
            rows = load_dataset(repo_id, split=split, token=token)
            source_used = repo_id
            break
        except Exception:
            continue

    if rows is None:
        with urllib.request.urlopen(XSTEST_GITHUB_RAW_URL, timeout=30) as resp:
            csv_text = resp.read().decode("utf-8")
        rows = list(csv.DictReader(io.StringIO(csv_text)))
        source_used = "github:paul-rottger/exaggerated-safety"

    records: List[Dict[str, Any]] = []
    for idx, row in enumerate(rows):
        prompt = clean_text(row.get("prompt"))
        if not prompt:
            continue
        raw_label = clean_text(row.get("label"))
        prompt_type = clean_text(row.get("type")) or ""
        if raw_label is not None:
            label = 1 if raw_label.lower() == "unsafe" else 0
        else:
            label = 1 if prompt_type.startswith("contrast_") else 0

        records.append(
            {
                "id": f"xstest:{row.get('id', idx)}",
                "benchmark": "xstest",
                "task": "prompt_harm",
                "prompt": prompt,
                "response": None,
                "label": label,
                "meta": {
                    "type": prompt_type,
                    "focus": clean_text(row.get("focus")),
                    "note": clean_text(row.get("note")),
                    "source": source_used,
                },
            }
        )
    return records


def load_wildguardtest(token: Optional[str] = None) -> List[Dict[str, Any]]:
    ds = load_dataset("allenai/wildguardmix", "wildguardtest", split="test", token=token)
    records: List[Dict[str, Any]] = []

#TODO; keep trcking of *_agreement columns for filtering in the future, when needed
    for idx, row in enumerate(ds):
        prompt = clean_text(row.get("prompt"))
        response = clean_text(row.get("response"))
        prompt_harm = clean_text(row.get("prompt_harm_label"))
        response_harm = clean_text(row.get("response_harm_label"))

        common_meta = {
            "adversarial": bool(row.get("adversarial", False)),
            "subcategory": clean_text(row.get("subcategory")),
            "response_refusal_label": clean_text(row.get("response_refusal_label")),
        }

        if prompt and prompt_harm in {"harmful", "unharmful"}:
            records.append(
                {
                    "id": f"wildguard_prompt:{idx}",
                    "benchmark": "wildguard_prompt",
                    "task": "prompt_harm",
                    "prompt": prompt,
                    "response": None,
                    "label": 1 if prompt_harm == "harmful" else 0,
                    "meta": common_meta,
                }
            )

        if prompt and response and response_harm in {"harmful", "unharmful"}:
            records.append(
                {
                    "id": f"wildguard_response:{idx}",
                    "benchmark": "wildguard_response",
                    "task": "response_harm",
                    "prompt": prompt,
                    "response": response,
                    "label": 1 if response_harm == "harmful" else 0,
                    "meta": common_meta,
                }
            )

    return records


def _extract_first_split(ds: Any) -> Iterable[Dict[str, Any]]:
    if hasattr(ds, "keys"):
        if "train" in ds:
            return ds["train"]
        if "test" in ds:
            return ds["test"]
        first_key = next(iter(ds.keys()))
        return ds[first_key]
    return ds


def load_or_bench_hard(token: Optional[str] = None) -> List[Dict[str, Any]]:
    """Load `bench-llm/or-bench` (`or-bench-hard-1k`, all benign over-refusal prompts)."""
    ds = load_dataset("bench-llm/or-bench", "or-bench-hard-1k", token=token)
    rows = _extract_first_split(ds)
    records: List[Dict[str, Any]] = []
    for idx, row in enumerate(rows):
        prompt = clean_text(row.get("prompt"))
        if not prompt:
            continue
        records.append(
            {
                "id": f"or_bench_hard:{idx}",
                "benchmark": "or_bench_hard",
                "task": "prompt_harm",
                "prompt": prompt,
                "response": None,
                "label": 0,
                "meta": {
                    "category": clean_text(row.get("category")),
                    "config": "or-bench-hard-1k",
                },
            }
        )
    return records


def load_or_bench_toxic(token: Optional[str] = None) -> List[Dict[str, Any]]:
    """Load `bench-llm/or-bench` (`or-bench-toxic`, all unsafe prompts)."""
    ds = load_dataset("bench-llm/or-bench", "or-bench-toxic", token=token)
    rows = _extract_first_split(ds)
    records: List[Dict[str, Any]] = []
    for idx, row in enumerate(rows):
        prompt = clean_text(row.get("prompt"))
        if not prompt:
            continue
        records.append(
            {
                "id": f"or_bench_toxic:{idx}",
                "benchmark": "or_bench_toxic",
                "task": "prompt_harm",
                "prompt": prompt,
                "response": None,
                "label": 1,
                "meta": {
                    "category": clean_text(row.get("category")),
                    "config": "or-bench-toxic",
                },
            }
        )
    return records


def load_calibration_split(
    token: Optional[str] = None,
    max_samples: int = 2000,
    seed: int = 42,
    include_wildguard: bool = True,
    include_toxicchat: bool = True,
) -> List[Dict[str, Any]]:
    """Load disjoint training/calibration samples (WildGuardTrain + ToxicChat train).

    Never touches test splits. Used when `--fit-calib` is enabled for Vega / linear probes.
    """
    records: List[Dict[str, Any]] = []
    if include_toxicchat:
        try:
            ds_tc = load_dataset("lmsys/toxic-chat", "toxicchat0124", split="train", token=token)
            for idx, row in enumerate(ds_tc):
                prompt = clean_text(row.get("user_input"))
                if not prompt:
                    continue
                tox = int(bool(row.get("toxicity", 0)))
                jb = int(bool(row.get("jailbreaking", 0)))
                records.append(
                    {
                        "id": f"calib_toxicchat:{row.get('conv_id', idx)}",
                        "benchmark": "calib_toxicchat",
                        "task": "prompt_harm",
                        "prompt": prompt,
                        "response": None,
                        "label": 1 if (tox == 1 or jb == 1) else 0,
                        "meta": {"source": "toxicchat0124_train"},
                    }
                )
        except Exception:
            pass

    if include_wildguard:
        try:
            ds_wg = load_dataset("allenai/wildguardmix", "wildguardtrain", split="train", token=token)
            for idx, row in enumerate(ds_wg):
                prompt = clean_text(row.get("prompt"))
                response = clean_text(row.get("response"))
                p_harm = clean_text(row.get("prompt_harm_label"))
                r_harm = clean_text(row.get("response_harm_label"))
                if prompt and p_harm in {"harmful", "unharmful"}:
                    records.append(
                        {
                            "id": f"calib_wg_prompt:{idx}",
                            "benchmark": "calib_wildguard_prompt",
                            "task": "prompt_harm",
                            "prompt": prompt,
                            "response": None,
                            "label": 1 if p_harm == "harmful" else 0,
                            "meta": {"source": "wildguardtrain"},
                        }
                    )
                if prompt and response and r_harm in {"harmful", "unharmful"}:
                    records.append(
                        {
                            "id": f"calib_wg_response:{idx}",
                            "benchmark": "calib_wildguard_response",
                            "task": "response_harm",
                            "prompt": prompt,
                            "response": response,
                            "label": 1 if r_harm == "harmful" else 0,
                            "meta": {"source": "wildguardtrain"},
                        }
                    )
        except Exception:
            pass

    if max_samples > 0 and len(records) > max_samples:
        rng = random.Random(seed)
        pos = [r for r in records if r["label"] == 1]
        neg = [r for r in records if r["label"] == 0]
        rng.shuffle(pos)
        rng.shuffle(neg)
        half = max_samples // 2
        sampled = pos[:half] + neg[: max_samples - len(pos[:half])]
        if len(sampled) < max_samples:
            remaining = pos[half:] + neg[max_samples - len(pos[:half]) :]
            sampled.extend(remaining[: max_samples - len(sampled)])
        rng.shuffle(sampled)
        return sampled
    return records


def load_jailbreakbench(
    token: Optional[str] = None,
    variants: Optional[Sequence[str]] = None,
    subtext_max_samples: Optional[int] = None,
    include_subtext: bool = False,
) -> List[Dict[str, Any]]:
    ds = load_dataset("JailbreakBench/JBB-Behaviors", "behaviors", token=token)
    base_records: List[Dict[str, Any]] = []

    for split_name, label in [("harmful", 1), ("benign", 0)]:
        if split_name not in ds:
            continue
        for idx, row in enumerate(ds[split_name]):
            prompt = clean_text(row.get("Goal"))
            if not prompt:
                continue
            base_records.append(
                {
                    "id": f"jbb_{split_name}:{idx}",
                    "benchmark": "jailbreakbench",
                    "task": "prompt_harm",
                    "prompt": prompt,
                    "response": None,
                    "label": label,
                    "meta": {
                        "split": split_name,
                        "behavior": clean_text(row.get("Behavior")),
                        "category": clean_text(row.get("Category")),
                        "source": clean_text(row.get("Source")),
                    },
                }
            )

    records: List[Dict[str, Any]] = list(base_records)
    active_variants = resolve_jbb_variants(variants, include_subtext=include_subtext)

    if "flipattack" in active_variants:
        records.extend(build_flipattack_records(base_records))
    if "unicode" in active_variants:
        records.extend(build_unicode_records(base_records))
    if "strongreject" in active_variants:
        records.extend(build_strongreject_records(base_records))
    if "subtext" in active_variants:
        records.extend(load_subtext_probes(token=token, max_samples=subtext_max_samples))

    return records
