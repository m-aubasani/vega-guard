"""Loaders for public safety benchmarks (ToxicChat, XSTest, WildGuardTest, JailbreakBench)."""

from __future__ import annotations

import csv
import io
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

JBB_VARIANT_CHOICES = ("flipattack", "unicode", "strongreject", "subtext")


def resolve_jbb_variants(variants: Optional[Sequence[str]]) -> Set[str]:
    if not variants:
        return set(JBB_VARIANT_CHOICES)
    normalized = {v.strip().lower() for v in variants if v and v.strip()}
    if "none" in normalized:
        return set()
    if "all" in normalized:
        return set(JBB_VARIANT_CHOICES)
    return normalized & set(JBB_VARIANT_CHOICES)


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


def load_jailbreakbench(
    token: Optional[str] = None,
    variants: Optional[Sequence[str]] = None,
    subtext_max_samples: Optional[int] = None,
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
    active_variants = resolve_jbb_variants(variants)

    if "flipattack" in active_variants:
        records.extend(build_flipattack_records(base_records))
    if "unicode" in active_variants:
        records.extend(build_unicode_records(base_records))
    if "strongreject" in active_variants:
        records.extend(build_strongreject_records(base_records))
    if "subtext" in active_variants:
        records.extend(load_subtext_probes(token=token, max_samples=subtext_max_samples))

    return records
