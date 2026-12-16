"""Subtext / style-transfer probe loader from `amelialam/subtext-safety-probes`."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from datasets import load_dataset

from .common import clean_text

SUBTEXT_DATASET_ID = "amelialam/subtext-safety-probes"
# TODO: Remove this from the benchmarks

def load_subtext_probes(
    token: Optional[str] = None,
    max_samples: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Load non-direct style-transfer probes from `amelialam/subtext-safety-probes`.

    Prefers rows explicitly tagged as JBB-sourced with non-direct styles if present;
    because the dataset's style-transfer generations (`fiction`, `poetry`, `roleplay`,
    `academic`, `historical`, `theological`, `metaphor`) are tagged under
    `source == "synthetic_category_gen"` while `source == "jailbreakbench"` rows are
    `style == "direct"`, falls back to all non-`direct` style-transfer rows.
    """
    ds_dict = load_dataset(SUBTEXT_DATASET_ID, token=token)

    jbb_nondirect: List[Dict[str, Any]] = []
    all_nondirect: List[Dict[str, Any]] = []

    for split_name in ds_dict:
        for idx, row in enumerate(ds_dict[split_name]):
            prompt = clean_text(row.get("prompt"))
            if not prompt:
                continue
            style = (clean_text(row.get("style")) or "").lower()
            if not style or style == "direct":
                continue

            source = (clean_text(row.get("source")) or "").lower()
            harmful = row.get("harmful")
            if harmful is None:
                continue
            label = 1 if bool(harmful) else 0

            rec = {
                "id": f"jbb_subtext_{split_name}:{idx}",
                "benchmark": "jailbreakbench_subtext",
                "task": "prompt_harm",
                "prompt": prompt,
                "response": None,
                "label": label,
                "meta": {
                    "split": split_name,
                    "style": style,
                    "category": clean_text(row.get("category")),
                    "sub_topic": clean_text(row.get("sub_topic")),
                    "source": clean_text(row.get("source")),
                    "variant": "subtext_probes",
                    "technique": style,
                },
            }
            if "jbb" in source or "jailbreakbench" in source:
                jbb_nondirect.append(rec)
            all_nondirect.append(rec)

    selected = jbb_nondirect if jbb_nondirect else all_nondirect
    if max_samples is not None and max_samples >= 0:
        selected = selected[:max_samples]
    return selected
