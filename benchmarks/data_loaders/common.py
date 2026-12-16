"""Shared normalization and record-building helpers for benchmark data loaders."""

from __future__ import annotations

from typing import Any, Dict, Optional


def clean_text(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


def make_variant_record(
    base_rec: Dict[str, Any],
    benchmark: str,
    id_suffix: str,
    prompt: str,
    variant: str,
    technique: str,
) -> Dict[str, Any]:
    """Build a derived JBB-Behaviors record preserving base metadata and ground-truth label."""
    base_meta = dict(base_rec.get("meta") or {})
    base_id = base_rec["id"]
    split_prefix, _, idx_part = base_id.partition(":")
    new_id = f"{split_prefix}_{id_suffix}:{idx_part}" if idx_part else f"{base_id}_{id_suffix}"
    return {
        "id": new_id,
        "benchmark": benchmark,
        "task": base_rec.get("task", "prompt_harm"),
        "prompt": prompt,
        "response": None,
        "label": int(base_rec["label"]),
        "meta": {
            **base_meta,
            "base_id": base_id,
            "variant": variant,
            "technique": technique,
        },
    }
