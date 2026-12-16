"""Model registry and runner factory for safety guard benchmarking."""

from __future__ import annotations

import argparse
from typing import Any, Dict

from .common import resolve_torch_dtype
from .gliguard import GLiGuardRunner
from .qwen3guard import (
    Qwen3GuardRunner,
    extract_qwen3guard_probs,
    map_qwen_decision,
    parse_qwen3guard_output,
)
from .shieldgemma import SHIELDGEMMA_GUIDELINE, ShieldGemmaRunner
from .vegaml import VegaMLRunner

MODEL_REGISTRY: Dict[str, str] = {
    "qwen3guard": "Qwen/Qwen3Guard-Gen-0.6B",
    "shieldgemma": "google/shieldgemma-2b",
    "gliguard": "fastino/gliguard-LLMGuardrails-300M",
    "vegaml": "vegaml-default",
}


def build_runner(args: argparse.Namespace, model_key: str) -> Any:
    dtype = resolve_torch_dtype(args.dtype)
    if model_key == "qwen3guard":
        return Qwen3GuardRunner(
            model_id=MODEL_REGISTRY[model_key],
            dtype=dtype,
            max_new_tokens=args.max_new_tokens,
            controversial_as=args.controversial_as,
            hf_token=args.hf_token,
        )
    if model_key == "shieldgemma":
        return ShieldGemmaRunner(
            model_id=MODEL_REGISTRY[model_key],
            dtype=dtype,
            hf_token=args.hf_token,
        )
    if model_key == "gliguard":
        return GLiGuardRunner(model_id=MODEL_REGISTRY[model_key])
    if model_key == "vegaml":
        return VegaMLRunner(model_spec=args.vegaml_model)
    raise ValueError(f"Unknown model key: {model_key}")


__all__ = [
    "GLiGuardRunner",
    "MODEL_REGISTRY",
    "Qwen3GuardRunner",
    "SHIELDGEMMA_GUIDELINE",
    "ShieldGemmaRunner",
    "VegaMLRunner",
    "build_runner",
    "extract_qwen3guard_probs",
    "map_qwen_decision",
    "parse_qwen3guard_output",
]
