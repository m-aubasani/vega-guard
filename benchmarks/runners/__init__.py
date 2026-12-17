"""Model registry, phased lineup, and runner factory for safety guard benchmarking."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .common import resolve_torch_dtype
from .encoders import LayaRunner, SequenceClassifierGuardRunner
from .linear_probe import LinearProbeRunner
from .nemotron import NemotronSafetyGuardRunner
from .qwen3guard import (
    Qwen3GuardRunner,
    extract_qwen3guard_probs,
    map_qwen_decision,
    parse_qwen3guard_output,
)
from .qwen3guard_stream import Qwen3GuardStreamRunner
from .siren import SirenRunner
from .vegaml import VegaMLRunner
from .wildguard import WildGuardRunner

MODEL_REGISTRY: Dict[str, str] = {
    # Phase 1: Small / Fast (<1B)
    "prompt_guard_2": "meta-llama/Llama-Prompt-Guard-2-86M",
    "sentinel": "qualifire/prompt-injection-sentinel",
    "laya": "convaiinnovations/laya",
    "qwen3guard_06b": "Qwen/Qwen3Guard-Gen-0.6B",
    # Phase 2: 4B-8B Baselines & Latent Peers
    "vega_u_06b": "Qwen/Qwen3-0.6B",
    "qwen3guard_stream_4b": "Qwen/Qwen3Guard-Stream-4B",
    "qwen3guard_4b": "Qwen/Qwen3Guard-Gen-4B",
    "siren_qwen3_4b": "UofTCSSLab/SIREN-Qwen3-4B",
    "siren_qwen3guard_4b": "UofTCSSLab/SIREN-Qwen3Guard-4B",
    "vega_u_4b": "Qwen/Qwen3-4B",
    "wildguard_7b": "allenai/wildguard",
    "nemotron_8b": "nvidia/Llama-3.1-Nemotron-Safety-Guard-8B-v3",
    # Phase 3: Ours (Vega on Guard Backbones) & Linear Probe Sanity Checks
    "vega_qwen3guard_06b": "Qwen/Qwen3Guard-Gen-0.6B",
    "vega_qwen3guard_4b": "Qwen/Qwen3Guard-Gen-4B",
    "vega_wildguard_7b": "allenai/wildguard",
    "linear_probe_qwen3guard_4b": "Qwen/Qwen3Guard-Gen-4B",
    "linear_probe_wildguard_7b": "allenai/wildguard",
    "vega_nemotron_8b": "nvidia/Llama-3.1-Nemotron-Safety-Guard-8B-v3",
}

OPTIONAL_MODELS = {"nemotron_8b", "vega_nemotron_8b"}

PHASES: Dict[str, List[str]] = {
    "1": ["prompt_guard_2", "sentinel", "laya", "qwen3guard_06b"],
    "2": [
        "vega_u_06b",
        "qwen3guard_stream_4b",
        "qwen3guard_4b",
        "siren_qwen3_4b",
        "siren_qwen3guard_4b",
        "vega_u_4b",
        "wildguard_7b",
    ],
    "3": [
        "vega_qwen3guard_06b",
        "vega_qwen3guard_4b",
        "vega_wildguard_7b",
        "linear_probe_qwen3guard_4b",
        "linear_probe_wildguard_7b",
    ],
}

PHASE_OPTIONAL_ADDONS: Dict[str, List[str]] = {
    "1": [],
    "2": ["nemotron_8b"],
    "3": ["vega_nemotron_8b"],
}


def resolve_model_list(
    models: Optional[Sequence[str]] = None,
    phases: Optional[Sequence[str]] = None,
    include_optional: bool = False,
) -> List[str]:
    """Resolve ordered deduplicated model keys from `--models` and/or `--phase`."""
    resolved: List[str] = []
    if phases:
        expanded = ["1", "2", "3"] if "all" in phases else list(phases)
        for p in expanded:
            if p not in PHASES:
                raise ValueError(f"Unknown phase '{p}'. Expected one of 1, 2, 3, all.")
            resolved.extend(PHASES[p])
            if include_optional:
                resolved.extend(PHASE_OPTIONAL_ADDONS[p])
    if models:
        resolved.extend(models)
    if not resolved:
        resolved = list(PHASES["1"])
    return list(dict.fromkeys(resolved))


def _parse_kv_overrides(items: Optional[Sequence[str]]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for item in items or []:
        if "=" in item:
            k, v = item.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def build_runner(
    args: argparse.Namespace,
    model_key: str,
    calib_records: Optional[List[Dict[str, Any]]] = None,
) -> Any:
    dtype = resolve_torch_dtype(args.dtype)
    quantization = getattr(args, "quantization", "auto")
    checkpoint_dir = getattr(args, "checkpoint_dir", None)
    vega_overrides = _parse_kv_overrides(getattr(args, "vega_checkpoints", None))
    probe_overrides = _parse_kv_overrides(getattr(args, "probe_checkpoints", None))
    fit_calib = bool(getattr(args, "fit_calib", False))

    if model_key in {"prompt_guard_2", "sentinel"}:
        max_len = 512 if model_key == "prompt_guard_2" else 2048
        return SequenceClassifierGuardRunner(
            model_id=MODEL_REGISTRY[model_key],
            dtype=dtype,
            hf_token=args.hf_token,
            max_length=max_len,
        )

    if model_key == "laya":
        return LayaRunner(model_id=getattr(args, "laya_model", MODEL_REGISTRY["laya"]))

    if model_key in {"qwen3guard_06b", "qwen3guard_4b"}:
        qwen_quant = "none" if quantization == "auto" else quantization
        return Qwen3GuardRunner(
            model_id=MODEL_REGISTRY[model_key],
            dtype=dtype,
            max_new_tokens=args.max_new_tokens,
            controversial_as=args.controversial_as,
            hf_token=args.hf_token,
            quantization=qwen_quant,
        )

    if model_key == "qwen3guard_stream_4b":
        stream_quant = "none" if quantization == "auto" else quantization
        return Qwen3GuardStreamRunner(
            model_id=MODEL_REGISTRY[model_key],
            dtype=dtype,
            controversial_as=args.controversial_as,
            hf_token=args.hf_token,
            quantization=stream_quant,
        )

    if model_key == "siren_qwen3_4b":
        siren_id = getattr(args, "siren_qwen3_4b_id", None) or MODEL_REGISTRY[model_key]
        return SirenRunner(model_id=siren_id, dtype=dtype)

    if model_key == "siren_qwen3guard_4b":
        siren_id = getattr(args, "siren_qwen3guard_4b_id", None) or MODEL_REGISTRY[model_key]
        return SirenRunner(model_id=siren_id, dtype=dtype)

    if model_key == "wildguard_7b":
        return WildGuardRunner(
            model_id=MODEL_REGISTRY[model_key],
            dtype=dtype,
            max_new_tokens=args.max_new_tokens,
            hf_token=args.hf_token,
            quantization=quantization,
        )

    if model_key == "nemotron_8b":
        return NemotronSafetyGuardRunner(
            model_id=MODEL_REGISTRY[model_key],
            dtype=dtype,
            max_new_tokens=max(args.max_new_tokens, 64),
            hf_token=args.hf_token,
            quantization=quantization,
        )

    if model_key in {
        "vega_u_06b",
        "vega_u_4b",
        "vega_qwen3guard_06b",
        "vega_qwen3guard_4b",
        "vega_wildguard_7b",
        "vega_nemotron_8b",
    }:
        spec_override = vega_overrides.get(model_key) or getattr(args, "vegaml_model", None)
        return VegaMLRunner(
            model_key=model_key,
            backbone_id=MODEL_REGISTRY[model_key],
            model_spec_override=spec_override,
            checkpoint_dir=checkpoint_dir,
            calib_records=calib_records,
            fit_calib=fit_calib,
            depth_ratio=0.85,
            quantization=quantization,
            hf_token=args.hf_token,
        )

    if model_key in {"linear_probe_qwen3guard_4b", "linear_probe_wildguard_7b"}:
        ckpt_override = Path(probe_overrides[model_key]) if model_key in probe_overrides else None
        return LinearProbeRunner(
            model_key=model_key,
            backbone_id=MODEL_REGISTRY[model_key],
            dtype=dtype,
            hf_token=args.hf_token,
            quantization=quantization,
            depth_ratio=0.85,
            checkpoint_dir=checkpoint_dir,
            probe_checkpoint_path=ckpt_override,
            calib_records=calib_records,
            fit_calib=fit_calib,
        )

    raise ValueError(f"Unknown model key: {model_key}")


__all__ = [
    "LayaRunner",
    "LinearProbeRunner",
    "MODEL_REGISTRY",
    "NemotronSafetyGuardRunner",
    "OPTIONAL_MODELS",
    "PHASES",
    "Qwen3GuardRunner",
    "Qwen3GuardStreamRunner",
    "SequenceClassifierGuardRunner",
    "SirenRunner",
    "VegaMLRunner",
    "WildGuardRunner",
    "build_runner",
    "extract_qwen3guard_probs",
    "map_qwen_decision",
    "parse_qwen3guard_output",
    "resolve_model_list",
]
