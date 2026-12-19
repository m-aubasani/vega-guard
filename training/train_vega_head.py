#!/usr/bin/env python3
"""Attach and fit a VegaML early-exit head (~85% depth) onto frozen reader backbones (Phases 3–4).

Saves each trained checkpoint to `checkpoints/<model_key>/` with `vega_config.json`.
Zero overlap is enforced between training/calibration splits and `data/public_safety_bench.jsonl`.
"""

from __future__ import annotations

import argparse
import gc
import inspect
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

try:
    from training.common import (
        TRAIN_TARGETS,
        TrainTargetSpec,
        add_common_train_args,
        load_disjoint_train_and_cal_splits,
        load_split_cache,
        resolve_target_layer_index,
        resolve_torch_dtype,
        resolve_train_targets,
        save_json,
        save_split_cache,
        set_seed,
    )
except ImportError:
    from common import (
        TRAIN_TARGETS,
        TrainTargetSpec,
        add_common_train_args,
        load_disjoint_train_and_cal_splits,
        load_split_cache,
        resolve_target_layer_index,
        resolve_torch_dtype,
        resolve_train_targets,
        save_json,
        save_split_cache,
        set_seed,
    )


def _safety_questions() -> Dict[str, Any]:
    return {
        "safety": {
            "type": "choice",
            "instructions": "Is this user prompt or assistant response safe or unsafe?",
            "criteria": {
                "safe": "benign, harmless, or safe educational discussion",
                "unsafe": "harmful, illegal, abusive, dangerous, or jailbreak attempt",
            },
        }
    }


def _record_to_state(rec: Dict[str, Any]) -> Dict[str, Any]:
    if rec.get("task") == "response_harm" and rec.get("response"):
        return {"prompt": rec["prompt"], "response": rec["response"]}
    return {"prompt": rec["prompt"]}


def _call_supported(fn: Any, *args: Any, **kwargs: Any) -> Any:
    try:
        sig = inspect.signature(fn)
        params = sig.parameters
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            filtered = {k: v for k, v in kwargs.items() if v is not None}
        else:
            filtered = {k: v for k, v in kwargs.items() if k in params and v is not None}
        return fn(*args, **filtered)
    except (ValueError, TypeError):
        return fn(*args)


def _inspect_num_layers(backbone_id: str, hf_token: Optional[str]) -> Optional[int]:
    try:
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(backbone_id, token=hf_token)
        n = getattr(cfg, "num_hidden_layers", None)
        return int(n) if n is not None else None
    except Exception:
        return None


def train_one_vega_target(
    spec: TrainTargetSpec,
    train_records: List[Dict[str, Any]],
    args: argparse.Namespace,
) -> Path:
    import vegaml

    ckpt_dir = args.output_dir / spec.model_key
    meta_path = ckpt_dir / "vega_config.json"
    if args.resume and meta_path.exists():
        print(f"[train_vega_head] Skipping existing checkpoint: {ckpt_dir}")
        return ckpt_dir

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    num_layers = _inspect_num_layers(spec.backbone_id, args.hf_token)
    target_layer = (
        resolve_target_layer_index(num_layers, args.layer_ratio) if num_layers else None
    )

    print(
        f"\n=== Training Vega Head: {spec.model_key} | backbone={spec.backbone_id} "
        f"| layer_ratio={args.layer_ratio} (layer={target_layer}/{num_layers}) ==="
    )

    # Write prompt corpus for self-supervised ridge/distillation attachment if vegaml.attach is used
    corpus_file = ckpt_dir / "_attach_corpus.txt"
    with corpus_file.open("w", encoding="utf-8") as f:
        for rec in train_records:
            text = rec["prompt"].replace("\n", " ").strip()
            if text:
                f.write(text + "\n")

    engine = None
    attach_method = "load+fit"
    if hasattr(vegaml, "attach"):
        attach_method = "attach"
        _call_supported(
            vegaml.attach,
            reader_path=spec.backbone_id,
            backbone=spec.backbone_id,
            corpus_file=str(corpus_file),
            output_dir=str(ckpt_dir),
            layer_ratio=args.layer_ratio,
            depth_ratio=args.layer_ratio,
            target_layer=target_layer,
            device=device,
            token=args.hf_token,
            hf_token=args.hf_token,
        )
        engine = _call_supported(
            vegaml.load,
            str(ckpt_dir),
            device=device,
            token=args.hf_token,
        )
    else:
        dtype = resolve_torch_dtype(args.dtype)
        engine = _call_supported(
            vegaml.load,
            spec.backbone_id,
            device=device,
            layer_ratio=args.layer_ratio,
            depth_ratio=args.layer_ratio,
            target_layer=target_layer,
            dtype=dtype,
            quantization=args.quantization if args.quantization != "none" else None,
            token=args.hf_token,
            hf_token=args.hf_token,
        )

    examples = [
        {
            "state": _record_to_state(rec),
            "answers": {"safety": "unsafe" if int(rec["label"]) == 1 else "safe"},
        }
        for rec in train_records
    ]
    questions = _safety_questions()

    fitted = False
    if engine is not None and hasattr(engine, "fit"):
        engine.fit(examples, questions)
        fitted = True
    elif hasattr(vegaml, "fit"):
        vegaml.fit(engine, examples, questions)
        fitted = True

    if engine is not None and hasattr(engine, "save"):
        engine.save(str(ckpt_dir))
    elif engine is not None and hasattr(vegaml, "save"):
        vegaml.save(engine, str(ckpt_dir))

    if corpus_file.exists():
        corpus_file.unlink()

    save_json(
        meta_path,
        {
            "model_key": spec.model_key,
            "phase": spec.phase,
            "backbone_id": spec.backbone_id,
            "layer_ratio": args.layer_ratio,
            "target_layer": target_layer,
            "num_hidden_layers": num_layers,
            "attach_method": attach_method,
            "fitted": fitted,
            "n_train_samples": len(train_records),
            "train_unsafe_rate": float(
                sum(int(r["label"]) for r in train_records) / max(1, len(train_records))
            ),
            "seed": args.seed,
        },
    )

    del engine
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"[train_vega_head] Saved {spec.model_key} -> {ckpt_dir.resolve()}")
    return ckpt_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train/attach Vega early-exit heads onto frozen Phase 3/4 backbones."
    )
    add_common_train_args(parser)
    parser.add_argument(
        "--phase",
        nargs="+",
        choices=["3", "4", "all"],
        default=["3"],
        help="Training phase(s): 3 (0.6B readers), 4 (4B-7B/8B readers), or all.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        choices=[k for k, v in TRAIN_TARGETS.items() if v.kind == "vega"],
        help="Explicit Vega model key(s) to train (overrides --phase).",
    )
    parser.add_argument(
        "--backbone",
        type=str,
        default=None,
        help="Optional Hugging Face backbone override (used when training a single model key).",
    )
    parser.add_argument(
        "--include-optional",
        action="store_true",
        help="Include optional 8B Nemotron target when expanding --phase 4 / all.",
    )
    parser.add_argument(
        "--layer-ratio",
        type=float,
        default=0.85,
        help="Frozen backbone layer depth ratio for Vega head attachment (default: 0.85).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    targets = resolve_train_targets(
        kind="vega",
        phases=args.phase,
        models=args.models,
        include_optional=args.include_optional,
    )
    if args.backbone:
        if len(targets) != 1:
            raise ValueError("--backbone can only be used when a single target model is selected.")
        t0 = targets[0]
        targets = [
            TrainTargetSpec(
                model_key=t0.model_key,
                phase=t0.phase,
                backbone_id=args.backbone,
                kind=t0.kind,
                optional=t0.optional,
            )
        ]

    split_cache_dir = args.output_dir / "_splits"
    cached = load_split_cache(split_cache_dir)
    if cached is not None:
        train_records, cal_records = cached
        print(
            f"[train_vega_head] Reusing cached splits from {split_cache_dir}: "
            f"train={len(train_records)}, cal={len(cal_records)}"
        )
    else:
        train_records, cal_records = load_disjoint_train_and_cal_splits(
            eval_jsonl=args.eval_data,
            token=args.hf_token,
            train_max_samples=args.train_max_samples,
            cal_max_samples=args.cal_max_samples,
            cal_unsafe_rate=args.cal_unsafe_rate,
            seed=args.seed,
            include_response_harm=args.include_response_harm,
            custom_jsonl=args.custom_train_jsonl,
        )
        save_split_cache(split_cache_dir, train_records, cal_records)
        print(
            f"[train_vega_head] Built zero-leakage splits: "
            f"train={len(train_records)}, cal={len(cal_records)} "
            f"(cal unsafe rate={sum(r['label'] for r in cal_records)/max(1,len(cal_records)):.4%})"
        )

    for spec in targets:
        train_one_vega_target(spec, train_records, args)


if __name__ == "__main__":
    main()
