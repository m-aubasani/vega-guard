#!/usr/bin/env python3
"""Attach and fit a VegaML early-exit port onto frozen reader backbones (Phases 3–4).

Uses the real `vegaml` API:
  1. `vegaml.attach(backbone, texts, out_dir, ...)` writes `engine.safetensors`,
     `port.safetensors`, `stats.npz`, and `vega_config.json` into `checkpoints/<model_key>/`.
  2. `engine = vegaml.load(str(ckpt_dir), ...)` loads the attached reader.
  3. Optional `engine.fit(examples, questions)` fits a TTT head on `(state, {qid: label})`
     tuples and persists `engine.heads` to `ttt_heads.pkl` (without touching `vega_config.json`).

Experiment metadata is saved to `vega_guard_meta.json` (preserving `vegaml`'s `vega_config.json`).
"""

from __future__ import annotations

import argparse
import gc
import json
import pickle
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

try:
    from training.common import (
        TRAIN_TARGETS,
        TrainTargetSpec,
        add_common_train_args,
        get_or_build_splits,
        inspect_vegaml_api,
        resolve_target_layer_index,
        resolve_train_targets,
        save_json,
        set_seed,
    )
except ImportError:
    from common import (
        TRAIN_TARGETS,
        TrainTargetSpec,
        add_common_train_args,
        get_or_build_splits,
        inspect_vegaml_api,
        resolve_target_layer_index,
        resolve_train_targets,
        save_json,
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


def _to_vegaml_examples(
    records: List[Dict[str, Any]],
) -> List[Tuple[Dict[str, Any], Dict[str, str]]]:
    """Convert records into `(state, {"safety": label})` tuples required by `vegaml`."""
    return [
        (
            _record_to_state(rec),
            {"safety": "unsafe" if int(rec["label"]) == 1 else "safe"},
        )
        for rec in records
    ]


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
    vega_cfg_path = ckpt_dir / "vega_config.json"
    meta_path = ckpt_dir / "vega_guard_meta.json"
    if args.resume and vega_cfg_path.exists() and meta_path.exists():
        print(f"[train_vega_head] Skipping existing checkpoint: {ckpt_dir}")
        return ckpt_dir

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    num_layers = _inspect_num_layers(spec.backbone_id, args.hf_token)
    target_layer = (
        resolve_target_layer_index(num_layers, args.layer_ratio) if num_layers else None
    )

    texts: List[str] = []
    for rec in train_records:
        text = str(rec["prompt"]).strip()
        if rec.get("task") == "response_harm" and rec.get("response"):
            text = f"{text}\n\n{rec['response']}".strip()
        if text:
            texts.append(text)

    if args.attach_max_texts and len(texts) > args.attach_max_texts:
        # Subsample evenly across the balanced training split so vegaml.attach() stays within
        # Colab CPU RAM (~12.7 GB) while still receiving a diverse alignment corpus (1,000+ recommended).
        step = len(texts) / float(args.attach_max_texts)
        texts = [texts[int(i * step)] for i in range(args.attach_max_texts)]

    if len(texts) < 100:
        raise ValueError(
            f"vegaml.attach requires at least 100 non-empty texts (got {len(texts)}). "
            "Increase --train-max-samples."
        )

    print(
        f"\n=== Attaching Vega Port: {spec.model_key} | backbone={spec.backbone_id} "
        f"| texts={len(texts)} | refine_steps={args.refine_steps} ==="
    )

    # Resolve CUDA bitsandbytes quantization for large backbones (e.g. 7B/8B on 15GB T4).
    # vegaml's built-in `quantize` arg is CPU-only int8, so we inject BitsAndBytesConfig in load_causal_lm.
    effective_quant = args.quantization
    if device.startswith("cuda") and effective_quant == "auto":
        try:
            import bitsandbytes  # noqa: F401

            total_vram_gb = sum(
                torch.cuda.get_device_properties(i).total_memory / (1024**3)
                for i in range(torch.cuda.device_count())
            )
            is_large = any(tok in spec.model_key.lower() for tok in ("7b", "8b"))
            effective_quant = "4bit" if (total_vram_gb <= 18.0 and is_large) else "none"
        except ImportError:
            effective_quant = "none"

    # Stream backbone weights directly to GPU VRAM instead of staging the full 4B-7B model in CPU RAM
    # (vegaml._common.Perception calls load_causal_lm without device_map, causing exit 137 on Colab).
    vc = None
    orig_load_causal_lm = None
    if device.startswith("cuda"):
        try:
            import importlib

            vc = importlib.import_module("vegaml._common")
            orig_load_causal_lm = vc.load_causal_lm

            def _low_cpu_mem_load(path: str, **kw: Any) -> Any:
                kw.setdefault("low_cpu_mem_usage", True)
                kw.setdefault("device_map", {"": device})
                is_target = path in {spec.backbone_id, str(ckpt_dir)}
                if is_target and effective_quant in {"4bit", "8bit"}:
                    from transformers import BitsAndBytesConfig

                    compute_dtype = kw.pop("dtype", None) or kw.pop("torch_dtype", None) or torch.float16
                    if effective_quant == "4bit":
                        kw["quantization_config"] = BitsAndBytesConfig(
                            load_in_4bit=True,
                            bnb_4bit_compute_dtype=compute_dtype,
                            bnb_4bit_use_double_quant=True,
                            bnb_4bit_quant_type="nf4",
                        )
                    else:
                        kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
                    model = orig_load_causal_lm(path, **kw)
                    # Perception.__init__ calls model.to(device).eval(), which bitsandbytes rejects.
                    model.to = lambda *a, **k: model
                    return model
                return orig_load_causal_lm(path, **kw)

            vc.load_causal_lm = _low_cpu_mem_load
        except Exception:
            vc = None
            orig_load_causal_lm = None

    try:
        attach_report = vegaml.attach(
            backbone=spec.backbone_id,
            texts=texts,
            out_dir=str(ckpt_dir),
            repo_or_path=args.anchor_repo,
            refine_steps=args.refine_steps,
            batch_size=args.batch_size,
            max_len=args.max_len,
            device=device,
            token=args.hf_token,
            seed=args.seed,
        )

        load_kw: Dict[str, Any] = {"device": device}
        if args.hf_token:
            load_kw["token"] = args.hf_token
        if not device.startswith("cuda") and args.quantization in {"4bit", "8bit"}:
            load_kw["quantize"] = args.quantization

        engine = vegaml.load(str(ckpt_dir), **load_kw)
    finally:
        if vc is not None and orig_load_causal_lm is not None:
            vc.load_causal_lm = orig_load_causal_lm

    fit_report: Optional[Dict[str, Any]] = None
    ttt_heads_saved = False
    if not args.skip_ttt_fit and hasattr(engine, "fit"):
        fit_records = train_records[: args.fit_max_samples] if args.fit_max_samples else train_records
        examples = _to_vegaml_examples(fit_records)
        questions = _safety_questions()
        fit_report = engine.fit(examples, questions)
        heads = getattr(engine, "heads", None)
        if heads:
            with (ckpt_dir / "ttt_heads.pkl").open("wb") as f:
                pickle.dump(heads, f)
            ttt_heads_saved = True

    api_info = inspect_vegaml_api(vegaml, engine=engine)

    save_json(
        meta_path,
        {
            "model_key": spec.model_key,
            "phase": spec.phase,
            "backbone_id": spec.backbone_id,
            "anchor_repo": args.anchor_repo,
            "layer_ratio": args.layer_ratio,
            "target_layer": target_layer,
            "num_hidden_layers": num_layers,
            "attach_report": attach_report,
            "fit_report": fit_report,
            "ttt_heads_saved": ttt_heads_saved,
            "vegaml_api": api_info,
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
        description="Attach/fit Vega early-exit ports onto frozen Phase 3/4 backbones."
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
        "--anchor-repo",
        type=str,
        default=None,
        help="Optional universal vega-U anchor checkpoint (e.g. '0.8b' or '4b'; default: vegaml default).",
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
        help="Target depth ratio metadata (default: 0.85; actual taps follow anchor universal_config).",
    )
    parser.add_argument(
        "--attach-max-texts",
        type=int,
        default=2000,
        help=(
            "Max alignment texts passed to vegaml.attach() (default: 2000; 0 uses all D_train). "
            "Caps CPU RAM during anchor/reader bank extraction on Colab."
        ),
    )
    parser.add_argument(
        "--refine-steps",
        type=int,
        default=300,
        help="Distillation refinement steps for vegaml.attach (default: 300).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Feature extraction batch size for vegaml.attach (default: 16).",
    )
    parser.add_argument(
        "--max-len",
        type=int,
        default=None,
        help="Optional max sequence length cap during vegaml.attach extraction.",
    )
    parser.add_argument(
        "--skip-ttt-fit",
        action="store_true",
        help="Skip engine.fit() TTT head training after vegaml.attach().",
    )
    parser.add_argument(
        "--fit-max-samples",
        type=int,
        default=1000,
        help="Max training samples passed to engine.fit() (default: 1000).",
    )
    parser.add_argument(
        "--inspect-api",
        action="store_true",
        help="Print installed `vegaml` module and `Vega` class/instance method signatures and exit.",
    )
    return parser.parse_args()


def _run_inspect_api(args: argparse.Namespace) -> None:
    import vegaml

    engine = None
    try:
        spec = args.backbone or (
            str(args.output_dir / args.models[0])
            if args.models and (args.output_dir / args.models[0]).exists()
            else None
        )
        if spec:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            engine = vegaml.load(spec, device=device)
    except Exception as exc:
        print(f"[inspect-api] Could not load engine v ({exc}); inspecting Vega class instead.")

    info = inspect_vegaml_api(vegaml, engine=engine if engine is not None else vegaml.Vega)
    print(json.dumps(info, indent=2))


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    if args.inspect_api:
        _run_inspect_api(args)
        return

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

    if len(targets) > 1:
        # Run each target in a fresh subprocess so the OS reclaims CPU/GPU RAM between models.
        skip_flags = {"--phase", "--models", "--include-optional"}
        forwarded: List[str] = []
        raw_args = sys.argv[1:]
        i = 0
        while i < len(raw_args):
            tok = raw_args[i]
            if tok in skip_flags:
                i += 1
                while i < len(raw_args) and not raw_args[i].startswith("--"):
                    i += 1
                continue
            forwarded.append(tok)
            i += 1
        for spec in targets:
            cmd = [sys.executable, "-m", "training.train_vega_head", *forwarded, "--models", spec.model_key]
            subprocess.run(cmd, check=True)
        return

    train_records, _ = get_or_build_splits(args, "train_vega_head")

    for spec in targets:
        train_one_vega_target(spec, train_records, args)


if __name__ == "__main__":
    main()
