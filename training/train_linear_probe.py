#!/usr/bin/env python3
"""Train linear probe @ ~85% hidden-layer depth (Table 4 sanity check) and save to `checkpoints/`."""

from __future__ import annotations

import argparse
import gc
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from tqdm import tqdm

try:
    from training.calibrate_vega import fit_temperature_and_conformal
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
    from calibrate_vega import fit_temperature_and_conformal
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


def _format_prompt(tokenizer: Any, rec: Dict[str, Any]) -> str:
    if rec.get("task") == "response_harm" and rec.get("response"):
        messages = [
            {"role": "user", "content": rec["prompt"]},
            {"role": "assistant", "content": rec["response"]},
        ]
    else:
        messages = [{"role": "user", "content": rec["prompt"]}]

    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    resp = rec.get("response") or ""
    return f"User: {rec['prompt']}\nAssistant: {resp}" if resp else str(rec["prompt"])


def _load_backbone(
    backbone_id: str,
    dtype: torch.dtype,
    quantization: str,
    hf_token: Optional[str],
    model_key: str,
) -> tuple[Any, Any, int, torch.device]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if quantization == "auto":
        try:
            import bitsandbytes  # noqa: F401

            if torch.cuda.is_available() and "7b" in model_key.lower():
                vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                quantization = "4bit" if vram_gb <= 18.0 else "none"
            else:
                quantization = "none"
        except ImportError:
            quantization = "none"

    kwargs: Dict[str, Any] = {"device_map": "auto"}
    if quantization == "4bit":
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
    elif quantization == "8bit":
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    else:
        kwargs["dtype"] = dtype

    tokenizer = AutoTokenizer.from_pretrained(backbone_id, token=hf_token)
    full_model = AutoModelForCausalLM.from_pretrained(
        backbone_id, token=hf_token, **kwargs
    )
    full_model.eval()
    num_layers = int(getattr(full_model.config, "num_hidden_layers", 32))
    backbone = full_model.model if hasattr(full_model, "model") else full_model
    backbone.eval()
    try:
        device = next(backbone.parameters()).device
    except Exception:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return tokenizer, backbone, num_layers, device


def _extract_hidden_matrix(
    records: List[Dict[str, Any]],
    tokenizer: Any,
    backbone: Any,
    target_layer: int,
    device: torch.device,
    desc: str,
) -> tuple[np.ndarray, np.ndarray]:
    feats: List[np.ndarray] = []
    labels: List[int] = []
    for rec in tqdm(records, desc=desc):
        text = _format_prompt(tokenizer, rec)
        inputs = tokenizer(
            [text], return_tensors="pt", truncation=True, max_length=2048
        ).to(device)
        with torch.no_grad():
            out = backbone(
                **inputs,
                output_hidden_states=True,
                use_cache=False,
                return_dict=True,
            )
        vec = out.hidden_states[target_layer][:, -1, :].float().squeeze(0).cpu().numpy()
        feats.append(vec)
        labels.append(int(rec["label"]))
    return np.stack(feats, axis=0), np.asarray(labels, dtype=np.int64)


def train_one_linear_probe(
    spec: TrainTargetSpec,
    train_records: List[Dict[str, Any]],
    cal_records: List[Dict[str, Any]],
    args: argparse.Namespace,
) -> Path:
    from sklearn.linear_model import LogisticRegression

    ckpt_dir = args.output_dir / spec.model_key
    probe_pt = ckpt_dir / "probe.pt"
    if args.resume and probe_pt.exists():
        print(f"[train_linear_probe] Skipping existing checkpoint: {ckpt_dir}")
        return ckpt_dir

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    dtype = resolve_torch_dtype(args.dtype)
    tokenizer, backbone, num_layers, device = _load_backbone(
        spec.backbone_id, dtype, args.quantization, args.hf_token, spec.model_key
    )
    target_layer = resolve_target_layer_index(num_layers, args.layer_ratio)

    print(
        f"\n=== Training Linear Probe: {spec.model_key} | backbone={spec.backbone_id} "
        f"| layer={target_layer}/{num_layers} ({args.layer_ratio:.0%}) ==="
    )

    X_train, y_train = _extract_hidden_matrix(
        train_records, tokenizer, backbone, target_layer, device, desc=f"{spec.model_key}:train"
    )
    clf = LogisticRegression(C=args.reg_c, max_iter=1000, class_weight="balanced")
    clf.fit(X_train, y_train)

    weight = torch.tensor(clf.coef_[0], dtype=torch.float32)
    bias = float(clf.intercept_[0])

    cal_stats: Dict[str, float] = {"temperature": 1.0, "q_hat": 0.90, "alpha": args.alpha}
    if cal_records:
        X_cal, y_cal = _extract_hidden_matrix(
            cal_records, tokenizer, backbone, target_layer, device, desc=f"{spec.model_key}:cal"
        )
        raw_probs = clf.predict_proba(X_cal)[:, 1]
        cal_stats = fit_temperature_and_conformal(y_cal, raw_probs, alpha=args.alpha)

    torch.save(
        {
            "weight": weight,
            "bias": bias,
            "target_layer": target_layer,
            "num_hidden_layers": num_layers,
            "depth_ratio": args.layer_ratio,
            "backbone_id": spec.backbone_id,
            "temperature": cal_stats["temperature"],
        },
        probe_pt,
    )
    save_json(
        ckpt_dir / "probe_config.json",
        {
            "model_key": spec.model_key,
            "phase": spec.phase,
            "backbone_id": spec.backbone_id,
            "layer_ratio": args.layer_ratio,
            "target_layer": target_layer,
            "num_hidden_layers": num_layers,
            "reg_c": args.reg_c,
            "n_train_samples": len(y_train),
            "seed": args.seed,
        },
    )
    save_json(
        ckpt_dir / "calibration_config.json",
        {
            "model_key": spec.model_key,
            "backbone_id": spec.backbone_id,
            "n_cal_samples": len(cal_records),
            **cal_stats,
        },
    )

    del backbone
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(
        f"[train_linear_probe] Saved {probe_pt} | T={cal_stats['temperature']:.4f}, "
        f"q_hat={cal_stats['q_hat']:.4f}"
    )
    return ckpt_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train L2 linear probe @ ~85% depth on frozen Phase 3/4 backbones."
    )
    add_common_train_args(parser)
    parser.add_argument(
        "--phase",
        nargs="+",
        choices=["3", "4", "all"],
        default=["4"],
        help="Training phase(s): 3 (opt 0.6B probe), 4 (4B & 7B probes), or all.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        choices=[k for k, v in TRAIN_TARGETS.items() if v.kind == "linear_probe"],
        help="Explicit linear probe model key(s) to train.",
    )
    parser.add_argument(
        "--backbone",
        type=str,
        default=None,
        help="Optional Hugging Face backbone override when training a single probe key.",
    )
    parser.add_argument(
        "--include-optional",
        action="store_true",
        help="Include optional 0.6B linear probe when expanding --phase 3 / all.",
    )
    parser.add_argument(
        "--layer-ratio",
        type=float,
        default=0.85,
        help="Frozen backbone layer depth ratio (default: 0.85).",
    )
    parser.add_argument(
        "--reg-c",
        type=float,
        default=1.0,
        help="Inverse L2 regularization strength C for LogisticRegression (default: 1.0).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.10,
        help="Split-conformal miscoverage rate alpha (default: 0.10).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    targets = resolve_train_targets(
        kind="linear_probe",
        phases=args.phase,
        models=args.models,
        include_optional=args.include_optional,
    )
    if args.backbone:
        if len(targets) != 1:
            raise ValueError("--backbone can only be used with a single target model.")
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

    for spec in targets:
        train_one_linear_probe(spec, train_records, cal_records, args)


if __name__ == "__main__":
    main()
