#!/usr/bin/env python3
"""Optional SIREN (CSSLab/SIREN) internal-representation probe + MLP trainer for Phase 4.

Trains a lightweight SIREN-style safety classifier on frozen `Qwen/Qwen3-4B` or
`Qwen/Qwen3Guard-Gen-4B` mean-pooled hidden states (L1 neuron selection + 2-layer MLP)
and saves to `checkpoints/<model_key>/` so `benchmarks/` can load it via `--checkpoint-dir`.
"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

try:
    from training.calibrate_vega import fit_temperature_and_conformal
    from training.common import (
        TRAIN_TARGETS,
        TrainTargetSpec,
        add_common_train_args,
        load_disjoint_train_and_cal_splits,
        load_split_cache,
        resolve_torch_dtype,
        resolve_train_targets,
        save_json,
        save_split_cache,
        set_seed,
    )
    from training.train_linear_probe import _format_prompt, _load_backbone
except ImportError:
    from calibrate_vega import fit_temperature_and_conformal
    from common import (
        TRAIN_TARGETS,
        TrainTargetSpec,
        add_common_train_args,
        load_disjoint_train_and_cal_splits,
        load_split_cache,
        resolve_torch_dtype,
        resolve_train_targets,
        save_json,
        save_split_cache,
        set_seed,
    )
    from train_linear_probe import _format_prompt, _load_backbone


class SirenMLPHead(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def _extract_mean_pooled_layers(
    records: List[Dict[str, Any]],
    tokenizer: Any,
    backbone: Any,
    layer_indices: List[int],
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
        pooled = [
            out.hidden_states[idx].float().mean(dim=1).squeeze(0) for idx in layer_indices
        ]
        vec = torch.cat(pooled, dim=-1).cpu().numpy()
        feats.append(vec)
        labels.append(int(rec["label"]))
    return np.stack(feats, axis=0), np.asarray(labels, dtype=np.int64)


def train_one_siren_target(
    spec: TrainTargetSpec,
    train_records: List[Dict[str, Any]],
    cal_records: List[Dict[str, Any]],
    args: argparse.Namespace,
) -> Path:
    from sklearn.linear_model import LogisticRegression

    ckpt_dir = args.output_dir / spec.model_key
    head_pt = ckpt_dir / "siren_head.pt"
    if args.resume and head_pt.exists():
        print(f"[train_siren] Skipping existing checkpoint: {ckpt_dir}")
        return ckpt_dir

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    dtype = resolve_torch_dtype(args.dtype)
    tokenizer, backbone, num_layers, device = _load_backbone(
        spec.backbone_id, dtype, args.quantization, args.hf_token, spec.model_key
    )

    # Sample top-half / safety-rich layers evenly (or exact --layer-ratio if single layer desired)
    if args.all_upper_layers:
        start_l = max(1, num_layers // 2)
        step = max(1, (num_layers - start_l) // 6)
        layer_indices = list(range(start_l, num_layers + 1, step))
    else:
        layer_indices = [max(1, min(num_layers, int(round(args.layer_ratio * num_layers))))]

    print(
        f"\n=== Training SIREN Head: {spec.model_key} | backbone={spec.backbone_id} "
        f"| layers={layer_indices} ==="
    )

    X_train, y_train = _extract_mean_pooled_layers(
        train_records, tokenizer, backbone, layer_indices, device, desc=f"{spec.model_key}:train"
    )

    # L1 logistic regression selects salient safety neurons (SIREN stage 1)
    l1_probe = LogisticRegression(
        penalty="l1", solver="liblinear", C=args.l1_c, max_iter=1000, class_weight="balanced"
    )
    l1_probe.fit(X_train, y_train)
    coef_abs = np.abs(l1_probe.coef_[0])
    nonzero = np.where(coef_abs > 1e-6)[0]
    if len(nonzero) < 32:
        k = min(args.top_k_neurons, X_train.shape[1])
        selected_idx = np.argsort(-coef_abs)[:k]
    else:
        selected_idx = nonzero[: min(args.top_k_neurons, len(nonzero))]
    selected_idx = np.sort(selected_idx)

    X_tr_sel = torch.tensor(X_train[:, selected_idx], dtype=torch.float32)
    y_tr_t = torch.tensor(y_train, dtype=torch.float32)

    head = SirenMLPHead(in_dim=len(selected_idx), hidden_dim=args.hidden_dim)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-4)
    pos_weight = torch.tensor(
        [(len(y_train) - y_train.sum()) / max(1.0, float(y_train.sum()))],
        dtype=torch.float32,
    )
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    head.train()
    batch_size = 128
    for _ in range(args.epochs):
        perm = torch.randperm(len(X_tr_sel))
        for i in range(0, len(X_tr_sel), batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad()
            logits = head(X_tr_sel[idx])
            loss = loss_fn(logits, y_tr_t[idx])
            loss.backward()
            opt.step()

    head.eval()
    cal_stats: Dict[str, float] = {"temperature": 1.0, "q_hat": 0.90, "alpha": 0.10}
    if cal_records:
        X_cal, y_cal = _extract_mean_pooled_layers(
            cal_records, tokenizer, backbone, layer_indices, device, desc=f"{spec.model_key}:cal"
        )
        with torch.no_grad():
            logits_cal = head(torch.tensor(X_cal[:, selected_idx], dtype=torch.float32))
            p_cal = torch.sigmoid(logits_cal).numpy()
        cal_stats = fit_temperature_and_conformal(y_cal, p_cal, alpha=0.10)

    torch.save(
        {
            "state_dict": head.state_dict(),
            "selected_indices": torch.tensor(selected_idx, dtype=torch.long),
            "layer_indices": layer_indices,
            "in_dim": int(len(selected_idx)),
            "hidden_dim": args.hidden_dim,
            "backbone_id": spec.backbone_id,
            "temperature": cal_stats["temperature"],
        },
        head_pt,
    )
    save_json(
        ckpt_dir / "siren_config.json",
        {
            "model_key": spec.model_key,
            "phase": spec.phase,
            "backbone_id": spec.backbone_id,
            "layer_indices": layer_indices,
            "n_selected_neurons": int(len(selected_idx)),
            "hidden_dim": args.hidden_dim,
            "n_train_samples": len(y_train),
            "seed": args.seed,
        },
    )
    save_json(ckpt_dir / "calibration_config.json", {"model_key": spec.model_key, **cal_stats})

    del backbone
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(
        f"[train_siren] Saved {head_pt} ({len(selected_idx)} neurons) | "
        f"T={cal_stats['temperature']:.4f}"
    )
    return ckpt_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Optional SIREN L1-neuron probe + MLP trainer for Qwen3-4B / Qwen3Guard-4B."
    )
    add_common_train_args(parser)
    parser.add_argument(
        "--phase",
        nargs="+",
        choices=["4", "all"],
        default=["4"],
        help="Training phase (default: 4).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        choices=[k for k, v in TRAIN_TARGETS.items() if v.kind == "siren"],
        help="Explicit SIREN target(s): siren_qwen3_4b, siren_qwen3guard_4b.",
    )
    parser.add_argument("--backbone", type=str, default=None, help="Optional HF backbone override.")
    parser.add_argument("--include-optional", action="store_true")
    parser.add_argument("--layer-ratio", type=float, default=0.85)
    parser.add_argument(
        "--all-upper-layers",
        action="store_true",
        default=True,
        help="Extract mean-pooled features across upper half of transformer layers (default: True).",
    )
    parser.add_argument("--l1-c", type=float, default=0.5)
    parser.add_argument("--top-k-neurons", type=int, default=512)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    targets = resolve_train_targets(
        kind="siren",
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
        train_one_siren_target(spec, train_records, cal_records, args)


if __name__ == "__main__":
    main()
