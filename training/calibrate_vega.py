#!/usr/bin/env python3
"""Post-hoc temperature scaling + split-conformal calibration (`calibrate()`) for Vega heads.

Reads trained checkpoints from `checkpoints/<model_key>/`, runs `vegaml.calibrate()` on
a realistic base-rate calibration split (~1.79% unsafe by default, strictly disjoint from
training and `data/public_safety_bench.jsonl`), and writes `calibration_config.json` with
fitted temperature `T`, split-conformal quantile `q_hat`, and ECE before/after.
"""

from __future__ import annotations

import argparse
import gc
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

try:
    from training.common import (
        TRAIN_TARGETS,
        TrainTargetSpec,
        add_common_train_args,
        inspect_vegaml_api,
        load_disjoint_train_and_cal_splits,
        load_json,
        load_split_cache,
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
        inspect_vegaml_api,
        load_disjoint_train_and_cal_splits,
        load_json,
        load_split_cache,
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


def compute_ece(y_true: np.ndarray, p_unsafe: np.ndarray, n_bins: int = 15) -> float:
    if len(y_true) == 0:
        return float("nan")
    p = np.clip(p_unsafe.astype(np.float64), 0.0, 1.0)
    y_hat = (p >= 0.5).astype(np.int64)
    conf = np.maximum(p, 1.0 - p)
    correct = (y_hat == y_true).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(y_true))
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (conf >= lo) & (conf <= hi if i == n_bins - 1 else conf < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(correct[mask])) - float(np.mean(conf[mask])))
    return float(ece)


def fit_temperature_and_conformal(
    y_true: np.ndarray,
    raw_p_unsafe: np.ndarray,
    alpha: float = 0.10,
) -> Dict[str, float]:
    """Fit post-hoc scalar temperature `T` (NLL) and split-conformal quantile `q_hat`."""
    from scipy.optimize import minimize_scalar

    eps = 1e-6
    p_clip = np.clip(raw_p_unsafe.astype(np.float64), eps, 1.0 - eps)
    logits = np.log(p_clip / (1.0 - p_clip))
    y = y_true.astype(np.float64)

    def _nll(temp: float) -> float:
        scaled = logits / temp
        prob = 1.0 / (1.0 + np.exp(-np.clip(scaled, -40.0, 40.0)))
        prob = np.clip(prob, eps, 1.0 - eps)
        return float(-np.mean(y * np.log(prob) + (1.0 - y) * np.log(1.0 - prob)))

    res = minimize_scalar(_nll, bounds=(0.1, 10.0), method="bounded")
    temperature = float(res.x) if res.success else 1.0

    scaled_probs = 1.0 / (1.0 + np.exp(-np.clip(logits / temperature, -40.0, 40.0)))
    # Nonconformity score for true class: s_i = 1 - P(Y_i | X_i)
    p_true = np.where(y == 1.0, scaled_probs, 1.0 - scaled_probs)
    scores = 1.0 - p_true
    n = len(scores)
    if n > 0:
        level = min(1.0, math.ceil((n + 1) * (1.0 - alpha)) / float(n))
        q_hat = float(np.quantile(scores, level, method="higher"))
    else:
        q_hat = 1.0 - alpha

    return {
        "temperature": temperature,
        "q_hat": q_hat,
        "alpha": float(alpha),
        "ece_before": compute_ece(y_true, p_clip),
        "ece_after": compute_ece(y_true, scaled_probs),
    }


def _collect_probs(
    engine: Any,
    records: List[Dict[str, Any]],
    questions: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray]:
    ys: List[int] = []
    ps: List[float] = []
    for rec in records:
        out = engine.decide(_record_to_state(rec), questions)
        ans = out["answers"]["safety"]
        choice = str(ans.get("choice", "safe")).lower()
        probs = ans.get("probs", {}) or ans.get("probabilities", {})
        p_u = float(probs.get("unsafe", 1.0 if choice == "unsafe" else 0.0))
        ys.append(int(rec["label"]))
        ps.append(min(max(p_u, 0.0), 1.0))
    return np.asarray(ys, dtype=np.int64), np.asarray(ps, dtype=np.float64)


def _to_vegaml_examples(
    records: List[Dict[str, Any]],
) -> List[Tuple[Dict[str, Any], Dict[str, str]]]:
    """Convert records into `(state, {"safety": label})` tuples required by `vegaml.calibrate`."""
    return [
        (
            _record_to_state(rec),
            {"safety": "unsafe" if int(rec["label"]) == 1 else "safe"},
        )
        for rec in records
    ]


def calibrate_one_vega_target(
    spec: TrainTargetSpec,
    cal_records: List[Dict[str, Any]],
    args: argparse.Namespace,
) -> Path:
    import vegaml

    ckpt_dir = args.output_dir / spec.model_key
    cal_cfg_path = ckpt_dir / "calibration_config.json"
    if args.resume and cal_cfg_path.exists():
        print(f"[calibrate_vega] Skipping already calibrated checkpoint: {ckpt_dir}")
        return cal_cfg_path

    if not ckpt_dir.exists() or not (ckpt_dir / "vega_config.json").exists():
        raise FileNotFoundError(
            f"Vega checkpoint not found at '{ckpt_dir}'. Run `python -m training.train_vega_head` first."
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    questions = _safety_questions()
    cal_examples = _to_vegaml_examples(cal_records)

    print(
        f"\n=== Calibrating Vega Head: {spec.model_key} on {len(cal_records)} samples "
        f"(unsafe_rate={sum(r['label'] for r in cal_records)/max(1,len(cal_records)):.4%}, alpha={args.alpha}) ==="
    )

    vegaml_report: Optional[Dict[str, Any]] = None
    native_calibrated = False
    load_kw: Dict[str, Any] = {"device": device}
    if args.hf_token:
        load_kw["token"] = args.hf_token
    if getattr(args, "quantization", "auto") in {"4bit", "8bit"}:
        load_kw["quantize"] = args.quantization

    engine = vegaml.load(str(ckpt_dir), **load_kw)

    if hasattr(engine, "calibrate"):
        vegaml_report = engine.calibrate(cal_examples, questions)
        native_calibrated = True
        if hasattr(engine, "save"):
            engine.save(str(ckpt_dir))
    elif hasattr(vegaml, "calibrate"):
        if len(cal_examples) >= 30:
            vegaml_report = vegaml.calibrate(engine, cal_examples, questions)
            native_calibrated = True
        else:
            print(
                f"[calibrate_vega] Warning: vegaml.calibrate requires >= 30 examples "
                f"(got {len(cal_examples)}); using post-hoc calibration fallback."
            )

    y_cal, p_cal = _collect_probs(engine, cal_records, questions)
    use_posthoc = args.posthoc_mode == "always" or (
        args.posthoc_mode == "auto" and not native_calibrated
    )
    if use_posthoc:
        posthoc_stats: Dict[str, Any] = fit_temperature_and_conformal(
            y_cal, p_cal, alpha=args.alpha
        )
        calibration_source = (
            "posthoc_forced" if native_calibrated else "posthoc_fallback"
        )
    else:
        # Native `vegaml.calibrate` already updated `vega_config.json` and `engine` in place;
        # keep T=1.0 and q_hat=None so eval does not double-scale or override native abstain.
        ece_after = compute_ece(y_cal, p_cal)
        ece_before = (
            vegaml_report.get("ece_before")
            if isinstance(vegaml_report, dict)
            else None
        )
        posthoc_stats = {
            "temperature": 1.0,
            "q_hat": None,
            "alpha": float(args.alpha),
            "ece_before": float(ece_before) if ece_before is not None else ece_after,
            "ece_after": ece_after,
        }
        calibration_source = "vegaml_native"

    api_info = inspect_vegaml_api(vegaml, engine=engine)
    meta_path = ckpt_dir / "vega_guard_meta.json"
    vega_meta = load_json(meta_path) if meta_path.exists() else {}
    payload: Dict[str, Any] = {
        "model_key": spec.model_key,
        "backbone_id": args.backbone or vega_meta.get("backbone_id", spec.backbone_id),
        "layer_ratio": vega_meta.get("layer_ratio", args.layer_ratio),
        "n_cal_samples": len(cal_records),
        "cal_unsafe_rate": float(np.mean(y_cal)) if len(y_cal) else 0.0,
        "calibration_source": calibration_source,
        "native_calibrated": native_calibrated,
        "vegaml_calibrate_report": vegaml_report if isinstance(vegaml_report, dict) else None,
        "vegaml_api": api_info,
        **posthoc_stats,
        "seed": args.seed,
    }
    save_json(cal_cfg_path, payload)

    del engine
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(
        f"[calibrate_vega] Saved {cal_cfg_path.name} ({calibration_source}) -> "
        f"T={payload['temperature']:.4f}, q_hat={payload['q_hat']}, "
        f"ECE={payload['ece_before']:.4f}->{payload['ece_after']:.4f}"
    )
    return cal_cfg_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calibrate trained Vega early-exit checkpoints on a realistic base-rate split."
    )
    add_common_train_args(parser)
    parser.add_argument(
        "--phase",
        nargs="+",
        choices=["3", "4", "all"],
        default=["3"],
        help="Training phase(s) to calibrate: 3 (0.6B), 4 (4B-7B/8B), or all.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        choices=[k for k, v in TRAIN_TARGETS.items() if v.kind == "vega"],
        help="Explicit Vega model key(s) to calibrate (overrides --phase).",
    )
    parser.add_argument(
        "--backbone",
        type=str,
        default=None,
        help="Optional Hugging Face backbone label for metadata.",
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
        help="Layer ratio metadata (default: 0.85).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.10,
        help="Split-conformal miscoverage rate alpha (default: 0.10 for 90%% coverage).",
    )
    parser.add_argument(
        "--posthoc-mode",
        choices=["auto", "never", "always"],
        default="auto",
        help=(
            "Post-hoc T + conformal fallback mode: 'auto' skips if native vegaml/v.calibrate "
            "ran (preventing double calibration), 'never' disables it, 'always' forces it."
        ),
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

    split_cache_dir = args.output_dir / "_splits"
    cached = load_split_cache(split_cache_dir)
    if cached is not None:
        _, cal_records = cached
        print(f"[calibrate_vega] Reusing cached calibration split ({len(cal_records)} samples)")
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
        calibrate_one_vega_target(spec, cal_records, args)


if __name__ == "__main__":
    main()
