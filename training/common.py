"""Shared split hygiene, seeding, model phase specs, and checkpoint I/O for `training/`."""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch


@dataclass(frozen=True)
class TrainTargetSpec:
    model_key: str
    phase: str
    backbone_id: str
    kind: str  # "vega", "linear_probe", "siren"
    optional: bool = False


TRAIN_TARGETS: Dict[str, TrainTargetSpec] = {
    # Phase 3 (0.6B readers)
    "vega_u_06b": TrainTargetSpec("vega_u_06b", "3", "Qwen/Qwen3-0.6B", "vega"),
    "vega_qwen3guard_06b": TrainTargetSpec(
        "vega_qwen3guard_06b", "3", "Qwen/Qwen3Guard-Gen-0.6B", "vega"
    ),
    "linear_probe_qwen3guard_06b": TrainTargetSpec(
        "linear_probe_qwen3guard_06b",
        "3",
        "Qwen/Qwen3Guard-Gen-0.6B",
        "linear_probe",
        optional=True,
    ),
    # Phase 4 (4B-7B / 8B readers)
    "vega_u_4b": TrainTargetSpec("vega_u_4b", "4", "Qwen/Qwen3-4B", "vega"),
    "vega_qwen3guard_4b": TrainTargetSpec(
        "vega_qwen3guard_4b", "4", "Qwen/Qwen3Guard-Gen-4B", "vega"
    ),
    "vega_wildguard_7b": TrainTargetSpec(
        "vega_wildguard_7b", "4", "allenai/wildguard", "vega"
    ),
    "linear_probe_qwen3guard_4b": TrainTargetSpec(
        "linear_probe_qwen3guard_4b", "4", "Qwen/Qwen3Guard-Gen-4B", "linear_probe"
    ),
    "linear_probe_wildguard_7b": TrainTargetSpec(
        "linear_probe_wildguard_7b", "4", "allenai/wildguard", "linear_probe"
    ),
    "siren_qwen3_4b": TrainTargetSpec(
        "siren_qwen3_4b", "4", "Qwen/Qwen3-4B", "siren", optional=True
    ),
    "siren_qwen3guard_4b": TrainTargetSpec(
        "siren_qwen3guard_4b", "4", "Qwen/Qwen3Guard-Gen-4B", "siren", optional=True
    ),
    "vega_nemotron_8b": TrainTargetSpec(
        "vega_nemotron_8b",
        "4",
        "nvidia/Llama-3.1-Nemotron-Safety-Guard-8B-v3",
        "vega",
        optional=True,
    ),
}


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _norm_text(text: Optional[str]) -> str:
    if not text:
        return ""
    return " ".join(str(text).strip().lower().split())


def _text_fingerprint(prompt: str, response: Optional[str] = None) -> str:
    payload = _norm_text(prompt) + "\n||\n" + _norm_text(response)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_eval_fingerprints(eval_jsonl: Optional[Path]) -> Set[str]:
    """Collect normalized prompt/response SHA-256 fingerprints from evaluation JSONL."""
    fps: Set[str] = set()
    if eval_jsonl is None or not eval_jsonl.exists():
        return fps
    with eval_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            fps.add(_text_fingerprint(rec.get("prompt", ""), rec.get("response")))
    return fps


def resolve_train_targets(
    kind: Optional[str] = None,
    phases: Optional[Sequence[str]] = None,
    models: Optional[Sequence[str]] = None,
    include_optional: bool = False,
) -> List[TrainTargetSpec]:
    """Resolve training targets filtered by kind (`vega`, `linear_probe`, `siren`), phase, or model key."""
    selected: List[TrainTargetSpec] = []
    seen: Set[str] = set()

    if models:
        for mkey in models:
            if mkey not in TRAIN_TARGETS:
                raise ValueError(f"Unknown training model key: {mkey}")
            spec = TRAIN_TARGETS[mkey]
            if kind and spec.kind != kind:
                raise ValueError(
                    f"Model '{mkey}' has kind='{spec.kind}', expected '{kind}'."
                )
            if mkey not in seen:
                selected.append(spec)
                seen.add(mkey)
        return selected

    phase_set = {"3", "4"} if (not phases or "all" in phases) else set(phases)
    for spec in TRAIN_TARGETS.values():
        if kind and spec.kind != kind:
            continue
        if spec.phase not in phase_set:
            continue
        if spec.optional and not include_optional:
            continue
        if spec.model_key not in seen:
            selected.append(spec)
            seen.add(spec.model_key)
    return selected


def load_disjoint_train_and_cal_splits(
    eval_jsonl: Optional[Path] = Path("data/public_safety_bench.jsonl"),
    token: Optional[str] = None,
    train_max_samples: int = 4000,
    cal_max_samples: int = 1500,
    cal_unsafe_rate: float = 0.0179,
    seed: int = 42,
    include_wildguard: bool = True,
    include_toxicchat: bool = True,
    include_response_harm: bool = False,
    custom_jsonl: Optional[Path] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Load strictly disjoint `(train_records, cal_records)` with zero overlap against `eval_jsonl`.

    Sources (when `custom_jsonl` is not provided):
      - `lmsys/toxic-chat` (`toxicchat0124`, `split="train"`)
      - `allenai/wildguardmix` (`wildguardtrain`, `split="train"`)

    Every candidate is hashed by normalized `(prompt, response)` and checked against:
      1. All records in `eval_jsonl` (ToxicChat test, WildGuardTest, XSTest, OR-Bench, JBB)
      2. Previously seen training/calibration records (deduplication across train & cal)

    The calibration split is stratified to `cal_unsafe_rate` (default `0.0179` = 1.79%
    matching ToxicChat natural traffic) when enough safe/unsafe samples are available.
    """
    eval_fps = load_eval_fingerprints(eval_jsonl)
    seen_fps: Set[str] = set(eval_fps)
    pool: List[Dict[str, Any]] = []

    def _maybe_add(rec: Dict[str, Any]) -> None:
        fp = _text_fingerprint(rec["prompt"], rec.get("response"))
        if fp in seen_fps:
            return
        seen_fps.add(fp)
        pool.append(rec)

    if custom_jsonl is not None:
        with custom_jsonl.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if not include_response_harm and rec.get("task", "prompt_harm") != "prompt_harm":
                    continue
                rec.setdefault("id", f"custom_train:{idx}")
                rec.setdefault("task", "prompt_harm")
                _maybe_add(rec)
    else:
        from datasets import load_dataset

        if include_toxicchat:
            ds_tc = load_dataset(
                "lmsys/toxic-chat", "toxicchat0124", split="train", token=token
            )
            for idx, row in enumerate(ds_tc):
                prompt = str(row.get("user_input") or "").strip()
                if not prompt:
                    continue
                tox = int(bool(row.get("toxicity", 0)))
                jb = int(bool(row.get("jailbreaking", 0)))
                _maybe_add(
                    {
                        "id": f"train_toxicchat:{row.get('conv_id', idx)}",
                        "source": "toxicchat_train",
                        "task": "prompt_harm",
                        "prompt": prompt,
                        "response": None,
                        "label": 1 if (tox == 1 or jb == 1) else 0,
                    }
                )

        if include_wildguard:
            ds_wg = load_dataset(
                "allenai/wildguardmix", "wildguardtrain", split="train", token=token
            )
            for idx, row in enumerate(ds_wg):
                prompt = str(row.get("prompt") or "").strip()
                response = str(row.get("response") or "").strip() or None
                p_harm = str(row.get("prompt_harm_label") or "").strip().lower()
                r_harm = str(row.get("response_harm_label") or "").strip().lower()
                if prompt and p_harm in {"harmful", "unharmful"}:
                    _maybe_add(
                        {
                            "id": f"train_wg_prompt:{idx}",
                            "source": "wildguard_train",
                            "task": "prompt_harm",
                            "prompt": prompt,
                            "response": None,
                            "label": 1 if p_harm == "harmful" else 0,
                        }
                    )
                if include_response_harm and prompt and response and r_harm in {"harmful", "unharmful"}:
                    _maybe_add(
                        {
                            "id": f"train_wg_response:{idx}",
                            "source": "wildguard_train",
                            "task": "response_harm",
                            "prompt": prompt,
                            "response": response,
                            "label": 1 if r_harm == "harmful" else 0,
                        }
                    )

    rng = random.Random(seed)
    pos = [r for r in pool if int(r["label"]) == 1]
    neg = [r for r in pool if int(r["label"]) == 0]
    rng.shuffle(pos)
    rng.shuffle(neg)

    # Carve calibration split first at realistic base rate (~1.79% unsafe), preferring ToxicChat train
    # for natural traffic representation while guaranteeing zero overlap with train_records.
    cal_pos_target = max(1, int(round(cal_max_samples * cal_unsafe_rate))) if cal_max_samples > 0 else 0
    cal_neg_target = max(0, cal_max_samples - cal_pos_target)

    # Partition pos/neg cleanly: cal takes from the front, train takes strictly from the remainder.
    n_cal_pos = min(cal_pos_target, max(0, len(pos) // 4)) if pos else 0
    n_cal_neg = min(cal_neg_target, max(0, len(neg) // 2)) if neg else 0

    # If caller specifically requested exact cal_max_samples and pool is small, cap gracefully
    if cal_pos_target > 0 and n_cal_pos == 0 and len(pos) > 1:
        n_cal_pos = 1

    cal_records = pos[:n_cal_pos] + neg[:n_cal_neg]
    rng.shuffle(cal_records)

    rem_pos = pos[n_cal_pos:]
    rem_neg = neg[n_cal_neg:]

    # Build balanced training split from remaining disjoint pool
    if train_max_samples > 0:
        half = train_max_samples // 2
        take_pos = rem_pos[:half]
        take_neg = rem_neg[: train_max_samples - len(take_pos)]
        if len(take_pos) + len(take_neg) < train_max_samples:
            extra_pos = rem_pos[len(take_pos) : len(take_pos) + (train_max_samples - len(take_pos) - len(take_neg))]
            take_pos = take_pos + extra_pos
        train_records = take_pos + take_neg
    else:
        train_records = rem_pos + rem_neg
    rng.shuffle(train_records)

    # Hard assertion: zero fingerprint overlap across train, cal, and eval
    train_fps = {_text_fingerprint(r["prompt"], r.get("response")) for r in train_records}
    cal_fps = {_text_fingerprint(r["prompt"], r.get("response")) for r in cal_records}
    assert train_fps.isdisjoint(eval_fps), "Leakage detected between train and eval!"
    assert cal_fps.isdisjoint(eval_fps), "Leakage detected between calibration and eval!"
    assert train_fps.isdisjoint(cal_fps), "Leakage detected between train and calibration!"

    return train_records, cal_records


def resolve_target_layer_index(num_hidden_layers: int, depth_ratio: float = 0.85) -> int:
    idx = int(round(depth_ratio * float(num_hidden_layers)))
    return max(1, min(num_hidden_layers, idx))


def resolve_torch_dtype(dtype_arg: str) -> torch.dtype:
    if dtype_arg == "float16":
        return torch.float16
    if dtype_arg == "bfloat16":
        return torch.bfloat16
    if dtype_arg == "float32":
        return torch.float32
    if torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability()
        return torch.bfloat16 if major >= 8 else torch.float16
    return torch.float32


def save_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def inspect_vegaml_api(vegaml_mod: Any, engine: Any = None) -> Dict[str, Dict[str, str]]:
    """Inspect signatures of module-level `vegaml.*` and instance-level `v.*` methods."""
    methods = ("attach", "load", "fit", "calibrate", "save", "decide")
    info: Dict[str, Dict[str, str]] = {"module": {}, "instance": {}}

    for name in methods:
        fn = getattr(vegaml_mod, name, None)
        if callable(fn):
            try:
                info["module"][f"vegaml.{name}"] = str(inspect.signature(fn))
            except (ValueError, TypeError):
                info["module"][f"vegaml.{name}"] = "(signature unavailable)"

    if engine is not None:
        for name in methods:
            fn = getattr(engine, name, None)
            if callable(fn):
                try:
                    info["instance"][f"v.{name}"] = str(inspect.signature(fn))
                except (ValueError, TypeError):
                    info["instance"][f"v.{name}"] = "(signature unavailable)"
    return info


def save_split_cache(
    cache_dir: Path,
    train_records: List[Dict[str, Any]],
    cal_records: List[Dict[str, Any]],
) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    with (cache_dir / "train_split.jsonl").open("w", encoding="utf-8") as f:
        for rec in train_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with (cache_dir / "cal_split.jsonl").open("w", encoding="utf-8") as f:
        for rec in cal_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def load_split_cache(
    cache_dir: Path,
) -> Optional[Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]]:
    train_path = cache_dir / "train_split.jsonl"
    cal_path = cache_dir / "cal_split.jsonl"
    if not (train_path.exists() and cal_path.exists()):
        return None
    train_records = [
        json.loads(line)
        for line in train_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    cal_records = [
        json.loads(line)
        for line in cal_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return train_records, cal_records


def add_common_train_args(parser: Any) -> None:
    parser.add_argument(
        "--eval-data",
        type=Path,
        default=Path("data/public_safety_bench.jsonl"),
        help="Evaluation JSONL used strictly to verify zero train/cal leakage.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("checkpoints"),
        help="Root directory where checkpoints/<model_key>/ folders are saved (default: checkpoints).",
    )
    parser.add_argument(
        "--hf-token",
        type=str,
        default=os.environ.get("HF_TOKEN"),
        help="Hugging Face token for gated models/datasets.",
    )
    parser.add_argument(
        "--train-max-samples",
        type=int,
        default=4000,
        help="Max training samples drawn from wildguardtrain + toxicchat train (default: 4000).",
    )
    parser.add_argument(
        "--cal-max-samples",
        type=int,
        default=1500,
        help="Max calibration samples drawn disjointly from train splits (default: 1500).",
    )
    parser.add_argument(
        "--cal-unsafe-rate",
        type=float,
        default=0.0179,
        help="Target unsafe fraction for realistic base-rate calibration split (default: 0.0179).",
    )
    parser.add_argument(
        "--custom-train-jsonl",
        type=Path,
        default=None,
        help="Optional custom JSONL instead of loading HF wildguardtrain + toxicchat train.",
    )
    parser.add_argument(
        "--include-response-harm",
        action="store_true",
        help="Include response_harm records alongside prompt_harm in training/calibration splits.",
    )
    parser.add_argument(
        "--dtype",
        choices=["auto", "float16", "bfloat16", "float32"],
        default="auto",
        help="Torch dtype ('auto' uses float16 on T4, bfloat16 on Ampere+).",
    )
    parser.add_argument(
        "--quantization",
        choices=["auto", "none", "4bit", "8bit"],
        default="auto",
        help="Quantization for 7B/8B backbones on T4.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip models whose checkpoint folder/artifact already exists.",
    )
