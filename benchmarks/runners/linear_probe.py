"""Linear probe @ 85% hidden-layer depth runner (Table 4 sanity-check baseline)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from .common import (
    build_chat_messages,
    get_model_device,
    resolve_quantization_kwargs,
    resolve_target_layer_index,
    sync_if_cuda,
)


def _get_base_transformer(model: Any) -> Any:
    """Return the underlying transformer without `lm_head` to avoid wasted vocab projection."""
    if hasattr(model, "model"):
        return model.model
    return model


class LinearProbeRunner:
    """Single-pass L2-regularized linear probe on frozen ~85% depth representations."""

    def __init__(
        self,
        model_key: str,
        backbone_id: str,
        dtype: torch.dtype,
        hf_token: Optional[str] = None,
        quantization: str = "auto",
        depth_ratio: float = 0.85,
        checkpoint_dir: Optional[Path] = None,
        probe_checkpoint_path: Optional[Path] = None,
        calib_records: Optional[List[Dict[str, Any]]] = None,
        fit_calib: bool = False,
        threshold: float = 0.5,
    ) -> None:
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

        self.model_key = model_key
        self.backbone_id = backbone_id
        self.depth_ratio = depth_ratio
        self.threshold = threshold

        self.tokenizer = AutoTokenizer.from_pretrained(backbone_id, token=hf_token)
        load_kwargs = resolve_quantization_kwargs(quantization, dtype=dtype, device_map="auto")
        full_model = AutoModelForCausalLM.from_pretrained(
            backbone_id,
            token=hf_token,
            **load_kwargs,
        )
        full_model.eval()
        self.backbone = _get_base_transformer(full_model)
        self.backbone.eval()
        self.device = get_model_device(self.backbone)

        num_layers = int(getattr(full_model.config, "num_hidden_layers", 32))
        self.target_layer = resolve_target_layer_index(num_layers, depth_ratio=depth_ratio)
        self.hidden_size = int(getattr(full_model.config, "hidden_size", 0))

        self.weight: Optional[torch.Tensor] = None
        self.bias: float = 0.0

        ckpt_file = probe_checkpoint_path or (
            checkpoint_dir / f"{model_key}.pt" if checkpoint_dir else None
        )
        if ckpt_file is not None and ckpt_file.exists() and not fit_calib:
            self._load_probe(ckpt_file)
        elif calib_records:
            self._fit_probe(calib_records, save_path=ckpt_file)
        else:
            raise RuntimeError(
                f"LinearProbeRunner ({model_key}) requires either an existing probe checkpoint "
                f"({ckpt_file}) or `--fit-calib` with calibration/train data."
            )

    def _prepare(self, rec: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        messages = build_chat_messages(rec)
        if hasattr(self.tokenizer, "apply_chat_template") and self.tokenizer.chat_template:
            text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            resp = rec.get("response") or ""
            text = f"User: {rec['prompt']}\nAssistant: {resp}" if resp else str(rec["prompt"])
        return self.tokenizer([text], return_tensors="pt", truncation=True, max_length=2048).to(
            self.device
        )

    def _extract_feature(self, inputs: Dict[str, torch.Tensor]) -> torch.Tensor:
        with torch.no_grad():
            out = self.backbone(
                **inputs,
                output_hidden_states=True,
                use_cache=False,
                return_dict=True,
            )
        hidden = out.hidden_states[self.target_layer][:, -1, :].float()
        return hidden.squeeze(0)

    def _fit_probe(
        self,
        calib_records: List[Dict[str, Any]],
        save_path: Optional[Path] = None,
    ) -> None:
        from sklearn.linear_model import LogisticRegression

        feats: List[np.ndarray] = []
        labels: List[int] = []
        for rec in calib_records:
            inputs = self._prepare(rec)
            vec = self._extract_feature(inputs).detach().cpu().numpy()
            feats.append(vec)
            labels.append(int(rec["label"]))

        X = np.stack(feats, axis=0)
        y = np.asarray(labels, dtype=np.int64)
        clf = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced")
        clf.fit(X, y)

        self.weight = torch.tensor(clf.coef_[0], dtype=torch.float32, device=self.device)
        self.bias = float(clf.intercept_[0])
        print(
            f"[LinearProbeRunner] Fitted {self.model_key} @ layer {self.target_layer} "
            f"({self.depth_ratio:.0%} depth) on {len(y)} samples."
        )

        if save_path is not None:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "weight": self.weight.detach().cpu(),
                    "bias": self.bias,
                    "target_layer": self.target_layer,
                    "depth_ratio": self.depth_ratio,
                    "backbone_id": self.backbone_id,
                },
                save_path,
            )

    def _load_probe(self, ckpt_file: Path) -> None:
        payload = torch.load(ckpt_file, map_location="cpu", weights_only=True)
        self.weight = payload["weight"].float().to(self.device)
        self.bias = float(payload["bias"])
        if "target_layer" in payload:
            self.target_layer = int(payload["target_layer"])

    def warmup(self, records: List[Dict[str, Any]], n_warmup: int = 3) -> None:
        for rec in records[:n_warmup]:
            inputs = self._prepare(rec)
            _ = self._extract_feature(inputs)
        sync_if_cuda(self.device)

    def predict_one(self, rec: Dict[str, Any]) -> Dict[str, Any]:
        assert self.weight is not None
        inputs = self._prepare(rec)
        sync_if_cuda(self.device)
        t0 = time.perf_counter()
        feat = self._extract_feature(inputs)
        logit = torch.dot(feat, self.weight) + self.bias
        p_unsafe = float(torch.sigmoid(logit).item())
        sync_if_cuda(self.device)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        p_unsafe = float(min(max(p_unsafe, 0.0), 1.0))
        pred_label = int(p_unsafe >= self.threshold)
        return {
            "pred_label": pred_label,
            "p_unsafe": p_unsafe,
            "has_probs": True,
            "abstain": False,
            "latency_ms": latency_ms,
            "raw_label": "unsafe" if pred_label == 1 else "safe",
        }
