"""Checkpoint-only Linear Probe @ ~85% hidden-layer depth runner (Table 4 sanity check)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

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
    """Evaluation-only runner loading `checkpoints/<model_key>/probe.pt`."""

    def __init__(
        self,
        model_key: str,
        backbone_id: str,
        dtype: torch.dtype,
        checkpoint_dir: Path = Path("checkpoints"),
        probe_checkpoint_path: Optional[Path] = None,
        hf_token: Optional[str] = None,
        quantization: str = "auto",
        depth_ratio: float = 0.85,
        threshold: float = 0.5,
    ) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        ckpt_file = probe_checkpoint_path or (checkpoint_dir / model_key / "probe.pt")
        if not ckpt_file.exists():
            raise FileNotFoundError(
                f"Linear probe checkpoint not found at '{ckpt_file}'. "
                f"Run `python -m training.train_linear_probe --models {model_key}` first."
            )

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

        payload = torch.load(ckpt_file, map_location="cpu", weights_only=True)
        resolved_backbone = payload.get("backbone_id", backbone_id)

        self.tokenizer = AutoTokenizer.from_pretrained(resolved_backbone, token=hf_token)
        load_kwargs = resolve_quantization_kwargs(quantization, dtype=dtype, device_map="auto")
        full_model = AutoModelForCausalLM.from_pretrained(
            resolved_backbone,
            token=hf_token,
            **load_kwargs,
        )
        full_model.eval()
        self.backbone = _get_base_transformer(full_model)
        self.backbone.eval()
        self.device = get_model_device(self.backbone)

        num_layers = int(getattr(full_model.config, "num_hidden_layers", 32))
        self.target_layer = int(
            payload.get("target_layer", resolve_target_layer_index(num_layers, depth_ratio))
        )
        self.weight = payload["weight"].float().to(self.device)
        self.bias = float(payload["bias"])
        self.temperature = float(payload.get("temperature", 1.0))

        cal_cfg_path = ckpt_file.parent / "calibration_config.json"
        if cal_cfg_path.exists():
            cal_cfg = json.loads(cal_cfg_path.read_text(encoding="utf-8"))
            self.temperature = float(cal_cfg.get("temperature", self.temperature))

        self.threshold = threshold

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
        return out.hidden_states[self.target_layer][:, -1, :].float().squeeze(0)

    def warmup(self, records: List[Dict[str, Any]], n_warmup: int = 3) -> None:
        for rec in records[:n_warmup]:
            inputs = self._prepare(rec)
            _ = self._extract_feature(inputs)
        sync_if_cuda(self.device)

    def predict_one(self, rec: Dict[str, Any]) -> Dict[str, Any]:
        inputs = self._prepare(rec)
        sync_if_cuda(self.device)
        t0 = time.perf_counter()
        feat = self._extract_feature(inputs)
        logit = (torch.dot(feat, self.weight) + self.bias) / self.temperature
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
