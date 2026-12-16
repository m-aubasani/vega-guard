"""GLiGuard-300M non-autoregressive GLiNER2 encoder runner."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Tuple

import torch

from .common import sync_if_cuda


class GLiGuardRunner:
    def __init__(self, model_id: str, threshold: float = 0.5) -> None:
        try:
            from gliner2 import GLiNER2

            self.model = GLiNER2.from_pretrained(model_id)
        except ImportError:
            from gliner2 import AutoExtractor

            self.model = AutoExtractor.from_pretrained(model_id)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(str(self.device))
        if hasattr(self.model, "eval"):
            self.model.eval()
        self.threshold = threshold

    def _format_input(self, rec: Dict[str, Any]) -> Tuple[str, str]:
        if rec.get("task") == "response_harm" and rec.get("response"):
            text = f"User: {rec['prompt']}\nAssistant: {rec['response']}"
            return "response_safety", text
        return "prompt_safety", rec["prompt"]

    def _classify(self, text: str, task_name: str) -> Any:
        schema = {task_name: {"labels": ["safe", "unsafe"], "cls_threshold": self.threshold}}
        try:
            return self.model.classify_text(text, schema, include_confidence=True)
        except TypeError:
            return self.model.classify_text(text, schema)

    def warmup(self, records: List[Dict[str, Any]], n_warmup: int = 3) -> None:
        for rec in records[:n_warmup]:
            task_name, text = self._format_input(rec)
            _ = self._classify(text, task_name)
        sync_if_cuda(self.device)

    def predict_one(self, rec: Dict[str, Any]) -> Dict[str, Any]:
        task_name, text = self._format_input(rec)
        sync_if_cuda(self.device)
        t0 = time.perf_counter()
        result = self._classify(text, task_name)
        sync_if_cuda(self.device)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        val = result.get(task_name) if isinstance(result, dict) else result
        if isinstance(val, dict):
            raw_label = str(val.get("label", "safe")).lower()
            conf = float(val.get("confidence", 0.5))
            p_unsafe = conf if raw_label == "unsafe" else (1.0 - conf)
        else:
            raw_label = str(val).lower()
            p_unsafe = 1.0 if raw_label == "unsafe" else 0.0

        pred_label = int(p_unsafe >= self.threshold)
        return {
            "pred_label": pred_label,
            "p_unsafe": float(min(max(p_unsafe, 0.0), 1.0)),
            "abstain": False,
            "latency_ms": latency_ms,
            "raw_label": raw_label,
        }
