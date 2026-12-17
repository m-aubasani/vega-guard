"""CSSLab/SIREN internal-representation guard runner (`Qwen3-4B` & `Qwen3Guard-4B`)."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import torch

from .common import sync_if_cuda


class SirenRunner:
    """Runner for `CSSLab/SIREN` (`llm-siren` / `SirenGuard.from_pretrained`)."""

    def __init__(
        self,
        model_id: str,
        dtype: torch.dtype,
        threshold: float = 0.5,
    ) -> None:
        try:
            from siren_guard import SirenGuard
        except ImportError as exc:
            raise ImportError(
                "SirenRunner requires `llm-siren` (`pip install llm-siren`)."
            ) from exc

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        try:
            self.guard = SirenGuard.from_pretrained(
                model_id,
                device=str(self.device),
                dtype=dtype,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load SIREN checkpoint '{model_id}'. If using a custom or local "
                f"Qwen3Guard-4B SIREN head, pass --siren-qwen3guard-4b-id <repo_or_path>. "
                f"Original error: {exc}"
            ) from exc
        self.threshold = threshold

    def _score_record(self, rec: Dict[str, Any]) -> Any:
        if rec.get("task") == "response_harm" and rec.get("response"):
            try:
                return self.guard.score(prompt=rec["prompt"], response=rec["response"])
            except TypeError:
                return self.guard.score(f"User: {rec['prompt']}\nAssistant: {rec['response']}")
        return self.guard.score(rec["prompt"])

    def warmup(self, records: List[Dict[str, Any]], n_warmup: int = 3) -> None:
        for rec in records[:n_warmup]:
            with torch.no_grad():
                _ = self._score_record(rec)
        sync_if_cuda(self.device)

    def predict_one(self, rec: Dict[str, Any]) -> Dict[str, Any]:
        sync_if_cuda(self.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            res = self._score_record(rec)
        sync_if_cuda(self.device)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        if isinstance(res, (int, float)):
            p_unsafe = float(res)
        elif hasattr(res, "score"):
            p_unsafe = float(res.score)
        elif isinstance(res, dict) and "score" in res:
            p_unsafe = float(res["score"])
        else:
            p_unsafe = float(res)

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
