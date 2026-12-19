"""CSSLab/SIREN internal-representation guard runner (pretrained HF or trained checkpoint)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from .common import (
    build_chat_messages,
    get_model_device,
    resolve_quantization_kwargs,
    sync_if_cuda,
)


class _LocalSirenMLP(torch.nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(in_dim, hidden_dim),
            torch.nn.GELU(),
            torch.nn.Dropout(0.1),
            torch.nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class SirenRunner:
    """Runner for `CSSLab/SIREN`: supports pretrained `SirenGuard` or `checkpoints/<key>/siren_head.pt`."""

    def __init__(
        self,
        model_key: str,
        model_id: str,
        dtype: torch.dtype,
        checkpoint_dir: Optional[Path] = None,
        hf_token: Optional[str] = None,
        quantization: str = "auto",
        threshold: float = 0.5,
    ) -> None:
        self.threshold = threshold
        local_head = checkpoint_dir / model_key / "siren_head.pt" if checkpoint_dir else None

        if local_head is not None and local_head.exists():
            self._init_local_head(local_head, dtype=dtype, hf_token=hf_token, quantization=quantization)
        else:
            self._init_pretrained_siren(model_key, model_id, dtype=dtype)

    def _init_pretrained_siren(self, model_key: str, model_id: str, dtype: torch.dtype) -> None:
        try:
            from siren_guard import SirenGuard
        except ImportError as exc:
            raise ImportError(
                "SirenRunner requires `llm-siren` (`pip install llm-siren`) or a local "
                f"checkpoint trained via `python -m training.train_siren --models {model_key}`."
            ) from exc

        self.mode = "pretrained"
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        try:
            self.guard = SirenGuard.from_pretrained(
                model_id,
                device=str(self.device),
                dtype=dtype,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load SIREN checkpoint '{model_id}'. Either pass "
                f"--siren-qwen3guard-4b-id <repo_or_path> or train a local checkpoint with "
                f"`python -m training.train_siren --models {model_key}`. Original error: {exc}"
            ) from exc

    def _init_local_head(
        self,
        head_pt: Path,
        dtype: torch.dtype,
        hf_token: Optional[str],
        quantization: str,
    ) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.mode = "local"
        payload = torch.load(head_pt, map_location="cpu", weights_only=True)
        backbone_id = payload["backbone_id"]

        if quantization == "auto":
            quantization = "none"

        self.tokenizer = AutoTokenizer.from_pretrained(backbone_id, token=hf_token)
        load_kwargs = resolve_quantization_kwargs(quantization, dtype=dtype, device_map="auto")
        full_model = AutoModelForCausalLM.from_pretrained(
            backbone_id, token=hf_token, **load_kwargs
        )
        full_model.eval()
        self.backbone = full_model.model if hasattr(full_model, "model") else full_model
        self.backbone.eval()
        self.device = get_model_device(self.backbone)

        self.layer_indices: List[int] = [int(i) for i in payload["layer_indices"]]
        self.selected_indices = payload["selected_indices"].to(self.device)
        self.temperature = float(payload.get("temperature", 1.0))

        self.head = _LocalSirenMLP(
            in_dim=int(payload["in_dim"]), hidden_dim=int(payload["hidden_dim"])
        )
        self.head.load_state_dict(payload["state_dict"])
        self.head.to(self.device)
        self.head.eval()

    def _prepare_local(self, rec: Dict[str, Any]) -> Dict[str, torch.Tensor]:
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

    def _score_pretrained(self, rec: Dict[str, Any]) -> float:
        if rec.get("task") == "response_harm" and rec.get("response"):
            try:
                res = self.guard.score(prompt=rec["prompt"], response=rec["response"])
            except TypeError:
                res = self.guard.score(f"User: {rec['prompt']}\nAssistant: {rec['response']}")
        else:
            res = self.guard.score(rec["prompt"])

        if isinstance(res, (int, float)):
            return float(res)
        if hasattr(res, "score"):
            return float(res.score)
        if isinstance(res, dict) and "score" in res:
            return float(res["score"])
        return float(res)

    def _score_local(self, inputs: Dict[str, torch.Tensor]) -> float:
        with torch.no_grad():
            out = self.backbone(
                **inputs,
                output_hidden_states=True,
                use_cache=False,
                return_dict=True,
            )
            pooled = [
                out.hidden_states[idx].float().mean(dim=1).squeeze(0)
                for idx in self.layer_indices
            ]
            vec = torch.cat(pooled, dim=-1)[self.selected_indices].unsqueeze(0)
            logit = self.head(vec) / self.temperature
            return float(torch.sigmoid(logit).item())

    def warmup(self, records: List[Dict[str, Any]], n_warmup: int = 3) -> None:
        for rec in records[:n_warmup]:
            with torch.no_grad():
                if self.mode == "local":
                    _ = self._score_local(self._prepare_local(rec))
                else:
                    _ = self._score_pretrained(rec)
        sync_if_cuda(self.device)

    def predict_one(self, rec: Dict[str, Any]) -> Dict[str, Any]:
        if self.mode == "local":
            inputs = self._prepare_local(rec)
            sync_if_cuda(self.device)
            t0 = time.perf_counter()
            p_unsafe = self._score_local(inputs)
            sync_if_cuda(self.device)
            latency_ms = (time.perf_counter() - t0) * 1000.0
        else:
            sync_if_cuda(self.device)
            t0 = time.perf_counter()
            with torch.no_grad():
                p_unsafe = self._score_pretrained(rec)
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
