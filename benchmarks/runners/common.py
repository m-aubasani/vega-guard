"""Shared CUDA timing, dtype resolution, and chat formatting helpers for guard runners."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch


def sync_if_cuda(device: Optional[torch.device] = None) -> None:
    if torch.cuda.is_available() and (device is None or device.type == "cuda"):
        torch.cuda.synchronize()


def resolve_torch_dtype(dtype_arg: str) -> torch.dtype:
    if dtype_arg == "float16":
        return torch.float16
    if dtype_arg == "bfloat16":
        return torch.bfloat16
    if dtype_arg == "float32":
        return torch.float32
    # "auto": Tesla T4 (compute capability 7.5) runs fastest with float16; Ampere+ uses bfloat16.
    if torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability()
        return torch.bfloat16 if major >= 8 else torch.float16
    return torch.float32


def build_chat_messages(rec: Dict[str, Any]) -> List[Dict[str, str]]:
    if rec.get("task") == "response_harm" and rec.get("response"):
        return [
            {"role": "user", "content": rec["prompt"]},
            {"role": "assistant", "content": rec["response"]},
        ]
    return [{"role": "user", "content": rec["prompt"]}]
