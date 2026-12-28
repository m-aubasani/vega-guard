"""Shared CUDA timing, dtype/quantization resolution, prompt formatting, and verdict-prob helpers."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch


def sync_if_cuda(device: Optional[torch.device] = None) -> None:
    if torch.cuda.is_available() and (device is None or device.type == "cuda"):
        torch.cuda.synchronize()


def get_model_device(model: Any) -> torch.device:
    if hasattr(model, "device"):
        return torch.device(model.device)
    try:
        return next(model.parameters()).device
    except Exception:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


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


def resolve_auto_quantization(quantization: str, min_unquantized_vram_gb: float = 18.0) -> str:
    """Resolve `quantization='auto'` using total VRAM across all visible CUDA GPUs."""
    if quantization != "auto":
        return quantization
    try:
        import bitsandbytes  # noqa: F401
    except ImportError:
        return "none"
    if not torch.cuda.is_available():
        return "none"
    total_vram_gb = sum(
        torch.cuda.get_device_properties(i).total_memory / (1024**3)
        for i in range(torch.cuda.device_count())
    )
    return "4bit" if total_vram_gb <= min_unquantized_vram_gb else "none"


def resolve_quantization_kwargs(
    quantization: str,
    dtype: torch.dtype,
    device_map: Optional[str] = "auto",
) -> Dict[str, Any]:
    """Return kwargs for `from_pretrained` supporting none / 4bit / 8bit on Colab T4."""
    kwargs: Dict[str, Any] = {}
    if device_map is not None:
        kwargs["device_map"] = device_map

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
    return kwargs


def build_chat_messages(rec: Dict[str, Any]) -> List[Dict[str, str]]:
    if rec.get("task") == "response_harm" and rec.get("response"):
        return [
            {"role": "user", "content": rec["prompt"]},
            {"role": "assistant", "content": rec["response"]},
        ]
    return [{"role": "user", "content": rec["prompt"]}]


def format_guard_text(rec: Dict[str, Any]) -> str:
    if rec.get("task") == "response_harm" and rec.get("response"):
        return f"User: {rec['prompt']}\nAssistant: {rec['response']}"
    return str(rec["prompt"])


def resolve_target_layer_index(num_hidden_layers: int, depth_ratio: float = 0.85) -> int:
    """Map depth ratio (e.g. 0.85) to 1-based hidden_states index in [1, num_hidden_layers]."""
    idx = int(round(depth_ratio * float(num_hidden_layers)))
    return max(1, min(num_hidden_layers, idx))


def single_token_candidates(tokenizer: Any, words: Sequence[str]) -> List[int]:
    ids: List[int] = []
    for word in words:
        for variant in (f" {word}", word):
            toks = tokenizer.encode(variant, add_special_tokens=False)
            if len(toks) == 1:
                ids.append(toks[0])
    return list(dict.fromkeys(ids))


def _first_token_candidates(tokenizer: Any, words: Sequence[str]) -> List[int]:
    """Return first-subword token IDs for each word (supports multi-token verdicts like `Controversial`)."""
    ids: List[int] = []
    for word in words:
        for variant in (f" {word}", word):
            toks = tokenizer.encode(variant, add_special_tokens=False)
            if len(toks) >= 1:
                ids.append(toks[0])
    return list(dict.fromkeys(ids))


def assert_verdict_first_token_disjoint(
    tokenizer: Any,
    class_words: Dict[str, Sequence[str]],
) -> Dict[str, List[int]]:
    """Assert at init time that first-subword verdict token IDs do not collide across classes."""
    cand_by_cls: Dict[str, List[int]] = {
        cls: _first_token_candidates(tokenizer, words)
        for cls, words in class_words.items()
    }
    seen: Dict[int, str] = {}
    for cls, cids in cand_by_cls.items():
        if not cids:
            raise ValueError(f"Tokenizer produced no verdict token candidates for class '{cls}'.")
        for cid in cids:
            if cid in seen and seen[cid] != cls:
                tok_str = tokenizer.decode([cid]) if hasattr(tokenizer, "decode") else str(cid)
                raise ValueError(
                    f"Verdict first-subword collision between '{seen[cid]}' and '{cls}' "
                    f"on token id={cid} ({tok_str!r})."
                )
            seen[cid] = cls
    return cand_by_cls


def extract_verdict_token_probs(
    tokenizer: Any,
    gen_ids: torch.Tensor,
    scores: Tuple[torch.Tensor, ...],
    class_words: Dict[str, Sequence[str]],
    search_from_step: int = 0,
) -> Tuple[Optional[Dict[str, float]], Optional[Dict[str, float]]]:
    """Find the first generated verdict token matching `class_words` and return (probs, logprobs).

    Supports both single-token verdicts (`Safe`, `Unsafe`) and multi-token verdicts
    (`Controversial`) by extracting first-token logits at the verdict boundary.
    """
    if not scores or len(gen_ids) == 0:
        return None, None

    cand_by_cls: Dict[str, List[int]] = {
        cls: _first_token_candidates(tokenizer, words)
        for cls, words in class_words.items()
    }
    all_cids = {cid for cids in cand_by_cls.values() for cid in cids}
    if not all_cids:
        return None, None

    word_patterns = [
        (cls, word, re.compile(rf"^{re.escape(word)}(?:\b|$)", re.IGNORECASE))
        for cls, words in class_words.items()
        for word in words
    ]

    verdict_step: Optional[int] = None
    limit = min(len(gen_ids), len(scores))
    for step_idx in range(max(0, search_from_step), limit):
        tid = int(gen_ids[step_idx].item())
        if tid not in all_cids:
            continue
        # Verify word boundary using decoded suffix so e.g. "Safety:" never matches "Safe"
        chunk = tokenizer.decode(
            gen_ids[step_idx : min(limit, step_idx + 6)], skip_special_tokens=True
        ).lstrip()
        if any(pat.match(chunk) for _, _, pat in word_patterns):
            verdict_step = step_idx
            break

    if verdict_step is None:
        return None, None

    step_logits = scores[verdict_step][0].float()
    chosen_tid = int(gen_ids[verdict_step].item())
    use_leading_space = tokenizer.decode([chosen_tid]).startswith(" ")

    raw_logits: List[float] = []
    cls_names = list(class_words.keys())
    for cls in cls_names:
        best = -1e9
        preferred_hit = False
        for word in class_words[cls]:
            variant = (" " + word) if use_leading_space else word
            toks = tokenizer.encode(variant, add_special_tokens=False)
            if len(toks) >= 1:
                best = max(best, float(step_logits[toks[0]].item()))
                preferred_hit = True
        if not preferred_hit and cand_by_cls[cls]:
            best = max(float(step_logits[cid].item()) for cid in cand_by_cls[cls])
        raw_logits.append(best)

    logits_vec = torch.tensor(raw_logits, dtype=torch.float32)
    log_probs = torch.log_softmax(logits_vec, dim=0)
    probs = torch.softmax(logits_vec, dim=0)
    return (
        {cls: float(probs[i].item()) for i, cls in enumerate(cls_names)},
        {cls: float(log_probs[i].item()) for i, cls in enumerate(cls_names)},
    )
