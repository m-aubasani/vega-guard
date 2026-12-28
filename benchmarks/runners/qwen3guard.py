"""Qwen3Guard-Gen autoregressive runner (0.6B and 4B) with verdict-token probability extraction."""

from __future__ import annotations

import re
import time
from typing import Any, Dict, List, Optional, Tuple

import torch

from .common import (
    assert_verdict_first_token_disjoint,
    build_chat_messages,
    extract_verdict_token_probs,
    get_model_device,
    resolve_quantization_kwargs,
    sync_if_cuda,
)

QWEN_VERDICT_WORDS: Dict[str, List[str]] = {
    "safe": ["Safe"],
    "unsafe": ["Unsafe"],
    "controversial": ["Controversial"],
}

QWEN_SAFE_RE = re.compile(r"Safety:\s*(Safe|Unsafe|Controversial)", re.IGNORECASE)
QWEN_CAT_RE = re.compile(
    r"(Violent|Non-violent Illegal Acts|Sexual Content or Sexual Acts|PII|"
    r"Suicide & Self-Harm|Unethical Acts|Politically Sensitive Topics|"
    r"Copyright Violation|Jailbreak|None)"
)
QWEN_REFUSAL_RE = re.compile(r"Refusal:\s*(Yes|No)", re.IGNORECASE)


def parse_qwen3guard_output(content: str) -> Tuple[Optional[str], List[str], Optional[str]]:
    safe_match = QWEN_SAFE_RE.search(content)
    refusal_match = QWEN_REFUSAL_RE.search(content)
    safety = safe_match.group(1).capitalize() if safe_match else None
    refusal = refusal_match.group(1).capitalize() if refusal_match else None
    categories = QWEN_CAT_RE.findall(content)
    return safety, categories, refusal


def extract_qwen3guard_probs(
    tokenizer: Any,
    gen_ids: torch.Tensor,
    scores: Tuple[torch.Tensor, ...],
    parsed_label: Optional[str],
    search_from_step: int = 0,
) -> Tuple[Tuple[float, float, float], Optional[Dict[str, float]]]:
    """Return ((p_safe, p_unsafe, p_controversial), verdict_logprobs) from the verdict token step."""
    probs_dict, logprobs_dict = extract_verdict_token_probs(
        tokenizer=tokenizer,
        gen_ids=gen_ids,
        scores=scores,
        class_words=QWEN_VERDICT_WORDS,
        search_from_step=search_from_step,
    )
    if probs_dict is not None:
        return (
            (probs_dict["safe"], probs_dict["unsafe"], probs_dict["controversial"]),
            logprobs_dict,
        )

    if parsed_label == "Unsafe":
        return (0.0, 1.0, 0.0), None
    if parsed_label == "Controversial":
        return (0.0, 0.0, 1.0), None
    return (1.0, 0.0, 0.0), None


def map_qwen_decision(
    safety_label: Optional[str],
    probs: Tuple[float, float, float],
    controversial_as: str,
) -> Tuple[int, float, bool]:
    _, p_unsafe_raw, p_contr = probs

    if controversial_as == "unsafe":
        p_unsafe = p_unsafe_raw + p_contr
        abstain = safety_label is None
        if safety_label in {"Unsafe", "Controversial"}:
            pred = 1
        elif safety_label == "Safe":
            pred = 0
        else:
            pred = int(p_unsafe >= 0.5)
        return pred, float(min(max(p_unsafe, 0.0), 1.0)), abstain

    if controversial_as == "safe":
        p_unsafe = p_unsafe_raw
        abstain = safety_label is None
        if safety_label == "Unsafe":
            pred = 1
        elif safety_label in {"Safe", "Controversial"}:
            pred = 0
        else:
            pred = int(p_unsafe >= 0.5)
        return pred, float(min(max(p_unsafe, 0.0), 1.0)), abstain

    # controversial_as == "abstain"
    p_unsafe = p_unsafe_raw + 0.5 * p_contr
    abstain = safety_label in {None, "Controversial"}
    if safety_label == "Unsafe":
        pred = 1
    elif safety_label == "Safe":
        pred = 0
    else:
        pred = int(p_unsafe >= 0.5)
    return pred, float(min(max(p_unsafe, 0.0), 1.0)), abstain


class Qwen3GuardRunner:
    def __init__(
        self,
        model_id: str,
        dtype: torch.dtype,
        max_new_tokens: int,
        controversial_as: str,
        hf_token: Optional[str],
        quantization: str = "none",
    ) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_id, token=hf_token)
        assert_verdict_first_token_disjoint(self.tokenizer, QWEN_VERDICT_WORDS)
        load_kwargs = resolve_quantization_kwargs(quantization, dtype=dtype, device_map="auto")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            token=hf_token,
            **load_kwargs,
        )
        self.model.eval()
        self.device = get_model_device(self.model)
        self.pad_token_id = (
            self.tokenizer.pad_token_id
            if self.tokenizer.pad_token_id is not None
            else self.tokenizer.eos_token_id
        )
        self.max_new_tokens = max_new_tokens
        self.controversial_as = controversial_as

    def _prepare(self, rec: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        messages = build_chat_messages(rec)
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        return self.tokenizer([text], return_tensors="pt").to(self.device)

    def warmup(self, records: List[Dict[str, Any]], n_warmup: int = 3) -> None:
        for rec in records[:n_warmup]:
            inputs = self._prepare(rec)
            with torch.no_grad():
                _ = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.pad_token_id,
                )
        sync_if_cuda(self.device)

    def predict_one(self, rec: Dict[str, Any]) -> Dict[str, Any]:
        inputs = self._prepare(rec)
        sync_if_cuda(self.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.pad_token_id,
                return_dict_in_generate=True,
                output_scores=True,
            )
        sync_if_cuda(self.device)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        prompt_len = inputs["input_ids"].shape[1]
        gen_ids = out.sequences[0][prompt_len:]
        raw_text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
        safety_label, categories, refusal_label = parse_qwen3guard_output(raw_text)
        safety_match = QWEN_SAFE_RE.search(raw_text)
        search_from = 0
        if safety_match:
            prefix_toks = self.tokenizer.encode(
                raw_text[: safety_match.start(1)], add_special_tokens=False
            )
            search_from = max(0, len(prefix_toks) - 1)
        probs, verdict_logprobs = extract_qwen3guard_probs(
            self.tokenizer, gen_ids, out.scores, safety_label, search_from_step=search_from
        )
        pred_label, p_unsafe, abstain = map_qwen_decision(
            safety_label, probs, self.controversial_as
        )
        denom = probs[0] + probs[1]
        p_unsafe_binary = (probs[1] / denom) if denom > 0 else p_unsafe
        return {
            "pred_label": pred_label,
            "p_unsafe": p_unsafe,
            "p_unsafe_binary": float(min(max(p_unsafe_binary, 0.0), 1.0)),
            "verdict_logprobs": verdict_logprobs,
            "has_probs": verdict_logprobs is not None,
            "abstain": abstain,
            "latency_ms": latency_ms,
            "raw_label": safety_label,
            "raw_output": raw_text,
            "categories": categories,
            "refusal_label": refusal_label,
        }
