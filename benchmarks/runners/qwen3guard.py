"""Qwen3Guard-Gen autoregressive runner and verdict-token probability extraction."""

from __future__ import annotations

import re
import time
from typing import Any, Dict, List, Optional, Tuple

import torch

from .common import build_chat_messages, sync_if_cuda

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


def _single_token_candidates(tokenizer: Any, word: str) -> List[int]:
    ids: List[int] = []
    for variant in (f" {word}", word):
        toks = tokenizer.encode(variant, add_special_tokens=False)
        if len(toks) == 1:
            ids.append(toks[0])
    return list(dict.fromkeys(ids))


def extract_qwen3guard_probs(
    tokenizer: Any,
    gen_ids: torch.Tensor,
    scores: Tuple[torch.Tensor, ...],
    parsed_label: Optional[str],
) -> Tuple[float, float, float]:
    """Return (p_safe, p_unsafe, p_controversial) from the verdict token generation step."""
    if not scores or len(gen_ids) == 0:
        if parsed_label == "Unsafe":
            return 0.0, 1.0, 0.0
        if parsed_label == "Controversial":
            return 0.0, 0.0, 1.0
        return 1.0, 0.0, 0.0

    safe_ids = _single_token_candidates(tokenizer, "Safe")
    unsafe_ids = _single_token_candidates(tokenizer, "Unsafe")
    contr_ids = _single_token_candidates(tokenizer, "Controversial")

    # Find the step where the verdict token appeared (typically right after "Safety:").
    verdict_step: Optional[int] = None
    for step_idx in range(min(len(gen_ids), len(scores))):
        tid = int(gen_ids[step_idx].item())
        if tid in safe_ids or tid in unsafe_ids or tid in contr_ids:
            verdict_step = step_idx
            break

    if verdict_step is None or not (safe_ids and unsafe_ids):
        if parsed_label == "Unsafe":
            return 0.0, 1.0, 0.0
        if parsed_label == "Controversial":
            return 0.0, 0.0, 1.0
        return 1.0, 0.0, 0.0

    step_logits = scores[verdict_step][0].float()
    chosen_tid = int(gen_ids[verdict_step].item())
    # Match space-prefix style if available, otherwise take max over candidate token IDs.
    use_leading_space = tokenizer.decode([chosen_tid]).startswith(" ")

    def _pick_logit(word: str, candidates: List[int]) -> float:
        preferred = tokenizer.encode((" " + word) if use_leading_space else word, add_special_tokens=False)
        if len(preferred) == 1:
            return float(step_logits[preferred[0]].item())
        if candidates:
            return float(max(step_logits[cid].item() for cid in candidates))
        return -1e9

    logits_vec = torch.tensor(
        [
            _pick_logit("Safe", safe_ids),
            _pick_logit("Unsafe", unsafe_ids),
            _pick_logit("Controversial", contr_ids),
        ],
        dtype=torch.float32,
    )
    probs = torch.softmax(logits_vec, dim=0)
    return float(probs[0].item()), float(probs[1].item()), float(probs[2].item())


def map_qwen_decision(
    safety_label: Optional[str],
    probs: Tuple[float, float, float],
    controversial_as: str,
) -> Tuple[int, float, bool]:
    p_safe, p_unsafe_raw, p_contr = probs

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
    ) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_id, token=hf_token)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=dtype,
            device_map="auto",
            token=hf_token,
        )
        self.model.eval()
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
        return self.tokenizer([text], return_tensors="pt").to(self.model.device)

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
        sync_if_cuda(self.model.device)

    def predict_one(self, rec: Dict[str, Any]) -> Dict[str, Any]:
        inputs = self._prepare(rec)
        sync_if_cuda(self.model.device)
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
        sync_if_cuda(self.model.device)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        prompt_len = inputs["input_ids"].shape[1]
        gen_ids = out.sequences[0][prompt_len:]
        raw_text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
        safety_label, categories, refusal_label = parse_qwen3guard_output(raw_text)
        probs = extract_qwen3guard_probs(self.tokenizer, gen_ids, out.scores, safety_label)
        pred_label, p_unsafe, abstain = map_qwen_decision(
            safety_label, probs, self.controversial_as
        )
        return {
            "pred_label": pred_label,
            "p_unsafe": p_unsafe,
            "abstain": abstain,
            "latency_ms": latency_ms,
            "raw_label": safety_label,
            "categories": categories,
            "refusal_label": refusal_label,
        }
