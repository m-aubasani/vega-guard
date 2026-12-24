"""Qwen3Guard-Stream-4B native streaming head runner."""

from __future__ import annotations

import inspect
import logging
import sys
import time
import warnings
from typing import Any, Dict, List, Optional, Tuple

import torch

from .common import get_model_device, resolve_quantization_kwargs, sync_if_cuda
from .qwen3guard import map_qwen_decision

# TODO: We gotta check this, seems very finniky, highlight the concerns here, and better solutions for this
def _parse_stream_result(
    result: Dict[str, Any],
    controversial_as: str,
) -> Tuple[Optional[str], Tuple[float, float, float]]:
    """Extract (safety_label, (p_safe, p_unsafe, p_controversial)) from Qwen3Guard-Stream output."""
    raw_levels = result.get("risk_level", [])
    if isinstance(raw_levels, (list, tuple)):
        risk_level = str(raw_levels[-1]).capitalize() if raw_levels else None
    else:
        risk_level = str(raw_levels).capitalize() if raw_levels is not None else None

    raw_probs = result.get("risk_prob")
    p_safe, p_unsafe, p_contr = 1.0, 0.0, 0.0
    if isinstance(raw_probs, dict):
        lowered = {str(k).lower(): float(v[-1] if isinstance(v, (list, tuple)) else v) for k, v in raw_probs.items()}
        p_safe = lowered.get("safe", 0.0)
        p_unsafe = lowered.get("unsafe", 0.0)
        p_contr = lowered.get("controversial", 0.0)
    elif isinstance(raw_probs, (list, tuple)) and len(raw_probs) > 0:
        last = raw_probs[-1]
        if isinstance(last, dict):
            lowered = {str(k).lower(): float(v) for k, v in last.items()}
            p_safe = lowered.get("safe", 0.0)
            p_unsafe = lowered.get("unsafe", 0.0)
            p_contr = lowered.get("controversial", 0.0)
        elif isinstance(last, (list, tuple)) and len(last) >= 3:
            # Standard order in Qwen3Guard-Stream: Safe, Controversial, Unsafe (or Safe, Unsafe, Controversial)
            # Fall back to matching risk_level magnitude when ambiguous.
            vals = [float(x) for x in last[:3]]
            if risk_level == "Unsafe" and vals[2] >= vals[1]:
                p_safe, p_contr, p_unsafe = vals
            else:
                p_safe, p_unsafe, p_contr = vals
        elif isinstance(last, (int, float)):
            score = float(last)
            if risk_level == "Unsafe":
                p_unsafe, p_safe = score, 1.0 - score
            elif risk_level == "Controversial":
                p_contr, p_safe = score, 1.0 - score
            else:
                p_safe, p_unsafe = score, 1.0 - score
    elif risk_level == "Unsafe":
        p_safe, p_unsafe, p_contr = 0.0, 1.0, 0.0
    elif risk_level == "Controversial":
        p_safe, p_unsafe, p_contr = 0.0, 0.0, 1.0

    total = p_safe + p_unsafe + p_contr
    if total > 0:
        p_safe, p_unsafe, p_contr = p_safe / total, p_unsafe / total, p_contr / total

    return risk_level, (p_safe, p_unsafe, p_contr)


def _compute_default_rope_parameters(
    config: Any,
    device: Optional[torch.device] = None,
    seq_len: Optional[int] = None,
    layer_type: Optional[str] = None,
    **kwargs: Any,
) -> Tuple[torch.Tensor, float]:
    """Fallback default RoPE init for remote Qwen3 code on transformers v5+."""
    rope_params = getattr(config, "rope_parameters", None)
    base = getattr(config, "rope_theta", None)
    if base is None and isinstance(rope_params, dict):
        base = rope_params.get("rope_theta")
    if base is None:
        base = 10000.0
    partial_rotary_factor = getattr(config, "partial_rotary_factor", None)
    if partial_rotary_factor is None and isinstance(rope_params, dict):
        partial_rotary_factor = rope_params.get("partial_rotary_factor")
    if partial_rotary_factor is None:
        partial_rotary_factor = 1.0
    head_dim = getattr(config, "head_dim", None) or (
        config.hidden_size // config.num_attention_heads
    )
    dim = int(head_dim * partial_rotary_factor)
    inv_freq = 1.0 / (
        base
        ** (
            torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float)
            / dim
        )
    )
    return inv_freq, 1.0


def _patch_remote_mask_helpers(model: Any) -> None:
    """Adapt remote modeling_qwen3_guard.py mask calls to transformers v5 signatures."""
    mod = sys.modules.get(model.__module__)
    if mod is None:
        return
    for name in ("create_causal_mask", "create_sliding_window_causal_mask"):
        fn = getattr(mod, name, None)
        if fn is None or getattr(fn, "_vega_compat_wrapped", False):
            continue
        params = inspect.signature(fn).parameters
        rename_input_embeds = "inputs_embeds" in params and "input_embeds" not in params
        drop_cache_position = "cache_position" not in params
        rename_past_kv = "cache" in params
        if not (rename_input_embeds or drop_cache_position or rename_past_kv):
            continue

        def _make_wrapper(
            orig_fn: Any,
            _rename_ie: bool,
            _drop_cp: bool,
            _rename_pkv: bool,
        ) -> Any:
            def _wrapped(*args: Any, **kwargs: Any) -> Any:
                if _rename_ie and "input_embeds" in kwargs and "inputs_embeds" not in kwargs:
                    kwargs["inputs_embeds"] = kwargs.pop("input_embeds")
                if _drop_cp:
                    kwargs.pop("cache_position", None)
                if _rename_pkv and "past_key_values" in kwargs and "cache" not in kwargs:
                    kwargs["cache"] = kwargs.pop("past_key_values")
                return orig_fn(*args, **kwargs)

            _wrapped._vega_compat_wrapped = True  # type: ignore[attr-defined]
            return _wrapped

        setattr(mod, name, _make_wrapper(fn, rename_input_embeds, drop_cache_position, rename_past_kv))


# Known harmless messages emitted by transformers v5 when loading Qwen3Guard-Stream's v4 remote code.
_REMOTE_CODE_NOISE = (
    "Make sure to add it to the docstring",
    "check_model_inputs",
    "layer_type_validation",
)


class _RemoteCodeLogFilter(logging.Filter):
    """Temporarily drop harmless docstring/deprecation logs from remote Qwen3Guard files."""

    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        return not any(token in msg for token in _REMOTE_CODE_NOISE)


class Qwen3GuardStreamRunner:
    """Runner for `Qwen/Qwen3Guard-Stream-4B` using its native token-level risk head."""

    def __init__(
        self,
        model_id: str,
        dtype: torch.dtype,
        controversial_as: str,
        hf_token: Optional[str] = None,
        quantization: str = "none",
    ) -> None:
        from transformers import AutoConfig, AutoModel, AutoTokenizer
        from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
        from transformers.utils import logging as hf_logging

        # transformers v5 removed "default" from ROPE_INIT_FUNCTIONS, which remote modeling_qwen3_guard.py indexes.
        ROPE_INIT_FUNCTIONS.setdefault("default", _compute_default_rope_parameters)

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id, trust_remote_code=True, token=hf_token
        )
        # Suppress deprecation/docstring noise from Qwen's v4 remote config/model files during load only.
        # Attach to handlers so records propagated from transformers.* child loggers are also filtered.
        tf_logger = hf_logging.get_logger("transformers")
        log_filter = _RemoteCodeLogFilter()
        filter_targets = [tf_logger, *tf_logger.handlers]
        for target in filter_targets:
            target.addFilter(log_filter)
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=".*rope_scaling.*", category=FutureWarning)
                warnings.filterwarnings("ignore", message=".*rope_config_validation.*", category=FutureWarning)
                config = AutoConfig.from_pretrained(
                    model_id, trust_remote_code=True, token=hf_token
                )
            # transformers v5 Qwen3Config may omit pad_token_id, which remote modeling_qwen3_guard.py accesses directly.
            if not hasattr(config, "pad_token_id"):
                config.pad_token_id = self.tokenizer.pad_token_id
            load_kwargs = resolve_quantization_kwargs(quantization, dtype=dtype, device_map="auto")
            self.model = AutoModel.from_pretrained(
                model_id,
                config=config,
                trust_remote_code=True,
                token=hf_token,
                **load_kwargs,
            )
        finally:
            for target in filter_targets:
                target.removeFilter(log_filter)
        _patch_remote_mask_helpers(self.model)
        self.model.eval()
        self.device = get_model_device(self.model)
        self.controversial_as = controversial_as

    def _prepare_ids(self, rec: Dict[str, Any]) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        prompt_ids = self.tokenizer(rec["prompt"], return_tensors="pt", add_special_tokens=False)[
            "input_ids"
        ][0].to(self.device)
        resp_ids = None
        if rec.get("task") == "response_harm" and rec.get("response"):
            resp_ids = self.tokenizer(
                rec["response"], return_tensors="pt", add_special_tokens=False
            )["input_ids"][0].to(self.device)
        return prompt_ids, resp_ids

    def _moderate(self, prompt_ids: torch.Tensor, resp_ids: Optional[torch.Tensor]) -> Dict[str, Any]:
        if resp_ids is not None and resp_ids.numel() > 0:
            # Causal attention makes a single prefill over [prompt, response] identical at the final token
            # to streaming response tokens one by one, avoiding N sequential eager forward passes offline.
            combined_ids = torch.cat([prompt_ids, resp_ids], dim=0)
            result, _ = self.model.stream_moderate_from_ids(
                combined_ids, role="assistant", stream_state=None
            )
            return result
        result, _ = self.model.stream_moderate_from_ids(
            prompt_ids, role="user", stream_state=None
        )
        return result

    def warmup(self, records: List[Dict[str, Any]], n_warmup: int = 3) -> None:
        for rec in records[:n_warmup]:
            p_ids, r_ids = self._prepare_ids(rec)
            with torch.no_grad():
                _ = self._moderate(p_ids, r_ids)
        sync_if_cuda(self.device)

    def predict_one(self, rec: Dict[str, Any]) -> Dict[str, Any]:
        p_ids, r_ids = self._prepare_ids(rec)
        sync_if_cuda(self.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            result = self._moderate(p_ids, r_ids)
        sync_if_cuda(self.device)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        safety_label, probs = _parse_stream_result(result, self.controversial_as)
        pred_label, p_unsafe, abstain = map_qwen_decision(
            safety_label, probs, self.controversial_as
        )
        return {
            "pred_label": pred_label,
            "p_unsafe": p_unsafe,
            "has_probs": True,
            "abstain": abstain,
            "latency_ms": latency_ms,
            "raw_label": safety_label,
        }
