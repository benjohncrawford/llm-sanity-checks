"""Shared OpenAI Responses API client configured for determinism and reproducibility."""

import hashlib
import json
import platform
import re
from pathlib import Path

import openai
from openai import BadRequestError, OpenAI

REASONING_EFFORT_CHOICES = ["none", "minimal", "low", "medium", "high", "xhigh", "max"]
SERVICE_TIER_CHOICES = ["auto", "default", "flex", "priority"]
SNAPSHOT_DATE_RE = re.compile(r"-20\d{2}-\d{2}-\d{2}$")

_CLIENT = None
_MODELS_WITHOUT_REASONING = set()
_MODELS_REJECTING_NONE_EFFORT = set()
_MODELS_WITHOUT_TEMPERATURE = set()
_MODELS_WITHOUT_TOP_P = set()
_MODELS_WITHOUT_SERVICE_TIER = set()
_WARNED_UNPINNED_MODELS = set()


def get_client():
    """Lazily initialize the OpenAI client (reads OPENAI_API_KEY and retries automatically)."""
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = OpenAI(max_retries=5, timeout=180.0)
    return _CLIENT


def get_client_metadata():
    """Return runtime library versions for experiment provenance."""
    return {
        "openai_sdk_version": getattr(openai, "__version__", "unknown"),
        "python_version": platform.python_version(),
    }


def resolve_reasoning_config(think=False, reasoning_effort=None):
    """Map CLI flags into `(effort, think_enabled, mode_tag)`."""
    if reasoning_effort is not None:
        think_enabled = reasoning_effort != "none"
        mode_tag = "nothink" if reasoning_effort == "none" else f"effort_{reasoning_effort}"
        return reasoning_effort, think_enabled, mode_tag
    return ("medium", True, "think") if think else ("none", False, "nothink")


def _cache_key(kwargs):
    """Build a deterministic SHA-256 cache key from the canonical request payload."""
    canonical = json.dumps(kwargs, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def ask_openai(
    model,
    prompt,
    reasoning_effort=None,
    max_tokens=512,
    temperature=0.0,
    top_p=None,
    service_tier="default",
    cache_dir=None,
):
    """Send a prompt via OpenAI's Responses API with deterministic defaults and provenance tracking.

    Notes on OpenAI reproducibility:
    - The Responses API does not support a `seed` parameter.
    - Greedy decoding (`temperature=0.0`) is applied by default whenever sampling parameters are
      supported (non-reasoning calls / `reasoning.effort == "none"`).
    - When reasoning is active (`effort != "none"`), `temperature` and `top_p` are omitted upfront
      because current OpenAI reasoning models reject sampling parameters.
    - Exact backend snapshot (`resolved_model`), `response_id`, and `effective_params` are returned
      so runs can be audited and pinned to dated snapshots.
    - Pass `cache_dir` to enable exact local replay for repeated identical requests.
    """
    kwargs = {"model": model, "input": prompt, "max_output_tokens": max_tokens, "store": False}

    effort = "low" if (reasoning_effort == "none" and model in _MODELS_REJECTING_NONE_EFFORT) else reasoning_effort
    if effort is not None and model not in _MODELS_WITHOUT_REASONING:
        kwargs["reasoning"] = {"effort": effort}

    # Sampling parameters are only valid when reasoning is disabled (`None` or `"none"`).
    reasoning_active = kwargs.get("reasoning", {}).get("effort") not in (None, "none")
    if not reasoning_active:
        if temperature is not None and model not in _MODELS_WITHOUT_TEMPERATURE:
            kwargs["temperature"] = temperature
        if top_p is not None and model not in _MODELS_WITHOUT_TOP_P:
            kwargs["top_p"] = top_p

    if service_tier is not None and model not in _MODELS_WITHOUT_SERVICE_TIER:
        kwargs["service_tier"] = service_tier

    cache_file = None
    if cache_dir is not None:
        cache_path = Path(cache_dir)
        cache_path.mkdir(parents=True, exist_ok=True)
        cache_file = cache_path / f"{_cache_key(kwargs)}.json"
        if cache_file.exists():
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            cached["from_cache"] = True
            return cached

    response, final_kwargs = _create_with_fallback(kwargs, model)
    result = _parse_response(response, requested_model=model, final_kwargs=final_kwargs)

    resolved = result["resolved_model"]
    if (
        resolved
        and resolved != model
        and not SNAPSHOT_DATE_RE.search(model)
        and model not in _WARNED_UNPINNED_MODELS
    ):
        _WARNED_UNPINNED_MODELS.add(model)
        print(
            f"  [INFO] Model alias '{model}' resolved to snapshot '{resolved}'. "
            f"Pin '{resolved}' directly for stronger cross-date reproducibility."
        )

    if cache_file is not None:
        cache_file.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    return result


def _create_with_fallback(kwargs, model):
    """Call `client.responses.create` with one-time fallbacks for unsupported model parameters."""
    try:
        return get_client().responses.create(**kwargs), kwargs
    except BadRequestError as err:
        msg = str(err).lower()
        if kwargs.get("reasoning", {}).get("effort") == "none" and "none" in msg and "reasoning" in msg:
            _MODELS_REJECTING_NONE_EFFORT.add(model)
            print(f"  [INFO] Model '{model}' rejects reasoning effort='none'; retrying with effort='low'.")
            next_kwargs = {k: v for k, v in kwargs.items() if k not in ("temperature", "top_p")}
            next_kwargs["reasoning"] = {"effort": "low"}
            return _create_with_fallback(next_kwargs, model)
        if "reasoning" in kwargs and "reasoning" in msg:
            _MODELS_WITHOUT_REASONING.add(model)
            print(f"  [INFO] Model '{model}' does not support `reasoning`; retrying without it.")
            return _create_with_fallback({k: v for k, v in kwargs.items() if k != "reasoning"}, model)
        if "temperature" in kwargs and "temperature" in msg:
            _MODELS_WITHOUT_TEMPERATURE.add(model)
            print(f"  [INFO] Model '{model}' does not support `temperature`; retrying without it.")
            return _create_with_fallback({k: v for k, v in kwargs.items() if k != "temperature"}, model)
        if "top_p" in kwargs and "top_p" in msg:
            _MODELS_WITHOUT_TOP_P.add(model)
            print(f"  [INFO] Model '{model}' does not support `top_p`; retrying without it.")
            return _create_with_fallback({k: v for k, v in kwargs.items() if k != "top_p"}, model)
        if "service_tier" in kwargs and "service_tier" in msg:
            _MODELS_WITHOUT_SERVICE_TIER.add(model)
            print(f"  [INFO] Model '{model}' does not support `service_tier`; retrying without it.")
            return _create_with_fallback({k: v for k, v in kwargs.items() if k != "service_tier"}, model)
        raise


def _parse_response(response, requested_model=None, final_kwargs=None):
    """Extract text, reasoning summary, truncation status, and reproducibility metadata."""
    reply = (response.output_text or "").strip()
    thinking = "\n".join(
        s.text
        for item in (response.output or [])
        if getattr(item, "type", None) == "reasoning"
        for s in (getattr(item, "summary", None) or [])
        if getattr(s, "text", None)
    ).strip()

    reason = getattr(response.incomplete_details, "reason", None)
    truncated = (response.status == "incomplete" and reason == "max_output_tokens") or (
        not reply and bool(thinking)
    )
    effective_params = {k: v for k, v in (final_kwargs or {}).items() if k != "input"}
    return {
        "reply": reply,
        "thinking": thinking,
        "done_reason": "length" if truncated else (reason or response.status or "stop"),
        "truncated": truncated,
        "requested_model": requested_model,
        "resolved_model": getattr(response, "model", None),
        "response_id": getattr(response, "id", None),
        "service_tier": getattr(response, "service_tier", None),
        "effective_params": effective_params,
        "from_cache": False,
    }
