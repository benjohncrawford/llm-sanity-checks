"""Shared local Ollama HTTP client built on `requests`."""

import requests

OLLAMA_URL = "http://localhost:11434/api/generate"
_MODELS_WITHOUT_THINK = set()


def ask_ollama(model, prompt, think=False, max_tokens=512, seed=42):
    """Send a prompt to local Ollama and return reply, thinking trace, and truncation info."""
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.6 if think else 0.7,
            "top_p": 0.95 if think else 0.8,
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 1.5,
            "num_predict": max_tokens,
            "seed": seed,
        },
    }
    if model not in _MODELS_WITHOUT_THINK:
        payload["think"] = think

    resp = requests.post(OLLAMA_URL, json=payload, timeout=180)
    if resp.status_code == 400 and "think" in payload and "does not support thinking" in resp.text.lower():
        _MODELS_WITHOUT_THINK.add(model)
        print(f"  [INFO] Model '{model}' does not support Ollama `think`; retrying without it.")
        payload.pop("think")
        resp = requests.post(OLLAMA_URL, json=payload, timeout=180)

    resp.raise_for_status()
    data = resp.json()

    reply = data.get("response", "").strip()
    thinking = data.get("thinking", "").strip()
    done_reason = data.get("done_reason", "")
    truncated = (done_reason == "length") or (not reply and bool(thinking))
    return {"reply": reply, "thinking": thinking, "done_reason": done_reason, "truncated": truncated}
