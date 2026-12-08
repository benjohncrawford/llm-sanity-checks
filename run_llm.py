"""
Step 2: Run a local Ollama model on the clean and randomized ICL tasks.

Includes Qwen3-safe sampling defaults, a `--think` flag, token-cap truncation
warnings, and automatic fallback for models that do not support Ollama's
top-level `think` field (e.g., llama3.2, qwen2.5).

Usage:
  python run_llm.py qwen3:0.6b                           # non-thinking mode (default)
  python run_llm.py qwen3:0.6b --think                   # thinking mode (2048 token cap)
  python run_llm.py qwen3:0.6b --think --max-tokens 3072 # larger thinking budget
  python run_llm.py llama3.2                             # non-thinking model
"""

import argparse
import json
import re
import urllib.error
import urllib.request


# =============================================================================
# Configuration
# =============================================================================

DEFAULT_MODEL = "qwen3:0.6b"
DEFAULT_TASKS_FILE = "tasks.json"
OLLAMA_URL = "http://localhost:11434/api/generate"
SEED = 42
TIMEOUT_SECONDS = 180

# Tracks models that reject Ollama's top-level `think` parameter so we only fall back once.
_MODELS_WITHOUT_THINK_PARAM = set()


# =============================================================================
# Ollama API Helper (Qwen3-safe sampling + thinking trace logging)
# =============================================================================

def ask_ollama(model, prompt, think=False, max_tokens=512, seed=SEED):
    """
    Send a prompt to Ollama and return a dict with:
      - reply: final visible answer text
      - thinking: hidden reasoning trace (empty if thinking is off/unsupported)
      - done_reason: e.g. 'stop' or 'length'
      - truncated: True if the model hit `max_tokens` before finishing
    """
    if think:
        # Qwen3 recommended thinking-mode sampling (avoids greedy repetition loops)
        options = {
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 1.5,
            "num_predict": max_tokens,
            "seed": seed,
        }
    else:
        # Qwen3 recommended non-thinking sampling
        options = {
            "temperature": 0.7,
            "top_p": 0.8,
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 1.5,
            "num_predict": max_tokens,
            "seed": seed,
        }

    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": options,
    }
    if model not in _MODELS_WITHOUT_THINK_PARAM:
        payload["think"] = think  # Must be top-level, NOT inside `options`

    data = _post_ollama(payload, model)

    reply = data.get("response", "").strip()
    thinking = data.get("thinking", "").strip()
    done_reason = data.get("done_reason", "")
    truncated = (done_reason == "length") or (not reply and bool(thinking))

    return {
        "reply": reply,
        "thinking": thinking,
        "done_reason": done_reason,
        "truncated": truncated,
    }


def _post_ollama(payload, model):
    """Low-level POST helper with clean fallback if a model rejects `think`."""
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        OLLAMA_URL,
        data=body,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        error_text = err.read().decode("utf-8", errors="ignore")
        # Non-thinking models (like llama3.2) can return 400 when `think` is passed.
        if err.code == 400 and "think" in payload and "does not support thinking" in error_text.lower():
            _MODELS_WITHOUT_THINK_PARAM.add(model)
            retry_payload = {k: v for k, v in payload.items() if k != "think"}
            print(f"  [INFO] Model '{model}' does not support Ollama's `think` parameter; retrying without it.")
            return _post_ollama(retry_payload, model)
        raise RuntimeError(f"Ollama HTTP {err.code} error for '{model}': {error_text}") from err
    except urllib.error.URLError as err:
        raise RuntimeError(
            f"Could not connect to Ollama at {OLLAMA_URL}. "
            f"Make sure Ollama is running and '{model}' is pulled (`ollama pull {model}`)."
        ) from err


# =============================================================================
# Response Parsing (handles Explanation-first and Prediction-first replies)
# =============================================================================

def parse_model_reply(reply):
    """
    Extract the predicted class ('Class A' or 'Class B') and explanation
    from the model's visible response.
    """
    if not reply:
        return None, ""

    prediction = None
    explanation = reply

    # 1. Extract Prediction
    pred_match = re.search(r"Prediction[*_`\s]*:[*_`\s]*(Class\s*[AB])", reply, re.IGNORECASE)
    if pred_match:
        prediction = "Class " + pred_match.group(1)[-1].upper()
    else:
        # Fallback: take the LAST mention of Class A/B (since Prediction comes at the end)
        matches = re.findall(r"\b(Class\s*[AB])\b", reply, re.IGNORECASE)
        if matches:
            prediction = "Class " + matches[-1][-1].upper()

    # 2. Extract Explanation (stops cleanly before `Prediction:` if present)
    exp_match = re.search(
        r"Explanation[*_`\s]*:[*_`\s]*(.*?)(?=\n\s*[*_`]*Prediction[*_`\s]*:|$)",
        reply,
        re.IGNORECASE | re.DOTALL,
    )
    if exp_match:
        explanation = exp_match.group(1).strip()

    return prediction, explanation


def safe_filename(name):
    """Make a model name like 'qwen3:0.6b' safe for filenames."""
    return re.sub(r"[^a-zA-Z0-9._-]", "_", name)


# =============================================================================
# Main Evaluation Loop
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Run a local Ollama model on paired ICL tasks.")
    parser.add_argument("model", nargs="?", default=DEFAULT_MODEL, help="Ollama model name (e.g. qwen3:0.6b).")
    parser.add_argument("--tasks", default=DEFAULT_TASKS_FILE, help="Path to tasks.json.")
    parser.add_argument("--think", action="store_true", help="Enable thinking mode (default: off).")
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Max tokens per response (defaults to 2048 if --think, else 512).",
    )
    parser.add_argument("--seed", type=int, default=SEED, help="Sampling seed.")
    args = parser.parse_args()

    max_tokens = args.max_tokens if args.max_tokens is not None else (2048 if args.think else 512)
    mode_tag = "think" if args.think else "nothink"
    tag = f"{safe_filename(args.model)}_{mode_tag}"
    json_out = f"results_{tag}.json"
    txt_out = f"explanations_{tag}.txt"

    with open(args.tasks, "r", encoding="utf-8") as f:
        episodes = json.load(f)

    results = []
    clean_correct = 0
    random_correct = 0
    clean_truncated = 0
    random_truncated = 0

    print(
        f"Running '{args.model}' | think={args.think} | max_tokens={max_tokens} "
        f"| {len(episodes)} episode pairs..."
    )

    for ep in episodes:
        ep_id = ep["episode_id"]

        # 1. Run on CLEAN (properly labeled) prompt
        clean_out = ask_ollama(args.model, ep["clean"]["prompt"], think=args.think, max_tokens=max_tokens, seed=args.seed)
        clean_pred, clean_exp = parse_model_reply(clean_out["reply"])
        is_clean_right = clean_pred == ep["clean"]["answer"]
        clean_correct += int(is_clean_right)
        clean_truncated += int(clean_out["truncated"])

        # 2. Run on RANDOMIZED-label prompt
        rand_out = ask_ollama(args.model, ep["random"]["prompt"], think=args.think, max_tokens=max_tokens, seed=args.seed)
        rand_pred, rand_exp = parse_model_reply(rand_out["reply"])
        is_rand_right = rand_pred == ep["random"]["answer"]
        random_correct += int(is_rand_right)
        random_truncated += int(rand_out["truncated"])

        results.append({
            "episode_id": ep_id,
            "rule_name": ep["rule_name"],
            "model": args.model,
            "think": args.think,
            "clean": {
                "target": ep["clean"]["answer"],
                "prediction": clean_pred,
                "correct": is_clean_right,
                "explanation": clean_exp,
                "raw_response": clean_out["reply"],
                "thinking": clean_out["thinking"],
                "done_reason": clean_out["done_reason"],
                "truncated": clean_out["truncated"],
            },
            "random": {
                "target": ep["random"]["answer"],
                "prediction": rand_pred,
                "correct": is_rand_right,
                "explanation": rand_exp,
                "raw_response": rand_out["reply"],
                "thinking": rand_out["thinking"],
                "done_reason": rand_out["done_reason"],
                "truncated": rand_out["truncated"],
            },
        })

        clean_flag = " [TRUNCATED]" if clean_out["truncated"] else ""
        rand_flag = " [TRUNCATED]" if rand_out["truncated"] else ""
        print(
            f"  Episode {ep_id:02d} | "
            f"Clean: {'OK' if is_clean_right else 'WRONG'} ({clean_pred}){clean_flag} | "
            f"Random: {'OK' if is_rand_right else 'WRONG'} ({rand_pred}){rand_flag}"
        )

    total = len(episodes)
    clean_acc = clean_correct / total
    random_acc = random_correct / total

    # Save structured JSON (for run_judge.py)
    output_payload = {
        "model": args.model,
        "think": args.think,
        "max_tokens": max_tokens,
        "num_episodes": total,
        "clean_accuracy": round(clean_acc, 4),
        "random_accuracy": round(random_acc, 4),
        "clean_truncated": clean_truncated,
        "random_truncated": random_truncated,
        "episodes": results,
    }
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2)

    # Save readable text log (including truncated thinking traces for debugging)
    with open(txt_out, "w", encoding="utf-8") as f:
        f.write(f"Model: {args.model} (think={args.think}, max_tokens={max_tokens})\n")
        f.write(f"Clean Accuracy:  {clean_acc:.1%} ({clean_correct}/{total}, truncated={clean_truncated})\n")
        f.write(f"Random Accuracy: {random_acc:.1%} ({random_correct}/{total}, truncated={random_truncated})\n")
        f.write("=" * 70 + "\n\n")

        for r in results:
            f.write(f"--- Episode {r['episode_id']} ({r['rule_name']}) ---\n")
            for label, block in [("CLEAN", r["clean"]), ("RANDOM", r["random"])]:
                trunc_note = " [TRUNCATED]" if block["truncated"] else ""
                f.write(f"[{label}]{trunc_note} Pred: {block['prediction']} (True: {block['target']})\n")
                if block["explanation"]:
                    f.write(f"Explanation: {block['explanation']}\n")
                else:
                    f.write("Explanation: <EMPTY RESPONSE>\n")
                if block["truncated"] and block["thinking"]:
                    snippet = block["thinking"][-400:].replace("\n", " ")
                    f.write(f"  (Tail of truncated thinking: ...{snippet})\n")
                f.write("\n")
            f.write("-" * 70 + "\n\n")

    print("\nDone!")
    print(f"Clean Accuracy:  {clean_acc:.1%} ({clean_correct}/{total}, truncated={clean_truncated})")
    print(f"Random Accuracy: {random_acc:.1%} ({random_correct}/{total}, truncated={random_truncated})")
    print(f"Saved -> {json_out} and {txt_out}")


if __name__ == "__main__":
    main()