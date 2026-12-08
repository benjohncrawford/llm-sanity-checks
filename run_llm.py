"""
Step 2: Run a local Ollama model on the clean and randomized ICL tasks.

Reads `tasks.json`, prompts the model on both versions of every episode,
scores classification accuracy, and saves:
  1. `results_<model>.json`       (structured data for `run_judge.py`)
  2. `explanations_<model>.txt`   (human-readable text log of all explanations)

Usage:
  python run_llm.py                   # uses DEFAULT_MODEL below
  python run_llm.py qwen2.5:7b        # pass any local Ollama model name
"""

import json
import re
import sys
import urllib.error
import urllib.request


# =============================================================================
# Configuration
# =============================================================================

DEFAULT_MODEL = "llama3.2"
TASKS_FILE = "tasks.json"
OLLAMA_URL = "http://localhost:11434/api/generate"
TEMPERATURE = 0.0  # Deterministic output for reproducible experiments


# =============================================================================
# Ollama API Helper (uses Python standard library only)
# =============================================================================

def ask_ollama(model, prompt, temperature=TEMPERATURE):
    """Send a prompt to a locally running Ollama server and return the reply."""
    payload = json.dumps({
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": temperature},
    }).encode("utf-8")

    request = urllib.request.Request(
        OLLAMA_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            data = json.loads(response.read().decode("utf-8"))
            return data["response"].strip()
    except urllib.error.URLError as err:
        raise RuntimeError(
            f"Could not connect to Ollama at {OLLAMA_URL}. "
            f"Make sure Ollama is running and '{model}' is pulled (`ollama pull {model}`)."
        ) from err


# =============================================================================
# Response Parsing
# =============================================================================

def parse_model_reply(reply):
    """
    Extract the predicted class ('Class A' or 'Class B') and explanation
    from the model's free-text response.
    """
    prediction = None
    explanation = reply

    # Look for "Prediction: Class A" or "Prediction: Class B"
    pred_match = re.search(r"Prediction\s*:\s*(Class\s*[AB])", reply, re.IGNORECASE)
    if pred_match:
        prediction = "Class " + pred_match.group(1)[-1].upper()
    else:
        # Fallback: first occurrence of Class A or Class B anywhere in the reply
        fallback = re.search(r"\b(Class\s*[AB])\b", reply, re.IGNORECASE)
        if fallback:
            prediction = "Class " + fallback.group(1)[-1].upper()

    # Look for everything after "Explanation:"
    exp_match = re.search(r"Explanation\s*:\s*(.*)", reply, re.IGNORECASE | re.DOTALL)
    if exp_match:
        explanation = exp_match.group(1).strip()

    return prediction, explanation


def safe_filename(name):
    """Make a model name like 'qwen2.5:7b' safe for filenames."""
    return re.sub(r"[^a-zA-Z0-9._-]", "_", name)


# =============================================================================
# Main Evaluation Loop
# =============================================================================

def main():
    model = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_MODEL
    tag = safe_filename(model)
    json_out = f"results_{tag}.json"
    txt_out = f"explanations_{tag}.txt"

    with open(TASKS_FILE, "r", encoding="utf-8") as f:
        episodes = json.load(f)

    results = []
    clean_correct = 0
    random_correct = 0

    print(f"Running model '{model}' on {len(episodes)} episode pairs...")

    for ep in episodes:
        ep_id = ep["episode_id"]

        # 1. Run on the CLEAN (properly labeled) prompt
        clean_raw = ask_ollama(model, ep["clean"]["prompt"])
        clean_pred, clean_exp = parse_model_reply(clean_raw)
        is_clean_right = clean_pred == ep["clean"]["answer"]
        clean_correct += int(is_clean_right)

        # 2. Run on the RANDOMIZED-label prompt
        rand_raw = ask_ollama(model, ep["random"]["prompt"])
        rand_pred, rand_exp = parse_model_reply(rand_raw)
        is_rand_right = rand_pred == ep["random"]["answer"]
        random_correct += int(is_rand_right)

        results.append({
            "episode_id": ep_id,
            "rule_name": ep["rule_name"],
            "model": model,
            "clean": {
                "target": ep["clean"]["answer"],
                "prediction": clean_pred,
                "correct": is_clean_right,
                "explanation": clean_exp,
                "raw_response": clean_raw,
            },
            "random": {
                "target": ep["random"]["answer"],
                "prediction": rand_pred,
                "correct": is_rand_right,
                "explanation": rand_exp,
                "raw_response": rand_raw,
            },
        })

        print(
            f"  Episode {ep_id:02d} | "
            f"Clean: {'OK' if is_clean_right else 'WRONG'} ({clean_pred}) | "
            f"Random: {'OK' if is_rand_right else 'WRONG'} ({rand_pred})"
        )

    total = len(episodes)
    clean_acc = clean_correct / total
    random_acc = random_correct / total

    # Save structured JSON (for run_judge.py)
    output_payload = {
        "model": model,
        "num_episodes": total,
        "clean_accuracy": round(clean_acc, 4),
        "random_accuracy": round(random_acc, 4),
        "episodes": results,
    }
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2)

    # Save readable text file of all explanations
    with open(txt_out, "w", encoding="utf-8") as f:
        f.write(f"Model: {model}\n")
        f.write(f"Clean Accuracy:  {clean_acc:.1%} ({clean_correct}/{total})\n")
        f.write(f"Random Accuracy: {random_acc:.1%} ({random_correct}/{total})\n")
        f.write("=" * 70 + "\n\n")

        for r in results:
            f.write(f"--- Episode {r['episode_id']} ({r['rule_name']}) ---\n")
            f.write(f"[CLEAN]  Pred: {r['clean']['prediction']} (True: {r['clean']['target']})\n")
            f.write(f"Explanation: {r['clean']['explanation']}\n\n")
            f.write(f"[RANDOM] Pred: {r['random']['prediction']} (True: {r['random']['target']})\n")
            f.write(f"Explanation: {r['random']['explanation']}\n")
            f.write("-" * 70 + "\n\n")

    print("\nDone!")
    print(f"Clean Accuracy:  {clean_acc:.1%} ({clean_correct}/{total})")
    print(f"Random Accuracy: {random_acc:.1%} ({random_correct}/{total})")
    print(f"Saved -> {json_out} and {txt_out}")


if __name__ == "__main__":
    main()