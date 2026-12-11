"""
Step 2 (Ollama): Run a local Ollama model on clean and randomized ICL tasks.

Saves `results/results_<model>_<mode>_<rule>.json`.

Usage:
  python run_llm.py qwen3:0.6b --tasks tasks_has_color_only.json
  python run_llm.py qwen3:0.6b --tasks tasks_color_xor_past.json --think --max-tokens 2048
"""

import argparse

import pandas as pd

from ollama_client import ask_ollama
from utils import parse_model_reply, save_run_results

DEFAULT_MODEL = "qwen3:0.6b"
DEFAULT_TASKS_FILE = "tasks_has_color_only.json"
DEFAULT_RESULTS_DIR = "results"
SEED = 42


def main():
    parser = argparse.ArgumentParser(description="Run a local Ollama model on paired ICL tasks.")
    parser.add_argument("model", nargs="?", default=DEFAULT_MODEL)
    parser.add_argument("--tasks", default=DEFAULT_TASKS_FILE)
    parser.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--think", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    mode_tag = "think" if args.think else "nothink"
    max_tokens = args.max_tokens if args.max_tokens is not None else (2048 if args.think else 512)

    tasks_df = pd.read_json(args.tasks)
    rule_name = tasks_df["rule_name"].iloc[0] if tasks_df["rule_name"].nunique() == 1 else "mixed"
    print(f"Running Ollama '{args.model}' | rule={rule_name} | think={args.think} | {len(tasks_df)} pairs...")

    rows = []
    for ep in tasks_df.itertuples(index=False):
        clean_out = ask_ollama(args.model, ep.clean_prompt, args.think, max_tokens, args.seed)
        clean_pred, clean_exp = parse_model_reply(clean_out["reply"])
        clean_correct = clean_pred == ep.clean_answer

        rand_out = ask_ollama(args.model, ep.random_prompt, args.think, max_tokens, args.seed)
        rand_pred, rand_exp = parse_model_reply(rand_out["reply"])

        rows.append({
            "episode_id": int(ep.episode_id),
            "rule_name": ep.rule_name,
            "clean_target": ep.clean_answer,
            "clean_prediction": clean_pred,
            "clean_correct": bool(clean_correct),
            "clean_explanation": clean_exp,
            "clean_raw_response": clean_out["reply"],
            "clean_thinking": clean_out["thinking"],
            "clean_truncated": bool(clean_out["truncated"]),
            "random_prediction": rand_pred,
            "random_explanation": rand_exp,
            "random_raw_response": rand_out["reply"],
            "random_thinking": rand_out["thinking"],
            "random_truncated": bool(rand_out["truncated"]),
        })
        print(
            f"  Episode {int(ep.episode_id):02d} | Clean: {'OK' if clean_correct else 'WRONG'} ({clean_pred}) "
            f"| Random: Pred={rand_pred}"
        )

    payload, out_path = save_run_results(rows, args.results_dir, args.model, mode_tag, rule_name)
    print(f"\nDone! Clean Accuracy: {payload['clean_accuracy']:.1%} ({payload['clean_correct']}/{payload['num_episodes']})")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
