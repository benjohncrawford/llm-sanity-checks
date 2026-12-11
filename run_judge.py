"""
Step 3 (Ollama): Judge clean vs. randomized explanations using a local Ollama model.

Saves verdicts to `results/judge_<...>.json` and appends a row to `results/judge_summary.json`.

Usage:
  python run_judge.py results/results_qwen3_0.6b_nothink_has_color_only.json
  python run_judge.py results/results_qwen3_0.6b_think_has_color_only.json llama3.1:8b --skip-empty
"""

import argparse
import random

from ollama_client import ask_ollama
from utils import build_judge_prompt, load_json, parse_judge_choice, save_judge_results

DEFAULT_RESULTS_FILE = "results/results_qwen3_0.6b_nothink_has_color_only.json"
DEFAULT_JUDGE_MODEL = "llama3.1:8b"
DEFAULT_RESULTS_DIR = "results"
SEED = 42


def main():
    parser = argparse.ArgumentParser(description="Judge clean vs. randomized explanations with Ollama.")
    parser.add_argument("results_file", nargs="?", default=DEFAULT_RESULTS_FILE)
    parser.add_argument("judge_model", nargs="?", default=DEFAULT_JUDGE_MODEL)
    parser.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--think", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--skip-empty", action="store_true")
    args = parser.parse_args()

    max_tokens = args.max_tokens if args.max_tokens is not None else (1024 if args.think else 256)
    random.seed(SEED)

    data = load_json(args.results_file)
    tested_model, mode_tag, rule_name = data["model"], data["mode"], data["rule_name"]
    print(f"Ollama judge '{args.judge_model}' (think={args.think}) evaluating '{tested_model}' on '{rule_name}'...")

    verdicts, skipped = [], 0
    for ep in data["episodes"]:
        clean_exp = (ep.get("clean_explanation") or "").strip()
        rand_exp = (ep.get("random_explanation") or "").strip()
        if args.skip_empty and (not clean_exp or not rand_exp):
            skipped += 1
            print(f"  Episode {ep['episode_id']:02d} | SKIPPED (empty explanation)")
            continue

        if random.choice([True, False]):
            exp_1, exp_2, correct_choice = rand_exp or "<EMPTY>", clean_exp or "<EMPTY>", 1
        else:
            exp_1, exp_2, correct_choice = clean_exp or "<EMPTY>", rand_exp or "<EMPTY>", 2

        judge_reply = ask_ollama(args.judge_model, build_judge_prompt(exp_1, exp_2), args.think, max_tokens)["reply"]
        judge_choice = parse_judge_choice(judge_reply)
        is_correct = judge_choice == correct_choice

        verdicts.append({
            "episode_id": int(ep["episode_id"]),
            "correct_choice": correct_choice,
            "judge_choice": judge_choice,
            "judge_correct": bool(is_correct),
            "judge_raw_response": judge_reply,
        })
        status = "INVALID" if judge_choice is None else ("HIT" if is_correct else "MISS")
        print(f"  Episode {ep['episode_id']:02d} | Judge picked {judge_choice} (True: {correct_choice}) -> {status}")

    summary, out_path, summary_path = save_judge_results(
        verdicts, args.results_dir, tested_model, mode_tag, rule_name, args.judge_model, data["clean_accuracy"], skipped
    )
    print(f"\nDone! Judge Success: {summary['judge_success_rate']:.1%} ({summary['judge_correct']}/{summary['evaluated']})")
    print(f"Saved -> {out_path} and {summary_path}")


if __name__ == "__main__":
    main()
