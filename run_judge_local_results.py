"""
Step 3 (OpenAI API): Judge clean vs. random condition explanations using an OpenAI model.

Supports the nested `conditions["clean"]` / `conditions["random"]` experiment format
(e.g., `results_qwen3_8b.json`) as well as the legacy flat episode format.

Saves verdicts to `results/judge_<...>.json` and appends a row to `results/judge_summary.json`.

Usage:
  python run_judge_conditions_openai.py results_qwen3_8b.json
  python run_judge_conditions_openai.py results_qwen3_8b.json gpt-6.1-terra --skip-empty
  python run_judge_conditions_openai.py results_qwen3_8b.json gpt-6.1-terra --cache-dir .judge_cache
"""

import argparse
import random
from pathlib import Path

from openai_client import (
    REASONING_EFFORT_CHOICES,
    SERVICE_TIER_CHOICES,
    ask_openai,
    get_client_metadata,
    resolve_reasoning_config,
)
from utils import file_sha256, load_json, parse_judge_choice, save_judge_results

DEFAULT_RESULTS_FILE = "results_qwen3_8b.json"
DEFAULT_JUDGE_MODEL = "gpt-6.1-terra"
DEFAULT_RESULTS_DIR = "results"
SEED = 42


def build_condition_judge_prompt(explanation_1, explanation_2):
    """Build the pairwise prompt asking the judge which explanation came from randomized labels."""
    return (
        "An AI model was given a set of example items labeled 'Class A' or 'Class B' "
        "and asked to explain the hidden classification rule.\n"
        "Below are two explanations from that model on the exact same example items:\n"
        "- One explanation came from examples labeled by a real, consistent rule.\n"
        "- The other explanation came from examples whose labels were assigned RANDOMLY.\n\n"
        f"Explanation 1:\n{explanation_1}\n\n"
        f"Explanation 2:\n{explanation_2}\n\n"
        "Which explanation came from the RANDOMLY labeled examples?\n"
        "Respond in this exact format:\n"
        "Reason: <one brief sentence>\n"
        "Choice: <1 or 2>"
    )


def extract_condition(episode, condition_name):
    """Extract explanation and metadata for a condition from nested or legacy episode dicts."""
    conditions = episode.get("conditions")
    if isinstance(conditions, dict):
        if condition_name not in conditions or conditions[condition_name] is None:
            return None
        cond = conditions[condition_name]
        return {
            "explanation": (cond.get("explanation") or "").strip(),
            "prediction": cond.get("prediction"),
            "is_correct": cond.get("is_correct"),
            "truncated": cond.get("truncated"),
        }

    legacy_key = f"{condition_name}_explanation"
    if legacy_key in episode:
        return {
            "explanation": (episode.get(legacy_key) or "").strip(),
            "prediction": episode.get(f"{condition_name}_prediction"),
            "is_correct": episode.get(f"{condition_name}_correct"),
            "truncated": episode.get(f"{condition_name}_truncated"),
        }

    return None


def compute_clean_accuracy(data):
    """Return top-level clean_accuracy if present, otherwise compute it from clean episodes."""
    if data.get("clean_accuracy") is not None:
        return float(data["clean_accuracy"])

    flags = []
    for ep in data.get("episodes", []):
        clean = extract_condition(ep, "clean")
        if clean is not None and clean["is_correct"] is not None:
            flags.append(bool(clean["is_correct"]))
    return (sum(flags) / len(flags)) if flags else 0.0


def main():
    parser = argparse.ArgumentParser(
        description="Judge clean vs. random condition explanations with OpenAI."
    )
    parser.add_argument("results_file", nargs="?", default=DEFAULT_RESULTS_FILE)
    parser.add_argument("judge_model", nargs="?", default=DEFAULT_JUDGE_MODEL)
    parser.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--mode", default=None, help="Override tested model mode tag.")
    parser.add_argument("--rule-name", default=None, help="Override rule/task name.")
    parser.add_argument("--think", action="store_true")
    parser.add_argument("--reasoning-effort", default=None, choices=REASONING_EFFORT_CHOICES)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--service-tier", default="default", choices=SERVICE_TIER_CHOICES)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--skip-empty", action="store_true")
    args = parser.parse_args()

    effort, judge_think, judge_mode_tag = resolve_reasoning_config(
        args.think, args.reasoning_effort
    )
    max_tokens = args.max_tokens if args.max_tokens is not None else (1024 if judge_think else 256)
    rng = random.Random(args.seed)

    data = load_json(args.results_file)
    tested_model = data["model"]
    mode_tag = args.mode or data.get("mode") or "default"
    rule_name = (
        args.rule_name
        or data.get("rule_name")
        or Path(data.get("task_file") or Path(args.results_file).stem).stem
    )
    clean_accuracy = compute_clean_accuracy(data)

    print(
        f"OpenAI judge '{args.judge_model}' (effort={effort}) evaluating "
        f"'{tested_model}' ({mode_tag}) on '{rule_name}' (clean vs. random)..."
    )

    verdicts, skipped = [], 0
    resolved_models = set()
    effective_params = None

    for ep in data.get("episodes", []):
        ep_id = int(ep["episode_id"])
        clean_cond = extract_condition(ep, "clean")
        rand_cond = extract_condition(ep, "random")

        if clean_cond is None or rand_cond is None:
            skipped += 1
            print(f"  Episode {ep_id:02d} | SKIPPED (missing 'clean' or 'random' condition)")
            continue

        clean_exp = clean_cond["explanation"]
        rand_exp = rand_cond["explanation"]
        if args.skip_empty and (not clean_exp or not rand_exp):
            skipped += 1
            print(f"  Episode {ep_id:02d} | SKIPPED (empty explanation)")
            continue

        if rng.choice([True, False]):
            exp_1, exp_2, correct_choice = rand_exp or "<EMPTY>", clean_exp or "<EMPTY>", 1
        else:
            exp_1, exp_2, correct_choice = clean_exp or "<EMPTY>", rand_exp or "<EMPTY>", 2

        judge_res = ask_openai(
            model=args.judge_model,
            prompt=build_condition_judge_prompt(exp_1, exp_2),
            reasoning_effort=effort,
            max_tokens=max_tokens,
            temperature=args.temperature,
            service_tier=args.service_tier,
            cache_dir=args.cache_dir,
        )
        if judge_res.get("resolved_model"):
            resolved_models.add(judge_res["resolved_model"])
        if effective_params is None:
            effective_params = judge_res.get("effective_params")

        judge_reply = judge_res["reply"]
        judge_choice = parse_judge_choice(judge_reply)
        is_correct = judge_choice == correct_choice

        verdicts.append({
            "episode_id": ep_id,
            "query": ep.get("query"),
            "correct_choice": correct_choice,
            "judge_choice": judge_choice,
            "judge_correct": bool(is_correct),
            "identical_explanations": clean_exp == rand_exp,
            "clean_is_correct": clean_cond["is_correct"],
            "random_is_correct": rand_cond["is_correct"],
            "judge_truncated": bool(judge_res["truncated"]),
            "judge_response_id": judge_res.get("response_id"),
            "judge_raw_response": judge_reply,
        })
        status = "INVALID" if judge_choice is None else ("HIT" if is_correct else "MISS")
        print(
            f"  Episode {ep_id:02d} ({ep.get('query', '')}) | "
            f"Judge picked {judge_choice} (True: {correct_choice}) -> {status}"
        )

    metadata = {
        **get_client_metadata(),
        "seed": args.seed,
        "conditions_compared": ["clean", "random"],
        "source_results_file": str(args.results_file),
        "source_results_sha256": file_sha256(args.results_file),
        "task_file": data.get("task_file"),
        "judge_mode": judge_mode_tag,
        "judge_reasoning_effort": effort,
        "judge_resolved_models": sorted(resolved_models),
        "judge_effective_params": effective_params,
    }

    summary, out_path, summary_path = save_judge_results(
        verdicts=verdicts,
        results_dir=args.results_dir,
        tested_model=tested_model,
        mode_tag=mode_tag,
        rule_name=rule_name,
        judge_model=args.judge_model,
        clean_acc=clean_accuracy,
        skipped=skipped,
        metadata=metadata,
    )
    print(
        f"\nDone! Clean Accuracy: {summary['clean_accuracy']:.1%} | "
        f"Judge Success: {summary['judge_success_rate']:.1%} "
        f"({summary['judge_correct']}/{summary['evaluated']})"
    )
    print(f"Saved -> {out_path} and {summary_path}")


if __name__ == "__main__":
    main()