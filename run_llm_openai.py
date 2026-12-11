"""
Step 2 (OpenAI API): Run an OpenAI model on clean and randomized ICL tasks.

Saves `results/results_<model>_<mode>_<rule>.json` with deterministic defaults
(`temperature=0.0` when supported, `service_tier="default"`, and full provenance).

Usage:
  python run_llm_openai.py gpt-6-luna --tasks tasks_has_color_only.json
  python run_llm_openai.py gpt-6-luna --tasks tasks_has_color_only__and__is_past_tense_only.json --cache-dir .openai_cache
  python run_llm_openai.py gpt-6.2-astra --tasks tasks_color_xor_past.json --reasoning-effort low
"""

import argparse

import pandas as pd

from openai_client import (
    REASONING_EFFORT_CHOICES,
    SERVICE_TIER_CHOICES,
    ask_openai,
    get_client_metadata,
    resolve_reasoning_config,
)
from utils import file_sha256, parse_model_reply, save_run_results

DEFAULT_MODEL = "gpt-6-luna"
DEFAULT_TASKS_FILE = "tasks_has_color_only.json"
DEFAULT_RESULTS_DIR = "results"


def main():
    parser = argparse.ArgumentParser(description="Run an OpenAI model on paired ICL tasks.")
    parser.add_argument("model", nargs="?", default=DEFAULT_MODEL)
    parser.add_argument("--tasks", default=DEFAULT_TASKS_FILE)
    parser.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--think", action="store_true")
    parser.add_argument("--reasoning-effort", default=None, choices=REASONING_EFFORT_CHOICES)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (default: 0.0 for greedy decoding).")
    parser.add_argument("--top-p", type=float, default=None, help="Optional nucleus sampling parameter (leave unset with temperature=0.0).")
    parser.add_argument("--service-tier", default="default", choices=SERVICE_TIER_CHOICES, help="Pin OpenAI service tier (default: 'default').")
    parser.add_argument("--cache-dir", default=None, help="Optional directory for exact SHA-256 response caching.")
    args = parser.parse_args()

    effort, think_enabled, mode_tag = resolve_reasoning_config(args.think, args.reasoning_effort)
    max_tokens = args.max_tokens if args.max_tokens is not None else (2048 if think_enabled else 512)

    tasks_df = pd.read_json(args.tasks)
    rule_name = tasks_df["rule_name"].iloc[0] if tasks_df["rule_name"].nunique() == 1 else "mixed"
    print(f"Running OpenAI '{args.model}' | rule={rule_name} | effort={effort} | temp={args.temperature} | {len(tasks_df)} pairs...")

    rows = []
    resolved_models = set()
    effective_params = None

    for ep in tasks_df.itertuples(index=False):
        clean_out = ask_openai(
            args.model, ep.clean_prompt, effort, max_tokens,
            temperature=args.temperature, top_p=args.top_p,
            service_tier=args.service_tier, cache_dir=args.cache_dir,
        )
        clean_pred, clean_exp = parse_model_reply(clean_out["reply"])
        clean_correct = clean_pred == ep.clean_answer

        rand_out = ask_openai(
            args.model, ep.random_prompt, effort, max_tokens,
            temperature=args.temperature, top_p=args.top_p,
            service_tier=args.service_tier, cache_dir=args.cache_dir,
        )
        rand_pred, rand_exp = parse_model_reply(rand_out["reply"])

        for out in (clean_out, rand_out):
            if out.get("resolved_model"):
                resolved_models.add(out["resolved_model"])
            effective_params = out.get("effective_params") or effective_params

        rows.append({
            "episode_id": int(ep.episode_id),
            "rule_name": ep.rule_name,
            "num_rules": int(getattr(ep, "num_rules", 1)),
            "clean_target": ep.clean_answer,
            "clean_prediction": clean_pred,
            "clean_correct": bool(clean_correct),
            "clean_explanation": clean_exp,
            "clean_raw_response": clean_out["reply"],
            "clean_thinking": clean_out["thinking"],
            "clean_truncated": bool(clean_out["truncated"]),
            "clean_response_id": clean_out.get("response_id"),
            "random_prediction": rand_pred,
            "random_explanation": rand_exp,
            "random_raw_response": rand_out["reply"],
            "random_thinking": rand_out["thinking"],
            "random_truncated": bool(rand_out["truncated"]),
            "random_response_id": rand_out.get("response_id"),
        })
        print(
            f"  Episode {int(ep.episode_id):02d} | Clean: {'OK' if clean_correct else 'WRONG'} ({clean_pred}) "
            f"| Random: Pred={rand_pred}"
        )

    metadata = {
        **get_client_metadata(),
        "requested_model": args.model,
        "resolved_models": sorted(resolved_models),
        "effective_params": effective_params,
        "tasks_file": str(args.tasks),
        "tasks_sha256": file_sha256(args.tasks),
        "cache_enabled": args.cache_dir is not None,
    }
    payload, out_path = save_run_results(rows, args.results_dir, args.model, mode_tag, rule_name, metadata=metadata)
    print(f"\nDone! Clean Accuracy: {payload['clean_accuracy']:.1%} ({payload['clean_correct']}/{payload['num_episodes']})")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
