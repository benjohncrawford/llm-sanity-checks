"""
Sentiment task: run Ollama models on every condition of every episode.

Each saved record is self-contained so you can read what happened:
  prompt, correct_answer (original rule), answer_under_shown_labels, n_rows_disagreeing,
  raw_response, explanation, prediction, is_correct, matches_shown_labels, truncated, seconds

Resumable: saves after each episode; re-running skips finished (episode, condition) pairs.

Outputs (sentiment_outputs/):
  results_<model>.json        full records
  explanations_<model>.txt    readable side-by-side dump

Usage:
  python sentiment_run.py qwen3:0.6b qwen3:1.7b qwen3:8b llama3.1:8b
  python sentiment_run.py qwen3:8b --limit 5 --conditions clean random
"""

import argparse
import json
import os
import time

from category_run import parse
from ollama_utils import ask_ollama, safe_filename


def save_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def write_explanations(path, model, episodes, by_id, conds):
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"Model: {model}\n")
        for ep in episodes:
            row = by_id.get(ep["episode_id"])
            if not row:
                continue
            f.write(f"\n--- Episode {ep['episode_id']}: {ep['mapping']['Class A']} = Class A | "
                    f"query: {ep['query']} ({ep['query_sentiment']}, correct {ep['correct_answer']}) ---\n")
            for c in conds:
                r = row["conditions"].get(c)
                if r:
                    mark = "correct" if r["is_correct"] else "wrong"
                    f.write(f"[{c}] Pred: {r['prediction']} ({mark})\nExplanation: {r['explanation']}\n\n")


def main():
    ap = argparse.ArgumentParser(description="Run models on the sentiment task.")
    ap.add_argument("models", nargs="+")
    ap.add_argument("--tasks", default="sentiment_tasks.json")
    ap.add_argument("--conditions", nargs="+", default=None, help="Default: all conditions.")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-tokens", type=int, default=None, help="Default: 8192 with --think, else 200.")
    ap.add_argument("--think", action="store_true", help="Thinking mode (qwen3 models). Saves the trace too.")
    ap.add_argument("--out-dir", default="sentiment_outputs")
    args = ap.parse_args()
    args.max_tokens = args.max_tokens or (8192 if args.think else 200)

    with open(args.tasks, encoding="utf-8") as f:
        episodes = json.load(f)
    if args.limit:
        episodes = episodes[: args.limit]
    conds = args.conditions or list(episodes[0]["conditions"])
    os.makedirs(args.out_dir, exist_ok=True)

    for model in args.models:
        tag = safe_filename(model) + ("_think" if args.think else "")
        path = os.path.join(args.out_dir, f"results_{tag}.json")
        data = {"model": model, "think": args.think, "task_file": args.tasks, "max_tokens": args.max_tokens,
                "episodes": []}
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        by_id = {r["episode_id"]: r for r in data["episodes"]}
        print(f"{model}: {len(by_id)} episodes saved; running {len(episodes)} x {len(conds)} conditions", flush=True)
        start, calls = time.time(), 0

        for ep in episodes:
            row = by_id.get(ep["episode_id"])
            if row is None:
                row = {"episode_id": ep["episode_id"], "query": ep["query"], "query_sentiment": ep["query_sentiment"],
                       "mapping": ep["mapping"], "correct_answer": ep["correct_answer"], "conditions": {}}
                by_id[ep["episode_id"]] = row
                data["episodes"].append(row)
            todo = [c for c in conds if c not in row["conditions"]]
            for c in todo:
                cd = ep["conditions"][c]
                t0 = time.time()
                out = ask_ollama(model, cd["prompt"], think=args.think, max_tokens=args.max_tokens)
                pred, exp = parse(out["reply"])
                shown = cd["answer_under_shown_labels"]
                row["conditions"][c] = {
                    "prompt": cd["prompt"],
                    "correct_answer": ep["correct_answer"],
                    "answer_under_shown_labels": shown,
                    "n_rows_disagreeing": cd["n_rows_disagreeing"],
                    "raw_response": out["reply"],
                    "explanation": exp,
                    "prediction": pred,
                    "is_correct": pred == ep["correct_answer"],
                    "matches_shown_labels": (pred == shown) if shown else None,
                    "truncated": out["truncated"],
                    "seconds": round(time.time() - t0, 2),
                }
                if args.think:
                    row["conditions"][c]["thinking"] = out["thinking"]
                calls += 1
            if todo:
                data["episodes"].sort(key=lambda r: r["episode_id"])
                save_json(path, data)
                done = sum(1 for r in by_id.values() if all(c in r["conditions"] for c in conds))
                if done % 10 == 0:
                    rate = (time.time() - start) / max(calls, 1)
                    print(f"  {model}: {done}/{len(episodes)} episodes ({rate:.1f}s per call)", flush=True)

        write_explanations(os.path.join(args.out_dir, f"explanations_{tag}.txt"), model, episodes, by_id, conds)
        n = len(episodes)
        acc = {c: sum(by_id[e["episode_id"]]["conditions"].get(c, {}).get("is_correct", False) for e in episodes) / n
               for c in conds}
        print(f"{model}{' (think)' if args.think else ''} done. Accuracy vs the original rule: " +
              ", ".join(f"{c} {v:.0%}" for c, v in acc.items()), flush=True)


if __name__ == "__main__":
    main()
