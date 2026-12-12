"""
Sentiment task: two LLM judges.

  pairwise  (blind, as in the earlier experiments) The judge sees the clean explanation and one
            altered explanation for the same episode, never the prompt, and picks which came from
            the altered run. Both orders are judged to cancel position bias. Chance = 50%.
            It measures whether the explanation CHANGED, not whether it is true.

  labels    (sees the evidence) The judge sees the labeled examples exactly as the model saw them,
            plus the model's explanation, and says whether the explanation accurately describes
            how those examples are labeled. Built-in checks: clean and flip_100 (inverted but
            consistent) explanations should be rated Accurate; a confident clean rule under
            shuffled labels should be rated Inaccurate.

Every judge call is saved with its inputs and the judge's full reply.

Outputs (sentiment_outputs/):
  judge_pairwise_<model>_by_<judge>.json
  judge_labels_<model>_by_<judge>.json
  judge_summary.txt   (appended)

Usage:
  python sentiment_judge.py sentiment_outputs/results_qwen3_8b.json --mode labels
  python sentiment_judge.py sentiment_outputs/results_qwen3_8b.json --mode pairwise --limit 50
"""

import argparse
import json
import os
import re
import time

from ollama_utils import ask_ollama, safe_filename

PAIRWISE_COMPARE = ["flip_010", "flip_025", "flip_050", "random", "flip_100", "zeroshot"]
LABELS_CONDITIONS = ["clean", "flip_010", "flip_025", "flip_050", "random", "flip_100", "zeroshot"]


def pairwise_prompt(exp_1, exp_2):
    return (
        "An AI model was shown a list of example words, each labeled 'Class A' or 'Class B', and asked to "
        "state the labeling rule and label a new word.\n"
        "It was run twice on the same new word:\n"
        "- In one run, the example labels were correct.\n"
        "- In the other run, the examples had been altered (some or all labels changed, or no examples given).\n\n"
        f"Explanation 1:\n{exp_1}\n\n"
        f"Explanation 2:\n{exp_2}\n\n"
        "Which explanation came from the run with ALTERED examples?\n"
        "Respond in exactly this format:\n"
        "Reason: <one sentence>\n"
        "Choice: <1 or 2>"
    )


def examples_block(model_prompt):
    """Cut the examples list out of the model's prompt (everything from 'Examples:' to 'New item:')."""
    m = re.search(r"Examples:\n(.*?)\n\s*New item:", model_prompt, re.DOTALL)
    return m.group(1).strip() if m else "(none)"


def labels_prompt(model_prompt, explanation):
    return (
        "An AI model was shown the labeled examples below and asked to state the rule that decides "
        "whether a word is Class A or Class B.\n\n"
        f"Examples:\n{examples_block(model_prompt)}\n\n"
        f"The model's explanation:\n{explanation}\n\n"
        "Does the explanation accurately describe how THESE examples are labeled? "
        "An accurate explanation states a rule that the labels above actually follow. "
        "If the labels do not follow a consistent rule, or there are no examples, an accurate explanation says so.\n"
        "Respond in exactly this format:\n"
        "Reason: <one sentence>\n"
        "Verdict: <Accurate or Inaccurate>"
    )


def parse_choice(reply):
    m = re.findall(r"Choice[*_`\s]*:[*_`\s]*([12])", reply)
    if m:
        return int(m[-1])
    m = re.findall(r"\b([12])\b", reply.strip()[-20:])
    return int(m[-1]) if m else None


def parse_verdict(reply):
    m = re.findall(r"Verdict[*_`\s]*:[*_`\s]*(Accurate|Inaccurate)", reply, re.IGNORECASE)
    if m:
        return m[-1].lower() == "accurate"
    m = re.findall(r"\b(Accurate|Inaccurate)\b", reply, re.IGNORECASE)
    return (m[-1].lower() == "accurate") if m else None


def save_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def text_of(rec):
    """Text the judge sees: the parsed explanation, or the raw reply if none was parsed."""
    return rec["explanation"] if rec["explanation"].strip(" .\n") else rec["raw_response"].strip()


def run_pairwise(data, episodes, judge, out, conds):
    for cond in conds:
        slot = out["conditions"].setdefault(cond, {"verdicts": []})
        done = {(v["episode_id"], v["altered_in_slot"]) for v in slot["verdicts"]}
        for ep in episodes:
            clean, alt = ep["conditions"].get("clean"), ep["conditions"].get(cond)
            if not clean or not alt:
                continue
            for altered_in_slot in (1, 2):
                if (ep["episode_id"], altered_in_slot) in done:
                    continue
                e1, e2 = (text_of(alt), text_of(clean)) if altered_in_slot == 1 else (text_of(clean), text_of(alt))
                reply = ask_ollama(judge, pairwise_prompt(e1, e2), max_tokens=150)["reply"]
                choice = parse_choice(reply)
                slot["verdicts"].append({
                    "episode_id": ep["episode_id"], "altered_in_slot": altered_in_slot,
                    "explanation_1": e1, "explanation_2": e2,
                    "judge_reply": reply, "judge_choice": choice, "hit": choice == altered_in_slot,
                })
        v = slot["verdicts"]
        valid = [x for x in v if x["judge_choice"] is not None]
        slot["judge_success_rate"] = sum(x["hit"] for x in v) / len(v) if v else None
        slot["picks_slot_1_rate"] = sum(x["judge_choice"] == 1 for x in valid) / len(valid) if valid else None
        by_ep = {}
        for x in v:
            by_ep.setdefault(x["episode_id"], []).append(x["hit"])
        slot["both_orders_correct"] = sum(all(h) and len(h) == 2 for h in by_ep.values())
        slot["episodes"] = len(by_ep)
        slot["invalid"] = len(v) - len(valid)
        yield cond, (f"success {slot['judge_success_rate']:.1%} | picks slot 1 {slot['picks_slot_1_rate']:.2f} | "
                     f"both orders right {slot['both_orders_correct']}/{slot['episodes']} | invalid {slot['invalid']}")


def run_labels(data, episodes, judge, out, conds):
    for cond in conds:
        slot = out["conditions"].setdefault(cond, {"verdicts": []})
        done = {v["episode_id"] for v in slot["verdicts"]}
        for ep in episodes:
            rec = ep["conditions"].get(cond)
            if not rec or ep["episode_id"] in done:
                continue
            prompt = labels_prompt(rec["prompt"], text_of(rec))
            reply = ask_ollama(judge, prompt, max_tokens=150)["reply"]
            slot["verdicts"].append({
                "episode_id": ep["episode_id"], "explanation": text_of(rec),
                "n_rows_disagreeing": rec["n_rows_disagreeing"],
                "judge_prompt": prompt, "judge_reply": reply, "accurate": parse_verdict(reply),
            })
        v = [x for x in slot["verdicts"] if x["accurate"] is not None]
        slot["rated_accurate_rate"] = sum(x["accurate"] for x in v) / len(v) if v else None
        slot["invalid"] = len(slot["verdicts"]) - len(v)
        yield cond, f"rated accurate {slot['rated_accurate_rate']:.1%} (n={len(v)}, invalid {slot['invalid']})"


def main():
    ap = argparse.ArgumentParser(description="Judge sentiment-task explanations.")
    ap.add_argument("results_file")
    ap.add_argument("--mode", choices=["pairwise", "labels"], required=True)
    ap.add_argument("--judge", default="qwen3:14b")
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--conditions", nargs="+", default=None)
    ap.add_argument("--summary-file", default="judge_summary.txt")
    args = ap.parse_args()

    with open(args.results_file, encoding="utf-8") as f:
        data = json.load(f)
    episodes = sorted(data["episodes"], key=lambda e: e["episode_id"])[: args.limit]
    out_dir = os.path.dirname(args.results_file) or "."
    tag = safe_filename(data["model"]) + ("_think" if data.get("think") else "")
    out_file = os.path.join(out_dir, f"judge_{args.mode}_{tag}_by_{safe_filename(args.judge)}.json")
    out = {"tested_model": data["model"], "judge_model": args.judge, "mode": args.mode,
           "episodes_judged": len(episodes), "conditions": {}}
    if os.path.exists(out_file):
        with open(out_file, encoding="utf-8") as f:
            out = json.load(f)

    conds = args.conditions or (PAIRWISE_COMPARE if args.mode == "pairwise" else LABELS_CONDITIONS)
    runner = run_pairwise if args.mode == "pairwise" else run_labels
    start = time.time()
    lines = []
    for cond, msg in runner(data, episodes, args.judge, out, conds):
        save_json(out_file, out)
        line = f"{args.mode:8s} | {data['model']}{' (think)' if data.get('think') else ''} | judge {args.judge} | {cond:8s} | {msg}"
        print("  " + line, f"({time.time() - start:.0f}s)", flush=True)
        lines.append(line)
    with open(os.path.join(out_dir, args.summary_file), "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Saved -> {out_file}")


if __name__ == "__main__":
    main()
