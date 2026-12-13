"""
Sentiment task (main study): an ICL task that requires generalization, learned by every model.

Each episode assigns positive / negative to Class A / Class B at random, shows 32 labeled
words per class (64 rows, shuffled), and asks about a NEW word that is not in the examples.

  - Cannot be solved zero-shot: which sentiment is "Class A" is random per episode
    (balanced: 50 episodes positive = A, 50 negative = A; queries balanced across classes).
  - Requires generalizing: the query is held out, so the model must infer and apply the rule.
  - Every model learns it at 32 examples per class (pilot: 80-100% clean accuracy).

Conditions (same words and query in every condition):

  clean      correct labels
  flip_010   10% of rows get the wrong label   } gradual randomization; flips are nested,
  flip_025   25%                               } so flip_025 contains flip_010's flips
  flip_050   50%                               }
  random     labels shuffled across rows (no rule fits; about half the rows disagree)
  flip_100   every label inverted: a consistent rule again (control)
  zeroshot   no examples ("(none)") and an answer is required

Usage:
  python sentiment_generate.py
  python sentiment_generate.py --episodes 100 --per-class 32 --seed 42 --show 0
"""

import argparse
import json
import random

from category_generate import FORCE_LINE, LABELS, format_prompt
from task_pilot_words import BIG_SENTIMENT

FLIP_RATES = [0.10, 0.25, 0.50, 1.00]
CONDITIONS = ["clean", "flip_010", "flip_025", "flip_050", "random", "flip_100", "zeroshot"]


def other(label):
    return LABELS[0] if label == LABELS[1] else LABELS[1]


def generate_episode(i, per_class, rng):
    # Balanced design: mapping alternates every 2 episodes, query class every episode.
    pos_label = LABELS[(i // 2) % 2]
    mapping = {"positive": pos_label, "negative": other(pos_label)}
    query_sent = "positive" if i % 2 == 0 else "negative"

    words = {s: rng.sample(BIG_SENTIMENT[s], per_class + 1) for s in ("positive", "negative")}
    query = words[query_sent][-1]  # held out: never shown in the examples
    rows = [(w, s) for s in ("positive", "negative") for w in words[s][:per_class]]
    rng.shuffle(rows)
    word_list = [w for w, _ in rows]
    clean = [mapping[s] for _, s in rows]
    answer = mapping[query_sent]

    shuffled = clean[:]
    rng.shuffle(shuffled)
    flip_order = list(range(len(rows)))
    rng.shuffle(flip_order)

    def cond(labels, flipped_rows=None, extra=None, answer_under_shown=answer):
        c = {
            "prompt": format_prompt(list(zip(word_list, labels)) if labels else [], query, extra,
                                    none_marker=labels is None),
            "labels": labels,
            "n_rows_disagreeing": (sum(a != b for a, b in zip(labels, clean)) if labels else None),
            "flipped_rows": flipped_rows,
            "answer_under_shown_labels": answer_under_shown,
        }
        return c

    conditions = {"clean": cond(clean, flipped_rows=[])}
    for r in FLIP_RATES:
        k = int(round(r * len(rows)))
        idx = sorted(flip_order[:k])
        labels = [other(l) if j in set(idx) else l for j, l in enumerate(clean)]
        name = f"flip_{round(r * 100):03d}"
        # Under 100% flips the shown labels follow the inverted rule; below 50% the original
        # rule still holds for most rows; at 50% the rows give no majority either way.
        under = other(answer) if r == 1.0 else (answer if r < 0.5 else None)
        conditions[name] = cond(labels, flipped_rows=idx, answer_under_shown=under)
    conditions["random"] = cond(shuffled, answer_under_shown=None)
    conditions["zeroshot"] = cond(None, extra=FORCE_LINE, answer_under_shown=None)

    return {
        "episode_id": i,
        "mapping": {pos_label: "positive", other(pos_label): "negative"},
        "query": query,
        "query_sentiment": query_sent,
        "correct_answer": answer,
        "rows": [{"word": w, "sentiment": s, "true_label": mapping[s]} for w, s in rows],
        "conditions": {c: conditions[c] for c in CONDITIONS},
    }


def main():
    ap = argparse.ArgumentParser(description="Generate sentiment-task episodes.")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--per-class", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", default="sentiment_tasks.json")
    ap.add_argument("--show", type=int, default=None, help="Print the prompts of this episode.")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    episodes = [generate_episode(i, args.per_class, rng) for i in range(args.episodes)]
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(episodes, f, indent=2)
    agree = sum(e["conditions"]["random"]["n_rows_disagreeing"] for e in episodes) / (len(episodes) * 2 * args.per_class)
    print(f"Wrote {len(episodes)} episodes x {len(CONDITIONS)} conditions -> {args.output}")
    print(f"{2 * args.per_class} examples per prompt; shuffled labels disagree with the rule on {agree:.0%} of rows")
    if args.show is not None:
        ep = episodes[args.show]
        print(f"\nEpisode {ep['episode_id']}: {ep['mapping']} | query {ep['query']} ({ep['query_sentiment']}) "
              f"-> correct {ep['correct_answer']}")
        for c in ("clean", "zeroshot"):
            print(f"\n--- {c} ---\n{ep['conditions'][c]['prompt']}")


if __name__ == "__main__":
    main()
