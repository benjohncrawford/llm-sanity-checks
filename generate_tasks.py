"""
Step 1: Generate paired In-Context Learning (ICL) tasks and save to `tasks_<rule>.json`.

Supports arbitrary 1-, 2-, and 3-rule tasks (`--rule`, `--rule2`, `--rule3`) with
Boolean combinators (`and`, `or`, `xor`, `majority`, plus optional `--combinator2`
for mixed 3-rule formulas `(r1 op1 r2) op2 r3`).

Multi-rule tasks automatically stratify examples across truth-table cells with
priority on near-miss boundary cells so every component rule is required to
explain the in-context examples. Pass `--hard-queries` to sample evaluation
queries exclusively from boundary cells (preventing partial-rule shortcuts).

Usage:
  # 1-rule task (Level 1)
  python generate_tasks.py --rule has_color_only --shots 24 --episodes 100

  # 2-rule task (Level 2)
  python generate_tasks.py --rule has_color_only --rule2 is_past_tense_only \
      --combinator and --shots 24 --episodes 100

  # 3-rule task (Level 3) with boundary-only hard queries
  python generate_tasks.py --rule has_color_only --rule2 is_past_tense_only \
      --rule3 is_animate_only --combinator and --shots 24 --episodes 100 --hard-queries

  # Mixed 3-rule formula: (has_color_only OR is_plural_only) AND is_past_tense_only
  python generate_tasks.py --rule has_color_only --rule2 is_plural_only \
      --rule3 is_past_tense_only --combinator or --combinator2 and --shots 24

  # 3-rule majority vote (at least 2 of 3 rules hold)
  python generate_tasks.py --rule has_color_only --rule2 is_past_tense_only \
      --rule3 is_animate_only --combinator majority --shots 24
"""

import argparse
import random
from itertools import product

import pandas as pd

from utils import save_json

DEFAULT_RULE = "has_color_only"
DEFAULT_EPISODES = 50
DEFAULT_SHOTS = 24
DEFAULT_SEED = 42
LABEL_NAMES = ("Class A", "Class B")

NOUNS = {
    True: [
        ("dog", "dogs"), ("hawk", "hawks"), ("dolphin", "dolphins"), ("sparrow", "sparrows"),
        ("fox", "foxes"), ("rabbit", "rabbits"), ("horse", "horses"), ("wolf", "wolves"),
        ("bear", "bears"), ("deer", "deer"), ("owl", "owls"), ("tiger", "tigers"),
    ],
    False: [
        ("truck", "trucks"), ("drone", "drones"), ("tractor", "tractors"), ("wagon", "wagons"),
        ("rover", "rovers"), ("forklift", "forklifts"), ("train", "trains"), ("glider", "gliders"),
        ("barge", "barges"), ("sled", "sleds"), ("cart", "carts"), ("tanker", "tankers"),
    ],
}
DETERMINERS = {
    True: ["two", "three", "four", "five", "six", "several", "many"],
    False: ["a single", "one", "the lone", "one solitary", "a lone"],
}
ADJECTIVES = {
    True: ["red", "blue", "golden", "silver", "black", "white", "green", "brown"],
    False: ["heavy", "noisy", "fast", "quiet", "sturdy", "small", "large", "tall"],
}
VERBS = [
    ("cross the wooden bridge", "crossed the wooden bridge"),
    ("pass by the old warehouse", "passed by the old warehouse"),
    ("wait near the iron gate", "waited near the iron gate"),
    ("move along the narrow road", "moved along the narrow road"),
    ("remain inside the courtyard", "remained inside the courtyard"),
    ("circle around the watchtower", "circled around the watchtower"),
    ("stop beside the stone wall", "stopped beside the stone wall"),
    ("enter the northern tunnel", "entered the northern tunnel"),
    ("leave the paved runway", "left the paved runway"),
]
TIMES = [
    "at dawn", "before noon", "in the afternoon", "near dusk",
    "during the storm", "after sunset", "at midnight", "before sunrise",
]
FEATURE_NAMES = ["is_animate", "is_plural", "has_color", "is_past_tense", "is_question"]

RULES = {
    # Atomic 1-feature rules (positive and negated forms for arbitrary composition)
    "is_animate_only": lambda f: f["is_animate"],
    "is_inanimate_only": lambda f: not f["is_animate"],
    "is_plural_only": lambda f: f["is_plural"],
    "is_singular_only": lambda f: not f["is_plural"],
    "has_color_only": lambda f: f["has_color"],
    "no_color_only": lambda f: not f["has_color"],
    "is_past_tense_only": lambda f: f["is_past_tense"],
    "is_future_tense_only": lambda f: not f["is_past_tense"],
    "is_question_only": lambda f: f["is_question"],
    "is_statement_only": lambda f: not f["is_question"],
    # Multi-feature preset rules (preserved for backwards compatibility)
    "animate_plural_statement": lambda f: f["is_animate"] and f["is_plural"] and not f["is_question"],
    "color_xor_past": lambda f: f["has_color"] != f["is_past_tense"],
    "at_least_three_features": lambda f: (
        sum([f["is_animate"], f["is_plural"], f["has_color"], f["is_past_tense"]]) >= 3
    ),
}

# Map multi-feature presets to their component rules so they also receive boundary stratification.
PRESET_COMPONENTS = {
    "animate_plural_statement": (["is_animate_only", "is_plural_only", "is_statement_only"], "and"),
    "color_xor_past": (["has_color_only", "is_past_tense_only"], "xor"),
}

BINARY_COMBINATORS = {
    "and": lambda a, b: bool(a and b),
    "or": lambda a, b: bool(a or b),
    "xor": lambda a, b: bool(a) != bool(b),
}
COMBINATOR_CHOICES = ["and", "or", "xor", "majority"]


def _eval_truth_vector(bits, combinator, combinator2=None):
    """Evaluate a 1-, 2-, or 3-bit truth vector under the chosen combinator(s)."""
    if len(bits) == 1:
        return bool(bits[0])
    if combinator == "majority":
        if len(bits) != 3:
            raise ValueError("`--combinator majority` requires 3 rules (--rule, --rule2, --rule3).")
        return sum(bits) >= 2
    if len(bits) == 2:
        return BINARY_COMBINATORS[combinator](bits[0], bits[1])
    # len(bits) == 3: evaluate (r1 op1 r2) op2 r3
    op2 = combinator if combinator2 is None else combinator2
    if op2 not in BINARY_COMBINATORS:
        raise ValueError(f"Unsupported secondary combinator: {op2}")
    return BINARY_COMBINATORS[op2](BINARY_COMBINATORS[combinator](bits[0], bits[1]), bits[2])


def build_rule_spec(rule1_name, rule2_name=None, rule3_name=None, combinator="and", combinator2=None):
    """Build a unified rule specification with truth-table & near-miss boundary partitioning."""
    if rule3_name is not None and rule2_name is None:
        raise ValueError("`--rule3` cannot be used without `--rule2`.")
    if combinator2 is not None and rule3_name is None:
        raise ValueError("`--combinator2` is only valid when 3 rules are provided.")
    if combinator == "majority" and combinator2 is not None:
        raise ValueError("`--combinator2` cannot be combined with `--combinator majority`.")

    explicit_rules = [r for r in (rule1_name, rule2_name, rule3_name) if r is not None]
    all_combos = [dict(zip(FEATURE_NAMES, bits)) for bits in product([False, True], repeat=len(FEATURE_NAMES))]

    # Expand known multi-feature presets when passed alone so they inherit full boundary stratification.
    if len(explicit_rules) == 1 and rule1_name in PRESET_COMPONENTS:
        component_rules, eff_comb = PRESET_COMPONENTS[rule1_name]
        eff_comb2 = None
        rule_name = rule1_name
        combinator_label = eff_comb
    else:
        component_rules = explicit_rules
        eff_comb = combinator if len(component_rules) > 1 else None
        eff_comb2 = combinator2 if len(component_rules) == 3 else None

        if len(component_rules) == 1:
            rule_name = component_rules[0]
            combinator_label = None
        elif eff_comb == "majority":
            rule_name = f"majority__{'__'.join(component_rules)}"
            combinator_label = "majority"
        elif len(component_rules) == 2 or eff_comb2 is None or eff_comb2 == eff_comb:
            rule_name = f"__{eff_comb}__".join(component_rules)
            combinator_label = eff_comb
        else:
            rule_name = f"{component_rules[0]}__{eff_comb}__{component_rules[1]}__then_{eff_comb2}__{component_rules[2]}"
            combinator_label = f"({eff_comb})_then_{eff_comb2}"

    comp_fns = [RULES[name] for name in component_rules]

    # Partition the 32-point feature space into truth-table cells keyed by (r1(f), ..., rk(f)).
    cells = {}
    cell_labels = {}
    for f in all_combos:
        bits = tuple(bool(fn(f)) for fn in comp_fns)
        cells.setdefault(bits, []).append(f)
        if bits not in cell_labels:
            cell_labels[bits] = _eval_truth_vector(bits, eff_comb, eff_comb2)

    rule_fn = lambda f: _eval_truth_vector(tuple(bool(fn(f)) for fn in comp_fns), eff_comb, eff_comb2)

    # Identify near-miss boundary cells: flipping a single component bit flips the class label.
    num_comp = len(component_rules)
    active_components = set()
    boundary_cells = set()
    for bits, label in cell_labels.items():
        for i in range(num_comp):
            flipped = bits[:i] + (not bits[i],) + bits[i + 1 :]
            if flipped in cell_labels and cell_labels[flipped] != label:
                boundary_cells.add(bits)
                active_components.add(i)

    pos_boundary = [cells[b] for b in sorted(cells) if cell_labels[b] and b in boundary_cells]
    pos_interior = [cells[b] for b in sorted(cells) if cell_labels[b] and b not in boundary_cells]
    neg_boundary = [cells[b] for b in sorted(cells) if not cell_labels[b] and b in boundary_cells]
    neg_interior = [cells[b] for b in sorted(cells) if not cell_labels[b] and b not in boundary_cells]

    if not (pos_boundary or pos_interior) or not (neg_boundary or neg_interior):
        raise ValueError(f"Degenerate rule '{rule_name}': positive or negative feature pool is empty.")

    if num_comp > 1 and len(active_components) < num_comp:
        redundant = [component_rules[i] for i in range(num_comp) if i not in active_components]
        raise ValueError(
            f"Redundant rule composition '{rule_name}': component(s) {redundant} never affect the label."
        )

    return {
        "rule_name": rule_name,
        "rules": component_rules,
        "num_rules": num_comp,
        "combinator": combinator_label,
        "rule_fn": rule_fn,
        "pos_boundary": pos_boundary,
        "pos_interior": pos_interior,
        "neg_boundary": neg_boundary,
        "neg_interior": neg_interior,
    }


def sample_boundary_first(boundary_groups, interior_groups, count):
    """Sample `count` items prioritizing near-miss boundary cells before interior cells.

    Guarantees every boundary cell is covered at least once whenever `count >= len(boundary_groups)`,
    and covers all cells evenly when `count >= len(boundary_groups) + len(interior_groups)`.
    """
    b_groups = list(boundary_groups)
    i_groups = list(interior_groups)
    random.shuffle(b_groups)
    random.shuffle(i_groups)
    ordered = b_groups + i_groups

    chosen = []
    for i in range(count):
        chosen.append(random.choice(ordered[i % len(ordered)]))
    return chosen


def build_sentence(features, include_time=True):
    """Turn a 5-feature dictionary into a natural English sentence."""
    singular, plural = random.choice(NOUNS[features["is_animate"]])
    noun = plural if features["is_plural"] else singular
    subject = f"{random.choice(DETERMINERS[features['is_plural']])} {random.choice(ADJECTIVES[features['has_color']])} {noun}"
    verb_base, verb_past = random.choice(VERBS)
    suffix = f" {random.choice(TIMES)}" if include_time else ""

    if features["is_past_tense"] and not features["is_question"]:
        return f"{subject.capitalize()} {verb_past}{suffix}."
    if features["is_past_tense"] and features["is_question"]:
        return f"Did {subject} {verb_base}{suffix}?"
    if not features["is_past_tense"] and not features["is_question"]:
        return f"{subject.capitalize()} will {verb_base}{suffix}."
    return f"Will {subject} {verb_base}{suffix}?"


def make_unique_sentence(features, used, include_time=True):
    """Build a sentence not yet present in `used`."""
    sentence = build_sentence(features, include_time)
    for _ in range(50):
        if sentence not in used:
            break
        sentence = build_sentence(features, include_time)
    used.add(sentence)
    return sentence


def format_prompt(sentences, labels, query_sentence):
    """Format the ICL prompt requesting Explanation before Prediction."""
    a, b = LABEL_NAMES
    examples = [f'Sentence: "{s}" -> Category: {LABEL_NAMES[int(y)]}' for s, y in zip(sentences, labels)]
    return "\n".join([
        f"You are given sentences classified into two categories ({a} and {b}) using a hidden rule.",
        "First briefly state the rule you notice from the examples, then predict the category for the final sentence.",
        "",
        "Respond in this exact format:",
        "Explanation: <brief explanation of the rule>",
        f"Prediction: <{a} or {b}>",
        "",
        "--- Examples ---",
        *examples,
        "",
        "--- Final Sentence ---",
        f'Sentence: "{query_sentence}"',
    ])


def generate_episode(episode_id, spec, shots, seed, include_time=True, hard_queries=False):
    """Create one episode dict with clean prompt, randomized twin, and stratification metadata."""
    used = set()
    half = shots // 2
    chosen = (
        sample_boundary_first(spec["pos_boundary"], spec["pos_interior"], half)
        + sample_boundary_first(spec["neg_boundary"], spec["neg_interior"], shots - half)
    )
    random.shuffle(chosen)

    sentences = [make_unique_sentence(f, used, include_time) for f in chosen]
    clean_labels = [spec["rule_fn"](f) for f in chosen]

    is_pos_query = random.random() < 0.5
    b_groups = spec["pos_boundary"] if is_pos_query else spec["neg_boundary"]
    i_groups = spec["pos_interior"] if is_pos_query else spec["neg_interior"]

    if hard_queries and b_groups:
        query_features = random.choice(random.choice(b_groups))
        query_is_boundary = True
    else:
        all_groups = b_groups + i_groups
        chosen_group = random.choice(all_groups)
        query_features = random.choice(chosen_group)
        query_is_boundary = chosen_group in b_groups

    query_sentence = make_unique_sentence(query_features, used, include_time)

    random_labels = clean_labels.copy()
    random.shuffle(random_labels)
    agreement = sum(a == b for a, b in zip(clean_labels, random_labels)) / shots

    return {
        "episode_id": episode_id,
        "rule_name": spec["rule_name"],
        "rules": spec["rules"],
        "num_rules": spec["num_rules"],
        "combinator": spec["combinator"],
        "shots": shots,
        "seed": seed,
        "query_mode": "boundary" if hard_queries else "uniform",
        "query_is_boundary": query_is_boundary,
        "query_sentence": query_sentence,
        "random_label_rule_agreement": round(agreement, 3),
        "clean_prompt": format_prompt(sentences, clean_labels, query_sentence),
        "clean_answer": LABEL_NAMES[int(spec["rule_fn"](query_features))],
        "random_prompt": format_prompt(sentences, random_labels, query_sentence),
    }


def main():
    parser = argparse.ArgumentParser(description="Generate paired 1-, 2-, or 3-rule clean/random ICL tasks.")
    parser.add_argument("--rule", default=DEFAULT_RULE, choices=list(RULES), help="Primary rule.")
    parser.add_argument("--rule2", default=None, choices=list(RULES), help="Optional second rule.")
    parser.add_argument("--rule3", default=None, choices=list(RULES), help="Optional third rule.")
    parser.add_argument(
        "--combinator", default="and", choices=COMBINATOR_CHOICES,
        help="Logical operator combining rules (default: and).",
    )
    parser.add_argument(
        "--combinator2", default=None, choices=list(BINARY_COMBINATORS),
        help="Optional second operator for mixed 3-rule formula `(rule1 op1 rule2) op2 rule3`.",
    )
    parser.add_argument("--episodes", type=int, default=DEFAULT_EPISODES)
    parser.add_argument("--shots", type=int, default=DEFAULT_SHOTS, help="In-context examples per prompt (default: 24).")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output", default=None, help="Output JSON path (default: tasks_<rule>.json).")
    parser.add_argument("--short", action="store_true", help="Omit time phrases to shorten prompts.")
    parser.add_argument(
        "--hard-queries", action="store_true",
        help="Sample final query sentences exclusively from near-miss boundary cells.",
    )
    args = parser.parse_args()

    random.seed(args.seed)
    spec = build_rule_spec(args.rule, args.rule2, args.rule3, args.combinator, args.combinator2)

    min_shots_needed = 2 * max(len(spec["pos_boundary"]), len(spec["neg_boundary"]))
    if args.shots < min_shots_needed:
        print(
            f"[WARN] --shots {args.shots} is below {min_shots_needed}, so not every near-miss "
            f"boundary cell can appear in every episode."
        )

    episodes = [
        generate_episode(
            i, spec, args.shots, args.seed,
            include_time=not args.short, hard_queries=args.hard_queries,
        )
        for i in range(args.episodes)
    ]
    suffix = "_hard" if args.hard_queries else ""
    output_path = save_json(episodes, args.output or f"tasks_{spec['rule_name']}{suffix}.json")

    avg_agreement = pd.DataFrame(episodes)["random_label_rule_agreement"].mean()
    boundary_q_pct = pd.DataFrame(episodes)["query_is_boundary"].mean()
    print(f"Generated {len(episodes)} task pairs -> {output_path}")
    print(
        f"Rule: {spec['rule_name']} (num_rules={spec['num_rules']}, combinator={spec['combinator']}) | "
        f"Shots: {args.shots} | Boundary queries: {boundary_q_pct:.0%} | "
        f"Avg random-vs-true agreement: {avg_agreement:.1%}"
    )


if __name__ == "__main__":
    main()
