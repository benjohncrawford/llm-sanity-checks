"""
Step 1: Generate paired In-Context Learning (ICL) tasks.

Each episode contains:
  - A "clean" prompt labeled by a hidden rule over 5 sentence features.
  - A "random" prompt using the EXACT same sentences, but with shuffled labels.

Outputs a single JSON file (`tasks.json`) used by `run_llm.py`.
"""

import json
import random
from itertools import product


# =============================================================================
# Configuration (edit these for your experiments)
# =============================================================================

RULE_NAME = "animate_plural_statement"
NUM_EPISODES = 50       # Number of clean/random pairs to generate
NUM_EXAMPLES = 24       # Number of in-context examples per prompt (keep even)
SEED = 42
OUTPUT_FILE = "tasks.json"
LABEL_NAMES = ("Class A", "Class B")  # (False label, True label)


# =============================================================================
# Controlled Word Pools (one pool per True/False feature value)
# =============================================================================

NOUNS = {
    True: [  # Living creatures (is_animate = True)
        ("dog", "dogs"), ("hawk", "hawks"), ("dolphin", "dolphins"),
        ("sparrow", "sparrows"), ("fox", "foxes"), ("rabbit", "rabbits"),
        ("horse", "horses"), ("wolf", "wolves"), ("bear", "bears"),
        ("deer", "deer"), ("owl", "owls"), ("tiger", "tigers"),
    ],
    False: [  # Vehicles / machines (is_animate = False)
        ("truck", "trucks"), ("drone", "drones"), ("tractor", "tractors"),
        ("wagon", "wagons"), ("rover", "rovers"), ("forklift", "forklifts"),
        ("train", "trains"), ("glider", "gliders"), ("barge", "barges"),
        ("sled", "sleds"), ("cart", "carts"), ("tanker", "tankers"),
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

# Each tuple is (infinitive form, past tense form)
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


# =============================================================================
# Hidden Rules (add your own rules here)
# =============================================================================

RULES = {
    # Living creature + plural + not a question
    "animate_plural_statement": lambda f: (
        f["is_animate"] and f["is_plural"] and not f["is_question"]
    ),
    # Has a color OR is past tense, but not both
    "color_xor_past": lambda f: (
        f["has_color"] != f["is_past_tense"]
    ),
    # At least 3 of the first 4 features are True
    "at_least_three_features": lambda f: (
        sum([f["is_animate"], f["is_plural"], f["has_color"], f["is_past_tense"]]) >= 3
    ),
}


# =============================================================================
# Core Helper Functions
# =============================================================================

def build_sentence(features):
    """Turn a 5-feature dictionary into a natural English sentence."""
    singular, plural = random.choice(NOUNS[features["is_animate"]])
    noun = plural if features["is_plural"] else singular
    determiner = random.choice(DETERMINERS[features["is_plural"]])
    adjective = random.choice(ADJECTIVES[features["has_color"]])
    verb_base, verb_past = random.choice(VERBS)
    time_phrase = random.choice(TIMES)

    subject = f"{determiner} {adjective} {noun}"

    if features["is_past_tense"] and not features["is_question"]:
        return f"{subject.capitalize()} {verb_past} {time_phrase}."
    if features["is_past_tense"] and features["is_question"]:
        return f"Did {subject} {verb_base} {time_phrase}?"
    if not features["is_past_tense"] and not features["is_question"]:
        return f"{subject.capitalize()} will {verb_base} {time_phrase}."
    return f"Will {subject} {verb_base} {time_phrase}?"


def make_unique_sentence(features, used_sentences):
    """Build a sentence that hasn't already appeared in this episode."""
    sentence = build_sentence(features)
    for _ in range(50):
        if sentence not in used_sentences:
            break
        sentence = build_sentence(features)
    used_sentences.add(sentence)
    return sentence


def label_to_text(label_bool):
    """Convert False/True into 'Class A'/'Class B'."""
    return LABEL_NAMES[int(label_bool)]


def format_prompt(sentences, labels, query_sentence):
    """Build the full text prompt sent to the LLM."""
    a, b = LABEL_NAMES
    lines = [
        f"You are given sentences classified into two categories ({a} and {b}) using a hidden rule.",
        "Using only the examples below, predict the category for the final sentence and explain the rule.",
        "",
        "Respond in this exact format:",
        f"Prediction: <{a} or {b}>",
        "Explanation: <brief explanation of the rule>",
        "",
        "--- Examples ---",
    ]
    for sentence, label in zip(sentences, labels):
        lines.append(f'Sentence: "{sentence}" -> Category: {label_to_text(label)}')

    lines.extend([
        "",
        "--- Final Sentence ---",
        f'Sentence: "{query_sentence}" -> Category:',
    ])
    return "\n".join(lines)


def generate_episode(episode_id, rule_fn, positive_pool, negative_pool, num_examples):
    """Create one matched pair: a clean episode and its randomized-label twin."""
    used_sentences = set()

    # 1. Pick a balanced 50/50 split of True and False examples under the true rule
    half = num_examples // 2
    chosen_features = (
        [random.choice(positive_pool) for _ in range(half)]
        + [random.choice(negative_pool) for _ in range(num_examples - half)]
    )
    random.shuffle(chosen_features)

    # 2. Realize the support sentences and compute their true labels
    sentences = [make_unique_sentence(f, used_sentences) for f in chosen_features]
    clean_labels = [rule_fn(f) for f in chosen_features]

    # 3. Pick one balanced query sentence
    query_pool = positive_pool if random.random() < 0.5 else negative_pool
    query_features = random.choice(query_pool)
    query_sentence = make_unique_sentence(query_features, used_sentences)
    clean_query_label = rule_fn(query_features)

    # 4. Create the randomized twin using the EXACT same sentences but shuffled labels
    random_labels = clean_labels.copy()
    random.shuffle(random_labels)
    random_query_label = random.choice([True, False])

    # Sanity metric: how often the randomized labels still agree with the true rule (~0.50)
    rule_agreement = sum(a == b for a, b in zip(clean_labels, random_labels)) / num_examples

    return {
        "episode_id": episode_id,
        "rule_name": RULE_NAME,
        "query_sentence": query_sentence,
        "random_label_rule_agreement": round(rule_agreement, 3),
        "clean": {
            "prompt": format_prompt(sentences, clean_labels, query_sentence),
            "answer": label_to_text(clean_query_label),
        },
        "random": {
            "prompt": format_prompt(sentences, random_labels, query_sentence),
            "answer": label_to_text(random_query_label),
        },
    }


def main():
    random.seed(SEED)
    rule_fn = RULES[RULE_NAME]

    # Enumerate all 2^5 = 32 possible binary feature combinations
    all_combos = [
        dict(zip(FEATURE_NAMES, bits))
        for bits in product([False, True], repeat=len(FEATURE_NAMES))
    ]
    positive_pool = [f for f in all_combos if rule_fn(f)]
    negative_pool = [f for f in all_combos if not rule_fn(f)]

    episodes = [
        generate_episode(i, rule_fn, positive_pool, negative_pool, NUM_EXAMPLES)
        for i in range(NUM_EPISODES)
    ]

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(episodes, f, indent=2)

    avg_agreement = sum(ep["random_label_rule_agreement"] for ep in episodes) / len(episodes)
    print(f"Generated {len(episodes)} clean/random task pairs -> {OUTPUT_FILE}")
    print(f"Rule: {RULE_NAME} | Shots per prompt: {NUM_EXAMPLES}")
    print(f"Avg random-vs-true label agreement: {avg_agreement:.1%} (expected ~50%)")


if __name__ == "__main__":
    main()