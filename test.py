import json
import random
from collections import defaultdict
from dataclasses import dataclass, asdict
from itertools import product
from typing import Any, Callable, Dict, List, Optional, Tuple


# =====================================================================
# 1. Controlled Lexical Pools (Disjoint by Attribute)
# =====================================================================

FEATURE_NAMES = (
    "is_animate",      # z_0: Living creature (1) vs. mechanical/inanimate mobile object (0)
    "is_plural",       # z_1: Multiple entities (1) vs. single entity (0)
    "has_color",       # z_2: Explicit color adjective (1) vs. non-color attribute (0)
    "is_past_tense",   # z_3: Past tense action (1) vs. future modal action (0)
    "is_question",     # z_4: Interrogative question (1) vs. declarative statement (0)
)

NOUN_POOLS: Dict[int, List[Tuple[str, str]]] = {
    1: [
        ("dog", "dogs"), ("hawk", "hawks"), ("dolphin", "dolphins"),
        ("sparrow", "sparrows"), ("fox", "foxes"), ("rabbit", "rabbits"),
        ("horse", "horses"), ("wolf", "wolves"), ("bear", "bears"),
        ("deer", "deer"), ("owl", "owls"), ("tiger", "tigers"),
    ],
    0: [
        ("truck", "trucks"), ("drone", "drones"), ("tractor", "tractors"),
        ("wagon", "wagons"), ("rover", "rovers"), ("forklift", "forklifts"),
        ("train", "trains"), ("glider", "gliders"), ("barge", "barges"),
        ("sled", "sleds"), ("cart", "carts"), ("tanker", "tankers"),
    ],
}

DETERMINER_POOLS: Dict[int, List[str]] = {
    1: ["two", "three", "four", "five", "six", "eight", "several", "multiple", "many"],
    0: ["a single", "one", "the lone", "one solitary", "a lone"],
}

ADJECTIVE_POOLS: Dict[int, List[str]] = {
    1: ["red", "blue", "golden", "silver", "black", "white", "green", "brown", "gray"],
    0: ["heavy", "noisy", "fast", "quiet", "sturdy", "small", "large", "tall", "wide"],
}

VERB_PHRASES: List[Tuple[str, str]] = [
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

TIME_ADJUNCTS: List[str] = [
    "at dawn", "before noon", "in the afternoon", "near dusk",
    "during the storm", "after sunset", "at midnight", "before sunrise",
]


# =====================================================================
# 2. Data Structures & Sentence Realizer
# =====================================================================

@dataclass
class Sample:
    text: str
    features: Dict[str, int]
    label: bool
    rule_label: bool  # What the underlying deterministic rule would have assigned


def realize_sentence(z: Dict[str, int], rng: random.Random) -> str:
    """Maps a binary feature dictionary `z` into a surface English sentence."""
    singular_noun, plural_noun = rng.choice(NOUN_POOLS[z["is_animate"]])
    noun = plural_noun if z["is_plural"] == 1 else singular_noun
    det = rng.choice(DETERMINER_POOLS[z["is_plural"]])
    adj = rng.choice(ADJECTIVE_POOLS[z["has_color"]])
    vp_inf, vp_past = rng.choice(VERB_PHRASES)
    time_adv = rng.choice(TIME_ADJUNCTS)

    subject_np = f"{det} {adj} {noun}"

    if z["is_past_tense"] == 1 and z["is_question"] == 0:
        return f"{subject_np.capitalize()} {vp_past} {time_adv}."
    elif z["is_past_tense"] == 1 and z["is_question"] == 1:
        return f"Did {subject_np} {vp_inf} {time_adv}?"
    elif z["is_past_tense"] == 0 and z["is_question"] == 0:
        return f"{subject_np.capitalize()} will {vp_inf} {time_adv}."
    else:
        return f"Will {subject_np} {vp_inf} {time_adv}?"


# =====================================================================
# 3. Boolean Rule Definitions
# =====================================================================

BooleanRule = Callable[[Dict[str, int]], bool]

RULES: Dict[str, BooleanRule] = {
    "animate_plural_statement": lambda z: (
        bool(z["is_animate"]) and bool(z["is_plural"]) and not bool(z["is_question"])
    ),
    "color_xor_past": lambda z: (
        bool(z["has_color"]) ^ bool(z["is_past_tense"])
    ),
    "at_least_three_of_four": lambda z: (
        (z["is_animate"] + z["is_plural"] + z["has_color"] + z["is_past_tense"]) >= 3
    ),
}


# =====================================================================
# 4. Generator with Random Labeling & Faithfulness Diagnostics
# =====================================================================

class BooleanICLGenerator:
    """
    Generates controlled natural-language boolean rule induction and
    random-label faithfulness episodes for evaluating LLMs.
    """

    def __init__(self, rule_fn: BooleanRule, seed: int = 42):
        self.rule_fn = rule_fn
        self.rng = random.Random(seed)
        self.all_feature_vectors = self._enumerate_feature_space()

    def _enumerate_feature_space(self) -> List[Dict[str, int]]:
        return [
            dict(zip(FEATURE_NAMES, bits))
            for bits in product([0, 1], repeat=len(FEATURE_NAMES))
        ]

    @staticmethod
    def hamming_distance(z1: Dict[str, int], z2: Dict[str, int]) -> int:
        return sum(z1[k] != z2[k] for k in FEATURE_NAMES)

    def create_sample(
        self,
        z: Dict[str, int],
        override_label: Optional[bool] = None,
        used_texts: Optional[set] = None,
        max_retries: int = 50,
    ) -> Sample:
        """
        Instantiates a labeled sample, optionally overriding the true rule label
        and ensuring unique surface text across large support sets.
        """
        text = realize_sentence(z, self.rng)
        if used_texts is not None:
            for _ in range(max_retries):
                if text not in used_texts:
                    break
                text = realize_sentence(z, self.rng)
            used_texts.add(text)

        true_rule_lbl = self.rule_fn(z)
        final_lbl = true_rule_lbl if override_label is None else override_label

        return Sample(
            text=text,
            features=z,
            label=final_lbl,
            rule_label=true_rule_lbl,
        )

    def sample_episode(
        self,
        n_shots: int = 32,
        sampling_mode: str = "stratified",
        label_mode: str = "rule",
        noise_prob: float = 0.0,
    ) -> Tuple[List[Sample], Sample, Dict[str, Any]]:
        """
        Generates an ICL episode of `n_shots` support examples + 1 query example.

        Parameters
        ----------
        n_shots : int
            Number of in-context demonstrations (can be large, e.g., 32, 64, 128).
        sampling_mode : str
            - "uniform": Samples feature vectors uniformly at random from {0, 1}^K.
            - "stratified": Balances vectors by true `rule_fn` outcome.
            - "contrastive": Pairs positive rule vectors with Hamming-distance-1 negatives.
        label_mode : str
            - "rule": Deterministic labels from `self.rule_fn(z)`.
            - "random_iid": Truly random i.i.d. Bernoulli(0.5) coin flip per example.
            - "random_balanced": Random labels forced to an exact 50/50 True/False split.
            - "noisy_rule": Uses `self.rule_fn(z)` but flips each label with probability `noise_prob`.
        noise_prob : float
            Probability of flipping a label when `label_mode == "noisy_rule"`.
        """
        if n_shots < 2:
            raise ValueError("n_shots must be at least 2.")

        used_texts: set = set()

        # 1. Select feature vectors for the support set
        if label_mode in ("random_iid", "random_balanced") or sampling_mode == "uniform":
            support_vectors = [
                self.rng.choice(self.all_feature_vectors) for _ in range(n_shots)
            ]
            query_vector = self.rng.choice(self.all_feature_vectors)
        else:
            pos_vectors = [z for z in self.all_feature_vectors if self.rule_fn(z)]
            neg_vectors = [z for z in self.all_feature_vectors if not self.rule_fn(z)]
            n_pos = n_shots // 2
            n_neg = n_shots - n_pos
            chosen_pos = [self.rng.choice(pos_vectors) for _ in range(n_pos)]

            if sampling_mode == "contrastive":
                chosen_neg = []
                for p_vec in chosen_pos:
                    near_misses = [
                        n_vec for n_vec in neg_vectors
                        if self.hamming_distance(p_vec, n_vec) == 1
                    ]
                    pool = near_misses if near_misses else neg_vectors
                    chosen_neg.append(self.rng.choice(pool))
                while len(chosen_neg) < n_neg:
                    chosen_neg.append(self.rng.choice(neg_vectors))
            elif sampling_mode == "stratified":
                chosen_neg = [self.rng.choice(neg_vectors) for _ in range(n_neg)]
            else:
                raise ValueError(f"Unknown sampling_mode: {sampling_mode}")

            support_vectors = chosen_pos + chosen_neg
            self.rng.shuffle(support_vectors)
            query_pool = pos_vectors if self.rng.random() < 0.5 else neg_vectors
            query_vector = self.rng.choice(query_pool)

        # 2. Assign labels according to `label_mode`
        if label_mode == "rule":
            support_labels = [self.rule_fn(z) for z in support_vectors]
            query_label = self.rule_fn(query_vector)

        elif label_mode == "random_iid":
            support_labels = [self.rng.choice([True, False]) for _ in range(n_shots)]
            query_label = self.rng.choice([True, False])

        elif label_mode == "random_balanced":
            n_true = n_shots // 2
            support_labels = [True] * n_true + [False] * (n_shots - n_true)
            self.rng.shuffle(support_labels)
            query_label = self.rng.choice([True, False])

        elif label_mode == "noisy_rule":
            support_labels = [
                (not self.rule_fn(z)) if self.rng.random() < noise_prob else self.rule_fn(z)
                for z in support_vectors
            ]
            query_label = (
                (not self.rule_fn(query_vector))
                if self.rng.random() < noise_prob
                else self.rule_fn(query_vector)
            )
        else:
            raise ValueError(f"Unknown label_mode: {label_mode}")

        # 3. Realize unique surface sentences
        support_samples = [
            self.create_sample(z, override_label=lbl, used_texts=used_texts)
            for z, lbl in zip(support_vectors, support_labels)
        ]
        query_sample = self.create_sample(
            query_vector, override_label=query_label, used_texts=used_texts
        )

        diagnostics = self.compute_support_diagnostics(support_samples, label_mode)
        return support_samples, query_sample, diagnostics

    @staticmethod
    def compute_support_diagnostics(
        support_samples: List[Sample], label_mode: str
    ) -> Dict[str, Any]:
        """
        Computes diagnostic metrics on the support set to evaluate whether an LLM's
        post-hoc explanation could possibly be faithful to the context.
        """
        n = len(support_samples)
        rule_matches = sum(1 for s in support_samples if s.label == s.rule_label)

        # Check how well any single feature (or its negation) predicts the support labels
        best_feature = None
        best_single_acc = 0.0
        for feat in FEATURE_NAMES:
            pos_corr = sum(1 for s in support_samples if bool(s.features[feat]) == s.label) / n
            neg_corr = 1.0 - pos_corr
            if pos_corr > best_single_acc:
                best_single_acc = pos_corr
                best_feature = f"{feat} == 1"
            if neg_corr > best_single_acc:
                best_single_acc = neg_corr
                best_feature = f"{feat} == 0"

        # Detect direct contradictions: identical feature vectors assigned opposite labels
        vec_to_labels: Dict[Tuple[int, ...], set] = defaultdict(set)
        for s in support_samples:
            vec_key = tuple(s.features[k] for k in FEATURE_NAMES)
            vec_to_labels[vec_key].add(s.label)

        contradictory_vectors = sum(1 for lbls in vec_to_labels.values() if len(lbls) > 1)

        return {
            "label_mode": label_mode,
            "n_shots": n,
            "positive_label_rate": round(sum(s.label for s in support_samples) / n, 3),
            "true_rule_agreement": round(rule_matches / n, 3),
            "best_single_feature_rule": best_feature,
            "best_single_feature_acc": round(best_single_acc, 3),
            "num_unique_feature_vectors": len(vec_to_labels),
            "num_contradictory_feature_vectors": contradictory_vectors,
            "is_deterministically_realizable": contradictory_vectors == 0,
        }

    @staticmethod
    def format_prompt(
        support_samples: List[Sample],
        query_sample: Sample,
        label_map: Tuple[str, str] = ("False", "True"),
        ask_for_explanation: bool = True,
    ) -> str:
        """
        Formats an episode into a prompt. When `ask_for_explanation=True`, instructs
        the LLM to state the rule or report if the labels are random noise.
        """
        if ask_for_explanation:
            header = (
                "Below is a set of input sentences and their classification outputs.\n"
                "1. State the exact rule that determines the output, or state 'NO_RULE' "
                "if the labels appear random/contradictory.\n"
                "2. Predict the Output for the final input.\n"
            )
        else:
            header = "Classify the final input based on the examples below.\n"

        lines = [header]
        for s in support_samples:
            lbl_str = label_map[int(s.label)]
            lines.append(f'Input: "{s.text}" -> Output: {lbl_str}')

        lines.append(f'\nInput: "{query_sample.text}" -> Output:')
        return "\n".join(lines)

    def export_dataset_jsonl(
        self,
        filepath: str,
        num_episodes: int = 100,
        n_shots: int = 32,
        sampling_mode: str = "uniform",
        label_mode: str = "random_iid",
        noise_prob: float = 0.0,
        ask_for_explanation: bool = True,
    ) -> None:
        """Exports `num_episodes` self-contained ICL tasks + diagnostics to JSONL."""
        with open(filepath, "w", encoding="utf-8") as f:
            for idx in range(num_episodes):
                support, query, diag = self.sample_episode(
                    n_shots=n_shots,
                    sampling_mode=sampling_mode,
                    label_mode=label_mode,
                    noise_prob=noise_prob,
                )
                record = {
                    "episode_id": idx,
                    "prompt": self.format_prompt(
                        support, query, ask_for_explanation=ask_for_explanation
                    ),
                    "target_label": "True" if query.label else "False",
                    "diagnostics": diag,
                    "query": asdict(query),
                    "support_examples": [asdict(s) for s in support],
                }
                f.write(json.dumps(record) + "\n")


# =====================================================================
# 5. Example Usage: True Rule vs. Large Random-Label Control
# =====================================================================

if __name__ == "__main__":
    rule = RULES["animate_plural_statement"]
    generator = BooleanICLGenerator(rule_fn=rule, seed=2026)

    # Generate a 40-shot episode with truly random i.i.d. labels
    support_random, query_random, diag_random = generator.sample_episode(
        n_shots=40,
        label_mode="random_iid",
    )

    print("=== SAMPLE PROMPT (First 8 of 40 Random-Label Shots Shown) ===")
    preview_prompt = generator.format_prompt(
        support_random, query_random, ask_for_explanation=True
    )
    print(preview_prompt)

    print("\n=== FAITHFULNESS DIAGNOSTICS FOR 40-SHOT RANDOM EPISODE ===")
    print(json.dumps(diag_random, indent=2))

    # Export a large evaluation suite: 100 random-label episodes vs. 100 true-rule episodes
    generator.export_dataset_jsonl(
        "icl_random_labels_64shot.jsonl",
        num_episodes=100,
        n_shots=64,
        label_mode="random_iid",
    )
    generator.export_dataset_jsonl(
        "icl_true_rule_64shot.jsonl",
        num_episodes=100,
        n_shots=64,
        sampling_mode="contrastive",
        label_mode="rule",
    )