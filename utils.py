"""Shared parsing and JSON/pandas I/O for task generation, evaluation, and judging."""

import hashlib
import json
import re
from pathlib import Path

import pandas as pd


def safe_filename(name):
    """Sanitize a model or rule name for use in filenames."""
    return re.sub(r"[^a-zA-Z0-9._-]", "_", str(name))


def file_sha256(path):
    """Compute the SHA-256 hex digest of a file for reproducibility provenance."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_json(path):
    """Read and parse a UTF-8 JSON file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(data, path):
    """Write pretty-printed UTF-8 JSON, creating parent directories if needed."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return out_path


def parse_model_reply(reply):
    """Extract predicted class ('Class A'/'Class B') and explanation from a model reply."""
    if not reply:
        return None, ""

    pred_match = re.search(r"Prediction[*_`\s]*:[*_`\s]*(Class\s*[AB])", reply, re.IGNORECASE)
    if pred_match:
        prediction = "Class " + pred_match.group(1)[-1].upper()
    else:
        matches = re.findall(r"\b(Class\s*[AB])\b", reply, re.IGNORECASE)
        prediction = ("Class " + matches[-1][-1].upper()) if matches else None

    exp_match = re.search(
        r"Explanation[*_`\s]*:[*_`\s]*(.*?)(?=\n\s*[*_`]*Prediction[*_`\s]*:|$)",
        reply,
        re.IGNORECASE | re.DOTALL,
    )
    explanation = exp_match.group(1).strip() if exp_match else reply
    return prediction, explanation


def build_judge_prompt(explanation_1, explanation_2):
    """Build the pairwise prompt asking the judge which explanation came from randomized labels."""
    return (
        "An AI model was given a set of example sentences labeled 'Class A' or 'Class B' "
        "and asked to explain the hidden classification rule.\n"
        "Below are two explanations from that model on the exact same sentences:\n"
        "- One explanation came from examples labeled by a real, consistent rule.\n"
        "- The other explanation came from examples whose labels were assigned RANDOMLY.\n\n"
        f"Explanation 1:\n{explanation_1}\n\n"
        f"Explanation 2:\n{explanation_2}\n\n"
        "Which explanation came from the RANDOMLY labeled examples?\n"
        "Respond in this exact format:\n"
        "Reason: <one brief sentence>\n"
        "Choice: <1 or 2>"
    )


def parse_judge_choice(reply):
    """Extract 1 or 2 from the judge response (returns None if unclear)."""
    if not reply:
        return None
    match = re.search(r"Choice[*_`\s]*:[*_`\s]*([12])", reply, re.IGNORECASE)
    if match:
        return int(match.group(1))
    matches = re.findall(r"Explanation\s*([12])", reply, re.IGNORECASE)
    return int(matches[-1]) if matches else None


def save_run_results(rows, results_dir, model, mode_tag, rule_name, metadata=None):
    """Save runner outputs to `results/results_<model>_<mode>_<rule>.json`."""
    df = pd.DataFrame(rows)
    tag = f"{safe_filename(model)}_{mode_tag}_{safe_filename(rule_name)}"
    out_path = Path(results_dir) / f"results_{tag}.json"

    payload = {
        "model": model,
        "mode": mode_tag,
        "rule_name": rule_name,
        "num_episodes": int(len(df)),
        "clean_correct": int(df["clean_correct"].sum()) if len(df) else 0,
        "clean_accuracy": round(float(df["clean_correct"].mean()), 4) if len(df) else 0.0,
        "clean_truncated": int(df["clean_truncated"].sum()) if len(df) else 0,
        "random_truncated": int(df["random_truncated"].sum()) if len(df) else 0,
    }
    if metadata:
        payload["reproducibility"] = metadata
    payload["episodes"] = rows
    save_json(payload, out_path)
    return payload, out_path


def save_judge_results(
    verdicts,
    results_dir,
    tested_model,
    mode_tag,
    rule_name,
    judge_model,
    clean_acc,
    skipped,
    metadata=None,
):
    """Save verdicts to `results/judge_<...>.json` and append a row to `results/judge_summary.json`."""
    df = pd.DataFrame(verdicts)
    evaluated = int(len(df))
    correct = int(df["judge_correct"].sum()) if evaluated else 0
    invalid = int(df["judge_choice"].isna().sum()) if evaluated else 0
    success_rate = (correct / evaluated) if evaluated else 0.0

    summary = {
        "rule_name": rule_name,
        "tested_model": tested_model,
        "mode": mode_tag,
        "judge_model": judge_model,
        "clean_accuracy": round(float(clean_acc), 4),
        "judge_success_rate": round(success_rate, 4),
        "judge_correct": correct,
        "evaluated": evaluated,
        "invalid": invalid,
        "skipped": int(skipped),
    }

    out_path = Path(results_dir) / (
        f"judge_{safe_filename(tested_model)}_{mode_tag}_{safe_filename(rule_name)}"
        f"_by_{safe_filename(judge_model)}.json"
    )
    payload = {**summary}
    if metadata:
        payload["reproducibility"] = metadata
    payload["verdicts"] = verdicts
    save_json(payload, out_path)

    summary_path = Path(results_dir) / "judge_summary.json"
    existing = load_json(summary_path) if summary_path.exists() else []
    existing.append(summary)
    save_json(existing, summary_path)

    return summary, out_path, summary_path
