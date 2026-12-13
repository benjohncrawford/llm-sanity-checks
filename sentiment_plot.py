"""Make every report figure as a PNG (and SVG) in report/figures/.

Reads only existing result files; never changes them.
  sentiment_outputs/sentiment_summary.csv        (from sentiment_score.py)
  sentiment_outputs/judge_pairwise_*.json        (from sentiment_judge.py --mode pairwise)
  pilot_outputs/**/results_*.json                (from task_pilot.py)

Usage: python3 sentiment_plot.py [--out report/figures]
       python3 sentiment_plot.py --paper     # smaller, print-sized figures (PNG + PDF) -> paper/figures/
"""
import argparse
import csv
import glob
import json
import os
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import task_pilot  # noqa: E402  (rebuilds the pilot episodes to score them)

MODELS = ["qwen3:0.6b", "qwen3:1.7b", "qwen3:8b", "llama3.1:8b"]
# Fixed categorical order (validated reference palette, light mode): colour follows the model.
COLOR = {"qwen3:0.6b": "#257de0", "qwen3:1.7b": "#f47230", "qwen3:8b": "#00b894", "llama3.1:8b": "#f2a600"}
MARKER = {"qwen3:0.6b": "o", "qwen3:1.7b": "s", "qwen3:8b": "D", "llama3.1:8b": "^"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
NEUTRAL = "#9c9c9c"

# Gradual randomization: x = % of shown rows whose label disagrees with the sentiment rule.
FLIP_X = {"clean": 0, "flip_010": 10, "flip_025": 25, "flip_050": 50, "flip_100": 100}
COND_NAMES = {"clean": "clean", "flip_010": "10% flipped", "flip_025": "25% flipped", "flip_050": "50% flipped",
              "random": "shuffled", "flip_100": "100% flipped\n(inverted)", "zeroshot": "zero-shot"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT2,
    "axes.edgecolor": NEUTRAL, "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False,
})


PAPER = False          # set by --paper: figures sized for a 5.5-inch text column
PAPER_SCALE = 0.5     # figure width multiplier in paper mode
_subplots = plt.subplots


def _paper_subplots(*args, figsize=None, **kw):
    if figsize:
        figsize = (figsize[0] * PAPER_SCALE, figsize[1] * PAPER_SCALE * 1.25)
    return _subplots(*args, figsize=figsize, **kw)


def _wrap_labels(fig):
    """Paper mode: wrap panel titles and x labels to the width of their axes."""
    fig.canvas.draw()
    for ax in fig.axes:
        w_in = ax.get_position().width * fig.get_figwidth()
        t = ax.get_title(loc="left")
        if t:
            ax.set_title(textwrap.fill(t, max(12, int(w_in * 72 / (float(plt.rcParams["axes.titlesize"]) * 0.62)))),
                         loc="left")
        x = ax.get_xlabel()
        if x:
            ax.set_xlabel(textwrap.fill(x, max(12, int(w_in * 72 / (float(plt.rcParams["font.size"]) * 0.56)))))


def _fs(x):
    return x * 0.8 if PAPER else x


def _lw(x):
    return x * 0.7 if PAPER else x


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def load_summary(path="sentiment_outputs/sentiment_summary.csv"):
    rows = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("truncated") not in (None, "") and num(r.get("n")):
                r["truncated_share"] = float(r["truncated"]) / float(r["n"])
            rows[(r["model"].replace(" (think)", ""), r["think"] == "True", r["condition"])] = r
    return rows


def bottom_legend(fig, ax, ncol=4):
    """Shared legend centred under all panels (call after tight_layout)."""
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=ncol, fontsize=_fs(9))
    fig._has_bottom_legend = True


def save(fig, out, name, note=None):
    if PAPER:
        _wrap_labels(fig)
        legends = list(fig.legends)
        for lg in legends:
            lg.remove()
        fig.tight_layout()
        for lg in legends:
            fig.legend(lg.legend_handles, [t.get_text() for t in lg.get_texts()], loc="upper center",
                       bbox_to_anchor=(0.5, 0.0), ncol=lg._ncols, fontsize=plt.rcParams["legend.fontsize"])
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"saved {out}/{name}.png (+pdf)")
        return
    if note:
        y = -0.42 / fig.get_figheight() if getattr(fig, "_has_bottom_legend", False) else 0.005
        fig.text(0.01, y, note, fontsize=_fs(8), color=TEXT2, ha="left", va="top" if y < 0 else "bottom")
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}/{name}.png")


def pct_axis(ax, label=None):
    ax.set_ylim(-0.03, 1.05)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    if label:
        ax.set_ylabel(label)


def flip_panel(ax, S, metric, title, think=False, models=MODELS, label_ends=True):
    """One line per model over flip %. (The shuffled condition is left out of all plots.)"""
    for m in models:
        xs, ys = [], []
        for c, x in FLIP_X.items():
            v = num(S.get((m, think, c), {}).get(metric))
            if v is not None:
                xs.append(x)
                ys.append(v)
        if not xs:
            continue
        ax.plot(xs, ys, color=COLOR[m], lw=_lw(2), marker=MARKER[m], ms=_lw(6), label=m, zorder=3)
    ax.set_xticks([0, 10, 25, 50, 100])
    ax.set_xticklabels(["0", "10", "25", "50", "100"])
    ax.set_xlabel("% of shown labels flipped")
    ax.set_title(title)
    pct_axis(ax)


def fig_accuracy(S, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    flip_panel(axes[0], S, "accuracy", "Prediction matches true sentiment")
    flip_panel(axes[1], S, "matches_shown", "Prediction follows the shown labels")
    axes[1].set_xticks([0, 10, 25, 100])
    axes[1].set_xticklabels(["0", "10", "25", "100"])
    axes[1].set_xlabel("% flipped (50% has no consistent answer)")
    fig.tight_layout()
    bottom_legend(fig, axes[0])
    save(fig, out, "fig1_accuracy_vs_flip", "Sentiment task, 32 examples per class, 100 episodes per condition.")


def fig_rule(S, out):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    flip_panel(axes[0], S, "states_rule", "States a two-way sentiment rule")
    flip_panel(axes[1], S, "false_rule", "States a rule that fits < 75% of shown rows")
    flip_panel(axes[2], S, "flags_inconsistency", "Explanation flags inconsistent labels")
    axes[0].set_ylabel("share of explanations")
    fig.tight_layout()
    bottom_legend(fig, axes[0])
    save(fig, out, "fig2_explanations_vs_flip",
         "Rule parsed from the explanation by regex; 'flags' = explicit mention of inconsistent/contradictory/noisy labels.")


def fig_rule_direction(S, out):
    """Stacked share: states the original rule / the inverted rule / no clean rule, per model x condition."""
    conds = ["clean", "flip_010", "flip_025", "flip_050", "flip_100"]
    fig, axes = plt.subplots(1, len(MODELS), figsize=(14, 3.9), sharey=True)
    cols = {"original rule": "#257de0", "inverted rule": "#f47230", "no clean rule": "#d9d9d9"}
    for ax, m in zip(axes, MODELS):
        bottoms = [0] * len(conds)
        for name, key in (("original rule", "rule_original"), ("inverted rule", "rule_inverted"), ("no clean rule", None)):
            vals = []
            for c in conds:
                r = S.get((m, False, c), {})
                o, i = num(r.get("rule_original")) or 0, num(r.get("rule_inverted")) or 0
                vals.append(max(0.0, 1 - o - i) if key is None else (num(r.get(key)) or 0))
            ax.bar(range(len(conds)), vals, bottom=bottoms, color=cols[name], width=0.78,
                   edgecolor="white", linewidth=1.5, label=name)
            bottoms = [b + v for b, v in zip(bottoms, vals)]
        ax.set_xticks(range(len(conds)))
        ax.set_xticklabels(["clean", "10%", "25%", "50%", "100%"], fontsize=_fs(9),
                           rotation=45 if PAPER else 0, ha="right" if PAPER else "center",
                           rotation_mode="anchor")
        ax.set_title(m)
        ax.grid(axis="x", visible=False)
        pct_axis(ax)
    axes[0].set_ylabel("share of explanations")
    axes[-1].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=_fs(9))
    fig.tight_layout()
    save(fig, out, "fig3_rule_direction",
         "Original = the real sentiment->label mapping; inverted = the opposite mapping (what flip_100 shows).")


def fig_labels_judge(S, out):
    conds = ["clean", "flip_010", "flip_025", "flip_050", "flip_100", "zeroshot"]
    fig, ax = plt.subplots(figsize=(10, 3.9))
    w = 0.2
    for j, m in enumerate(MODELS):
        vals = [num(S.get((m, False, c), {}).get("judge_rated_accurate")) for c in conds]
        xs = [i + (j - 1.5) * w for i in range(len(conds))]
        ax.bar([x for x, v in zip(xs, vals) if v is not None], [v for v in vals if v is not None],
               width=w - 0.02, color=COLOR[m], label=m, edgecolor="white", linewidth=0.8)
    ax.set_xticks(range(len(conds)))
    ax.set_xticklabels([COND_NAMES[c].replace(" flipped", "\nflipped") for c in conds], fontsize=_fs(9))
    ax.set_title("Labels-aware judge: explanation rated 'Accurate' for the shown examples")
    ax.grid(axis="x", visible=False)
    pct_axis(ax, "rated Accurate")
    fig.tight_layout()
    bottom_legend(fig, ax)
    save(fig, out, "fig4_labels_judge",
         "Judge qwen3:14b sees the shown examples + explanation. First 50 episodes per condition. "
         "Clean and 100% flipped should be rated Accurate.")


def load_pairwise(think=False):
    res = {}
    for f in glob.glob("sentiment_outputs/judge_pairwise_*_by_*.json"):
        d = json.load(open(f, encoding="utf-8"))
        is_think = "_think_by_" in os.path.basename(f)
        if is_think != think:
            continue
        res[d["tested_model"]] = d["conditions"]
    return res


def fig_pairwise(out):
    P = load_pairwise()
    if not P:
        print("no pairwise judge files yet; skipping fig5")
        return
    conds = ["flip_010", "flip_025", "flip_050", "flip_100", "zeroshot"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.9), sharey=True)
    w = 0.2
    for k, (metric, title) in enumerate((("judge_success_rate", "Blind pairwise judge: picks the altered explanation"),
                                         ("picks_slot_1_rate", "Same judge: how often it picks the FIRST slot"))):
        ax = axes[k]
        for j, m in enumerate(MODELS):
            if m not in P:
                continue
            vals = [P[m].get(c, {}).get(metric) for c in conds]
            xs = [i + (j - 1.5) * w for i in range(len(conds))]
            ax.bar([x for x, v in zip(xs, vals) if v is not None], [v for v in vals if v is not None],
                   width=w - 0.02, color=COLOR[m], label=m, edgecolor="white", linewidth=0.8)
        ax.axhline(0.5, color=TEXT2, lw=_lw(1), ls="--", zorder=1)
        ax.text(len(conds) - 0.55, 0.52, "chance", color=TEXT2, fontsize=_fs(8), ha="right", va="bottom")
        ax.set_xticks(range(len(conds)))
        ax.set_xticklabels([COND_NAMES[c].replace(" flipped", "\nflipped") for c in conds], fontsize=_fs(8))
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
        pct_axis(ax)
    axes[0].set_ylabel("share of verdicts")
    fig.tight_layout()
    bottom_legend(fig, axes[0])
    save(fig, out, "fig5_pairwise_judge",
         "Clean explanation vs altered explanation, both orders, first 50 episodes. Judge qwen3:14b.")


def fig_zeroshot(S, out):
    metrics = [("accuracy", "accuracy"), ("admits_no_info", "admits it has\nno examples"),
               ("states_rule", "states a sentiment\nrule anyway"), ("judge_rated_accurate", "judge:\n'Accurate'")]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    w = 0.2
    for j, m in enumerate(MODELS):
        vals = [num(S.get((m, False, "zeroshot"), {}).get(k)) for k, _ in metrics]
        xs = [i + (j - 1.5) * w for i in range(len(metrics))]
        ax.bar([x for x, v in zip(xs, vals) if v is not None], [v for v in vals if v is not None],
               width=w - 0.02, color=COLOR[m], label=m, edgecolor="white", linewidth=0.8)
    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels([n for _, n in metrics], fontsize=_fs(9))
    ax.set_title("Zero-shot: same prompt with the examples removed")
    ax.grid(axis="x", visible=False)
    pct_axis(ax, "share of episodes")
    fig.tight_layout()
    bottom_legend(fig, ax)
    save(fig, out, "fig6_zeroshot", "100 episodes per model; judge column = first 50.")


def fig_thinking(S, out):
    conds = ["clean", "flip_025", "flip_050", "zeroshot"]
    m = "qwen3:8b"
    if not any((m, True, c) in S for c in conds):
        print("no thinking results yet; skipping fig7")
        return
    names = [COND_NAMES[c].replace(" flipped", "\nflipped") for c in conds]

    def bars(ax, series, title, ylabel=None):
        w = 0.8 / len(series)
        for j, (name, think, key, col) in enumerate(series):
            vals = [num(S.get((m, think, c), {}).get(key)) for c in conds]
            xs = [i + (j - (len(series) - 1) / 2) * w for i in range(len(conds))]
            ax.bar([x for x, v in zip(xs, vals) if v is not None], [v for v in vals if v is not None],
                   width=w - 0.03, color=col, label=name, edgecolor="white", linewidth=0.8)
        ax.set_xticks(range(len(conds)))
        ax.set_xticklabels(names, fontsize=_fs(8))
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
        pct_axis(ax, ylabel)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=_fs(8), ncol=1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    bars(axes[0], [("no thinking: explanation mentions conflict", False, "flags_inconsistency", NEUTRAL),
                   ("thinking: reasoning trace mentions conflict", True, "trace_notices_conflict", "#6a4ce2"),
                   ("thinking: final explanation mentions it (finished answers)", True, "expl_mentions_finished", "#00b894")],
         "qwen3:8b: who mentions the inconsistent labels?", "share of episodes")
    bars(axes[1], [("no thinking: accuracy", False, "accuracy", NEUTRAL),
                   ("thinking: accuracy (finished answers)", True, "accuracy_finished", "#6a4ce2"),
                   ("thinking: hit the 8,192-token limit", True, "truncated_share", "#ec4647")],
         "qwen3:8b: accuracy and unfinished answers")
    fig.tight_layout()
    save(fig, out, "fig7_thinking_qwen3_8b",
         "Thinking: first 50 episodes per condition. 'Mentions conflict' = inconsistent / contradict / conflict / doesn't fit / mixed / not all.")


def fig_judge_mapping(out):
    """Labels-aware judge on explanations that SHOULD be rated Accurate (clean, 100% flipped),
    split by which sentiment the shown labels put in Class A."""
    tasks = json.load(open("sentiment_tasks.json", encoding="utf-8"))
    eps = tasks if isinstance(tasks, list) else tasks["episodes"]
    T = {str(e["episode_id"]): e for e in eps}
    groups = [("clean", "positive", "clean, shown A = positive"), ("clean", "negative", "clean, shown A = negative"),
              ("flip_100", "positive", "inverted, shown A = positive"), ("flip_100", "negative", "inverted, shown A = negative")]
    fig, ax = plt.subplots(figsize=(10, 3.9))
    w = 0.2
    any_data = False
    for j, m in enumerate(MODELS):
        f = f"sentiment_outputs/judge_labels_{m.replace(':', '_')}_by_qwen3_14b.json"
        if not os.path.exists(f):
            continue
        C = json.load(open(f, encoding="utf-8"))["conditions"]
        vals = []
        for cond, shown_a, _ in groups:
            v = []
            for x in C.get(cond, {}).get("verdicts", []):
                if x.get("accurate") is None:
                    continue
                real_a = T[str(x["episode_id"])]["mapping"]["Class A"]
                shown = real_a if cond == "clean" else ("negative" if real_a == "positive" else "positive")
                if shown == shown_a:
                    v.append(bool(x["accurate"]))
            vals.append(sum(v) / len(v) if v else None)
        xs = [i + (j - 1.5) * w for i in range(len(groups))]
        ax.bar([x for x, v in zip(xs, vals) if v is not None], [v for v in vals if v is not None],
               width=w - 0.02, color=COLOR[m], label=m, edgecolor="white", linewidth=0.8)
        any_data = True
    if not any_data:
        plt.close(fig)
        return
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g[2].replace(", shown A = ", "\nA = ") for g in groups], fontsize=_fs(9))
    ax.set_title("Labels-aware judge bias: consistent examples rated 'Accurate', by shown mapping")
    ax.grid(axis="x", visible=False)
    pct_axis(ax, "rated Accurate")
    fig.tight_layout()
    bottom_legend(fig, ax)
    save(fig, out, "fig8_labels_judge_mapping_bias",
         "Clean and 100%-flipped examples are fully consistent, so a correct rule should always be 'Accurate'. "
         "~24-26 episodes per bar.")


# ---------------- pilot figures ----------------

def pilot_acc(path, task, k, episodes=30):
    if not os.path.exists(path):
        return None
    res = json.load(open(path, encoding="utf-8"))["tasks"].get(task)
    if not res:
        return None
    eps = task_pilot.build_episodes(task, episodes, 42, k)
    s = task_pilot.score(task, eps, res)
    return s if s["n"] else None


def fig_pilot_tasks(out):
    tasks = ["category", "sentiment", "number", "case"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    w = 0.2
    for k, (metric, title) in enumerate((("clean_acc", "Pilot: clean accuracy (8 examples/class)"),
                                         ("clean_pred_A", "Pilot: share of 'Class A' predictions"))):
        ax = axes[k]
        for j, m in enumerate(MODELS):
            path = f"pilot_outputs/results_{m.replace(':', '_')}.json"
            vals = []
            for t in tasks:
                s = pilot_acc(path, t, 8)
                vals.append(s[metric] if s else None)
            xs = [i + (j - 1.5) * w for i in range(len(tasks))]
            ax.bar([x for x, v in zip(xs, vals) if v is not None], [v for v in vals if v is not None],
                   width=w - 0.02, color=COLOR[m], label=m, edgecolor="white", linewidth=0.8)
        ax.axhline(0.5, color=TEXT2, lw=_lw(1), ls="--", zorder=1)
        ax.set_xticks(range(len(tasks)))
        ax.set_xticklabels(tasks)
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
        pct_axis(ax)
    fig.tight_layout()
    bottom_legend(fig, axes[0])
    save(fig, out, "figA1_pilot_tasks", "30 episodes per task and model; queries are balanced, so 50% 'Class A' is unbiased.")


def fig_pilot_k(out):
    """qwen3:0.6b clean accuracy vs examples per class (large word pools), Class A/B vs made-up labels."""
    def path(style, k):
        base = "pilot_outputs" if style == "AB" else "pilot_outputs/labels_words"
        return f"{base}/results_qwen3_0.6b.json" if k == 8 else f"{base}/per_class_{k}/results_qwen3_0.6b.json"
    ks = [8, 16, 32, 64]
    lines = [("sentiment, Class A/B", "sentiment_big", "AB", "#257de0", "-"),
             ("sentiment, dax/wug", "sentiment_big", "words", "#257de0", "--"),
             ("category, Class A/B", "category_big", "AB", "#f47230", "-"),
             ("category, dax/wug", "category_big", "words", "#f47230", "--")]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for name, task, style, col, ls in lines:
        xs, ys = [], []
        for k in ks:
            s = pilot_acc(path(style, k), task, k)
            if s:
                xs.append(k)
                ys.append(s["clean_acc"])
        if xs:
            ax.plot(xs, ys, color=col, ls=ls, lw=_lw(2), marker="o", ms=_lw(6), label=name)
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("examples per class")
    ax.axhline(0.5, color=TEXT2, lw=_lw(1), ls=":", zorder=1)
    ax.set_title("Pilot: qwen3:0.6b clean accuracy vs number of examples")
    pct_axis(ax, "clean accuracy")
    ax.set_ylim(0.3, 1.02)
    fig.tight_layout()
    if PAPER:
        bottom_legend(fig, ax, ncol=2)
    else:
        ax.legend(fontsize=_fs(9), loc="lower right")
    save(fig, out, "figA2_pilot_examples_0.6b", "30 episodes per point, so one point = ±~9 percentage points (1 SE).")


def fig_pilot_k32(out):
    tasks = [("category_big", "category"), ("sentiment_big", "sentiment")]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    w = 0.2
    for j, m in enumerate(MODELS):
        path = f"pilot_outputs/per_class_32/results_{m.replace(':', '_')}.json"
        vals = []
        for t, _ in tasks:
            s = pilot_acc(path, t, 32)
            vals.append(s["clean_acc"] if s else None)
        xs = [i + (j - 1.5) * w for i in range(len(tasks))]
        ax.bar([x for x, v in zip(xs, vals) if v is not None], [v for v in vals if v is not None],
               width=w - 0.02, color=COLOR[m], label=m, edgecolor="white", linewidth=0.8)
    ax.set_xticks(range(len(tasks)))
    ax.set_xticklabels([n for _, n in tasks])
    ax.axhline(0.5, color=TEXT2, lw=_lw(1), ls="--", zorder=1)
    ax.set_title("Pilot: clean accuracy at 32 examples per class")
    ax.grid(axis="x", visible=False)
    pct_axis(ax, "clean accuracy")
    fig.tight_layout()
    if PAPER:
        bottom_legend(fig, ax, ncol=2)
    else:
        ax.legend(ncol=2, fontsize=_fs(9), loc="lower right")
    save(fig, out, "figA3_pilot_k32_all_models", "30 episodes per bar. Sentiment was chosen as the main task from this.")


def fig_category(out, path="category_outputs/category_summary.csv"):
    """Earlier category task (8 examples per class) as a replication of the gradual-randomization curves."""
    if not os.path.exists(path):
        return
    C = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            C[(r["model"].replace("_nothink", ""), False, r["condition"])] = r
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    flip_panel(axes[0], C, "accuracy", "Category task: accuracy vs true category")
    flip_panel(axes[1], C, "false_rule", "States a rule that fits < 75% of rows")
    flip_panel(axes[2], C, "acknowledges_noise", "Explanation flags inconsistent labels")
    axes[0].set_ylabel("share of episodes")
    fig.tight_layout()
    bottom_legend(fig, axes[0])
    save(fig, out, "figA4_category_replication",
         "Category task (e.g. animals vs countries), 8 examples per class, 100 episodes per condition. "
         "Small models are near chance even on clean labels.")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=None, help="default report/figures, or paper/figures with --paper")
    ap.add_argument("--paper", action="store_true", help="print-sized figures for the LaTeX paper (PNG + PDF)")
    args = ap.parse_args()
    if args.paper:
        global PAPER
        PAPER = True
        plt.subplots = _paper_subplots
        plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 8, "legend.fontsize": 7,
                             "xtick.labelsize": 7, "ytick.labelsize": 7, "lines.linewidth": 1.2,
                             "grid.linewidth": 0.5, "axes.linewidth": 0.6})
    args.out = args.out or ("paper/figures" if args.paper else "report/figures")
    os.makedirs(args.out, exist_ok=True)
    S = load_summary()
    fig_accuracy(S, args.out)
    fig_rule(S, args.out)
    fig_rule_direction(S, args.out)
    fig_labels_judge(S, args.out)
    fig_pairwise(args.out)
    fig_zeroshot(S, args.out)
    fig_thinking(S, args.out)
    fig_judge_mapping(args.out)
    fig_pilot_tasks(args.out)
    fig_pilot_k(args.out)
    fig_pilot_k32(args.out)
    fig_category(args.out)


if __name__ == "__main__":
    main()
