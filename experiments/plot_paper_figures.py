"""Draw the three data figures of the IEEE paper and print the numbers behind them.

    python experiments/plot_paper_figures.py

Writes to paper/figures/:
    fig_verifiers.pdf   recall / false-rejection rate / precision per verifier
    fig_cost.pdf        accuracy against external tokens per question
    fig_latency.pdf     where the seconds of one question go

Everything is recomputed from outputs/predictions/ and reports/, so a figure
cannot drift from the data. The branch counts printed at the end are the ones
in the data-flow figure (paper/figures/fig_flow.tex), which is drawn by hand.

In the diagrams and the latency chart, blue is work done on the device and orange
is the external supervisor. The other two charts compare things that are neither,
so the cost chart uses its own pair of hues.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from thesis_pipeline.gate import disagreement_score, majority_answer
from thesis_pipeline.gsm8k import answers_match, extract_final_answer
from thesis_pipeline.io_utils import read_jsonl

PRED = REPO / "outputs" / "predictions"
OUT = REPO / "paper" / "figures"
BEST = "15_pipeline_qwen9b_BEST_RESULT.jsonl"

BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
PALE_BLUE = "#a9cdf5"
INK, MUTED, GRID = "#191919", "#5f5f5f", "#e3e3e3"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.edgecolor": MUTED,
    "axes.linewidth": 0.6,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "pdf.fonttype": 42,
})


def load(name: str) -> dict[int, dict]:
    return {int(row["id"]): row for row in read_jsonl(PRED / name)}


def final(row: dict) -> str | None:
    return row.get("pred_final_answer") or extract_final_answer(row.get("prediction"))


def clean(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(width=0.6, length=2.5)
    ax.set_axisbelow(True)


def save(fig, name: str) -> None:
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"wrote paper/figures/{name}.pdf")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a proportion; behaves at n=12, where the normal one does not."""
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def judge_counts(name: str) -> tuple[int, int, int, int]:
    """(errors rejected, errors, correct rejected, correct) for a verdict-only pass."""
    rows = load(name).values()
    wrong = [r for r in rows if not r["attempts"][0]["exact_correct"]]
    right = [r for r in rows if r["attempts"][0]["exact_correct"]]
    rejected = lambda group: sum(not r["attempts"][0]["supervisor_accepted"] for r in group)
    return rejected(wrong), len(wrong), rejected(right), len(right)


def verifier_figure() -> None:
    # The self-verification run kept no per-question file. Its counts are the
    # only integers consistent with the 30-question preflight recorded in
    # docs/THESIS_DOSSIER.md 5.5.1 (recall .222, false-reject .417, precision .444).
    judges = [
        ("Solver itself, 2B\n($n=30$)", (4, 18, 5, 12)),
        ("Qwen3.5-9B\n($n=1{,}319$)", judge_counts("08_checker_qwen9b_marks_all.jsonl")),
        ("GLM-4.7-Flash, 30B\n($n=1{,}319$)",
         judge_counts("16_pipeline_glm30b_no_gate_every_question.jsonl")),
    ]
    measures = [("Recall", BLUE), ("False-rejection rate", ORANGE), ("Precision", AQUA)]
    fig, ax = plt.subplots(figsize=(3.45, 1.95))
    width = 0.25
    for j, (label, (tr, wrong, fr, right)) in enumerate(judges):
        print(label.replace("\n", " "), f"errors caught {tr}/{wrong}, correct rejected {fr}/{right}")
        for m, (k, n) in enumerate([(tr, wrong), (fr, right), (tr, tr + fr)]):
            x, p = j + (m - 1) * (width + 0.02), k / n
            low, high = wilson(k, n)
            ax.bar(x, p, width, color=measures[m][1])
            ax.errorbar(x, p, [[p - low], [high - p]], color=INK, lw=0.7, capsize=1.6, capthick=0.7)
            ax.text(x, high + 0.02, f"{p:.2f}", ha="center", va="bottom", fontsize=7, color=INK)
    ax.set_xticks(range(len(judges)), [j[0] for j in judges], fontsize=7.5)
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylabel("Rate")
    ax.grid(axis="y", color=GRID, lw=0.5)
    clean(ax)
    ax.tick_params(axis="x", length=0)
    ax.legend(handles=[Patch(color=c, label=n) for n, c in measures], ncol=3, frameon=False,
              loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=7.5,
              handlelength=0.9, handletextpad=0.4, columnspacing=1.2)
    save(fig, "fig_verifiers")


def cost_figure() -> None:
    with (REPO / "reports" / "fydp3_summary.csv").open(encoding="utf-8") as handle:
        table = {r["condition"]: r for r in csv.DictReader(handle)}
    acc = lambda key: 100 * int(table[key]["correct"]) / 1319
    single, vote = acc("local only (1 sample)"), acc("self-consistency@3 (majority)")
    pass3 = acc("pass@3 CEILING")
    arms = [
        ("hint-full", "GLM", AQUA, "s", (-5, 0), "right"),
        ("smart-gate", "GLM, combined gate", AQUA, "^", (4, 5), "right"),
        ("more-escalation", "GLM, 37.3%", AQUA, "D", (5, 0), "left"),
        ("BEST-qwen9b", "Qwen, combined gate", VIOLET, "o", (0, 6), "center"),
    ]
    names = {"hint-full": "a", "smart-gate": "b", "more-escalation": "c", "BEST-qwen9b": "d"}

    fig, ax = plt.subplots(figsize=(3.45, 2.35))
    ax.axhline(pass3, color=MUTED, lw=0.8, ls=(0, (4, 3)))
    ax.text(2, pass3 + 0.35, f"pass@3 without help, {pass3:.2f}%", fontsize=7, color=MUTED)
    ax.axhline(vote, color=MUTED, lw=0.6, ls=(0, (1, 2)))
    ax.plot(0, single, "o", color=INK, ms=4.5, clip_on=False, zorder=5)
    ax.annotate(f"Single sample, {single:.2f}%", (0, single), xytext=(6, -2.5),
                textcoords="offset points", fontsize=7)
    ax.plot(0, vote, "o", color=INK, ms=4.5, clip_on=False, zorder=5)
    ax.annotate(f"Majority vote, {vote:.2f}%", (0, vote), xytext=(6, 4),
                textcoords="offset points", fontsize=7)
    for key, _, colour, marker, offset, align in arms:
        x = float(table[key]["cloud_tokens_per_q"])
        low, high = acc(key), acc(f"{key} + voting")
        ax.plot([x, x], [low, high], color=colour, lw=0.9, zorder=2)
        ax.plot(x, low, marker, mfc="white", mec=colour, mew=1.0, ms=5, zorder=4)
        ax.plot(x, high, marker, color=colour, ms=5, zorder=4)
        ax.annotate(f"({names[key]}) {high:.2f}%", (x, high), xytext=offset,
                    textcoords="offset points", ha=align,
                    va="center" if offset[1] == 0 else "bottom", fontsize=7)
    ax.set_xlim(-8, 450)
    ax.set_ylim(54.5, 75)
    ax.set_xlabel("External tokens per question, averaged over all 1,319 questions")
    ax.set_ylabel("Accuracy (%)")
    ax.grid(axis="y", color=GRID, lw=0.5)
    clean(ax)
    ax.legend(handles=[
        Line2D([], [], marker="o", ls="", mfc="white", mec=MUTED, ms=5, label="Cascade instead of the vote"),
        Line2D([], [], marker="o", ls="", color=MUTED, ms=5, label="Cascade on top of the vote"),
        Patch(color=AQUA, label="GLM-4.7-Flash, 30B"),
        Patch(color=VIOLET, label="Qwen3.5-9B"),
    ], loc="upper left", bbox_to_anchor=(0.0, 0.87), frameon=False, fontsize=7,
        handlelength=0.9, handletextpad=0.5, labelspacing=0.3)
    save(fig, "fig_cost")


def latency_figure(judgments: int, retries: int) -> None:
    bench = json.loads((REPO / "reports" / "latency_benchmark.json").read_text(encoding="utf-8"))
    mean = {c["what"]: c["mean"] for c in bench["components"]}
    gen, judge = mean["local generation (1 answer)"], mean["checker judgement (1 answer)"]
    total, escalated = 1319, 396
    # latency_benchmark.json composes one judgment and one retry per escalation.
    # The reported run made 728 judgments and 579 retries, so compose from those.
    paths = [
        ("One local answer", gen, 0.0, 0.0),
        ("Kept on device (70%)", 3 * gen, 0.0, 0.0),
        ("Escalated (30%)", 3 * gen, retries / escalated * gen, judgments / escalated * judge),
        ("Mean, all questions", 3 * gen, retries / total * gen, judgments / total * judge),
    ]
    fig, ax = plt.subplots(figsize=(3.45, 1.45))
    for y, (label, samples, retry, wait) in enumerate(reversed(paths)):
        left = 0.0
        for value, colour in ((samples, BLUE), (retry, PALE_BLUE), (wait, ORANGE)):
            if value:
                ax.barh(y, value, 0.56, left=left, color=colour, edgecolor="white", lw=0.8)
                left += value
        ax.text(left + 0.9, y, f"{left:.1f} s", va="center", fontsize=7.5)
        print(f"{label:24s} samples {samples:6.2f}  retries {retry:6.2f}  verifier {wait:5.2f}"
              f"  total {left:6.2f} s  ({samples/left:.1%} / {retry/left:.1%} / {wait/left:.1%})")
    ax.set_yticks(range(len(paths)), [p[0] for p in reversed(paths)], fontsize=7.5)
    ax.set_xlim(0, 80)
    ax.set_xlabel("Seconds per question")
    ax.grid(axis="x", color=GRID, lw=0.5)
    clean(ax)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(handles=[Patch(color=BLUE, label="Local sampling"),
                       Patch(color=PALE_BLUE, label="Local retries"),
                       Patch(color=ORANGE, label="External supervisor")],
              ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(0.38, 1.0),
              fontsize=7.5, handlelength=0.9, handletextpad=0.4, columnspacing=1.2)
    save(fig, "fig_latency")


def flow_counts() -> tuple[int, int]:
    """Correct / incorrect answers on every branch of the best configuration."""
    tries = [load(f) for f in ("02_answers_finetuned_try1_main.jsonl",
                               "03_answers_finetuned_try2.jsonl",
                               "04_answers_finetuned_try3.jsonl")]
    best = load(BEST)
    answers = {i: [final(t[i]) for t in tries] for i in best}
    right = lambda answer, i: answers_match(answer, best[i]["gold_final_answer"])
    first = lambda i: right(answers[i][0], i)
    vote = lambda i: right(majority_answer(answers[i]), i)
    attempt = lambda k: lambda i: right(final(best[i]["attempts"][k]), i)
    accepted = lambda i, k: best[i]["attempts"][k]["supervisor_accepted"]

    def show(label, ids, test):
        good = sum(test(i) for i in ids)
        print(f"  {label:44s} {len(ids):5d}   correct {good:4d}   incorrect {len(ids) - good:4d}")
        return good

    print("\nBranch counts, best configuration")
    split = [i for i in best if disagreement_score(answers[i]) > 0.5]
    settled = [i for i in best if i not in set(split)]
    for size, name in ((0.0, "all three agree"), (1 / 3, "two agree")):
        group = [i for i in best if abs(disagreement_score(answers[i]) - size) < 1e-9]
        show(f"{name}, first answer", group, first)
        show(f"{name}, majority answer", group, vote)
    total = show("majority exists, majority answer", settled, vote)
    show("all differ, first answer", split, first)
    sent = [i for i in split if best[i]["escalated"]]
    total += show("  over budget, first answer kept", [i for i in split if i not in set(sent)], first)
    show("  escalated, first answer", sent, first)
    ok1 = [i for i in sent if accepted(i, 0)]
    no1 = [i for i in sent if not accepted(i, 0)]
    total += show("    accepted at once", ok1, attempt(0))
    show("    rejected", no1, attempt(0))
    show("    first retry", no1, attempt(1))
    total += show("      retry accepted", [i for i in no1 if accepted(i, 1)], attempt(1))
    no2 = [i for i in no1 if not accepted(i, 1)]
    show("      retry rejected", no2, attempt(1))
    total += show("      second retry, not checked", no2, attempt(2))
    print(f"  final correct {total} / {len(best)}")
    judgments = sum(r["supervisor_calls"] for r in best.values())
    retries = sum(len(r["attempts"]) - 1 for r in best.values())
    print(f"  judgments {judgments}, retries {retries}\n")
    return judgments, retries


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    verifier_figure()
    cost_figure()
    latency_figure(*flow_counts())
