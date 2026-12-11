"""Figure for the presentation / report: DFR_Tr^Val with five last-layer classifiers on Waterbirds.

Reads the summary written by 09_last_layer_ablations.py and draws five of its ten classifier rows
(the paper's l1 logistic regression, l2 logistic regression, the two linear SVMs and regularised
LDA): worst-group test accuracy on the left, mean test accuracy on the right, mean +- one standard
deviation over all runs (base models x repetitions).  No model is fitted here; the script only plots.

    python 10_fig_classifiers_slide.py
        [--summary results/ablations_draw/ablations_summary.csv]
        [--table9 results/table9/table9_ours.csv]
        [--out results/ablations_draw/classifiers_slide]

Outputs: <out>.png (300 dpi), <out>.pdf and <out>.csv (the plotted numbers).
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# key in ablations_summary.csv -> label on the figure, in plotting order (top to bottom)
ROWS = [
    ("l1_paper", r"$\ell_1$ logistic (DFR, the paper's method)", True),
    ("l2_wide", r"$\ell_2$ logistic", False),
    ("svm_l2", r"Linear SVM, $\ell_2$ penalty", False),
    ("svm_l1", r"Linear SVM, $\ell_1$ penalty", False),
    ("lda", "Regularised LDA", False),
]
BLUE, ORANGE, INK, MUTED, GRID, AXIS = "#2a78d6", "#eb6834", "#191919", "#666666", "#e3e3e0", "#9a9a96"
FS = 10


def read_summary(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["analysis"] == "classifiers"]
    by_key = {r["key"]: r for r in rows}
    missing = [k for k, _, _ in ROWS if k not in by_key]
    if missing:
        raise SystemExit(f"{path}: classifier rows not found: {missing}")
    return by_key


def read_erm(path):
    """Worst-group and mean test accuracy of the ERM base model (mean over seeds) from table9_ours.csv."""
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["method"] == "base":
                return tuple(float(r[c].split("+-")[0]) for c in ("ours_worst", "ours_mean"))
    raise SystemExit(f"{path}: no 'base' row")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--summary", default="results/ablations_draw/ablations_summary.csv")
    p.add_argument("--table9", default="results/table9/table9_ours.csv")
    p.add_argument("--out", default="results/ablations_draw/classifiers_slide")
    args = p.parse_args()

    by_key = read_summary(args.summary)
    erm_worst, erm_mean = read_erm(args.table9)
    data = []
    for key, label, is_paper in ROWS:
        r = by_key[key]
        data.append(dict(key=key, label=label, paper=is_paper, n_models=int(r["n_models"]), reps=int(r["reps"]),
                         worst=float(r["worst"]), worst_sd=float(r["worst_sd_total"]),
                         mean=float(r["mean"]), mean_sd=float(r["mean_sd_total"])))

    plt.rcParams.update({"font.size": FS})
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.0), sharey=True, gridspec_kw=dict(wspace=0.06))
    pos = list(range(len(data)))[::-1]
    panels = (("worst", "worst_sd", "Worst-group test accuracy (%)"), ("mean", "mean_sd", "Mean test accuracy (%)"))
    for ax, (v, s, xlabel) in zip(axes, panels):
        for y, d in zip(pos, data):
            ax.errorbar(d[v], y, xerr=d[s], color=BLUE if d["paper"] else ORANGE, marker="o", ms=6, capsize=3,
                        elinewidth=1.4, zorder=3)
            ax.annotate(f"{d[v]:.1f}", xy=(d[v], y), xytext=(0, 6), textcoords="offset points", ha="center",
                        fontsize=FS, color=INK)
        ax.set_xlabel(xlabel, fontsize=FS, color=INK, labelpad=4)
        ax.tick_params(axis="x", labelsize=FS, colors=INK, length=3, color=AXIS)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(AXIS)
    axes[0].set_yticks(pos)
    axes[0].set_yticklabels([d["label"] for d in data], fontsize=FS, color=INK)
    axes[0].set_ylim(-0.6, len(data) + 0.05)
    axes[0].set_xlim(90, 94.2)
    axes[0].set_xticks(range(90, 95))
    axes[1].set_xlim(93.6, 98.6)
    axes[1].set_xticks(range(94, 99))
    axes[0].annotate(f"ERM base model: {erm_worst:.1f} (off scale)", xy=(90.05, len(data) - 0.22), ha="left",
                     va="center", fontsize=FS - 1, color=MUTED)
    axes[1].axvline(erm_mean, color=MUTED, lw=1.2, ls=(0, (4, 3)), zorder=1)
    axes[1].annotate(f"ERM base model: {erm_mean:.1f}", xy=(erm_mean, (len(data) - 1) / 2), xytext=(6, 0),
                     textcoords="offset points", ha="left", va="center", rotation=90, fontsize=FS, color=MUTED)
    fig.subplots_adjust(left=0.36, right=0.975, top=0.985, bottom=0.17)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{args.out}.{ext}", dpi=300)
    with open(f"{args.out}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["key", "label", "n_models", "reps", "worst", "worst_sd", "mean", "mean_sd"])
        for d in data:
            w.writerow([d["key"], d["label"].replace("$", "").replace("\\ell_", "l"), d["n_models"], d["reps"],
                        f"{d['worst']:.2f}", f"{d['worst_sd']:.2f}", f"{d['mean']:.2f}", f"{d['mean_sd']:.2f}"])

    n_runs = data[0]["n_models"] * data[0]["reps"]
    print(f"ERM base model: worst {erm_worst:.1f}, mean {erm_mean:.1f}")
    print(f"{'classifier':<28}{'worst':>14}{'mean':>14}   ({data[0]['n_models']} base models x {data[0]['reps']} repetitions = {n_runs} runs)")
    for d in data:
        print(f"{d['key']:<28}{d['worst']:>8.1f} +- {d['worst_sd']:.1f}{d['mean']:>8.1f} +- {d['mean_sd']:.1f}")
    print(f"wrote {args.out}.png, {args.out}.pdf, {args.out}.csv")


if __name__ == "__main__":
    main()
