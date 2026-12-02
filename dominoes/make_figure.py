"""Collect Dominoes results and draw our Figure 2 next to the paper's.

Reads every <run>.json written by evaluate.py in --results_dir and writes there:
  runs.csv          one row per (dataset, correlation, seed): worst-group test accuracy (%) for
                    Original, Core-Only, Decoded, and Optimal (the Core-Only model of the same
                    dataset and seed), plus mean accuracies, chosen C, epochs trained;
  summary.csv       mean, std and number of seeds per (dataset, correlation), with the paper's values;
  figure2_ours.pdf / .png   two rows in the layout of the paper's Figure 2: paper (top), ours (bottom).

The paper's numbers (dominoes/paper_figure2.csv) are the values printed on the bars of its
Figure 2 (single numbers; the paper gives no seeds or error bars for this experiment).

    python dominoes/make_figure.py --results_dir results/dominoes
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PAIRS = ["mnist-mnist", "mnist-fashion", "mnist-cifar"]
PAIR_LABELS = {"mnist-mnist": "MNIST - MNIST", "mnist-fashion": "MNIST - Fashion", "mnist-cifar": "MNIST - CIFAR"}
CORRS = [1.0, 0.99, 0.95]
BARS = ["original", "coreonly", "decoded"]
# colours of the paper's Figure 2
COLORS = {"original": "#FDDCC0", "coreonly": "#EBC3C3", "decoded": "#D9C8EB", "optimal": "#A9A9A9"}
LABELS = {"original": "Original Acc.", "coreonly": "Core-Only Acc.", "decoded": "Decoded Acc.", "optimal": "Optimal Acc."}


def collect(results_dir):
    rows, optimal = [], {}
    for path in sorted(glob.glob(os.path.join(results_dir, "*.json"))):
        with open(path) as f:
            r = json.load(f)
        if "variant" not in r:
            continue
        if r["variant"] == "coreonly":
            optimal[(r["pair"], r["seed"])] = (100 * r["original"]["wga"], r["epochs_trained"])
            continue
        rows.append(dict(
            dataset=r["pair"], correlation=r["corr"], seed=r["seed"],
            original=100 * r["original"]["wga"], coreonly=100 * r["coreonly"]["wga"], decoded=100 * r["decoded"]["wga"],
            original_mean=100 * r["original"]["mean"], coreonly_mean=100 * r["coreonly"]["mean"],
            decoded_mean=100 * r["decoded"]["mean"], decoded_C=r["decoded"]["C"],
            train_acc=100 * r["train"]["mean"], epochs=r["epochs_trained"], run=r["run"]))
    runs = pd.DataFrame(rows)
    if len(runs):
        runs["optimal"] = [optimal.get((d, s), (np.nan, None))[0] for d, s in zip(runs.dataset, runs.seed)]
    # Optimal models whose dataset/seed has no Original run yet still go into the summary
    opt = pd.DataFrame([dict(dataset=d, seed=s, optimal=v[0], epochs=v[1]) for (d, s), v in optimal.items()])
    return runs, opt


def summarise(runs, opt, paper):
    out = []
    for d in PAIRS:
        for c in CORRS:
            row = dict(dataset=d, correlation=c)
            sub = runs[(runs.dataset == d) & np.isclose(runs.correlation, c)] if len(runs) else runs
            for b in BARS:
                v = sub[b].to_numpy() if len(sub) else np.array([])
                row[f"{b}_mean"] = v.mean() if len(v) else np.nan
                row[f"{b}_std"] = v.std(ddof=1) if len(v) > 1 else (0.0 if len(v) else np.nan)
            ov = opt[opt.dataset == d].optimal.to_numpy() if len(opt) else np.array([])
            row["optimal_mean"] = ov.mean() if len(ov) else np.nan
            row["optimal_std"] = ov.std(ddof=1) if len(ov) > 1 else (0.0 if len(ov) else np.nan)
            row["n_seeds"] = len(sub)
            p = paper[(paper.dataset == d) & np.isclose(paper.correlation, c)].iloc[0]
            for b in BARS + ["optimal"]:
                row[f"paper_{b}"] = p[b]
            out.append(row)
    return pd.DataFrame(out)


def draw_row(ax, values, errors, title):
    """values/errors: dict (pair, corr, bar) -> number; optimal under (pair, None, 'optimal')."""
    w, x0 = 1.0, 0.0
    ticks, ticklabels, centers = [], [], []
    for pi, d in enumerate(PAIRS):
        start = x0
        for c in CORRS:
            xs = x0 + np.arange(3) * w
            for k, b in enumerate(BARS):
                v, e = values.get((d, c, b), np.nan), errors.get((d, c, b), 0)
                if np.isnan(v):
                    ax.text(xs[k], 2, "–", ha="center", fontsize=6, color="grey")
                    continue
                ax.bar(xs[k], max(v, 0.6), w, color=COLORS[b], edgecolor="black", linewidth=0.8,
                       yerr=e if e else None, capsize=1.5, error_kw=dict(lw=0.6))
                ax.text(xs[k], max(v, 0.6) + (e or 0) + 2, f"{v:.0f}", ha="center", fontsize=5.5)
            ticks.append(xs[1]); ticklabels.append(f"{int(round(c * 100))}%")
            x0 += 3 * w + 0.4
        v, e = values.get((d, None, "optimal"), np.nan), errors.get((d, None, "optimal"), 0)
        if not np.isnan(v):
            ax.bar(x0, v, w, color=COLORS["optimal"], edgecolor="black", linewidth=0.8,
                   yerr=e if e else None, capsize=1.5, error_kw=dict(lw=0.6))
            ax.text(x0, v + (e or 0) + 2, f"{v:.0f}", ha="center", fontsize=5.5)
        else:
            ax.text(x0, 2, "–", ha="center", fontsize=6, color="grey")
        centers.append((start + x0) / 2)
        x0 += w + 1.2
        if pi < len(PAIRS) - 1:
            ax.axvline(x0 - 0.8, color="black", ls="--", lw=0.7)
    ax.set_xlim(-0.8, x0 - 0.8)
    ax.set_xticks(ticks, ticklabels, fontsize=7)
    for cx, d in zip(centers, PAIRS):
        ax.text(cx, -0.30, PAIR_LABELS[d], transform=ax.get_xaxis_transform(), ha="center", fontsize=8)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 50, 100])
    ax.set_ylabel("worst-group\nacc. (%)", fontsize=7)
    ax.set_title(title, fontsize=8, loc="left")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def figure(summary, path_base):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(2, 1, figsize=(10, 4.6))
    for ax, who in zip(axes, ("paper", "ours")):
        vals, errs = {}, {}
        for _, r in summary.iterrows():
            for b in BARS:
                key = (r.dataset, r.correlation, b)
                vals[key] = r[f"paper_{b}"] if who == "paper" else r[f"{b}_mean"]
                errs[key] = 0 if who == "paper" else r[f"{b}_std"]
            vals[(r.dataset, None, "optimal")] = r["paper_optimal"] if who == "paper" else r["optimal_mean"]
            errs[(r.dataset, None, "optimal")] = 0 if who == "paper" else r["optimal_std"]
        errs = {k: (0 if (v is None or (isinstance(v, float) and np.isnan(v))) else v) for k, v in errs.items()}
        if who == "paper":
            title = "Paper (Kirichenko et al., Figure 2; values printed on its bars)"
        else:
            n = summary.n_seeds.max()
            title = f"Ours (ResNet-20, mean ± std over seeds where >1; up to {n} seed(s); '–' = not run yet)"
        draw_row(ax, vals, errs, title)
    fig.legend(handles=[Patch(facecolor=COLORS[b], edgecolor="black", label=LABELS[b]) for b in BARS + ["optimal"]],
               loc="lower center", ncol=4, fontsize=7, frameon=True)
    fig.tight_layout(rect=(0, 0.07, 1, 1), h_pad=1.5)
    for ext in ("pdf", "png"):
        fig.savefig(f"{path_base}.{ext}", dpi=200)
    print(f"wrote {path_base}.pdf/.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results_dir", default="results/dominoes")
    args = ap.parse_args()

    paper = pd.read_csv(os.path.join(HERE, "paper_figure2.csv"))
    runs, opt = collect(args.results_dir)
    if len(runs):
        runs = runs.sort_values(["dataset", "correlation", "seed"], ascending=[True, False, True])
    runs.round(2).to_csv(os.path.join(args.results_dir, "runs.csv"), index=False)
    summary = summarise(runs, opt, paper)
    summary.round(2).to_csv(os.path.join(args.results_dir, "summary.csv"), index=False)
    cols = ["dataset", "correlation", "n_seeds"] + [f"{p}{b}" for b in BARS + ["optimal"] for p in ("paper_", "")]
    show = summary.copy()
    for b in BARS + ["optimal"]:
        show[b] = show[f"{b}_mean"].round(1)
    print(show[cols].to_string(index=False))
    figure(summary, os.path.join(args.results_dir, "figure2_ours"))


if __name__ == "__main__":
    main()
