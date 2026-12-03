"""D9 extension: tables and figures of Dominoes training dynamics.

Reads every <results_dir>/dyn_*_curve.csv written by eval_dynamics.py and writes to --results_dir:
  dynamics_long.csv      all curves of all runs (one row per run x epoch x metric)
  dynamics_summary.csv   mean / std / n over seeds per (pair, corr, metric, epoch)
  dynamics_t90.csv       per run: the pre-registered summary (notes/EXTENSION_D_training_dynamics.md):
                         Decoded(0), Decoded(500), t90 = first evaluated epoch where the decoded gain
                         G(t) = (Decoded(t) - Decoded(0)) / (Decoded(500) - Decoded(0)) >= 0.9,
                         Original(t90), Decoded(t90) - Original(t90), the first epoch from which
                         Original(t) stays within 5 points of Original(500); plus the descriptive
                         peak of Decoded(t), its epoch and its gain over Decoded(0) (t90 is undefined
                         when Decoded(500) <= Decoded(0), which happens at p = 1.00)
  dynamics_wga.pdf/.png  worst-group test accuracy vs epoch: one panel per (pair, correlation),
                         Original / Core-Only / Decoded / Optimal(t) / spurious-decodability,
                         mean over seeds with a +-1 std band; the reproduction's epoch-500 values
                         (results/dominoes/summary.csv, separate runs) as hollow markers at the
                         right; a separate strip shows the learning-rate schedule
  dynamics_groups.pdf/.png  per-group accuracy curves (Original, Core-Only, Decoded, train)

    python dominoes/plot_dynamics.py --results_dir results/dominoes_dynamics
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

PAIR_LABELS = {"mnist-mnist": "MNIST-MNIST", "mnist-fashion": "MNIST-Fashion", "mnist-cifar": "MNIST-CIFAR"}
PAIR_ORDER = ["mnist-mnist", "mnist-fashion", "mnist-cifar"]
# validated categorical slots 1-4 (dataviz reference palette, light); Optimal is a neutral reference
SERIES = [  # metric, label, colour, marker, linestyle
    ("decoded", "Decoded (DFR on features)", "#2a78d6", "o", "-"),
    ("original", "Original (own classifier)", "#eb6834", "s", "-"),
    ("coreonly", "Core-Only (own classifier)", "#1baf7a", "^", "-"),
    ("spurious_decoded", "Spurious feature decodable", "#eda100", "D", "--"),
    ("optimal", "Optimal(t) (Core-Only-trained)", "#6b6a66", "v", "-"),
]
GROUPS = ["g0_y0_s0", "g1_y0_s1", "g2_y1_s0", "g3_y1_s1"]
GROUP_LABELS = ["y0, top 0 (maj.)", "y0, top 1 (min.)", "y1, top 0 (min.)", "y1, top 1 (maj.)"]
GROUP_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
TICKS = [0, 0.25, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500]


def corr_tag(c):
    return f"{int(round(100 * c))}%"


def load(results_dir):
    files = sorted(glob.glob(os.path.join(results_dir, "dyn_*_curve.csv")))
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def summarise(df):
    keys = ["pair", "corr", "variant", "metric", "epoch"]
    cols = ["wga", "mean"] + [g for g in GROUPS if g in df]
    agg = df.groupby(keys)[cols].agg(["mean", "std", "count"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    return agg.reset_index()


def t90_table(df):
    rows = []
    for (pair, corr, seed, run), d in df[df.variant == "original"].groupby(["pair", "corr", "seed", "run"]):
        dec = d[d.metric == "decoded"].set_index("epoch").wga.sort_index() * 100
        org = d[d.metric == "original"].set_index("epoch").wga.sort_index() * 100
        row = dict(pair=pair, corr=corr, seed=seed, run=run, epochs_evaluated=len(dec))
        if 0 in dec.index and dec.index.max() > 0:
            last = dec.index.max()
            d0, dT = dec.loc[0], dec.loc[last]
            row.update(last_epoch=last, decoded_0=d0, decoded_last=dT, original_last=org.loc[last],
                       gain_last=dT - d0)
            # descriptive, for settings where Decoded(500) is close to Decoded(0) (e.g. p = 1.00):
            # the largest gain over the random-feature baseline and when it occurs
            row.update(decoded_peak=dec.max(), epoch_of_peak=dec.idxmax(), peak_gain=dec.max() - d0,
                       original_at_peak=org.loc[dec.idxmax()])
            if dT - d0 > 1e-9:
                g = (dec - d0) / (dT - d0)
                t90 = g[g >= 0.9].index.min()
                row.update(t90=t90, original_at_t90=org.loc[t90], decoded_at_t90=dec.loc[t90],
                           gap_at_t90=dec.loc[t90] - org.loc[t90])
                row["early_core_criterion_met"] = bool(row["gap_at_t90"] >= 20 or (corr == 1.0 and org.loc[t90] <= 5))
                # robustness to single-snapshot spikes: G >= 0.9 at this and the next 3 evaluated epochs
                ok = (g >= 0.9).to_numpy()
                stable = [g.index[i] for i in range(len(ok)) if ok[i:i + 4].all() and len(ok[i:i + 4]) == 4]
                if stable:
                    ts = stable[0]
                    row.update(t90_stable=ts, original_at_t90_stable=org.loc[ts], gap_at_t90_stable=dec.loc[ts] - org.loc[ts])
            else:
                row["note"] = "Decoded(last) <= Decoded(0): t90 undefined; see peak_gain"
            row["original_within5_of_last_from"] = _first_stable(org, org.loc[last])
        rows.append(row)
    return pd.DataFrame(rows)


def _first_stable(series, target, tol=5):
    """First epoch from which the curve stays within tol points of target until the end."""
    ok = (series - target).abs() <= tol
    for i in range(len(ok)):
        if ok.iloc[i:].all():
            return ok.index[i]
    return np.nan


def _setup_x(ax, xmax):
    ax.set_xscale("symlog", linthresh=1, linscale=0.6)
    ticks = [t for t in TICKS if t <= xmax]
    ax.set_xticks(ticks)
    ax.set_xticklabels([("¼" if t == 0.25 else "½" if t == 0.5 else f"{t:g}") for t in ticks], fontsize=7)
    ax.set_xlim(-0.05, xmax * 1.35)
    ax.minorticks_off()


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color("#8a8984"); ax.spines["bottom"].set_color("#8a8984")
    ax.tick_params(colors="#52514e", labelsize=7, length=2.5)
    ax.grid(axis="y", color="#e6e5e0", lw=0.6)
    ax.set_axisbelow(True)


def lr_curve(xmax, epochs_total=500, lr0=1e-2):
    ts = np.unique(np.concatenate([np.linspace(0, 1, 50), np.linspace(1, xmax, 400)]))
    # per-epoch cosine: the lr used during epoch e (1-based) is lr0 (1 + cos(pi (e-1)/T)) / 2
    lr = lr0 * (1 + np.cos(np.pi * np.floor(np.maximum(ts - 1e-9, 0)) / epochs_total)) / 2
    return ts, lr


def figure_wga(summ, repro, path_base):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    settings = summ[summ.variant == "original"][["pair", "corr"]].drop_duplicates()
    pairs = [p for p in PAIR_ORDER if p in set(settings.pair)]
    corrs = sorted(settings["corr"].unique(), reverse=True)
    xmax = summ.epoch.max()
    nr, nc = len(pairs), len(corrs)
    W, H = max(2.9 * nc + 0.9, 7.2), 2.35 * nr + 0.75 + 1.25
    fig = plt.figure(figsize=(W, H))
    gs = fig.add_gridspec(nr + 1, nc, height_ratios=[0.32] + [1] * nr, hspace=0.42, wspace=0.12)

    for j in range(nc):  # learning-rate strip (its own axis: no dual y-axes)
        ax = fig.add_subplot(gs[0, j])
        ts, lr = lr_curve(xmax)
        ax.plot(ts, lr * 1e3, color="#8a8984", lw=1.2)
        _setup_x(ax, xmax); _style(ax)
        ax.set_xticklabels([]); ax.set_ylim(0, 11); ax.set_yticks([0, 10])
        if j == 0:
            ax.set_ylabel("lr ×10³", fontsize=7, color="#52514e")
        else:
            ax.set_yticklabels([])
        ax.set_title(f"spurious correlation {corr_tag(corrs[j])}", fontsize=8.5, color="#0b0b0b", pad=4)

    for i, pair in enumerate(pairs):
        for j, corr in enumerate(corrs):
            ax = fig.add_subplot(gs[i + 1, j])
            _setup_x(ax, xmax); _style(ax)
            ax.set_ylim(-3, 103); ax.set_yticks([0, 25, 50, 75, 100])
            if j:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel(f"{PAIR_LABELS[pair]}\nworst-group test acc. (%)", fontsize=7.5, color="#0b0b0b")
            if i == nr - 1:
                ax.set_xlabel("epoch (symlog)", fontsize=7.5, color="#52514e")
            for metric, label, color, marker, ls in SERIES:
                if metric == "optimal":
                    d = summ[(summ.pair == pair) & (summ.metric == "optimal")]
                else:
                    d = summ[(summ.pair == pair) & np.isclose(summ["corr"], corr) & (summ.metric == metric)
                             & (summ.variant == "original")]
                d = d.sort_values("epoch")
                if len(d):
                    m, s = 100 * d.wga_mean.to_numpy(), 100 * d.wga_std.fillna(0).to_numpy()
                    if (d.wga_count > 1).any():
                        ax.fill_between(d.epoch, m - s, m + s, color=color, alpha=0.15, lw=0)
                    ax.plot(d.epoch, m, color=color, lw=1.6, ls=ls, marker=marker, ms=3.2,
                            markeredgecolor="#fcfcfb", markeredgewidth=0.5, zorder=3)
                elif metric == "optimal" and repro is not None:  # no Optimal(t) run: final value as reference
                    r = repro[(repro.dataset == pair)]
                    if len(r):
                        ax.axhline(r.optimal_mean.iloc[0], color=color, lw=1.0, ls=":", zorder=1)
                # reproduction epoch-500 (independent runs) as hollow markers right of the curve
                if repro is not None and metric in ("original", "coreonly", "decoded"):
                    r = repro[(repro.dataset == pair) & np.isclose(repro.correlation, corr)]
                    if len(r):
                        ax.errorbar(xmax * 1.22, r[f"{metric}_mean"].iloc[0], yerr=r[f"{metric}_std"].iloc[0],
                                    fmt=marker, ms=3.6, mfc="none", mec=color, ecolor=color, elinewidth=0.8,
                                    capsize=1.5, zorder=3)
            nseeds = int(summ[(summ.pair == pair) & np.isclose(summ["corr"], corr)].wga_count.max() or 0)
            if nseeds == 0:
                ax.text(0.5, 0.5, "not run", transform=ax.transAxes, ha="center", fontsize=8, color="#8a8984")
            else:
                ax.text(0.02, 0.03, f"n = {nseeds} seed{'s' if nseeds > 1 else ''}", transform=ax.transAxes,
                        fontsize=6.5, color="#52514e")

    handles = [Line2D([], [], color=c, lw=1.6, ls=ls, marker=mk, ms=4, label=l) for _, l, c, mk, ls in SERIES]
    handles.append(Line2D([], [], color="#52514e", lw=0, marker="o", mfc="none", ms=4,
                          label="Figure 2 reproduction, epoch 500 (mean ± std, 3 separate runs)"))
    fig.legend(handles=handles, loc="lower center", ncol=2 if W < 8 else 3, fontsize=7, frameon=False,
               bbox_to_anchor=(0.5, 0.01))
    # margins in inches: room for the y label on the left and the x label + legend at the bottom
    fig.subplots_adjust(left=0.85 / W, right=1 - 0.15 / W, top=1 - 0.35 / H, bottom=1.25 / H)
    for ext in ("pdf", "png"):
        fig.savefig(f"{path_base}.{ext}", dpi=220)
    plt.close(fig)
    print(f"wrote {path_base}.pdf/.png")


def figure_groups(summ, path_base):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    settings = summ[summ.variant == "original"][["pair", "corr"]].drop_duplicates()
    settings = sorted(settings.itertuples(index=False), key=lambda r: (PAIR_ORDER.index(r.pair), -r.corr))
    metrics = [("original", "Original"), ("coreonly", "Core-Only"), ("decoded", "Decoded (DFR)"), ("train", "Train set")]
    xmax = summ.epoch.max()
    H = 2.0 * len(settings) + 1.1
    fig, axes = plt.subplots(len(settings), 4, figsize=(11, H), squeeze=False)
    for i, st in enumerate(settings):
        for j, (metric, title) in enumerate(metrics):
            ax = axes[i, j]
            _setup_x(ax, xmax); _style(ax)
            ax.set_ylim(-3, 103); ax.set_yticks([0, 50, 100])
            d = summ[(summ.pair == st.pair) & np.isclose(summ["corr"], st.corr) & (summ.metric == metric)
                     & (summ.variant == "original")].sort_values("epoch")
            for g, lab, c in zip(GROUPS, GROUP_LABELS, GROUP_COLORS):
                if f"{g}_mean" in d and d[f"{g}_mean"].notna().any():
                    ax.plot(d.epoch, 100 * d[f"{g}_mean"], color=c, lw=1.4, marker="o", ms=2.5)
            if i == 0:
                ax.set_title(title, fontsize=8.5)
            if j == 0:
                ax.set_ylabel(f"{PAIR_LABELS[st.pair]} {corr_tag(st.corr)}\ngroup acc. (%)", fontsize=7.5)
            else:
                ax.set_yticklabels([])
            if i == len(settings) - 1:
                ax.set_xlabel("epoch (symlog)", fontsize=7.5)
    handles = [Line2D([], [], color=c, lw=1.4, marker="o", ms=3, label=l) for l, c in zip(GROUP_LABELS, GROUP_COLORS)]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=7, frameon=False)
    fig.subplots_adjust(left=0.08, right=0.99, top=1 - 0.35 / H, bottom=0.8 / H, hspace=0.35, wspace=0.08)
    for ext in ("pdf", "png"):
        fig.savefig(f"{path_base}.{ext}", dpi=220)
    plt.close(fig)
    print(f"wrote {path_base}.pdf/.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results_dir", default="results/dominoes_dynamics")
    ap.add_argument("--repro_summary", default="results/dominoes/summary.csv",
                    help="Figure 2 reproduction summary (epoch-500 reference markers); '' to omit")
    args = ap.parse_args()

    df = load(args.results_dir)
    if df.empty:
        print(f"no dyn_*_curve.csv in {args.results_dir}; nothing to plot")
        return
    df.to_csv(os.path.join(args.results_dir, "dynamics_long.csv"), index=False, float_format="%.6g")
    summ = summarise(df)
    summ.to_csv(os.path.join(args.results_dir, "dynamics_summary.csv"), index=False, float_format="%.6g")
    t90 = t90_table(df)
    t90.to_csv(os.path.join(args.results_dir, "dynamics_t90.csv"), index=False, float_format="%.6g")
    if len(t90):
        print(t90.to_string(index=False))
    repro = pd.read_csv(args.repro_summary) if args.repro_summary and os.path.exists(args.repro_summary) else None
    if (summ.variant == "original").any():
        figure_wga(summ, repro, os.path.join(args.results_dir, "dynamics_wga"))
        figure_groups(summ, os.path.join(args.results_dir, "dynamics_groups"))


if __name__ == "__main__":
    main()
