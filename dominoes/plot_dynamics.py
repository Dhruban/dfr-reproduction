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
                         when Decoded(500) <= Decoded(0), which happens at p = 1.00). Runs not yet
                         evaluated up to --final_epoch (e.g. an evaluation job still running) are listed with
                         complete=False and their evaluated range, but get no t90 / criterion: G(t) is defined
                         relative to Decoded(500), not to the last epoch evaluated so far
  dynamics_wga.pdf/.png  worst-group test accuracy vs epoch: one panel per (pair, correlation),
                         Original / Core-Only / Decoded / Optimal(t) / spurious-decodability,
                         mean over seeds with a +-1 std band; the reproduction's epoch-500 values
                         (results/dominoes/summary.csv, separate runs) as hollow markers at the
                         right; a separate strip shows the learning-rate schedule
  dynamics_groups.pdf/.png  per-group accuracy curves (Original, Core-Only, Decoded, train)
Works on incomplete matrices: (pair, correlation) settings that were not run are shown as "not run" panels,
partially evaluated runs as truncated curves labelled with the epoch they reach.

    python dominoes/plot_dynamics.py --results_dir results/dominoes_dynamics [--final_epoch 500]
    python dominoes/plot_dynamics.py --results_dir results/dominoes_dynamics --epochs e20 \
        --out_dir results/dominoes_dynamics/e20     # all seeds on the common E20 epochs (P1-P3)
"""
import argparse
import glob
import os
import sys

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


def _curve(d, metric):
    """wga (%) of one metric of one run by epoch; NaN rows dropped, duplicate epochs collapsed."""
    c = d[d.metric == metric].groupby("epoch").wga.mean().sort_index() * 100
    return c.dropna()


def t90_table(df, final_epoch=500):
    """Per run. Original-variant runs: Decoded vs Original (pre-registered). Core-Only runs (P3): the same
    summaries of their own decoder ("optimal_decoded") with Optimal(t) in the Original columns; the
    early-core criterion does not apply to them (NaN). t50 (first epoch with G >= 0.5) is descriptive,
    added after the pilot (notes §12)."""
    rows = []
    for (pair, corr, variant, seed, run), d in df.groupby(["pair", "corr", "variant", "seed", "run"]):
        core = variant != "original"
        dec, org = (_curve(d, "optimal_decoded"), _curve(d, "optimal")) if core else (_curve(d, "decoded"), _curve(d, "original"))
        at = lambda s, t: s.get(t, np.nan)  # noqa: E731  (a metric missing at an epoch -> NaN, not KeyError)
        last = dec.index.max() if len(dec) else np.nan
        complete = bool(len(dec) and np.isclose(last, final_epoch))
        row = dict(pair=pair, corr=corr, variant=variant, seed=seed, run=run, epochs_evaluated=len(dec),
                   first_epoch=dec.index.min() if len(dec) else np.nan, last_epoch=last, complete=complete)
        if len(dec) and 0 in dec.index and last > 0:
            d0, dT = dec.loc[0], dec.loc[last]
            row.update(decoded_0=d0, decoded_last=dT, original_last=at(org, last), gain_last=dT - d0)
            # descriptive, for settings where Decoded(500) is close to Decoded(0) (e.g. p = 1.00):
            # the largest gain over the random-feature baseline and when it occurs
            row.update(decoded_peak=dec.max(), epoch_of_peak=dec.idxmax(), peak_gain=dec.max() - d0,
                       original_at_peak=at(org, dec.idxmax()))
            if not complete:
                row["note"] = (f"incomplete: evaluated to epoch {last:g} of {final_epoch:g}; t90 needs Decoded({final_epoch:g})"
                               "; *_last and peak columns refer to the evaluated range")
            elif dT - d0 > 1e-9:
                g = (dec - d0) / (dT - d0)
                t90 = g[g >= 0.9].index.min()
                row["t50"] = g[g >= 0.5].index.min()
                o90 = at(org, t90)
                row.update(t90=t90, original_at_t90=o90, decoded_at_t90=dec.loc[t90], gap_at_t90=dec.loc[t90] - o90)
                if np.isnan(o90) or core:
                    row["early_core_criterion_met"] = np.nan
                else:
                    row["early_core_criterion_met"] = bool(row["gap_at_t90"] >= 20 or (np.isclose(corr, 1.0) and o90 <= 5))
                # robustness to single-snapshot spikes: G >= 0.9 at this and the next 3 evaluated epochs
                ok = (g >= 0.9).to_numpy()
                stable = [g.index[i] for i in range(len(ok)) if ok[i:i + 4].all() and len(ok[i:i + 4]) == 4]
                if stable:
                    ts = stable[0]
                    row.update(t90_stable=ts, original_at_t90_stable=at(org, ts), gap_at_t90_stable=dec.loc[ts] - at(org, ts))
            else:
                row["note"] = "Decoded(last) <= Decoded(0): t90 undefined; see peak_gain"
            if len(org):
                row["original_within5_of_last_from"] = _first_stable(org, org.iloc[-1])
        elif len(dec):
            row["note"] = "epoch 0 not evaluated yet" if 0 not in dec.index else "only epoch 0 evaluated"
        else:
            row["note"] = "no decoded results"
        rows.append(row)
    return pd.DataFrame(rows)


def coverage(df):
    """Per (pair, corr) of original-variant runs: number of seeds and the smallest last evaluated epoch."""
    d = df[(df.variant == "original") & (df.metric == "decoded")]
    if d.empty:
        return pd.DataFrame(columns=["pair", "corr", "n_seeds", "min_last_epoch"])
    last = d.groupby(["pair", "corr", "seed"]).epoch.max().reset_index()
    return last.groupby(["pair", "corr"]).agg(n_seeds=("seed", "nunique"), min_last_epoch=("epoch", "min")).reset_index()


def _lookup(cov, pair, corr):
    if cov is None or cov.empty:
        return 0, np.nan
    r = cov[(cov.pair == pair) & np.isclose(cov["corr"].astype(float), corr)]
    return (int(r.n_seeds.iloc[0]), float(r.min_last_epoch.iloc[0])) if len(r) else (0, np.nan)


def _first_stable(series, target, tol=5):
    """First epoch from which the curve stays within tol points of target until the end."""
    if np.isnan(target):
        return np.nan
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


def figure_wga(summ, repro, path_base, cov=None, final_epoch=500):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    settings = summ[summ.variant == "original"][["pair", "corr"]].drop_duplicates()
    pairs = [p for p in PAIR_ORDER if p in set(settings.pair)]
    corrs = sorted(settings["corr"].unique(), reverse=True)
    xmax = max(float(summ.epoch.max()), 1.0)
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
            # incomplete matrices: a (pair, corr) never run has no rows at all, so count seeds from the
            # runs themselves (an empty selection's max() is NaN, and `NaN or 0` is still NaN)
            nseeds, reach = _lookup(cov, pair, corr) if cov is not None else (0, np.nan)
            if cov is None:
                cnt = summ[(summ.pair == pair) & np.isclose(summ["corr"], corr) & (summ.variant == "original")].wga_count.max()
                nseeds = 0 if pd.isna(cnt) else int(cnt)
            if nseeds == 0:
                ax.text(0.5, 0.5, "not run (D9)", transform=ax.transAxes, ha="center", fontsize=8, color="#8a8984")
            else:
                txt = f"n = {nseeds} seed{'s' if nseeds > 1 else ''}"
                if not np.isnan(reach) and reach < final_epoch:
                    txt += f"; evaluated to epoch {reach:g} so far"
                ax.text(0.0, 1.02, txt, transform=ax.transAxes, va="bottom", fontsize=6.5, color="#52514e")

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
    xmax = max(float(summ.epoch.max()), 1.0)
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
    ap.add_argument("--final_epoch", type=float, default=500, help="last epoch of a complete run (t90 needs it)")
    ap.add_argument("--epochs", default="all",
                    help="'all' evaluated epochs, or only 'e20' / 'primary' / a comma list: compares runs evaluated "
                         "densely (pilot) and on E20 (P1-P3) on exactly the same epochs")
    ap.add_argument("--out_dir", default=None, help="where tables and figures go (default: --results_dir)")
    ap.add_argument("--repro_summary", default="results/dominoes/summary.csv",
                    help="Figure 2 reproduction summary (epoch-500 reference markers); '' to omit")
    args = ap.parse_args()

    df = load(args.results_dir)
    out = args.out_dir or args.results_dir
    os.makedirs(out, exist_ok=True)
    if not df.empty and args.epochs != "all":
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from dyn_schedules import epoch_list
        keep = np.array(epoch_list(args.epochs))
        df = df[np.isclose(df.epoch.to_numpy()[:, None], keep[None, :]).any(1)]
        print(f"epochs restricted to {args.epochs} ({len(keep)} points)")
    if df.empty:
        print(f"no dyn_*_curve.csv in {args.results_dir}; nothing to plot")
        return
    df.to_csv(os.path.join(out, "dynamics_long.csv"), index=False, float_format="%.6g")
    summ = summarise(df)
    summ.to_csv(os.path.join(out, "dynamics_summary.csv"), index=False, float_format="%.6g")
    t90 = t90_table(df, args.final_epoch)
    t90.to_csv(os.path.join(out, "dynamics_t90.csv"), index=False, float_format="%.6g")
    if len(t90):
        print(t90.to_string(index=False))
    repro = pd.read_csv(args.repro_summary) if args.repro_summary and os.path.exists(args.repro_summary) else None
    if not (summ.variant == "original").any():
        print("no original-variant runs yet: tables written, figures skipped")
    else:
        figure_wga(summ, repro, os.path.join(out, "dynamics_wga"), coverage(df), args.final_epoch)
        figure_groups(summ, os.path.join(out, "dynamics_groups"))


if __name__ == "__main__":
    main()
