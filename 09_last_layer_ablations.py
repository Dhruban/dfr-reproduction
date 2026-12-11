"""Last-layer analyses on cached features (CPU only): one paper ablation reproduced, three results beyond the paper.

Everything here re-fits only the last layer, on the penultimate-layer features that 04_eval_table1.py
cached for every Appendix-C base model (results/table9/base_seed<N>_embeddings.npz), so it needs no GPU.
All available base-model seeds are used.

    python 09_last_layer_ablations.py [--table9_dir results/table9] [--out_dir results/ablations]
        [--reps 10] [--jobs 8] [--only refits,classifiers,csens,sweep] [--standardise train|draw]

Analyses (all for DFR_Tr^Val on Waterbirds, i.e. the last layer is refit on the validation set):
  refits       Paper Table 10: number of averaged logistic-regression refits in {1, 3, 5, 10, 20}.
  classifiers  Beyond the paper: other linear classifiers as the last layer, under the same protocol
               (l1 / l2 logistic regression, linear SVM with l2 / l1 penalty, shrunk LDA, ridge classifier,
               difference of class means).  The two fixed-C l2 rows relate to the paper's "without l1
               regularization" ablation (Appendix C, 87.72 +- 0.42); the paper does not say what replaced
               the l1 penalty there, so no row is claimed to be that experiment.
  csens        Beyond the paper: worst-group accuracy as a function of a fixed C (no tuning), l1 and l2.
  sweep        Beyond the paper: the reweighting-set size sweep of 08_size_sweep.py on every base model.

Protocol for one run (a re-implementation of dfr_on_validation_tune / dfr_on_validation_eval in the
authors' dfr_evaluate_spurious.py, with their default options):
  tuning   shuffle the validation set and cut it in half; group-balance one half (all images of its smallest
           group, as many random images from each other group); standardise with that half's statistics; fit
           once per hyper-parameter value; keep the value with the best worst-group accuracy on the other half
           (first one in grid order on ties).  One split, as in the authors' code.
  final    standardise with the statistics of the *training* features (as the authors' code does); fit on
           `refits` group-balanced draws from the whole validation set (133 per group); average the weights.
  test     worst-group accuracy, and mean accuracy weighted by the training-set group proportions.
Differences from the authors' script: (i) the random draws and the solver are seeded here (their script seeds
neither), and for a given (base model, repetition) every setting sees the same split and the same balanced
draws, so settings are compared on identical data and a rerun gives identical numbers; (ii) each setting is
repeated `--reps` times per base model.

--standardise chooses the statistics used to standardise the features in the final fits:
  train  (default) mean and std of the training features, as the authors' code does;
  draw   mean and std of the balanced validation draw that is being fit, as the paper's text says and as
         08_size_sweep.py does.  Results then go to results/ablations_draw unless --out_dir is given, and the
         size sweep is skipped (it already uses this standardisation).
The tuning stage is the same in both (statistics of the balanced half that is fit).

Spread reported for each setting (worst-group accuracy and mean accuracy):
  sd_total   std over all runs (base models x repetitions): what one run of DFR on one base model varies by;
             the closest analogue of a "+-" obtained from one DFR run per base model.
  sd_models  std over base models of the per-model average: variation due to the feature extractor.
  sd_draws   average over base models of the std over repetitions: variation due to DFR's random draws.

Outputs in --out_dir: ablations_runs.csv (one row per run), ablations_summary.csv, ablations_tables.tex,
check_vs_authors_script.csv, refits.pdf/.png, classifiers.pdf/.png, c_sensitivity.pdf/.png; and in --beyond_dir:
size_sweep_all_runs.csv, size_sweep_all_summary.csv, size_sweep_all.pdf/.png.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # one thread per worker process; parallelism comes from --jobs

import argparse
import glob
import importlib.util
import json
import pickle
import re
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

GROUPS = ["landbird_on_land", "landbird_on_water", "waterbird_on_land", "waterbird_on_water"]  # g = 2*y + place
PAPER_GRID = [1.0, 0.7, 0.3, 0.1, 0.07, 0.03, 0.01]            # C values of Appendix C / the authors' code
WIDE_GRID = [10.0, 3.0, 1.0, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001, 0.0003, 0.0001]
MAX_REFITS = 20
# Paper Table 10, Waterbirds row: worst-group accuracy (mean, +-) by number of retrains
PAPER_TABLE10 = {1: (91.21, 1.82), 3: (92.88, 0.45), 5: (91.73, 1.25), 10: (93.13, 0.29), 20: (92.89, 0.19)}
PAPER_DFR_VAL = (92.9, 0.2)        # Table 9 / Table 2, DFR_Tr^Val worst-group accuracy
PAPER_NO_L1 = (87.72, 0.42)        # Appendix C, "without l1 regularization" (replacement not specified)

# (key, label, classifier kind, hyper-parameter grid [weakest regularisation first], name of the hyper-parameter)
CLASSIFIERS = [
    ("l1_paper", "l1 logistic, paper's C grid (DFR as in the paper)", "logreg_l1", PAPER_GRID, "C"),
    ("l1_wide", "l1 logistic, wider C grid", "logreg_l1", WIDE_GRID, "C"),
    ("l2_wide", "l2 logistic, wider C grid", "logreg_l2", WIDE_GRID, "C"),
    ("l2_c1", "l2 logistic, C = 1 fixed (scikit-learn default)", "logreg_l2", [1.0], "C"),
    ("l2_c100", "l2 logistic, C = 100 fixed (almost no penalty)", "logreg_l2", [100.0], "C"),
    ("svm_l2", "linear SVM, l2 penalty", "svm_l2", [1.0, 0.1, 0.01, 1e-3, 1e-4, 1e-5], "C"),
    ("svm_l1", "linear SVM, l1 penalty", "svm_l1", [1.0, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001], "C"),
    ("lda", "LDA, shrunk covariance", "lda", [0.01, 0.03, 0.1, 0.3, 0.6, 0.9], "shrinkage"),
    ("ridge", "ridge classifier (penalised least squares)", "ridge", [1.0, 10.0, 100.0, 1e3, 1e4, 1e5], "alpha"),
    ("centroid", "difference of class means (no fitting)", "centroid", [None], "-"),
]
# fixed-C grids; an l1 penalty with C below about 0.01 leaves no non-zero weight, an l2 penalty acts at much smaller C
CSENS_GRID = {"l1": [100.0, 10.0, 1.0, 0.3, 0.1, 0.03, 0.01, 0.003],
              "l2": [100.0, 10.0, 1.0, 0.1, 0.01, 1e-3, 1e-4, 1e-5, 1e-6]}


def quiet():
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)  # scikit-learn >= 1.8 deprecates `penalty`


def _sklearn_at_least(major, minor):
    import sklearn
    parts = sklearn.__version__.split(".")
    return (int(parts[0]), int(parts[1])) >= (major, minor)


def lda_shrunk(x, y, s):
    """Two-class LDA with covariance (1 - s) * S + s * (trace(S) / d) * I, S the pooled within-class covariance.

    Same classifier as scikit-learn's LinearDiscriminantAnalysis(solver="lsqr", shrinkage=s), computed through the
    Woodbury identity because there are fewer examples than features (the two agree to rounding error).
    """
    x = x.astype(np.float64)
    n, d = x.shape
    means, parts, priors = [], [], []
    for k in (0, 1):
        xk = x[y == k]
        means.append(xk.mean(0)); priors.append(len(xk) / n)
        parts.append((xk - means[-1]) * np.sqrt(priors[-1] / len(xk)))
    z = np.vstack(parts)                                   # S = z' z
    a = s * (z ** 2).sum() / d                             # s * trace(S) / d
    diff = means[1] - means[0]
    k_mat = (1 - s) * (z @ z.T) + a * np.eye(n)
    w = (diff - (1 - s) * z.T @ np.linalg.solve(k_mat, z @ diff)) / a
    b = -0.5 * float(w @ (means[0] + means[1])) + float(np.log(priors[1] / priors[0]))
    return w, b


def fit_linear(kind, x, y, h, rs=None):
    """Fit one linear classifier on standardised features; return (weights, intercept) of its decision function.

    rs seeds liblinear's internal shuffling, so that a rerun gives identical numbers."""
    if kind == "centroid":
        m0, m1 = x[y == 0].mean(0), x[y == 1].mean(0)
        w = (m1 - m0).astype(np.float64)
        return w, float(-w @ (m0 + m1) / 2)
    if kind in ("logreg_l1", "logreg_l2"):  # same call as the authors' script (liblinear, default iterations)
        if _sklearn_at_least(1, 8):
            clf = LogisticRegression(l1_ratio=1.0 if kind.endswith("l1") else 0.0, C=h, solver="liblinear", random_state=rs)
        else:
            clf = LogisticRegression(penalty=kind[-2:], C=h, solver="liblinear", random_state=rs)
    elif kind == "svm_l2":  # dual solver: fewer examples than features
        clf = LinearSVC(penalty="l2", loss="squared_hinge", dual=True, C=h, max_iter=5000, random_state=rs)
    elif kind == "svm_l1":
        clf = LinearSVC(penalty="l1", loss="squared_hinge", dual=False, C=h, max_iter=2000, random_state=rs)
    elif kind == "lda":
        return lda_shrunk(x, y, h)
    elif kind == "ridge":
        clf = RidgeClassifier(alpha=h)
    else:
        raise ValueError(kind)
    clf.fit(x, y)
    return np.ravel(clf.coef_).astype(np.float64), float(np.ravel(clf.intercept_)[0])


def group_acc(pred, y, g):
    correct = pred == y
    return np.array([correct[g == k].mean() if (g == k).any() else np.nan for k in range(4)])


def make_draws(g_val, rng):
    """The random choices of one DFR_Tr^Val run, in the order the authors' code makes them."""
    idx = rng.permutation(len(g_val))
    n_half = len(g_val) // 2
    sel, fit = idx[:n_half], idx[n_half:]
    by_group = [rng.permutation(fit[g_val[fit] == k]) for k in range(4)]
    m = min(len(b) for b in by_group)
    tune_fit = np.concatenate([b[:m] for b in by_group])
    final = []
    for _ in range(MAX_REFITS):
        by_group = [rng.permutation(np.where(g_val == k)[0]) for k in range(4)]
        m = min(len(b) for b in by_group)
        final.append(np.concatenate([b[:m] for b in by_group]))
    return dict(tune_fit=tune_fit, tune_sel=sel, final=final)


def run_setting(model, rep, setting, seed, standardise="train"):
    """One DFR_Tr^Val run for one (base model, repetition, setting)."""
    quiet()
    t0 = time.time()
    analysis, key, label, kind, grid, refits, x = setting
    rng = np.random.default_rng([seed, model["seed"], rep])  # same draws for every setting of this (model, rep)
    draws = make_draws(model["val_g"], rng)
    rs = int(rng.integers(2 ** 31 - 1))  # solver seed, drawn after the data draws so that those are unchanged
    yv, gv = model["val_y"], model["val_g"]

    best, best_wg = grid[0], np.nan
    if len(grid) > 1:
        fi, se = draws["tune_fit"], draws["tune_sel"]
        sc = StandardScaler().fit(model["val_x"][fi])
        xf, xs = sc.transform(model["val_x"][fi]), sc.transform(model["val_x"][se])
        best_wg = -1.0
        for h in grid:
            w, b = fit_linear(kind, xf, yv[fi], h, rs)
            wg = np.nanmin(group_acc((xs @ w + b > 0).astype(int), yv[se], gv[se]))
            if wg > best_wg:
                best, best_wg = h, wg

    ws, bs, nnz = [], [], []
    for d in draws["final"][:refits]:
        if standardise == "train":      # features already standardised with the training-set statistics
            w, b = fit_linear(kind, model["val_xs"][d], yv[d], best, rs)
        else:                           # standardise with the statistics of this draw, then express the
            sc = StandardScaler().fit(model["val_x"][d])          # fitted layer in terms of the raw features
            w, b = fit_linear(kind, sc.transform(model["val_x"][d]), yv[d], best, rs)
            w = w / sc.scale_
            b = b - float(w @ sc.mean_)
        ws.append(w); bs.append(b); nnz.append(int((w != 0).sum()))
    w, b = np.mean(ws, axis=0), float(np.mean(bs))
    x_test = model["test_xs"] if standardise == "train" else model["test_x"]
    acc = group_acc((x_test @ w + b > 0).astype(int), model["test_y"], model["test_g"])
    row = dict(analysis=analysis, key=key, setting=label, x=x, standardise=standardise, model_seed=model["seed"],
               rep=rep, refits=refits,
               chosen=best, tune_worst=100 * best_wg, worst=100 * acc.min(),
               mean=100 * float((model["train_w"] * acc).sum()),
               nnz_per_fit=float(np.mean(nnz)), nnz_averaged=int((w != 0).sum()),
               seconds=round(time.time() - t0, 2))
    row.update({f"acc_{n}": 100 * a for n, a in zip(GROUPS, acc)})
    return row


def load_model(path):
    d = np.load(path)
    seed = int(re.search(r"seed(\d+)", os.path.basename(path)).group(1))
    tr_x, tr_g = d["original_train_emb"].astype(np.float32), d["original_train_g"].astype(int)
    sc = StandardScaler().fit(tr_x)
    counts = np.bincount(tr_g, minlength=4)
    val_x = d["original_val_emb"].astype(np.float32)
    return dict(seed=seed, path=path, train_w=counts / counts.sum(), n_train=int(len(tr_g)),
                val_x=val_x, val_xs=sc.transform(val_x), val_y=d["original_val_y"].astype(int),
                val_g=d["original_val_g"].astype(int),
                test_x=d["original_test_emb"].astype(np.float32),
                test_xs=sc.transform(d["original_test_emb"].astype(np.float32)),
                test_y=d["original_test_y"].astype(int), test_g=d["original_test_g"].astype(int))


def sd(v):
    v = np.asarray(v, dtype=float)
    return float(np.std(v, ddof=1)) if len(v) > 1 else np.nan


def summarise(runs):
    rows = []
    for (analysis, key), r in runs.groupby(["analysis", "key"], sort=False):
        out = dict(analysis=analysis, key=key, setting=r.setting.iloc[0], x=r.x.iloc[0], standardise=r.standardise.iloc[0],
                   n_models=r.model_seed.nunique(), reps=int(r.groupby("model_seed").size().iloc[0]))
        for col in ("worst", "mean"):
            per_model = r.groupby("model_seed")[col]
            out[col] = float(per_model.mean().mean())
            out[f"{col}_sd_total"] = sd(r[col])
            out[f"{col}_sd_models"] = sd(per_model.mean())
            out[f"{col}_sd_draws"] = float(per_model.apply(sd).mean())
        out["worst_pm"] = f"{out['worst']:.1f} +- {out['worst_sd_total']:.1f}"
        out["mean_pm"] = f"{out['mean']:.1f} +- {out['mean_sd_total']:.1f}"
        chosen = pd.to_numeric(r.chosen, errors="coerce").dropna()
        out["chosen_median"] = float(chosen.median()) if len(chosen) else np.nan
        out["nnz_per_fit"] = float(r.nnz_per_fit.mean())
        out["seconds_per_run"] = float(r.seconds.mean())
        rows.append(out)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures (same style as 08_size_sweep.py)
BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#6b6b6b"


def _style(ax):
    ax.grid(axis="y", color="#e3e3e0", lw=0.6)
    ax.tick_params(labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#9a9a96")


def _save(fig, out_dir, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"{name}.{ext}"), dpi=200, bbox_inches="tight")


def fig_refits(summary, out_dir, plt):
    s = summary[summary.analysis == "refits"].sort_values("x")
    pos = np.arange(len(s))
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ax.errorbar(pos - 0.08, [PAPER_TABLE10[int(v)][0] for v in s.x], yerr=[PAPER_TABLE10[int(v)][1] for v in s.x],
                color=GREY, marker="s", ms=5, lw=1.4, capsize=2.5, elinewidth=1, label="Paper (Table 10)")
    ax.errorbar(pos + 0.08, s.worst, yerr=s.worst_sd_total, color=BLUE, marker="o", ms=5, lw=1.6, capsize=2.5,
                elinewidth=1, label=f"Ours ({int(s.n_models.iloc[0])} base models x {int(s.reps.iloc[0])} repetitions)")
    ax.set_xticks(pos); ax.set_xticklabels([str(int(v)) for v in s.x])
    ax.set_xlabel("Number of averaged last-layer refits", fontsize=9)
    ax.set_ylabel("Worst-group test accuracy (%)", fontsize=9)
    ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    ax.set_title("Error bars: paper's +- ; ours, std over all runs", fontsize=7.5, color="#52514e", loc="left")
    _style(ax); fig.tight_layout(); _save(fig, out_dir, "refits"); plt.close(fig)


def fig_classifiers(summary, erm, out_dir, plt):
    s = summary[summary.analysis == "classifiers"].iloc[::-1]
    pos = np.arange(len(s))
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 0.36 * len(s) + 1.3), sharey=True)
    for ax, col, title, ref in zip(axes, ("worst", "mean"), ("Worst-group test accuracy (%)", "Mean test accuracy (%)"),
                                   erm if erm else (None, None)):
        colors = [BLUE if k == "l1_paper" else ORANGE for k in s.key]
        for p, v, e, c in zip(pos, s[col], s[f"{col}_sd_total"], colors):
            ax.errorbar(v, p, xerr=e, color=c, marker="o", ms=5, capsize=2.5, elinewidth=1.2)
            ax.annotate(f"{v:.1f}", xy=(v, p), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=7, color="#52514e")
        if ref is not None and col == "mean":  # the ERM worst-group accuracy is far off this scale; it is given in the caption
            ax.axvline(ref, color=GREY, lw=1, ls="--", zorder=0)
            ax.annotate(f"ERM base model: {ref:.1f}", xy=(ref, len(s) - 0.5), xytext=(-3, 0), textcoords="offset points",
                        ha="right", fontsize=7.5, color="#52514e")
        ax.set_xlabel(title, fontsize=9)
        ax.set_yticks(pos); ax.set_yticklabels([tex_label(t) for t in s.setting], fontsize=8)
        ax.set_ylim(-0.6, len(s) - 0.2)
        _style(ax); ax.grid(axis="x", color="#e3e3e0", lw=0.6); ax.grid(axis="y", visible=False)
    axes[0].set_title(f"Mean and std over all runs ({int(s.n_models.iloc[0])} base models x {int(s.reps.iloc[0])} repetitions); "
                      "blue: the paper's method", fontsize=7.5, color="#52514e", loc="left")
    fig.tight_layout(); _save(fig, out_dir, "classifiers"); plt.close(fig)


def fig_csens(summary, out_dir, plt):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4), sharex=True)
    for pen, color, marker in (("l1", BLUE, "o"), ("l2", ORANGE, "s")):
        s = summary[(summary.analysis == "csens") & summary.key.str.startswith(pen)].sort_values("x")
        s = s[s.nnz_per_fit >= 1]  # with every weight at zero the classifier is a constant; kept in the CSV only
        axes[0].errorbar(s.x, s.worst, yerr=s.worst_sd_total, color=color, marker=marker, ms=5, lw=1.6, capsize=2.5,
                         elinewidth=1, label=rf"$\ell_{pen[1]}$ penalty")
        axes[1].plot(s.x, s.nnz_per_fit, color=color, marker=marker, ms=5, lw=1.6)
    for ax, ylabel in zip(axes, ("Worst-group test accuracy (%)", "Non-zero last-layer weights per fit (of 2048)")):
        ax.axvspan(min(PAPER_GRID), max(PAPER_GRID), color="#f0efec", zorder=0)
        ax.set_xscale("log"); ax.set_xlabel("C (inverse regularisation strength), fixed", fontsize=9)
        ax.set_ylabel(ylabel, fontsize=9); _style(ax)
    axes[1].set_yscale("log")
    for ax in axes:
        ax.annotate("paper's C grid", xy=(0.1, 0.0), xycoords=("data", "axes fraction"), xytext=(0, 4),
                    textcoords="offset points", ha="center", fontsize=7.5, color="#52514e")
    handles, lab = axes[0].get_legend_handles_labels()
    fig.legend(handles, lab, fontsize=8, frameon=False, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.05))
    fig.tight_layout(); _save(fig, out_dir, "c_sensitivity"); plt.close(fig)


def fig_sweep(summary, erm, n_models, reps, out_dir, plt):
    n_list = sorted(summary.n_per_group.unique())
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), sharex=True)
    labels = {"l1": r"DFR, $\ell_1$ penalty (paper's setting)", "l2": r"DFR, $\ell_2$ penalty"}
    for ax, col, ylabel, ref in zip(axes, ("worst", "mean"), ("Worst-group test accuracy (%)", "Mean test accuracy (%)"),
                                    erm if erm else (None, None)):
        for pen, color, marker in (("l1", BLUE, "o"), ("l2", ORANGE, "s")):
            s = summary[summary.penalty == pen].sort_values("n_per_group")
            if len(s):
                ax.errorbar(s.n_per_group, s[col], yerr=s[f"{col}_sd_total"], color=color, marker=marker, ms=5, lw=1.6,
                            capsize=2.5, elinewidth=1, label=labels[pen])
        if ref is not None:
            ax.axhline(ref, color=GREY, lw=1, ls="--", zorder=0)
            ax.annotate(f"ERM base model: {ref:.1f}", xy=(n_list[-1], ref), xytext=(0, 3), textcoords="offset points",
                        ha="right", fontsize=7.5, color="#52514e")
        ax.set_xscale("log"); ax.set_xlim(n_list[0] / 1.35, n_list[-1] * 1.2)
        ax.set_xticks(n_list); ax.set_xticklabels([str(n) for n in n_list], fontsize=8); ax.minorticks_off()
        ax.set_xlabel("Minority-group images $n$ in the shrunken validation set", fontsize=9)
        ax.set_ylabel(ylabel, fontsize=9); _style(ax)
    handles, lab = axes[0].get_legend_handles_labels()
    fig.legend(handles, lab, fontsize=8, frameon=False, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle(f"{n_models} base models x {reps} random shrinkages; bars: std over all runs", fontsize=8, color="#52514e", y=1.0)
    fig.tight_layout(); _save(fig, out_dir, "size_sweep_all"); plt.close(fig)


def tex_label(text):
    return text.replace("l1 ", r"$\ell_1$ ").replace("l2 ", r"$\ell_2$ ")


def write_tex(summary, path, n_models, reps, how=""):
    def pm(r, col):
        return f"{r[col]:.1f} $\\pm$ {r[f'{col}_sd_total']:.1f}"
    L = [f"% generated by 09_last_layer_ablations.py: {n_models} base models x {reps} repetitions; +- is the std over all runs",
         f"% standardisation of the final fits: {how}"]
    s = summary[summary.analysis == "refits"].sort_values("x")
    if len(s):
        L += [r"\begin{tabular}{l" + "c" * len(s) + "}", r"\hline",
              "Number of refits & " + " & ".join(str(int(v)) for v in s.x) + r" \\", r"\hline",
              "Paper (Table 10) & " + " & ".join(f"{PAPER_TABLE10[int(v)][0]:.1f} $\\pm$ {PAPER_TABLE10[int(v)][1]:.1f}" for v in s.x) + r" \\",
              "Ours & " + " & ".join(pm(r, "worst") for _, r in s.iterrows()) + r" \\",
              "Ours, std over random draws only & " + " & ".join(f"{r.worst_sd_draws:.1f}" for _, r in s.iterrows()) + r" \\",
              r"\hline", r"\end{tabular}", ""]
    s = summary[summary.analysis == "classifiers"]
    if len(s):
        L += [r"\begin{tabular}{lcc}", r"\hline", r"Last-layer classifier & Worst (\%) & Mean (\%) \\", r"\hline"]
        L += [f"{tex_label(r.setting)} & {pm(r, 'worst')} & {pm(r, 'mean')} \\\\" for _, r in s.iterrows()]
        L += [r"\hline", r"\end{tabular}", ""]
    s = summary[summary.analysis == "csens"]
    if len(s):
        for pen in ("l1", "l2"):
            t = s[s.key.str.startswith(pen)].sort_values("x", ascending=False)
            L += [r"\begin{tabular}{l" + "c" * len(t) + "}", r"\hline",
                  rf"$C$ ($\ell_{pen[1]}$ penalty) & " + " & ".join(f"{v:g}" for v in t.x) + r" \\", r"\hline",
                  r"Worst (\%) & " + " & ".join(pm(r, "worst") for _, r in t.iterrows()) + r" \\", r"\hline", r"\end{tabular}", ""]
    open(path, "w").write("\n".join(L) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--table9_dir", default="results/table9")
    p.add_argument("--out_dir", default="results/ablations")
    p.add_argument("--beyond_dir", default="results/beyond")
    p.add_argument("--reps", type=int, default=10, help="independent repetitions of DFR's random draws per base model")
    p.add_argument("--sweep_reps", type=int, default=10)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--only", default="refits,classifiers,csens,sweep")
    p.add_argument("--standardise", default="train", choices=["train", "draw"],
                   help="statistics for standardising the final fits: training features (authors' code) or the "
                        "balanced validation draw being fit (paper's text, 08_size_sweep.py)")
    p.add_argument("--sweep_script", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "08_size_sweep.py"))
    args = p.parse_args()
    quiet()
    only = args.only.split(",")
    if args.standardise == "draw":
        if args.out_dir == p.get_default("out_dir"):
            args.out_dir = "results/ablations_draw"
        only = [a for a in only if a != "sweep"]  # the size sweep already standardises on each draw
    os.makedirs(args.out_dir, exist_ok=True); os.makedirs(args.beyond_dir, exist_ok=True)
    how = {"train": "training-set statistics (authors' code)", "draw": "statistics of each balanced draw (paper's text)"}
    print(f"standardisation of the final fits: {how[args.standardise]}; outputs in {args.out_dir}")

    paths = sorted(glob.glob(os.path.join(args.table9_dir, "base_seed*_embeddings.npz")),
                   key=lambda q: int(re.search(r"seed(\d+)", os.path.basename(q)).group(1)))
    assert paths, f"no base_seed*_embeddings.npz in {args.table9_dir}"
    models = [load_model(q) for q in paths]
    print(f"{len(models)} base model(s): seeds {[m['seed'] for m in models]}; validation groups "
          f"{np.bincount(models[0]['val_g'], minlength=4).tolist()}, test groups {np.bincount(models[0]['test_g'], minlength=4).tolist()}")

    # ERM reference (average over the base models) from 04_eval_table1.py's JSON files
    erm = []
    for m in models:
        j = os.path.join(args.table9_dir, f"base_seed{m['seed']}.json")
        if os.path.exists(j):
            t = json.load(open(j))["sets"]["original_test"]
            erm.append((t["worst_group_acc"], t["adjusted_mean_acc"]))
    erm = tuple(np.mean(erm, axis=0)) if erm else None

    # (analysis, key, label, classifier kind, grid, refits, x)
    settings = []
    if "refits" in only:
        settings += [("refits", f"refits_{r}", f"l1 logistic, {r} refit(s)", "logreg_l1", PAPER_GRID, r, r) for r in PAPER_TABLE10]
    if "classifiers" in only:
        settings += [("classifiers", k, label, kind, grid, MAX_REFITS, np.nan) for k, label, kind, grid, _ in CLASSIFIERS]
    if "csens" in only:
        settings += [("csens", f"{pen}_C{c:g}", f"{pen} logistic, C = {c:g} fixed", f"logreg_{pen}", [c], MAX_REFITS, c)
                     for pen in ("l1", "l2") for c in CSENS_GRID[pen]]

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if settings:
        t0 = time.time()
        tasks = [(m, r, s) for m in models for r in range(args.reps) for s in settings]
        print(f"{len(settings)} settings x {len(models)} models x {args.reps} repetitions = {len(tasks)} runs on {args.jobs} processes")
        rows = Parallel(n_jobs=args.jobs, verbose=0)(delayed(run_setting)(m, r, s, args.seed, args.standardise) for m, r, s in tasks)
        runs = pd.DataFrame(rows)
        runs.to_csv(os.path.join(args.out_dir, "ablations_runs.csv"), index=False)
        summary = summarise(runs)
        summary.to_csv(os.path.join(args.out_dir, "ablations_summary.csv"), index=False)
        json.dump({k: dict(label=label, classifier=kind, hyperparameter=name, grid=grid) for k, label, kind, grid, name in CLASSIFIERS},
                  open(os.path.join(args.out_dir, "classifier_grids.json"), "w"), indent=2)
        write_tex(summary, os.path.join(args.out_dir, "ablations_tables.tex"), len(models), args.reps, how[args.standardise])
        print(f"done in {time.time() - t0:.0f} s\n")
        show = ["setting", "worst_pm", "mean_pm", "worst_sd_models", "worst_sd_draws", "chosen_median", "nnz_per_fit"]
        for a, title in (("refits", "Paper Table 10 (number of refits)"), ("classifiers", "Other last-layer classifiers"),
                         ("csens", "Fixed C, no tuning")):
            s = summary[summary.analysis == a]
            if len(s):
                print(f"--- {title}: worst_pm / mean_pm are mean +- std over all {len(models)} x {args.reps} runs")
                if a == "refits":
                    s = s.assign(paper=[f"{PAPER_TABLE10[int(v)][0]:.2f} +- {PAPER_TABLE10[int(v)][1]:.2f}" for v in s.x])
                    show_a = ["setting", "paper"] + show[1:]
                else:
                    show_a = show
                s = s.assign(chosen_median=s.chosen_median.map(lambda v: f"{v:g}"))
                print(s[show_a].to_string(index=False, float_format=lambda v: f"{v:.2f}"), "\n")
        if "refits" in only:
            fig_refits(summary, args.out_dir, plt)
        if "classifiers" in only:
            fig_classifiers(summary, erm, args.out_dir, plt)
        if "csens" in only:
            fig_csens(summary, args.out_dir, plt)

        # sanity check: our re-implementation (paper grid, 20 refits) next to the authors' script on the same checkpoint
        ref = runs[runs.key.isin(["l1_paper", "refits_20"])].drop_duplicates(["model_seed", "rep"])
        chk = []
        for m in models:
            pk = os.path.join(args.table9_dir, f"base_seed{m['seed']}_dfr.pkl")
            r = ref[ref.model_seed == m["seed"]]
            row = dict(model_seed=m["seed"], ours_worst_mean=r.worst.mean(), ours_worst_min=r.worst.min(), ours_worst_max=r.worst.max(),
                       ours_C_values=" ".join(f"{c:g}" for c in sorted(r.chosen.unique())))
            if os.path.exists(pk):
                d = pickle.load(open(pk, "rb"))["dfr_val_results"]
                row.update(authors_script_worst=100 * float(np.min(d["test_accs"])), authors_script_C=d["best_hypers"][0])
            chk.append(row)
        if len(ref):
            chk = pd.DataFrame(chk)
            chk.to_csv(os.path.join(args.out_dir, "check_vs_authors_script.csv"), index=False)
            print("--- check: DFR_Tr^Val worst-group accuracy, this script (over repetitions) vs one run of the authors' script")
            print(chk.to_string(index=False, float_format=lambda v: f"{v:.2f}"), "\n")

    if "sweep" in only:
        t0 = time.time()
        spec = importlib.util.spec_from_file_location("size_sweep", args.sweep_script)
        sw = importlib.util.module_from_spec(spec); spec.loader.exec_module(sw)
        n_list, rows = [5, 10, 20, 35, 50, 75, 100, 133], []
        for m in models:
            sets = sw.load_sets(m["path"])
            max_n = int(np.bincount(sets["original_val"]["g"], minlength=4).min())
            out = Parallel(n_jobs=args.jobs, verbose=0)(
                delayed(sw.one_run)(sets, n, r, pen, m["train_w"], args.seed, MAX_REFITS, "natural", max_n)
                for pen in ("l1", "l2") for n in n_list if n <= max_n for r in range(args.sweep_reps))
            rows += [dict(model_seed=m["seed"], **o) for o in out]
        sruns = pd.DataFrame(rows).rename(columns={"adj_mean": "mean"})
        sruns.to_csv(os.path.join(args.beyond_dir, "size_sweep_all_runs.csv"), index=False)
        srows = []
        for (pen, n), r in sruns.groupby(["penalty", "n_per_group"], sort=False):
            o = dict(penalty=pen, n_per_group=n, n_available=int(r.n_available.iloc[0]), n_models=r.model_seed.nunique(), reps=args.sweep_reps)
            for col in ("worst", "mean"):
                pm_ = r.groupby("model_seed")[col]
                o.update({col: float(pm_.mean().mean()), f"{col}_sd_total": sd(r[col]), f"{col}_sd_models": sd(pm_.mean()),
                          f"{col}_sd_draws": float(pm_.apply(sd).mean())})
            o["worst_pm"] = f"{o['worst']:.1f} +- {o['worst_sd_total']:.1f}"; o["mean_pm"] = f"{o['mean']:.1f} +- {o['mean_sd_total']:.1f}"
            srows.append(o)
        ssum = pd.DataFrame(srows)
        ssum.to_csv(os.path.join(args.beyond_dir, "size_sweep_all_summary.csv"), index=False)
        fig_sweep(ssum, erm, len(models), args.sweep_reps, args.beyond_dir, plt)
        print(f"--- size sweep on {len(models)} base model(s), {args.sweep_reps} shrinkages each ({time.time() - t0:.0f} s)")
        print(ssum[["penalty", "n_per_group", "n_available", "worst_pm", "mean_pm", "worst_sd_models", "worst_sd_draws"]]
              .to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(f"\noutputs in {args.out_dir} and {args.beyond_dir}")


if __name__ == "__main__":
    main()
