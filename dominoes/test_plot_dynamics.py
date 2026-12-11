"""Regression tests for plot_dynamics.py on incomplete experimental matrices (CPU, seconds, synthetic data).

    python dominoes/test_plot_dynamics.py [--work_dir <scratch dir>] [--old <path to a previous plot_dynamics.py>]

Synthetic dyn_*_curve.csv files in the exact format eval_dynamics.write_curve produces (same columns,
the 71-snapshot dense schedule, partial runs evaluated in ascending epoch order as eval_dynamics does):
  pilot      the D9 pilot's state: MNIST-Fashion 100% complete, MNIST-CIFAR 99% complete, MNIST-CIFAR 100%
             evaluated on 51 of 71 snapshots -> a 2 x 2 grid with a missing (Fashion, 99%) panel. This is the
             configuration that raised "ValueError: cannot convert float NaN to integer".
  seeds      unequal seeds: (MNIST-MNIST, 95%) with 3 seeds, one of them partial; (MNIST-MNIST, 99%) 1 seed
  sparse     a single run with only epoch 0 evaluated; another missing the Original metric at some epochs and
             the spurious/train extras entirely (--no_extras); NaN group accuracies
  coreonly   only a Core-Only run (no original-variant runs): tables, no figures, no error
  empty      no curve files at all
Checks: no exception; figures and tables written when there is something to plot; partial runs are marked
complete=False and get no t90 / criterion; complete runs' t90 equals an independent recomputation; seed counts
are correct; existing columns of dynamics_t90.csv are unchanged for complete runs (compared with --old if given).
"""
import argparse
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import plot_dynamics as pdyn  # noqa: E402

DENSE = "0,0.125,0.25,0.5,0.75,1-10,12-20:2,25-50:5,60-500:10"


def dense_epochs():
    out = []
    for part in DENSE.split(","):
        if "-" in part:
            rng, _, step = part.partition(":")
            a, b = map(float, rng.split("-"))
            out += list(np.arange(a, b + 1e-9, float(step) if step else 1.0))
        else:
            out.append(float(part))
    return sorted(set(out))


EPOCHS = dense_epochs()
assert len(EPOCHS) == 71


def curve(pair, corr, seed, variant="original", n_eval=None, seed_shift=0.0, drop_original_at=(), extras=True,
          decoded_shape="rise"):
    """Long-format rows of one run, as eval_dynamics.curve_rows writes them."""
    tag = {1.0: "p100", 0.99: "p99", 0.95: "p95"}[corr] if variant == "original" else "coreonly"
    run = f"dyn_{pair}_{tag}_seed{seed}"
    rows = []
    eps = EPOCHS[:n_eval] if n_eval else EPOCHS
    for t in eps:
        x = np.log1p(t) / np.log1p(500)
        dec = (0.6 + 0.35 * x if decoded_shape == "rise" else 0.6 - 0.02 * x) + seed_shift
        org = 0.0 if corr == 1.0 else 0.8 * x ** 2
        base = dict(run=run, pair=pair, corr=corr, variant=variant, seed=seed, epoch=t, global_step=int(t * 100), lr=0.01)
        metrics = {"decoded" if variant == "original" else "optimal_decoded": dec,
                   "original" if variant == "original" else "optimal": org, "coreonly": 0.5 * x}
        if extras:
            metrics.update(spurious_decoded=0.97, train=0.99)
        for m, v in metrics.items():
            if m == "original" and t in drop_original_at:
                continue
            g = [min(1, v + 0.1), v, v, min(1, v + 0.1)]
            if m == "train" and corr == 1.0:
                g = [0.99, np.nan, np.nan, 0.99]  # empty minority groups at p = 1.00
            rows.append(dict(base, metric=m, wga=v, mean=v + 0.05, g0_y0_s0=g[0], g1_y0_s1=g[1], g2_y1_s0=g[2], g3_y1_s1=g[3]))
    return run, pd.DataFrame(rows).sort_values(["metric", "epoch"])


def write(d, runs):
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    for run, df in runs:
        df.to_csv(os.path.join(d, f"{run}_curve.csv"), index=False, float_format="%.6g")


def plot(d, script=None):
    script = script or os.path.join(HERE, "plot_dynamics.py")
    return subprocess.run([sys.executable, script, "--results_dir", d, "--repro_summary",
                           os.path.join(HERE, "..", "results", "dominoes", "summary.csv")], capture_output=True, text=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work_dir", default=os.path.join("/tmp", "test_plot_dynamics"))
    ap.add_argument("--old", default=None, help="previous plot_dynamics.py, to show the regression and compare outputs")
    args = ap.parse_args()
    w = os.path.abspath(args.work_dir)
    res = {}

    def check(name, cond, detail=""):
        res[name] = bool(cond)
        print(f"{'PASS' if cond else 'FAIL'}  {name}{'' if cond else '   ' + str(detail)[-800:]}", flush=True)

    figs = ("dynamics_wga.png", "dynamics_wga.pdf", "dynamics_groups.png", "dynamics_groups.pdf")
    tables = ("dynamics_long.csv", "dynamics_summary.csv", "dynamics_t90.csv")

    # ---- pilot -------------------------------------------------------------------------------------------------
    d = os.path.join(w, "pilot")
    write(d, [curve("mnist-fashion", 1.0, 1, decoded_shape="flat"), curve("mnist-cifar", 0.99, 1),
              curve("mnist-cifar", 1.0, 1, n_eval=51, decoded_shape="flat")])
    if args.old:
        p = plot(d, args.old)
        check("pilot_old_version_reproduces_the_bug", p.returncode != 0 and "cannot convert float NaN to integer" in p.stderr, p.stderr)
        write(d, [curve("mnist-fashion", 1.0, 1, decoded_shape="flat"), curve("mnist-cifar", 0.99, 1),
                  curve("mnist-cifar", 1.0, 1, n_eval=51, decoded_shape="flat")])
    p = plot(d)
    check("pilot_runs", p.returncode == 0, p.stderr)
    check("pilot_outputs", all(os.path.exists(os.path.join(d, f)) for f in figs + tables))
    t = pd.read_csv(os.path.join(d, "dynamics_t90.csv")).set_index("run")
    part = t.loc["dyn_mnist-cifar_p100_seed1"]
    check("pilot_partial_run_flagged", (not part.complete) and part.last_epoch == EPOCHS[50] and part.epochs_evaluated == 51
          and pd.isna(part.get("t90")) and pd.isna(part.get("early_core_criterion_met")) and "incomplete" in part.note, part.to_dict())
    full = t.loc["dyn_mnist-cifar_p99_seed1"]
    dec = curve("mnist-cifar", 0.99, 1)[1].query("metric == 'decoded'").set_index("epoch").wga * 100
    g = (dec - dec.loc[0]) / (dec.loc[500] - dec.loc[0])
    check("pilot_complete_run_t90", bool(full.complete) and np.isclose(full.t90, g[g >= 0.9].index.min()) and full.last_epoch == 500, full.to_dict())
    flat = t.loc["dyn_mnist-fashion_p100_seed1"]
    check("pilot_p100_t90_undefined_note", bool(flat.complete) and pd.isna(flat.get("t90")) and "undefined" in flat.note)
    cov = pdyn.coverage(pdyn.load(d))
    check("pilot_coverage", pdyn._lookup(cov, "mnist-cifar", 1.0) == (1, EPOCHS[50]) and pdyn._lookup(cov, "mnist-fashion", 0.99)[0] == 0
          and pdyn._lookup(cov, "mnist-cifar", 0.99) == (1, 500.0), cov)

    # ---- seeds -------------------------------------------------------------------------------------------------
    d = os.path.join(w, "seeds")
    write(d, [curve("mnist-mnist", 0.95, s, seed_shift=0.01 * s, n_eval=None if s < 3 else 30) for s in (1, 2, 3)]
          + [curve("mnist-mnist", 0.99, 1)])
    p = plot(d)
    check("seeds_runs", p.returncode == 0 and all(os.path.exists(os.path.join(d, f)) for f in figs), p.stderr)
    cov = pdyn.coverage(pdyn.load(d))
    check("seeds_coverage", pdyn._lookup(cov, "mnist-mnist", 0.95) == (3, EPOCHS[29]) and pdyn._lookup(cov, "mnist-mnist", 0.99) == (1, 500.0), cov)
    s = pd.read_csv(os.path.join(d, "dynamics_summary.csv"))
    s = s[(s.metric == "decoded") & np.isclose(s["corr"], 0.95)].set_index("epoch").wga_count
    check("seeds_summary_counts", s.loc[0] == 3 and s.loc[500] == 2, s.loc[[0, 500]].to_dict())

    # ---- sparse --------------------------------------------------------------------------------------------------
    d = os.path.join(w, "sparse")
    write(d, [curve("mnist-fashion", 0.95, 1, n_eval=1), curve("mnist-fashion", 0.99, 1, drop_original_at=(0.5, 500.0), extras=False)])
    p = plot(d)
    check("sparse_runs", p.returncode == 0 and all(os.path.exists(os.path.join(d, f)) for f in figs), p.stderr)
    t = pd.read_csv(os.path.join(d, "dynamics_t90.csv")).set_index("run")
    check("sparse_epoch0_only_note", t.loc["dyn_mnist-fashion_p95_seed1"].note == "only epoch 0 evaluated")
    r = t.loc["dyn_mnist-fashion_p99_seed1"]
    check("sparse_missing_original_is_nan_not_error", bool(r.complete) and pd.isna(r.original_last) and not pd.isna(r.t90), r.to_dict())

    # ---- coreonly only / empty ----------------------------------------------------------------------------------------
    d = os.path.join(w, "coreonly")
    write(d, [curve("mnist-cifar", 0.95, 1, variant="coreonly")])
    p = plot(d)
    check("coreonly_only_runs", p.returncode == 0 and os.path.exists(os.path.join(d, "dynamics_t90.csv"))
          and not os.path.exists(os.path.join(d, "dynamics_wga.png")) and "figures skipped" in p.stdout, p.stdout + p.stderr)
    d = os.path.join(w, "empty")
    write(d, [])
    p = plot(d)
    check("empty_runs", p.returncode == 0 and "nothing to plot" in p.stdout, p.stderr)

    # ---- unchanged results for complete runs (vs the previous version, on a complete matrix) ------------------------
    if args.old:
        d1, d2 = os.path.join(w, "cmp_old"), os.path.join(w, "cmp_new")
        runs = [curve(pr, c, 1) for pr in ("mnist-mnist", "mnist-fashion") for c in (0.99, 0.95)]
        write(d1, runs); write(d2, runs)
        p1, p2 = plot(d1, args.old), plot(d2)
        a, b = pd.read_csv(os.path.join(d1, "dynamics_t90.csv")), pd.read_csv(os.path.join(d2, "dynamics_t90.csv"))
        same = all(a[c].equals(b[c]) or np.allclose(a[c], b[c], equal_nan=True) for c in a.columns if c in b.columns and a[c].dtype != object)
        check("complete_matrix_t90_unchanged_vs_old", p1.returncode == 0 and p2.returncode == 0 and same and set(a.columns) <= set(b.columns),
              (p1.stderr, p2.stderr, set(a.columns) - set(b.columns)))
        check("complete_matrix_summary_identical_vs_old",
              open(os.path.join(d1, "dynamics_summary.csv")).read() == open(os.path.join(d2, "dynamics_summary.csv")).read())

    print(f"{sum(res.values())}/{len(res)} checks passed")
    sys.exit(0 if all(res.values()) else 1)


if __name__ == "__main__":
    main()
