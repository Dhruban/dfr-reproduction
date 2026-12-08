"""D9 P0: decoder-noise and feature diagnostics on EXISTING snapshots (CPU; no training, no new snapshots).

Scope (fixed in notes/EXTENSION_D_training_dynamics.md §13.1):
  runs    the three pilot runs (dyn_mnist-cifar_p99/p100, dyn_mnist-fashion_p100, seed 1)
  epochs  P0 = 0, 1, 10, 30, 60, 100, 200, 300, 400, 500 (all in the dense snapshot set)
  plus, if present on the cluster, the Figure 2 reproduction's saved epoch-500 features
  (logs/dominoes/dom_<pilot setting>_seed{1,2,3}/features.npz) with --features_npz.

Per (run, epoch), with the snapshot's 64-d penultimate features of the balanced validation set (DFR's
reweighting data) and of the test set:
  reference      the unchanged Figure 2 decoder (evaluate.decode); `reproduces_stored` = it equals the decoded
                 result stored by eval_dynamics.py for that snapshot (WGA, C, group accuracies).
  val_boot       R refits of the SAME decoder procedure (stratified half split, C chosen on the second half,
                 refit on all) on group-stratified bootstrap resamples of the validation set (resample r uses
                 split seed 10000*seed + r): the decoder-fit noise from the finite reweighting set. (Varying the
                 half split alone would only change the chosen C, whose effect is already in decoded_by_C.)
  test_boot      B group-stratified bootstrap resamples of the test set, scoring the reference decoder: the
                 evaluation noise of a WGA measured on 4 x 500 test images.
  total          each val_boot decoder scored on its own independent test bootstrap: both noise sources.
  features       mean L2 norm; effective rank (exp of the spectral entropy of the centred features) and
                 participation ratio; dead dimensions (std < 1e-6); mean over dimensions of the fraction of
                 variance explained by the core label y and by the spurious label s (balanced val set, so y and
                 s are independent there); linear CKA to the epoch-0 features of the same run.
  weights        L2 norm of all trainable parameters, of the last (64-channel) stage and of the linear head.
  timing         seconds per liblinear fit (to plan evaluation costs).

    python dominoes/dyn_p0.py --run_dir logs/dominoes_dynamics/dyn_mnist-cifar_p100_seed1 \\
        --data_root $DATA_ROOT/dominoes_src --out_dir results/dominoes_dynamics/p0 [--shard 0/2] [--workers 8]
    python dominoes/dyn_p0.py --features_npz logs/dominoes/dom_mnist-cifar_p100_seed1/features.npz --seed 1 \\
        --out_dir results/dominoes_dynamics/p0
    python dominoes/dyn_p0.py --summarize --out_dir results/dominoes_dynamics/p0

Resumable: an existing <out_dir>/<run>/ep*.json is skipped (--force recomputes). The summary writes
p0_decoder_noise.csv, p0_features.csv and p0_diagnostics.{png,pdf}.
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from dyn_schedules import epoch_list, shard_of  # noqa: E402


# ---------------------------------------------------------------------------------------------- decoder noise
def _fit_score(fv_tr, y_tr, fv_ev, y_ev, g_ev, C, seed, fit_seed):
    """Standardise on the fit set, fit liblinear l1 (evaluate.fit_lr), return (wga, predictions, seconds, nnz)."""
    if HERE not in sys.path:  # joblib worker processes
        sys.path.insert(0, HERE)
    from sklearn.preprocessing import StandardScaler
    from evaluate import fit_lr, wga_np
    t0 = time.time()
    sc = StandardScaler().fit(fv_tr)
    clf = fit_lr(sc.transform(fv_tr), y_tr, C, fit_seed)
    pred = clf.predict(sc.transform(fv_ev))
    wga = wga_np(pred, y_ev, g_ev)[0] if g_ev is not None else None
    return wga, pred, time.time() - t0, int((clf.coef_ != 0).sum())


def strat_boot(g, rng):
    """Indices of a bootstrap resample stratified by group (each group keeps its size)."""
    return np.concatenate([rng.choice(np.nonzero(g == k)[0], size=(g == k).sum(), replace=True)
                           for k in np.unique(g)])


def half_split(g, rng):
    """evaluate.decode's stratified half split (same RNG calls in the same order)."""
    first = np.zeros(len(g), dtype=bool)
    for k in range(4):
        ix = rng.permutation(np.nonzero(g == k)[0])
        first[ix[: len(ix) // 2]] = True
    return first


def decode_procedure(fv, yv, gv, ft, yt, gt, seed, split_seed):
    """evaluate.decode with the half split drawn from default_rng(split_seed), run serially (one process).
    With split_seed == seed and the original arrays this is exactly evaluate.decode (checked by the tests)."""
    from evaluate import C_GRID, wga_np
    first = half_split(gv, np.random.default_rng(split_seed))
    tune = [_fit_score(fv[first], yv[first], fv[~first], yv[~first], gv[~first], C, seed, seed) for C in C_GRID]
    tune_wga = {C: t[0] for C, t in zip(C_GRID, tune)}
    best = max(C_GRID, key=lambda c: (tune_wga[c], -c))
    _, pred, sec, nnz = _fit_score(fv, yv, ft, yt, gt, best, seed, seed)
    wga, accs = wga_np(pred, yt, gt)
    return dict(wga=wga, mean=float((pred == yt).mean()), group_accs=accs, C=best, nonzero_coefs=nnz,
                tune_wga={str(k): v for k, v in tune_wga.items()},
                fit_seconds=[round(t[2], 3) for t in tune] + [round(sec, 3)]), pred


def _resample(fv, yv, gv, ft, yt, gt, seed, r):
    """r = 0: the reference decoder on the original validation set; r >= 1: on a stratified bootstrap of it."""
    if r == 0:
        return decode_procedure(fv, yv, gv, ft, yt, gt, seed, seed)
    ix = strat_boot(gv, np.random.default_rng(10_000 * seed + r))
    return decode_procedure(fv[ix], yv[ix], gv[ix], ft, yt, gt, seed, 10_000 * seed + r)


def boot_wga(pred, yt, gt, idx_list):
    from evaluate import wga_np
    return np.array([wga_np(pred[ix], yt[ix], gt[ix])[0] for ix in idx_list])


def decoder_noise(fv, yv, gv, ft, yt, gt, seed, R, B, workers):
    """Reference decoder + R validation-bootstrap refits, in parallel over processes (each liblinear fit is
    single-threaded, so this is where the CPUs of the job are used)."""
    from joblib import Parallel, delayed
    out = Parallel(n_jobs=min(workers, R + 1), backend="loky")(
        delayed(_resample)(fv, yv, gv, ft, yt, gt, seed, r) for r in range(R + 1))
    (ref, pred), boots = out[0], out[1:]
    rng = np.random.default_rng(10_000 * seed)
    test_idx = [strat_boot(gt, rng) for _ in range(B)]
    tb = boot_wga(pred, yt, gt, test_idx)
    vb = []
    for r, (res, p) in enumerate(boots, start=1):
        res["total_wga"] = float(boot_wga(p, yt, gt, [test_idx[r % B]])[0])  # an independent test resample
        vb.append(res)
    q = lambda a, p: float(np.percentile(a, p))  # noqa: E731
    sd = lambda a: float(np.std(a, ddof=1)) if len(a) > 1 else float("nan")  # noqa: E731
    return dict(
        reference=ref,
        test_boot=dict(B=B, sd=sd(tb), q025=q(tb, 2.5), q50=q(tb, 50), q975=q(tb, 97.5)),
        val_boot=dict(R=R, runs=vb, wga=[v["wga"] for v in vb], sd=sd([v["wga"] for v in vb]),
                      mean=float(np.mean([v["wga"] for v in vb])), C=[v["C"] for v in vb]),
        total=dict(wga=[v["total_wga"] for v in vb], sd=sd([v["total_wga"] for v in vb])))


# ---------------------------------------------------------------------------------------------- features
def linear_cka(x, y):
    x = x - x.mean(0)
    y = y - y.mean(0)
    hsic = np.linalg.norm(y.T @ x) ** 2
    return float(hsic / (np.linalg.norm(x.T @ x) * np.linalg.norm(y.T @ y)))


def explained_fraction(x, lab):
    """Mean over non-dead dimensions of between-class variance / total variance for label `lab`."""
    keep = x.std(0) > 1e-6
    x = x[:, keep]
    mu = x.mean(0)
    tot = ((x - mu) ** 2).sum(0)
    between = sum((lab == c).sum() * (x[lab == c].mean(0) - mu) ** 2 for c in np.unique(lab))
    return float(np.mean(between / tot)) if keep.any() else float("nan")


def feature_stats(fv, yv, sv, f0=None):
    xc = fv - fv.mean(0)
    sing = np.linalg.svd(xc, compute_uv=False)
    lam = sing ** 2
    p = lam / lam.sum() if lam.sum() > 0 else lam
    nz = p[p > 0]
    out = dict(norm_mean=float(np.linalg.norm(fv, axis=1).mean()), eff_rank=float(np.exp(-(nz * np.log(nz)).sum())),
               participation_ratio=float(lam.sum() ** 2 / (lam ** 2).sum()) if lam.sum() > 0 else 0.0,
               dead_dims=int((fv.std(0) < 1e-6).sum()), var_frac_core=explained_fraction(fv, yv),
               var_frac_spurious=explained_fraction(fv, sv))
    if f0 is not None:
        out["cka_to_init"] = linear_cka(fv, f0)
    return out


def weight_stats(sd):
    import torch
    norm = lambda keys: float(torch.sqrt(sum((sd[k].double() ** 2).sum() for k in keys)))  # noqa: E731
    params = [k for k in sd if sd[k].is_floating_point() and "running_" not in k]
    last_stage = tuple(f"layers.{i}." for i in (6, 7, 8))  # ResNet-20: blocks 6-8 = the 64-channel stage
    return dict(w_all=norm(params), w_last_stage=norm([k for k in params if k.startswith(last_stage)]),
                w_head=norm([k for k in params if k.startswith("fc.")]))


# ---------------------------------------------------------------------------------------------- drivers
def write_json(path, obj):
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def run_snapshots(args):
    import torch
    from data import build
    from eval_dynamics import init_weights
    from evaluate import extract
    from resnet20 import ResNet20
    from train import snapshot_name

    run = os.path.basename(os.path.normpath(args.run_dir))
    targs = json.load(open(os.path.join(args.run_dir, "args.json")))
    assert targs["variant"] == "original", "P0 is defined for original-variant runs"
    snap_dir = args.snapshot_dir or targs.get("snapshot_dir") or os.path.join(args.run_dir, "snapshots")
    out_run = os.path.join(args.out_dir, run)
    os.makedirs(out_run, exist_ok=True)
    epochs = shard_of(sorted(epoch_list(args.epochs)), args.shard)
    todo = [t for t in epochs if args.force or not os.path.exists(os.path.join(out_run, snapshot_name(t).replace(".pt", ".json")))]
    print(f"{run}: {len(epochs)} P0 epochs in this job ({args.shard or 'all'}), {len(todo)} to do; "
          f"R={args.val_boot} val resamples, B={args.test_boot} test resamples, {args.workers} workers", flush=True)
    if not todo:
        return
    data = build(targs["pair"], targs["corr"], targs["seed"], args.data_root, variant=targs["variant"])
    va, te = data["val"], data["test"]
    yv, gv, sv, yt, gt = (a.numpy() for a in (va["y"], va["g"], va["s"], te["y"], te["g"]))
    model = ResNet20()
    model.load_state_dict(init_weights(targs["seed"]))
    f0 = extract(model, va["x"], "cpu")
    for t in todo:
        t0 = time.time()
        if t == 0:
            sd = init_weights(targs["seed"])
        else:
            path = os.path.join(snap_dir, snapshot_name(t))
            if not os.path.exists(path):
                print(f"  epoch {t:g}: snapshot missing ({path}); skipped", flush=True)
                continue
            sd = torch.load(path, map_location="cpu", weights_only=False)["model"]
        model.load_state_dict(sd)
        fv, ft = extract(model, va["x"], "cpu"), extract(model, te["x"], "cpu")
        res = dict(run=run, pair=targs["pair"], corr=targs["corr"], seed=targs["seed"], epoch=t, source="snapshot",
                   **decoder_noise(fv, yv, gv, ft, yt, gt, targs["seed"], args.val_boot, args.test_boot, args.workers),
                   features=feature_stats(fv, yv, sv, f0), weights=weight_stats(sd))
        stored = os.path.join(args.results_dir, run, snapshot_name(t).replace(".pt", ".json"))
        if os.path.exists(stored):
            st = json.load(open(stored))["decoded"]
            r = res["reference"]
            res["reproduces_stored"] = bool(st["wga"] == r["wga"] and st["C"] == r["C"] and st["group_accs"] == r["group_accs"])
        res["seconds"] = round(time.time() - t0, 1)
        write_json(os.path.join(out_run, snapshot_name(t).replace(".pt", ".json")), res)
        tb, vb = res["test_boot"], res["val_boot"]
        print(f"  epoch {t:g}: decoded {100 * res['reference']['wga']:.1f} (stored match: {res.get('reproduces_stored')}); "
              f"sd test-boot {100 * tb['sd']:.1f}, val-boot {100 * vb['sd']:.1f}, total {100 * res['total']['sd']:.1f}; "
              f"eff. rank {res['features']['eff_rank']:.1f}, CKA(init) {res['features']['cka_to_init']:.2f}; "
              f"max fit {max(max(v['fit_seconds']) for v in vb['runs']):.1f} s  [{res['seconds']:.0f} s]", flush=True)


def run_npz(args):
    """Epoch-500 features saved by evaluate.py for a Figure 2 reproduction run (cluster only, not in git)."""
    run = os.path.basename(os.path.dirname(os.path.abspath(args.features_npz)))
    out_run = os.path.join(args.out_dir, run)
    os.makedirs(out_run, exist_ok=True)
    out = os.path.join(out_run, "ep0500.000.json")
    if os.path.exists(out) and not args.force:
        print(f"{run}: done already")
        return
    z = np.load(args.features_npz)
    meta_path = os.path.join(os.path.dirname(args.features_npz), "args.json")
    targs = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    seed = int(targs.get("seed", args.seed))
    fv, ft = z["val_x"], z["test_x"]
    yv, gv, yt, gt = z["val_y"], z["val_g"], z["test_y"], z["test_g"]
    sv = gv % 2  # g = 2y + s
    t0 = time.time()
    res = dict(run=run, pair=targs.get("pair"), corr=targs.get("corr"), seed=seed, epoch=500.0, source="features.npz",
               **decoder_noise(fv, yv, gv, ft, yt, gt, seed, args.val_boot, args.test_boot, args.workers),
               features=feature_stats(fv, yv, sv))
    stored = os.path.join(args.repro_results, f"{run}.json")
    if os.path.exists(stored):
        st = json.load(open(stored))["decoded"]
        r = res["reference"]
        res["reproduces_stored"] = bool(st["wga"] == r["wga"] and st["C"] == r["C"] and st["group_accs"] == r["group_accs"])
    res["seconds"] = round(time.time() - t0, 1)
    write_json(out, res)
    print(f"{run}: decoded {100 * res['reference']['wga']:.1f} (stored match: {res.get('reproduces_stored')}); "
          f"sd val-boot {100 * res['val_boot']['sd']:.1f}, total {100 * res['total']['sd']:.1f}  [{res['seconds']:.0f} s]")


def summarize(args):
    import pandas as pd
    noise, feats = [], []
    for p in sorted(glob.glob(os.path.join(args.out_dir, "*", "ep*.json"))):
        r = json.load(open(p))
        vb, tb = r["val_boot"], r["test_boot"]
        fits = [s for v in vb["runs"] for s in v["fit_seconds"]] + r["reference"]["fit_seconds"]
        base = dict(run=r["run"], source=r["source"], pair=r["pair"], corr=r["corr"], seed=r["seed"], epoch=r["epoch"])
        noise.append(dict(base, decoded=100 * r["reference"]["wga"], C=r["reference"]["C"],
                          reproduces_stored=r.get("reproduces_stored"),
                          test_boot_sd=100 * tb["sd"], test_boot_q025=100 * tb["q025"], test_boot_q975=100 * tb["q975"],
                          val_boot_mean=100 * vb["mean"], val_boot_sd=100 * vb["sd"],
                          val_boot_min=100 * min(vb["wga"]), val_boot_max=100 * max(vb["wga"]),
                          val_boot_C=" ".join(f"{c:g}" for c in vb["C"]), total_sd=100 * r["total"]["sd"],
                          fit_s_median=float(np.median(fits)), fit_s_max=float(max(fits)), seconds=r.get("seconds")))
        feats.append(dict(base, **r["features"], **r.get("weights", {})))
    if not noise:
        print(f"no P0 results in {args.out_dir}")
        return
    nd = pd.DataFrame(noise).sort_values(["run", "epoch"])
    fd = pd.DataFrame(feats).sort_values(["run", "epoch"])
    nd.to_csv(os.path.join(args.out_dir, "p0_decoder_noise.csv"), index=False, float_format="%.5g")
    fd.to_csv(os.path.join(args.out_dir, "p0_features.csv"), index=False, float_format="%.5g")
    pd.set_option("display.width", 220)
    print(nd.drop(columns=["val_boot_C"]).round(2).to_string(index=False))
    print(fd.round(3).to_string(index=False))
    figure(nd[nd.source == "snapshot"], fd[fd.source == "snapshot"], os.path.join(args.out_dir, "p0_diagnostics"))


def figure(nd, fd, path_base):
    if nd.empty:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    runs = list(dict.fromkeys(nd.run))
    colors = ["#2a6fdb", "#e8613a", "#1aa37a", "#e6a700"]
    panels = [("decoded WGA (%) ± total sd", None), ("effective rank", "eff_rank"), ("CKA to epoch 0", "cka_to_init"),
              ("variance fraction: core y (solid), spurious s (dashed)", "var_frac_core"), ("‖W‖ all parameters", "w_all")]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.0 * len(panels), 2.9))
    for ax, (title, col) in zip(axes, panels):
        for c, run in zip(colors, runs):
            n, f = nd[nd.run == run].sort_values("epoch"), fd[fd.run == run].sort_values("epoch")
            x = np.maximum(n.epoch.to_numpy(), 0)
            label = run.replace("dyn_", "").replace("_seed", " s")
            if col is None:
                ax.fill_between(x, n.decoded - n.total_sd, n.decoded + n.total_sd, color=c, alpha=0.18, lw=0)
                ax.plot(x, n.decoded, color=c, lw=1.6, marker="o", ms=3, label=label)
            else:
                ax.plot(f.epoch, f[col], color=c, lw=1.6, marker="o", ms=3, label=label)
                if col == "var_frac_core":
                    ax.plot(f.epoch, f.var_frac_spurious, color=c, lw=1.2, ls="--", marker="s", ms=2.5)
        ax.set_xscale("symlog", linthresh=1)
        ax.set_xlim(-0.1, 520)
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("epoch (symlog)", fontsize=7.5)
        ax.tick_params(labelsize=7)
        ax.grid(axis="y", color="#e6e5e1", lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].legend(fontsize=6.5, frameon=False, loc="lower left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{path_base}.{ext}", dpi=200)
    plt.close(fig)
    print(f"wrote {path_base}.png/.pdf")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run_dir")
    ap.add_argument("--features_npz")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--data_root")
    ap.add_argument("--snapshot_dir", default=None)
    ap.add_argument("--results_dir", default="results/dominoes_dynamics", help="where eval_dynamics.py wrote ep*.json")
    ap.add_argument("--out_dir", default="results/dominoes_dynamics/p0")
    ap.add_argument("--repro_results", default="results/dominoes", help="--features_npz: Figure 2 result JSONs")
    ap.add_argument("--epochs", default="p0")
    ap.add_argument("--shard", default=None)
    ap.add_argument("--val_boot", type=int, default=10, help="R: bootstrap resamples of the validation set")
    ap.add_argument("--test_boot", type=int, default=2000, help="B: bootstrap resamples of the test set")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    ap.add_argument("--seed", type=int, default=1, help="--features_npz only, if the run has no args.json")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    import torch
    torch.set_num_threads(max(1, args.workers))
    if args.summarize:
        summarize(args)
    elif args.features_npz:
        run_npz(args)
    elif args.run_dir:
        assert args.data_root, "--data_root is required with --run_dir"
        run_snapshots(args)
    else:
        ap.error("give --run_dir, --features_npz or --summarize")


if __name__ == "__main__":
    main()
