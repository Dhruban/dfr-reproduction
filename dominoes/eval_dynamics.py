"""D9 extension: evaluate the training snapshots of one Dominoes run (CPU; separate from training).

For every snapshot (epoch t) of a run trained with `train.py --snapshot_epochs ...`, compute with
the *unchanged* Figure 2 evaluator (`evaluate.evaluate_model`, `evaluate.decode`):
  original     worst-group / mean / per-group test accuracy of the snapshot's own classifier
  coreonly     the same on Core-Only test images                       (original-variant runs)
  decoded      DFR: l1 logistic regression on the snapshot's penultimate features, fit on the
               group-balanced validation set, C in {0.1, 10, 100, 1000} chosen on a val half
  optimal      for a coreonly-variant run, its "original" score (= Core-Only test) is Optimal(t)
  train        per-group accuracy on the training set (memorisation of minority examples)
plus two diagnostics that the Figure 2 evaluator does not compute:
  spurious_decoded   the same decode() with the top digit s as target (is the spurious feature
                     still linearly present?)
  decoded_by_C       test accuracy of the decoder refit on the whole val set for EVERY C in the
                     grid (reported, never used for selection), to see whether the decoded curve
                     is driven by changes of the selected C.

Controlled across epochs: the dataset (train/val/test, built once from the run's seed), the DFR
reweighting data (the run's balanced validation set), the val half split used to choose C
(np.random.default_rng(seed)), the scaler/solver (liblinear, random_state=seed) and the C grid
are identical for every snapshot; only the network weights change.

    python dominoes/eval_dynamics.py --run_dir logs/dominoes_dynamics/dyn_mnist-cifar_p100_seed1 \
        --data_root $DATA_ROOT/dominoes_src --snapshot_dir $SNAP_ROOT/dyn_mnist-cifar_p100_seed1 \
        --out_dir results/dominoes_dynamics [--epochs primary|all|0,1,5,...] [--check_final]

    # stage 0: epoch-0 (initialisation) baseline of a reproduction run, rebuilt from its seed
    python dominoes/eval_dynamics.py --run_dir logs/dominoes/dom_mnist-cifar_p100_seed1 \
        --data_root $DATA_ROOT/dominoes_src --out_dir results/dominoes_dynamics/stage0 --reconstruct_epoch0

    # P1-P3 (dyn_campaign.sh): E20 epochs, diagnostics only at epochs 0/100/260/500, 4 parallel shards, then a
    # finalize pass that evaluates whatever a timed-out shard left and runs the final check
    python dominoes/eval_dynamics.py ... --epochs e20 --extras_epochs light --shard 0/4 --no_curve
    python dominoes/eval_dynamics.py ... --epochs e20 --extras_epochs light --check_final

Resumable: a snapshot whose <out_dir>/<run>/ep*.json exists is skipped (--force recomputes). Shards are cut
from the full schedule (not from what is pending), so shards that start at different times never overlap.
Every snapshot JSON records eval_seconds. The Figure 2 metrics (original, coreonly, decoded, train) never
depend on --extras_epochs or --shard (dominoes/test_campaign.py).
Outputs: <out_dir>/<run>/ep<t>.json (one per snapshot), <out_dir>/<run>_curve.csv (long format:
one row per epoch x metric with wga, mean, g0..g3), and with --check_final <out_dir>/<run>/final_check.json.
"""
import argparse
import glob
import json
import os
import re
import sys
import time

import numpy as np
import sklearn
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import build  # noqa: E402
from evaluate import C_GRID, decode, evaluate_model, extract, fit_lr, wga_np  # noqa: E402
from resnet20 import ResNet20  # noqa: E402
from train import pick_device, snapshot_name  # noqa: E402

from dyn_schedules import E20, LIGHT_EXTRAS, PRIMARY, SCHEDULES, epoch_list, shard_of  # noqa: E402,F401
GROUP_NAMES = ["y0_s0", "y0_s1", "y1_s0", "y1_s1"]


def init_weights(seed):
    """Exact epoch-0 weights of a train.py run: torch.manual_seed(seed), then ResNet20() on the CPU
    (data building in between uses private generators only)."""
    torch.manual_seed(seed)
    return ResNet20().state_dict()


def canon(x):
    """Canonical JSON text, so that NaN (empty training groups at p = 1.00) compares equal to NaN."""
    return json.dumps(x, sort_keys=True)


def same_weights(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k].cpu(), b[k].cpu()) for k in a)


def decoded_by_c(fv, yv, ft, yt, gt, seed):
    """Diagnostic only: decoder refit on the whole val set for each C; test accuracy for each."""
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(fv)
    out = {}
    for C in C_GRID:
        pred = fit_lr(sc.transform(fv), yv, C, seed).predict(sc.transform(ft))
        wga, accs = wga_np(pred, yt, gt)
        out[str(C)] = dict(wga=wga, mean=float((pred == yt).mean()), group_accs=accs)
    return out


def evaluate_snapshot(state_dict, data, targs, device, extras=True):
    """The Figure 2 metrics of one snapshot (evaluate_model, unchanged); for a Core-Only run also the decoder
    on its own (Core-Only) features ("optimal_decoded", always computed: it is P3's main curve); with extras
    the diagnostics spurious_decoded and decoded_by_C."""
    model = ResNet20().to(device)
    model.load_state_dict(state_dict)
    metrics, feats = evaluate_model(model, data, targs["variant"], targs["seed"], device)
    va, te = data["val"], data["test"]
    if feats is None:  # coreonly run: features of its own (Core-Only) data
        feats = (extract(model, va["x"], device), extract(model, te["x"], device))
        metrics["decoded"] = decode(feats[0], va["y"].numpy(), va["g"].numpy(), feats[1], te["y"].numpy(),
                                    te["g"].numpy(), targs["seed"])
    if extras:
        fv, ft = feats
        metrics["decoded_by_C"] = decoded_by_c(fv, va["y"].numpy(), ft, te["y"].numpy(), te["g"].numpy(), targs["seed"])
        if targs["variant"] == "original":
            metrics["spurious_decoded"] = decode(fv, va["s"].numpy(), va["g"].numpy(), ft, te["s"].numpy(),
                                                 te["g"].numpy(), targs["seed"])
    return metrics


def curve_rows(r):
    """Long-format rows of one snapshot result."""
    rows = []
    base = {k: r[k] for k in ("run", "pair", "corr", "variant", "seed", "epoch", "global_step", "lr")}
    names = {"original": "optimal" if r["variant"] == "coreonly" else "original",
             "coreonly": "coreonly", "decoded": "decoded" if r["variant"] == "original" else "optimal_decoded",
             "spurious_decoded": "spurious_decoded", "train": "train"}
    for key, metric in names.items():
        if key not in r:
            continue
        m = r[key]
        row = dict(base, metric=metric, wga=m["wga"], mean=m["mean"],
                   **{f"g{k}_{GROUP_NAMES[k]}": a for k, a in enumerate(m["group_accs"])})
        if "C" in m:
            row.update(C=m["C"], nonzero_coefs=m.get("nonzero_coefs"))
        rows.append(row)
    for C, m in r.get("decoded_by_C", {}).items():
        rows.append(dict(base, metric=f"decoded_C{C}", wga=m["wga"], mean=m["mean"],
                         **{f"g{k}_{GROUP_NAMES[k]}": a for k, a in enumerate(m["group_accs"])}))
    return rows


def write_curve(out_dir, run):
    import pandas as pd
    rows = []
    for path in sorted(glob.glob(os.path.join(out_dir, run, "ep*.json"))):
        with open(path) as f:
            rows += curve_rows(json.load(f))
    if rows:
        df = pd.DataFrame(rows).sort_values(["metric", "epoch"])
        path = os.path.join(out_dir, f"{run}_curve.csv")
        tmp = f"{path}.{os.getpid()}.tmp"  # parallel shards of one run may write at the same time
        df.to_csv(tmp, index=False, float_format="%.6g")
        os.replace(tmp, path)
        print(f"wrote {os.path.join(out_dir, f'{run}_curve.csv')} ({len(df)} rows)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run_dir", required=True, help="training log folder with args.json")
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--snapshot_dir", default=None, help="default: args.json snapshot_dir or <run_dir>/snapshots")
    ap.add_argument("--epochs", default="primary", help="'primary', 'e20', 'all' (every snapshot found) or a comma list")
    ap.add_argument("--extras_epochs", default="all",
                    help="where to compute the diagnostics spurious_decoded / decoded_by_C: 'all' (pilot), 'light' "
                         f"(only {LIGHT_EXTRAS}), 'none', or a comma list; never changes the Figure 2 metrics")
    ap.add_argument("--shard", default=None, help="'k/n': evaluate only every n-th snapshot of the schedule, starting "
                                                  "at k (parallel jobs of one run; each skips what is already done)")
    ap.add_argument("--no_curve", action="store_true", help="do not rewrite <run>_curve.csv (shard jobs)")
    ap.add_argument("--reconstruct_epoch0", action="store_true", help="evaluate only epoch 0, rebuilt from the seed")
    ap.add_argument("--check_final", action="store_true", help="compare the last snapshot with final_checkpoint.pt")
    ap.add_argument("--no_extras", action="store_true", help="same as --extras_epochs none")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "0")) or None)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    run = os.path.basename(os.path.normpath(args.run_dir))
    with open(os.path.join(args.run_dir, "args.json")) as f:
        targs = json.load(f)
    snap_dir = args.snapshot_dir or targs.get("snapshot_dir") or os.path.join(args.run_dir, "snapshots")
    device = pick_device(args.device)
    out_run = os.path.join(args.out_dir, run)
    os.makedirs(out_run, exist_ok=True)

    if args.reconstruct_epoch0:
        todo = {0.0: None}
    else:
        found = {float(re.match(r"ep([\d.]+)\.pt$", os.path.basename(p)).group(1)): p
                 for p in glob.glob(os.path.join(snap_dir, "ep*.pt"))}
        want = sorted(found) if args.epochs == "all" else epoch_list(args.epochs)
        missing = [t for t in want if t not in found and t <= targs["epochs"]]
        if missing:
            print(f"WARNING: {len(missing)} requested snapshots not found in {snap_dir}: {missing}")
        todo = {t: found[t] for t in want if t in found}

    pending = {t: p for t, p in todo.items()
               if args.force or not os.path.exists(os.path.join(out_run, snapshot_name(t).replace(".pt", ".json")))}
    n_pending = len(pending)
    # shards are cut from the full schedule, not from what is pending, so that every shard gets the same
    # epochs whenever it starts (a shard that starts after another has finished must not re-partition)
    mine = set(shard_of(sorted(todo), args.shard))
    pending = {t: p for t, p in pending.items() if t in mine}
    extras_at = None if args.extras_epochs == "all" and not args.no_extras else \
        set() if args.no_extras or args.extras_epochs == "none" else \
        set(LIGHT_EXTRAS if args.extras_epochs == "light" else epoch_list(args.extras_epochs))
    print(f"{run}: {len(todo)} snapshots selected, {len(todo) - n_pending} already evaluated, {n_pending} to do"
          + (f", {len(pending)} of them in shard {args.shard}" if args.shard else "")
          + f" (device {device}, {torch.get_num_threads()} threads; diagnostics at "
          + ("every epoch" if extras_at is None else f"epochs {sorted(extras_at)}") + ")")

    data = build(targs["pair"], targs["corr"], targs["seed"], args.data_root, variant=targs["variant"]) \
        if (pending or args.check_final) else None
    init = init_weights(targs["seed"])
    for t, path in sorted(pending.items()):
        out = os.path.join(out_run, snapshot_name(t).replace(".pt", ".json"))
        if os.path.exists(out) and not args.force:  # finished by a parallel job meanwhile
            continue
        t0 = time.time()
        if path is None:
            sd, meta = init, dict(epoch=0.0, global_step=0, lr=targs["lr"])
        else:
            meta = torch.load(path, map_location="cpu", weights_only=False)
            sd = meta["model"]
        res = dict(run=run, pair=targs["pair"], corr=targs["corr"], variant=targs["variant"], seed=targs["seed"],
                   epoch=t, global_step=meta.get("global_step"), lr=meta.get("lr"), snapshot=path,
                   torch=torch.__version__, sklearn=sklearn.__version__)
        if t == 0:
            res["init_matches_seed"] = same_weights(sd, init)
        res.update(evaluate_snapshot(sd, data, targs, device, extras=extras_at is None or t in extras_at))
        res["eval_seconds"] = round(time.time() - t0, 1)
        tmp = f"{out}.{os.getpid()}.tmp"
        with open(tmp, "w") as f:
            json.dump(res, f, indent=2)
        os.replace(tmp, out)
        msg = {k: round(100 * res[k]["wga"], 1) for k in ("original", "coreonly", "decoded", "spurious_decoded") if k in res}
        print(f"  epoch {t:g}: worst-group (%) {msg}  [{time.time() - t0:.0f} s]", flush=True)

    if args.check_final:
        chk = final_check(args, targs, run, snap_dir, out_run, data, device)
        with open(os.path.join(out_run, "final_check.json"), "w") as f:
            json.dump(chk, f, indent=2)
        print("final check: " + ", ".join(f"{k}={chk[k]}" for k in
                                         ("weights_equal", "metrics_equal", "log_identical_to_reproduction") if k in chk))

    if not args.no_curve:
        write_curve(args.out_dir, run)


def final_check(args, targs, run, snap_dir, out_run, data, device):
    """(1) last snapshot == final_checkpoint.pt (weights) and the Figure 2 evaluator gives identical
    metrics on final_checkpoint.pt; (2) comparison with the independent Figure 2 reproduction run of
    the same pair / correlation / seed (logs/dominoes/dom_*, results/dominoes/dom_*.json): identical
    validation log lines would mean GPU training was deterministic; otherwise the differences are
    run-to-run (cuDNN) variation, reported, not asserted."""
    from dyn_stage0 import LINE
    T = float(targs["epochs"])
    final = os.path.join(args.run_dir, "final_checkpoint.pt")
    last = os.path.join(snap_dir, snapshot_name(T))
    last_json = os.path.join(out_run, snapshot_name(T).replace(".pt", ".json"))
    chk = dict(final=final, snapshot=last)
    if os.path.exists(final) and os.path.exists(last):
        fck = torch.load(final, map_location="cpu", weights_only=False)
        chk["weights_equal"] = same_weights(fck["model"], torch.load(last, map_location="cpu", weights_only=False)["model"])
        m_final, _ = evaluate_model(_load(fck["model"], device), data, targs["variant"], targs["seed"], device)
        chk["final_metrics"] = m_final
        if os.path.exists(last_json):
            with open(last_json) as f:
                m_snap = json.load(f)
            chk["metrics_equal"] = all(canon(m_final[k]) == canon(m_snap[k]) for k in m_final)
    else:
        chk["error"] = "final_checkpoint.pt or the last snapshot is missing"

    repro_run = run.replace("dyn_", "dom_", 1)
    repro_dir = os.path.join(os.path.dirname(os.path.normpath(args.run_dir)), "..", "dominoes", repro_run)
    rlog, dlog = os.path.join(repro_dir, "log.txt"), os.path.join(args.run_dir, "log.txt")
    if os.path.exists(rlog) and os.path.exists(dlog):
        def val_lines(path):
            out = {}
            for line in open(path):
                m = LINE.search(line)
                if m and int(m.group(1)) not in out:
                    out[int(m.group(1))] = (float(m.group(6)), m.group(0))
            return out
        a, b = val_lines(rlog), val_lines(dlog)
        common = sorted(set(a) & set(b))
        chk["log_epochs_compared"] = len(common)
        chk["log_identical_to_reproduction"] = bool(common) and all(a[e][1] == b[e][1] for e in common)
        if common:
            diffs = [abs(a[e][0] - b[e][0]) for e in common]
            chk["val_wga_abs_diff_max"], chk["val_wga_abs_diff_mean"] = max(diffs), float(np.mean(diffs))
    rjson = os.path.join("results", "dominoes", f"{repro_run}.json")
    if os.path.exists(rjson) and "final_metrics" in chk:
        with open(rjson) as f:
            rep = json.load(f)
        chk["reproduction_run"] = repro_run
        chk["wga_this_minus_reproduction"] = {k: chk["final_metrics"][k]["wga"] - rep[k]["wga"]
                                              for k in ("original", "coreonly", "decoded", "train") if k in rep}
    return chk


def _load(state_dict, device):
    model = ResNet20().to(device)
    model.load_state_dict(state_dict)
    return model


if __name__ == "__main__":
    main()
