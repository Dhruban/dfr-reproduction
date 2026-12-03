"""D9 extension, stage 0 (no GPU, no new training): what the finished Figure 2 runs already tell us.

1. --logs: parse logs/dominoes/dom_*_seed*/log.txt of the 36 reproduction runs.  train.py logged
   the *validation* worst-group / mean / per-group accuracy of the model's own classifier on
   Original (for coreonly runs: Core-Only) images at epoch 1 and every 10 epochs.  Writes
   <out_dir>/val_curves.csv and val_curves.pdf/.png.  Validation, not test; own classifier only.
2. --epoch0: the exact initial weights of every reproduction run, rebuilt from its seed
   (eval_dynamics.init_weights), evaluated with the same evaluator as every snapshot: the
   random-feature baseline Decoded(0), Original(0), Core-Only(0).  Writes
   <out_dir>/epoch0/<run>.json and <out_dir>/epoch0.csv.  CPU, about 40 s per run.

    python dominoes/dyn_stage0.py --logs --out_dir results/dominoes_dynamics/stage0
    python dominoes/dyn_stage0.py --epoch0 --data_root $DATA_ROOT/dominoes_src --out_dir results/dominoes_dynamics/stage0
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

LINE = re.compile(r"epoch (\d+)/(\d+) lr (\S+) train loss (\S+) acc (\S+) \| val worst (\S+) mean (\S+) groups \[([^\]]*)\]")
RUN = re.compile(r"dom_(mnist-\w+)_(p100|p99|p95|coreonly)_seed(\d+)$")
CORR = {"p100": 1.0, "p99": 0.99, "p95": 0.95, "coreonly": np.nan}


def parse_logs(logs_dir):
    rows = []
    for d in sorted(glob.glob(os.path.join(logs_dir, "dom_*_seed*"))):
        m = RUN.match(os.path.basename(d))
        if not m:  # skips the 5-epoch timing runs (_ep5_)
            continue
        pair, tag, seed = m.group(1), m.group(2), int(m.group(3))
        seen = set()
        for line in open(os.path.join(d, "log.txt")):
            lm = LINE.search(line)
            if not lm:
                continue
            ep = int(lm.group(1))
            if ep in seen:  # a resumed run logs some epochs twice; keep the first
                continue
            seen.add(ep)
            g = [float(v) for v in lm.group(8).split(",")]
            rows.append(dict(run=os.path.basename(d), pair=pair, tag=tag, corr=CORR[tag], seed=seed, epoch=ep,
                             lr=float(lm.group(3)), train_loss=float(lm.group(4)), train_acc=float(lm.group(5)),
                             val_wga=float(lm.group(6)), val_mean=float(lm.group(7)),
                             **{f"val_g{k}": v for k, v in enumerate(g)}))
    return pd.DataFrame(rows)


def plot_val(df, path_base):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    pairs = [p for p in ["mnist-mnist", "mnist-fashion", "mnist-cifar"] if p in set(df.pair)]
    tags = [t for t in ["p100", "p99", "p95", "coreonly"] if t in set(df.tag)]
    seed_colors = {1: "#2a78d6", 2: "#eb6834", 3: "#1baf7a"}
    fig, axes = plt.subplots(len(pairs), len(tags), figsize=(2.5 * len(tags) + 0.5, 1.9 * len(pairs) + 0.8),
                             squeeze=False, sharex=True, sharey=True)
    for i, p in enumerate(pairs):
        for j, t in enumerate(tags):
            ax = axes[i, j]
            for seed, d in df[(df.pair == p) & (df.tag == t)].groupby("seed"):
                d = d.sort_values("epoch")
                ax.plot(d.epoch, 100 * d.val_wga, color=seed_colors.get(seed, "#52514e"), lw=1.2, marker="o", ms=2)
            ax.set_xscale("log"); ax.set_ylim(-3, 103)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.grid(axis="y", color="#e6e5e0", lw=0.6); ax.tick_params(labelsize=7)
            if i == 0:
                ax.set_title({"p100": "100%", "p99": "99%", "p95": "95%", "coreonly": "Core-Only model (val is Core-Only)"}[t],
                             fontsize=8)
            if j == 0:
                ax.set_ylabel(f"{p}\nval worst-group (%)", fontsize=7.5)
            if i == len(pairs) - 1:
                ax.set_xlabel("epoch (log)", fontsize=7.5)
    fig.legend(handles=[Line2D([], [], color=c, lw=1.2, marker="o", ms=3, label=f"seed {s}") for s, c in seed_colors.items()],
               loc="lower center", ncol=3, fontsize=7, frameon=False)
    fig.suptitle("Figure 2 reproduction runs: validation worst-group accuracy of the model's own classifier "
                 "(logged at epoch 1 and every 10 epochs)", fontsize=8.5)
    fig.subplots_adjust(left=0.1, right=0.99, top=0.88, bottom=0.14, hspace=0.3, wspace=0.08)
    for ext in ("pdf", "png"):
        fig.savefig(f"{path_base}.{ext}", dpi=200)
    plt.close(fig)
    print(f"wrote {path_base}.pdf/.png")


def epoch0(logs_dir, data_root, out_dir, device):
    import torch
    from data import build
    from eval_dynamics import evaluate_snapshot, init_weights
    from train import pick_device

    dev = pick_device(device)
    os.makedirs(os.path.join(out_dir, "epoch0"), exist_ok=True)
    rows = []
    for d in sorted(glob.glob(os.path.join(logs_dir, "dom_*_seed*"))):
        run = os.path.basename(d)
        if not RUN.match(run):
            continue
        out = os.path.join(out_dir, "epoch0", f"{run}.json")
        if not os.path.exists(out):
            with open(os.path.join(d, "args.json")) as f:
                targs = json.load(f)
            data = build(targs["pair"], targs["corr"], targs["seed"], data_root, variant=targs["variant"])
            res = dict(run=run, pair=targs["pair"], corr=targs["corr"], variant=targs["variant"], seed=targs["seed"],
                       epoch=0.0, torch=torch.__version__)
            res.update(evaluate_snapshot(init_weights(targs["seed"]), data, targs, dev))
            with open(out, "w") as f:
                json.dump(res, f, indent=2)
            print(f"{run}: epoch-0 decoded {100 * res['decoded']['wga']:.1f}%", flush=True)
        with open(out) as f:
            r = json.load(f)
        row = dict(run=run, pair=r["pair"], corr=r["corr"], variant=r["variant"], seed=r["seed"])
        for k in ("original", "coreonly", "decoded", "spurious_decoded", "train"):
            if k in r:
                row[f"{k}_wga"], row[f"{k}_mean"] = r[k]["wga"], r[k]["mean"]
        rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "epoch0.csv"), index=False, float_format="%.6g")
    print(f"wrote {os.path.join(out_dir, 'epoch0.csv')} ({len(rows)} runs)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logs_dir", default="logs/dominoes")
    ap.add_argument("--out_dir", default="results/dominoes_dynamics/stage0")
    ap.add_argument("--logs", action="store_true")
    ap.add_argument("--epoch0", action="store_true")
    ap.add_argument("--data_root", default=None)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    if args.logs:
        df = parse_logs(args.logs_dir)
        df.to_csv(os.path.join(args.out_dir, "val_curves.csv"), index=False, float_format="%.6g")
        print(f"parsed {df.run.nunique()} runs, {len(df)} rows")
        plot_val(df, os.path.join(args.out_dir, "val_curves"))
    if args.epoch0:
        assert args.data_root, "--epoch0 needs --data_root"
        epoch0(args.logs_dir, args.data_root, args.out_dir, args.device)


if __name__ == "__main__":
    main()
