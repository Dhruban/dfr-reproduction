"""D9 pilot analysis: recomputes every number in notes/EXTENSION_D_training_dynamics.md §12 from committed files.

    python dominoes/dyn_pilot_analysis.py            # reads results/, slurm_logs/; writes nothing

Reads only: results/dominoes/dom_*.json (Figure 2 reproduction, epoch 500, 3 seeds),
results/dominoes_dynamics/stage0/epoch0/dom_*.json (epoch-0 baselines of the same runs),
results/dominoes_dynamics/dyn_*/ep*.json and final_check.json (pilot), slurm_logs/dyn_eval_*.out (timings).
No GPU, no model weights, no new evaluation.
"""
import glob
import json
import os
import re

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RES = os.path.join(ROOT, "results")
PILOT = ["dyn_mnist-cifar_p99_seed1", "dyn_mnist-fashion_p100_seed1", "dyn_mnist-cifar_p100_seed1"]
SCHEDULES = {
    "dense (pilot, 71)": None,
    "primary (20)": [0, 0.125, 0.25, 0.5, 0.75, 1, 2, 3, 5, 10, 20, 50, 100, 150, 200, 250, 300, 400, 450, 500],
    "R15": [0, 1, 5, 10, 20, 50, 100, 150, 200, 250, 300, 350, 400, 450, 500],
    "R25": [0, 1, 2, 5, 10, 20, 30, 40, 50, 60, 80, 100, 120, 150, 180, 200, 220, 250, 280, 300, 350, 400, 450, 480, 500],
    "E20 (29)": [0, 1, 5, 10] + list(range(20, 501, 20)),
}


def load(path):
    with open(path) as f:
        return json.load(f)


def gain_stats(curve):
    """Pre-registered G(t) summaries (t90, t90_stable) plus t50, on a {epoch: decoded %} dict."""
    e = np.array(sorted(curve))
    d = np.array([curve[x] for x in e])
    out = dict(gain=round(float(d[-1] - d[0]), 1), t50=None, t90=None, t90_stable=None)
    if d[-1] <= d[0]:
        return out
    g = (d - d[0]) / (d[-1] - d[0])
    out["t50"] = float(e[np.argmax(g >= 0.5)])
    out["t90"] = float(e[np.argmax(g >= 0.9)])
    out["t90_stable"] = next((float(e[i]) for i in range(len(e)) if (g[i:i + 4] >= 0.9).all()), None)
    return out


def endpoint_table():
    """Epoch 0 (stage 0) vs epoch 500 (Figure 2 reproduction) decoded WGA, 3 seeds per setting."""
    rows = []
    for p in glob.glob(os.path.join(RES, "dominoes_dynamics", "stage0", "epoch0", "dom_*.json")):
        e0 = load(p)
        if e0["variant"] != "original":
            continue
        fin = load(os.path.join(RES, "dominoes", f"{e0['run']}.json"))
        rows.append(dict(pair=e0["pair"], corr=e0["corr"], seed=e0["seed"], dec0=100 * e0["decoded"]["wga"],
                         dec500=100 * fin["decoded"]["wga"], orig500=100 * fin["original"]["wga"]))
    df = pd.DataFrame(rows)
    df["gain"] = df.dec500 - df.dec0
    t = df.groupby(["pair", "corr"]).agg(n=("seed", "size"), dec0=("dec0", "mean"), dec0_sd=("dec0", "std"),
                                          dec500=("dec500", "mean"), dec500_sd=("dec500", "std"),
                                          gain=("gain", "mean"), gain_sd=("gain", "std"), gain_min=("gain", "min"),
                                          gain_max=("gain", "max"), orig500=("orig500", "mean"))
    return df, t


def pilot_curves():
    out = {}
    for r in PILOT:
        snaps = [load(p) for p in glob.glob(os.path.join(RES, "dominoes_dynamics", r, "ep*.json"))]
        rows = []
        for s in snaps:
            tr = s["train"]["group_accs"]
            rows.append(dict(epoch=s["epoch"], lr=s["lr"], decoded=100 * s["decoded"]["wga"],
                             decoded_mean=100 * s["decoded"]["mean"], C=s["decoded"]["C"],
                             spurious=100 * s["spurious_decoded"]["wga"], original=100 * s["original"]["wga"],
                             original_mean=100 * s["original"]["mean"], train_mean=100 * s["train"]["mean"],
                             train_minority=np.nan if np.isnan([tr[1], tr[2]]).all() else 100 * np.nanmean([tr[1], tr[2]]),
                             **{f"dec_g{k}": 100 * a for k, a in enumerate(s["decoded"]["group_accs"])},
                             **{f"byC_{c}": 100 * m["wga"] for c, m in s["decoded_by_C"].items()}))
        out[r] = pd.DataFrame(rows).sort_values("epoch").reset_index(drop=True)
    return out


def eval_seconds():
    sec = {}
    for f in glob.glob(os.path.join(ROOT, "slurm_logs", "dyn_eval_*.out")):
        txt = open(f).read()
        m = re.search(r"run=(\S+)", txt)
        if m:
            for e, s in re.findall(r"epoch ([\d.]+): worst-group.*\[(\d+) s\]", txt):
                sec[(m.group(1), float(e))] = int(s)
    return sec


def main():
    pd.set_option("display.width", 200)
    print("== 1. Pilot completeness and consistency")
    for r in PILOT:
        snaps = glob.glob(os.path.join(RES, "dominoes_dynamics", r, "ep*.json"))
        e0 = load(os.path.join(RES, "dominoes_dynamics", r, "ep0000.000.json"))
        s0 = load(os.path.join(RES, "dominoes_dynamics", "stage0", "epoch0", r.replace("dyn_", "dom_", 1) + ".json"))
        same0 = all(json.dumps(e0[k], sort_keys=True) == json.dumps(s0[k], sort_keys=True)
                    for k in ("original", "coreonly", "decoded", "train", "spurious_decoded") if k in s0)
        fc = load(os.path.join(RES, "dominoes_dynamics", r, "final_check.json"))
        print(f"{r}: {len(snaps)} snapshots; init_matches_seed={e0.get('init_matches_seed')}; epoch 0 == stage 0: {same0}; "
              f"weights_equal={fc.get('weights_equal')} metrics_equal={fc.get('metrics_equal')}; "
              f"val WGA |diff| vs reproduction max {fc.get('val_wga_abs_diff_max')}; "
              f"epoch-500 WGA this - reproduction (pp): "
              f"{ {k: round(100 * v, 1) for k, v in fc.get('wga_this_minus_reproduction', {}).items()} }")

    print("\n== 2. Epoch 0 vs epoch 500 decoded WGA (%), Figure 2 reproduction, 3 seeds")
    df, t = endpoint_table()
    print(t.round(1).to_string())
    print(df[df.pair == "mnist-cifar"].sort_values(["corr", "seed"]).round({"dec0": 1, "dec500": 1, "orig500": 1, "gain": 1}).to_string(index=False))

    print("\n== 3. Pilot curves: window medians of Decoded WGA (%)")
    curves = pilot_curves()
    wins = [(0, 1), (1, 10), (10, 50), (50, 100), (100, 200), (200, 300), (300, 400), (400, 500)]
    print(pd.DataFrame({r: [c[(c.epoch >= a) & (c.epoch <= b)].decoded.median() for a, b in wins] for r, c in curves.items()},
                       index=[f"[{a},{b}]" for a, b in wins]).round(1).to_string())
    for r, c in curves.items():
        first, last = c.iloc[0], c.iloc[-1]
        print(f"{r}: decoded groups ep0 {[round(float(first[f'dec_g{k}']), 1) for k in range(4)]} -> ep500 "
              f"{[round(float(last[f'dec_g{k}']), 1) for k in range(4)]}; decoded mean {first.decoded_mean:.1f} -> {last.decoded_mean:.1f}; "
              f"decoder at fixed C (ep0 -> ep500): "
              f"{ {k[4:]: (round(float(first[k]), 1), round(float(last[k]), 1)) for k in c.columns if k.startswith('byC_')} }; "
              f"spurious {first.spurious:.1f} -> min after ep 5 {c[c.epoch >= 5].spurious.min():.1f}; "
              f"max Original WGA {c.original.max():.1f}")
    c = curves["dyn_mnist-cifar_p99_seed1"]
    full = c[(c.train_minority >= 99.9)].epoch
    print("CIFAR 99%: first epoch with train minority acc 100%:", float(full.min()),
          "| epochs with train mean < 99.5 after epoch 20:", c[(c.epoch > 20) & (c.train_mean < 99.5)].epoch.tolist())

    print("\n== 4. Gain summaries by evaluation schedule (decoded WGA), and CPU eval time of that schedule")
    sec = eval_seconds()
    for r, c in curves.items():
        dense = dict(zip(c.epoch, c.decoded))
        for name, sch in SCHEDULES.items():
            pts = sorted(dense) if sch is None else [float(x) for x in sch]
            sub = {e: dense[e] for e in pts}
            cost = sum(sec.get((r, e), np.nan) for e in pts) / 3600
            print(f"{r:30s} {name:18s} {gain_stats(sub)}  eval {cost:.1f} h")


if __name__ == "__main__":
    main()
