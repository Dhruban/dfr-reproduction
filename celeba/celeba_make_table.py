"""CelebA column of Table 9 (and hence the CelebA rows of Table 2) of Kirichenko et al., next to ours.

    python celeba_make_table.py --results_dir results/celeba [--out results/celeba/table9_celeba]

Reads the pickles written by the authors' dfr_evaluate_spurious.py (through celeba_dfr.py):
  base_seed<N>_dfr.pkl                  -> Base (ERM), DFR_Tr^Tr, DFR_Tr^Val
  basenm_seed<N>_dfr.pkl                -> Base (ERM) without the minority group, DFR_Tr-NM^Tr
  basenm_seed<N>_dfr_noclassweights.pkl -> DFR_Tr-NM^Tr without class-weight tuning (ablation)
Pilot runs (pilot_seed<N>_*) are listed separately and never enter the table.

Worst(%) is the minimum over the four (hair colour, gender) test groups. Mean(%) weights the group
accuracies by their proportions in the full CelebA training set, as the paper does (Table 2 caption);
the plain test-set mean that the authors' script prints is kept in the JSON as mean_plain. Ours is
mean +- sample std over the seeds present (the paper: 5 runs).
"""
import argparse
import glob
import json
import os
import pickle
import re
from collections import defaultdict

import numpy as np

GROUPS = ["nonblond_female", "nonblond_male", "blond_female", "blond_male"]  # g = 2*y + place (y = Blond_Hair, place = Male)
TRAIN_COUNTS = np.array([71629, 66874, 22880, 1387], dtype=float)  # authors' celeba_metadata.csv, split 0
TRAIN_W = TRAIN_COUNTS / TRAIN_COUNTS.sum()
# Table 9 of the paper, CelebA column: (key, label, worst, mean); Table 2 has the same Base / DFR_Tr^Val numbers
ROWS = [
    ("base", "Base (ERM)", (46.9, 2.8), (95.3, 0.0)),
    ("dfr_tr", "DFR_Tr^Tr", (80.7, 2.4), (90.6, 0.7)),
    ("dfr_val", "DFR_Tr^Val", (88.3, 1.1), (91.3, 0.3)),
    ("base_nm", "Base (ERM), trained without the minority group", (21.7, 3.2), (95.2, 0.1)),
    ("dfr_tr_nm", "DFR_Tr-NM^Tr", (89.0, 1.1), (91.6, 0.4)),
    ("dfr_tr_nm_nocw", "DFR_Tr-NM^Tr, class weights not tuned (ablation)", None, None),
]
LATEX = {"base": r"Base (ERM)", "dfr_tr": r"$\mathrm{DFR}^{\mathrm{Tr}}_{\mathrm{Tr}}$",
         "dfr_val": r"$\mathrm{DFR}^{\mathrm{Val}}_{\mathrm{Tr}}$",
         "base_nm": r"Base (ERM), trained without the minority group",
         "dfr_tr_nm": r"$\mathrm{DFR}^{\mathrm{Tr}}_{\mathrm{Tr\text{-}NM}}$",
         "dfr_tr_nm_nocw": r"\quad same, class weights not tuned"}


def metrics(group_accs):
    a = 100 * np.asarray(group_accs, dtype=float)
    return {"group_acc": {g: round(float(v), 2) for g, v in zip(GROUPS, a)},
            "worst": round(float(a.min()), 2), "mean_adjusted": round(float((TRAIN_W * a).sum()), 2)}


def base_groups(res):
    return [res[f"accuracy_{y}_{p}"] for y in (0, 1) for p in (0, 1)]


def read_pickle(path):
    with open(path, "rb") as f:
        r = pickle.load(f)
    base = metrics(base_groups(r["base_model_results"]["test"]))
    base["mean_plain"] = round(100 * float(r["base_model_results"]["test"]["mean_accuracy"]), 2)
    out = {"base": base}
    for key, name in (("dfr_train_results", "dfr_tr"), ("dfr_val_results", "dfr_val")):
        m = metrics(r[key]["test_accs"])
        m["mean_plain"] = round(100 * float(r[key]["test_mean_acc"]), 2)
        m["hypers_C_w0_w1"] = [float(x) for x in r[key]["best_hypers"]]
        out[name] = m
    return out


def collect(results_dir):
    per_seed, pilots = defaultdict(dict), {}
    for f in sorted(glob.glob(os.path.join(results_dir, "*_dfr*.pkl"))):
        m = re.match(r"(base|basenm|pilot)_seed(\d+)_dfr(_noclassweights)?\.pkl$", os.path.basename(f))
        if not m:
            continue
        kind, seed, nocw = m.group(1), int(m.group(2)), bool(m.group(3))
        r = read_pickle(f)
        if kind == "pilot":
            pilots[os.path.basename(f)] = r
        elif kind == "base":
            per_seed["base"][seed], per_seed["dfr_tr"][seed], per_seed["dfr_val"][seed] = r["base"], r["dfr_tr"], r["dfr_val"]
        elif nocw:
            per_seed["dfr_tr_nm_nocw"][seed] = r["dfr_tr"]
        else:
            per_seed["base_nm"][seed], per_seed["dfr_tr_nm"][seed] = r["base"], r["dfr_tr"]
            per_seed["dfr_val_nm"][seed] = r["dfr_val"]  # not in the paper's table; kept in the JSON
    return per_seed, pilots


def mean_std(vals):
    if not vals:
        return None, None
    return float(np.mean(vals)), (float(np.std(vals, ddof=1)) if len(vals) > 1 else None)


def fmt(m, s, tex=False):
    if m is None:
        return "--"
    pm = r" $\pm$ " if tex else " ± "
    return f"{m:.1f}" if s is None else f"{m:.1f}{pm}{s:.1f}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results_dir", default="results/celeba")
    p.add_argument("--out", default=None, help="output prefix (default <results_dir>/table9_celeba)")
    args = p.parse_args()
    out = args.out or os.path.join(args.results_dir, "table9_celeba")
    per_seed, pilots = collect(args.results_dir)

    csv = ["method,paper_worst,paper_worst_std,paper_mean,paper_mean_std,ours_worst,ours_worst_std,ours_mean,ours_mean_std,"
           "n_seeds,seeds,ours_" + ",ours_".join(GROUPS)]
    tex = [r"\begin{table}[h]", r"\centering", r"\begin{tabular}{l cc cc}", r"\hline",
           r" & \multicolumn{2}{c}{Original paper (Table 9)} & \multicolumn{2}{c}{Ours} \\",
           r"Method & Worst (\%) & Mean (\%) & Worst (\%) & Mean (\%) \\", r"\hline"]
    print(f"{'method':<52} {'paper worst':>12} {'ours worst':>12} {'paper mean':>12} {'ours mean':>12}  seeds")
    for key, label, pw, pm in ROWS:
        seeds = per_seed.get(key, {})
        ss = sorted(seeds)
        wm, ws = mean_std([seeds[s]["worst"] for s in ss])
        mm, ms = mean_std([seeds[s]["mean_adjusted"] for s in ss])
        grp = [mean_std([seeds[s]["group_acc"][g] for s in ss])[0] for g in GROUPS]
        csv.append(",".join(str(x) for x in [key, *(pw or ("", "")), *(pm or ("", "")),
                                             "" if wm is None else round(wm, 2), "" if ws is None else round(ws, 2),
                                             "" if mm is None else round(mm, 2), "" if ms is None else round(ms, 2),
                                             len(ss), " ".join(map(str, ss)),
                                             *["" if v is None else round(v, 2) for v in grp]]))
        if key == "base_nm":
            tex.append(r"\hline")
        tex.append(f"{LATEX[key]} & {fmt(*pw, tex=True) if pw else '--'} & {fmt(*pm, tex=True) if pm else '--'} & "
                   f"{fmt(wm, ws, tex=True)} & {fmt(mm, ms, tex=True)} \\\\")
        print(f"{label:<52} {fmt(*pw) if pw else '--':>12} {fmt(wm, ws):>12} {fmt(*pm) if pm else '--':>12} {fmt(mm, ms):>12}  {ss}")
    n = sorted({len(v) for v in per_seed.values() if v})
    note = "" if not n else (f" ({n[0]} seed)" if n == [1] else f" ({n[0]}--{n[-1]} seeds, mean $\\pm$ std)")
    tex += [r"\hline", r"\end{tabular}",
            r"\caption{CelebA worst-group and mean test accuracy of the ERM base models and the DFR variants. "
            r"\textbf{Left: Table~9 of the original paper} (mean $\pm$ std over 5 runs). \textbf{Right: ours}" + note +
            r", with the authors' \texttt{dfr\_evaluate\_spurious.py}. Mean accuracy weights the four groups by their "
            r"training-set proportions, as in the paper.}", r"\label{tab:table9_celeba}", r"\end{table}"]
    with open(out + ".csv", "w") as f:
        f.write("\n".join(csv) + "\n")
    with open(out + ".tex", "w") as f:
        f.write("\n".join(tex) + "\n")
    with open(out + ".json", "w") as f:
        json.dump({"per_seed": per_seed, "pilots": pilots, "train_group_weights": TRAIN_W.round(6).tolist()}, f, indent=2)
    for name, r in pilots.items():
        print(f"pilot {name}: base worst {r['base']['worst']}, DFR_Tr^Tr worst {r['dfr_tr']['worst']}, "
              f"DFR_Tr^Val worst {r['dfr_val']['worst']} (not in the table)")
    print(f"wrote {out}.csv, .tex, .json")


if __name__ == "__main__":
    main()
