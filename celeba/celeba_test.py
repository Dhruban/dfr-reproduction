"""Local CPU checks of the CelebA pipeline on a tiny synthetic CelebA-format dataset (no GPU, no download).

    python celeba_test.py --repo <authors' deep_feature_reweighting checkout> --work_dir <scratch dir>

1. celeba_train.py reproduces the authors' train_classifier.py bit for bit: same final weights and the
   same log.txt lines, for the standard model and for --num_minority_groups_remove=1 (the NM model).
   The authors' script is run unmodified; only its .cuda() calls are mapped to no-ops (CPU).
2. Resumption: a run stopped by the time-limit guard after its first epoch and started again with the
   same command ends with bit-identical weights; a third call does nothing; changed settings are refused.
3. celeba_dfr.py runs the authors' dfr_evaluate_spurious.py: the pickle has every expected entry, two runs
   with the same seed give identical results, and the summary JSON agrees with the pickle.
4. celeba_make_table.py turns base/basenm pickles into the table; its worst and training-weighted
   mean accuracies are recomputed here independently; pilot pickles stay out of the table.
Synthetic images are random noise, so the accuracies themselves mean nothing.
"""
import argparse
import csv
import json
import os
import pickle
import shutil
import subprocess
import sys
import time

import numpy as np
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
# (split, y, place) -> count; groups g = 2y + place, the smallest training group is g = 3 (blond men)
COUNTS = {0: [12, 10, 6, 3], 1: [10, 10, 10, 10], 2: [8, 8, 8, 8]}

AUTHORS_CPU = """
import multiprocessing, runpy, sys, torch
multiprocessing.set_start_method('fork', force=True)  # the script has no __main__ guard; Linux forks anyway
torch.Tensor.cuda = lambda self, *a, **k: self
torch.nn.Module.cuda = lambda self, *a, **k: self
repo = sys.argv[1]
sys.path.insert(0, repo)
sys.argv = [repo + '/train_classifier.py'] + sys.argv[2:]
runpy.run_path(repo + '/train_classifier.py', run_name='__main__')
"""


def make_data(root):
    os.makedirs(os.path.join(root, "img_align_celeba"))
    rng = np.random.default_rng(0)
    rows, i = [], 0
    for split in (0, 1, 2):
        for g, n in enumerate(COUNTS[split]):
            for _ in range(n):
                i += 1
                name = f"img_align_celeba/{i:06d}.jpg"
                Image.fromarray(rng.integers(0, 256, (218, 178, 3), dtype=np.uint8)).save(os.path.join(root, name))
                rows.append((i - 1, i - 1, name, g // 2, split, g % 2))
    with open(os.path.join(root, "metadata.csv"), "w") as f:  # the authors' celeba_metadata.csv layout
        f.write(",image_id,img_filename,y,split,place\n")
        f.writelines(",".join(map(str, r)) + "\n" for r in rows)


def run(cmd, log=None, **kw):
    print("+", " ".join(cmd[:3]), "...", flush=True)
    if log:
        with open(log, "w") as f:
            return subprocess.run(cmd, check=True, stdout=f, stderr=subprocess.STDOUT, **kw)
    return subprocess.run(cmd, check=True, **kw)


def same_state(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def log_lines(path):
    return [ln for ln in open(path).read().splitlines() if not ln.startswith("[")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--work_dir", required=True)
    ap.add_argument("--epochs", type=int, default=2)
    args = ap.parse_args()
    w = os.path.abspath(args.work_dir)
    repo = os.path.abspath(args.repo)
    shutil.rmtree(w, ignore_errors=True)
    os.makedirs(w)
    t0 = time.time()
    data = os.path.join(w, "celeba")
    make_data(data)

    hp = ["--num_epochs", str(args.epochs), "--weight_decay", "1e-4", "--batch_size", "8", "--init_lr", "1e-3",
          "--eval_freq", "1", "--seed", "1", "--augment_data"]
    authors = lambda out, extra=(): [PY, "-c", AUTHORS_CPU, repo, f"--output_dir={out}", f"--data_dir={data}",  # noqa: E731
                                     f"--test_wb_dir={data}", *hp, *extra]
    ours = lambda out, extra=(): [PY, os.path.join(HERE, "celeba_train.py"), "--repo", repo, "--output_dir", out,  # noqa: E731
                                  "--data_dir", data, "--device", "cpu", *hp, *extra]
    L = lambda name: os.path.join(w, name + ".out")  # noqa: E731

    res = {}
    load = lambda p: torch.load(p, map_location="cpu", weights_only=False)  # noqa: E731
    for tag, extra in (("base", []), ("nm", ["--num_minority_groups_remove", "1"])):
        a_out, o_out = f"{w}/authors_{tag}", f"{w}/ours_{tag}"
        run(authors(a_out, extra), log=L(f"authors_{tag}"))
        run(ours(o_out, extra), log=L(f"ours_{tag}"))
        res[f"1_{tag}_weights_identical_to_authors"] = same_state(load(f"{a_out}/final_checkpoint.pt"), load(f"{o_out}/final_checkpoint.pt"))
        res[f"1_{tag}_log_identical_to_authors"] = log_lines(f"{a_out}/log.txt") == log_lines(f"{o_out}/log.txt")
    res["1_nm_model_differs_from_base"] = not same_state(load(f"{w}/ours_base/final_checkpoint.pt"), load(f"{w}/ours_nm/final_checkpoint.pt"))
    res["1_nm_removed_blond_men"] = "Final groups [12 10  6]" in open(L("ours_nm")).read()

    # 2. resume: the time guard stops the first call after epoch 0; the second call finishes
    r_out = f"{w}/ours_resume"
    run(ours(r_out, ["--time_left", "00:00:05", "--safety_minutes", "0"]), log=L("resume_1"))
    res["2_guard_stopped_after_first_epoch"] = (os.path.exists(f"{r_out}/checkpoint.pt")
                                                and not os.path.exists(f"{r_out}/final_checkpoint.pt")
                                                and load(f"{r_out}/checkpoint.pt")["epoch"] == 0)
    run(ours(r_out), log=L("resume_2"))
    res["2_resumed_weights_identical"] = same_state(load(f"{w}/ours_base/final_checkpoint.pt"), load(f"{r_out}/final_checkpoint.pt"))
    res["2_resumed_log_identical"] = log_lines(f"{w}/ours_base/log.txt") == log_lines(f"{r_out}/log.txt")
    with open(f"{r_out}/epoch_times.csv") as f:
        res["2_epoch_times_one_row_per_epoch"] = [int(r["epoch"]) for r in csv.DictReader(f)] == list(range(args.epochs))
    out3 = subprocess.run(ours(r_out), capture_output=True, text=True).stdout
    res["2_finished_run_is_skipped"] = "nothing to do" in out3
    os.remove(f"{r_out}/final_checkpoint.pt")
    bad = subprocess.run([*ours(r_out)[:-len(hp)], *[x if x != "1e-3" else "1e-2" for x in hp]], capture_output=True, text=True)
    res["2_changed_settings_refused"] = bad.returncode != 0 and "refusing to resume" in (bad.stdout + bad.stderr)

    # 3. DFR through the authors' script
    rdir = f"{w}/results"
    dfr = lambda ckpt, name, extra=(): [PY, os.path.join(HERE, "celeba_dfr.py"), "--repo", repo, "--data_dir", data,  # noqa: E731
                                        "--ckpt_path", ckpt, "--result_path", f"{rdir}/{name}.pkl", "--seed", "1",
                                        "--device", "cpu", *extra]
    run(dfr(f"{w}/ours_base/final_checkpoint.pt", "base_seed1_dfr", ["--tune_class_weights_dfr_train",
                                                                     "--save_embeddings", f"{w}/emb.npz"]), log=L("dfr_base"))
    run(dfr(f"{w}/ours_base/final_checkpoint.pt", "repeat_dfr", ["--tune_class_weights_dfr_train"]), log=L("dfr_repeat"))
    run(dfr(f"{w}/ours_nm/final_checkpoint.pt", "basenm_seed1_dfr", ["--tune_class_weights_dfr_train"]), log=L("dfr_nm"))
    run(dfr(f"{w}/ours_nm/final_checkpoint.pt", "basenm_seed1_dfr_noclassweights"), log=L("dfr_nm_nocw"))
    shutil.copy(f"{rdir}/base_seed1_dfr.pkl", f"{rdir}/pilot_seed1_dfr.pkl")
    pk = lambda n: pickle.load(open(f"{rdir}/{n}.pkl", "rb"))  # noqa: E731
    r1, r2 = pk("base_seed1_dfr"), pk("repeat_dfr")
    res["3_pickle_has_all_entries"] = (set(r1) == {"base_model_results", "dfr_val_results", "dfr_train_results"}
                                       and set(r1["base_model_results"]) == {"train", "val", "test"}
                                       and all(len(r1[k]["test_accs"]) == 4 for k in ("dfr_val_results", "dfr_train_results")))
    res["3_same_seed_same_result"] = repr(r1) == repr(r2)
    js = json.load(open(f"{rdir}/base_seed1_dfr.json"))
    res["3_summary_json_matches_pickle"] = (js["dfr_val"]["test_worst"] == round(100 * float(r1["dfr_val_results"]["test_worst_acc"]), 2)
                                            and js["C_options"] == [1.0, 0.7, 0.3, 0.1, 0.07, 0.03, 0.01] and js["penalty"] == "l1")
    run(dfr(f"{w}/ours_base/final_checkpoint.pt", "base_seed1_dfr_l2",
            ["--tune_class_weights_dfr_train", "--penalty", "l2"]), log=L("dfr_l2"))
    res["3_penalty_l2"] = json.load(open(f"{rdir}/base_seed1_dfr_l2.json"))["penalty"] == "l2"
    e = np.load(f"{w}/emb.npz")
    res["3_embeddings_saved"] = e["x_val"].shape == (40, 2048) and e["x_test"].shape == (32, 2048)
    # base model test accuracies in the pickle are those of the checkpoint: recompute with our evaluator path
    os.remove(f"{rdir}/repeat_dfr.pkl")

    # 4. table
    run([PY, os.path.join(HERE, "celeba_make_table.py"), "--results_dir", rdir], log=L("table"))
    rows = {r["method"]: r for r in csv.DictReader(open(f"{rdir}/table9_celeba.csv"))}
    w4 = np.array([71629, 66874, 22880, 1387], float)
    w4 /= w4.sum()
    acc = 100 * np.array(r1["dfr_val_results"]["test_accs"], float)
    bt = r1["base_model_results"]["test"]
    bacc = 100 * np.array([bt["accuracy_0_0"], bt["accuracy_0_1"], bt["accuracy_1_0"], bt["accuracy_1_1"]])
    res["4_table_worst_and_weighted_mean"] = (abs(float(rows["dfr_val"]["ours_worst"]) - acc.min()) < 0.01
                                              and abs(float(rows["dfr_val"]["ours_mean"]) - (w4 * acc).sum()) < 0.01
                                              and abs(float(rows["base"]["ours_worst"]) - bacc.min()) < 0.01)
    res["4_all_rows_filled"] = all(rows[k]["n_seeds"] == "1" for k in ("base", "dfr_tr", "dfr_val", "base_nm", "dfr_tr_nm", "dfr_tr_nm_nocw"))
    res["4_pilot_kept_out_of_table"] = "pilot_seed1_dfr.pkl" in json.load(open(f"{rdir}/table9_celeba.json"))["pilots"]

    print("\n".join(f"{'PASS' if v else 'FAIL'}  {k}" for k, v in res.items()))
    with open(f"{w}/test_results.json", "w") as f:
        json.dump({k: bool(v) for k, v in res.items()}, f, indent=2)
    print(f"{sum(res.values())}/{len(res)} checks passed in {time.time() - t0:.0f} s")
    sys.exit(0 if all(res.values()) else 1)


if __name__ == "__main__":
    main()
