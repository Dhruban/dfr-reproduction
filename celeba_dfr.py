"""Run the authors' UNMODIFIED dfr_evaluate_spurious.py on a CelebA checkpoint, with a fixed seed.

    python celeba_dfr.py --repo $REPO --data_dir $CELEBA_DIR --ckpt_path <final_checkpoint.pt> \
        --result_path results/celeba/base_seed1_dfr.pkl --seed 1 [--tune_class_weights_dfr_train] \
        [--save_embeddings <file.npz>] [--device cpu]

The authors' script draws its random balanced subsets with the global NumPy RNG (np.random.shuffle)
and never seeds it, so two runs on the same checkpoint give different DFR numbers. This wrapper seeds
NumPy, torch and Python's random with --seed, then executes the script file as __main__ with its own
command-line flags (runpy), so the method, hyper-parameter grids and outputs are exactly theirs.
liblinear's own randomness also comes from the global NumPy RNG, so the whole DFR stage becomes
deterministic given the embeddings.

Also written: <result_path minus .pkl>.json, a readable summary (worst / per-group / mean accuracy and
the chosen hyper-parameters), and with --save_embeddings the penultimate-layer embeddings and labels
of the val and test splits (and train with --save_train_embeddings; 1.3 GB for CelebA), for analyses
beyond the paper. --device cpu maps the script's .cuda() calls to no-ops (local tests only).
"""
import argparse
import json
import multiprocessing
import os
import pickle
import random
import runpy
import sys

import numpy as np
import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", default=os.environ.get("REPO"))
    p.add_argument("--data_dir", required=True)
    p.add_argument("--ckpt_path", required=True)
    p.add_argument("--result_path", required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--tune_class_weights_dfr_train", action="store_true")
    p.add_argument("--batch_size", type=int, default=100, help="the authors' default")
    p.add_argument("--save_embeddings", default=None)
    p.add_argument("--save_train_embeddings", action="store_true")
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = p.parse_args()
    if not args.repo:
        p.error("--repo (or $REPO) is required")
    repo = os.path.abspath(os.path.expanduser(args.repo))
    script = os.path.join(repo, "dfr_evaluate_spurious.py")
    os.makedirs(os.path.dirname(os.path.abspath(args.result_path)), exist_ok=True)

    if args.device == "cpu":
        torch.Tensor.cuda = lambda self, *a, **k: self
        torch.nn.Module.cuda = lambda self, *a, **k: self
        _load = torch.load
        torch.load = lambda f, *a, **k: _load(f, *a, **{**k, "map_location": "cpu"})

    # The authors' script has no `if __name__ == "__main__"` guard, so DataLoader workers must be forked:
    # under "spawn" (macOS) or "forkserver" (Python >= 3.14 on Linux) each worker would re-run the script.
    # Python 3.10 on Linux (Great Lakes) forks by default; this makes it explicit.
    if os.name == "posix":
        multiprocessing.set_start_method("fork", force=True)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    argv = [script, f"--data_dir={args.data_dir}", f"--ckpt_path={args.ckpt_path}",
            f"--result_path={args.result_path}", f"--batch_size={args.batch_size}"]
    if args.tune_class_weights_dfr_train:
        argv.append("--tune_class_weights_dfr_train")
    print("running:", " ".join(argv), f"(numpy/torch/random seeded with {args.seed})", flush=True)
    sys.argv = argv
    sys.path.insert(0, repo)
    g = runpy.run_path(script, run_name="__main__")

    with open(args.result_path, "rb") as f:
        r = pickle.load(f)
    summary = summarise(r)
    summary.update({"seed": args.seed, "ckpt_path": os.path.abspath(args.ckpt_path),
                    "tune_class_weights_dfr_train": args.tune_class_weights_dfr_train,
                    "C_options": list(g["C_OPTIONS"]), "class_weight_options": [list(w.values()) for w in g["CLASS_WEIGHT_OPTIONS"]],
                    "penalty": g["REG"]})
    js = os.path.splitext(args.result_path)[0] + ".json"
    with open(js, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"wrote {args.result_path} and {js}")

    if args.save_embeddings:
        splits = ["val", "test"] + (["train"] if args.save_train_embeddings else [])
        arrays = {}
        for s in splits:
            arrays[f"x_{s}"] = g["all_embeddings"][s].astype(np.float32)
            arrays[f"y_{s}"] = g["all_y"][s]
            arrays[f"g_{s}"] = g["all_g"][s]
        os.makedirs(os.path.dirname(os.path.abspath(args.save_embeddings)), exist_ok=True)
        np.savez(args.save_embeddings, **arrays)
        print(f"wrote {args.save_embeddings} ({', '.join(splits)})")


def summarise(r):
    """Percentages from the authors' result dict; group order g = 2*y + place."""
    def pct(v):
        return round(100 * float(v), 2)
    base = r["base_model_results"]
    out = {"base": {}}
    for split in ("train", "val", "test"):
        res = base[split]
        out["base"][split] = {"group_accs": [pct(res[f"accuracy_{y}_{p}"]) for y in (0, 1) for p in (0, 1)],
                              "worst": pct(res["worst_accuracy"]), "mean_plain": pct(res["mean_accuracy"])}
    for key, name in (("dfr_val_results", "dfr_val"), ("dfr_train_results", "dfr_train")):
        res = r[key]
        out[name] = {"test_group_accs": [pct(a) for a in res["test_accs"]], "test_worst": pct(res["test_worst_acc"]),
                     "test_mean_plain": pct(res["test_mean_acc"]),
                     "best_hypers_C_w0_w1": [float(x) for x in res["best_hypers"]]}
    return out


if __name__ == "__main__":
    main()
