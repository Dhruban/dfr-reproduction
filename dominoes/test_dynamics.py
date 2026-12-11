"""Local checks for the D9 training-dynamics code (CPU, where training is bit-deterministic).

    python dominoes/test_dynamics.py --data_root <dominoes_src> --work_dir <scratch dir> [--epochs 2]

1. Snapshots do not alter the training trajectory: a run with snapshots (incl. fractional ones)
   ends with bit-identical model weights AND optimiser state to a run without snapshots.
2. The last snapshot equals final_checkpoint.pt; the epoch-0 snapshot equals the weights rebuilt
   from the seed (eval_dynamics.init_weights), which stage 0 relies on.
3. Resumption: a snapshot run killed after its first checkpoint and restarted with the same
   command ends bit-identical to the uninterrupted run, with bit-identical snapshots.
4. The refactored evaluate.py writes a JSON byte-identical to the previous version (git HEAD~ of
   dominoes/evaluate.py, or --old_evaluate) on the same checkpoint.
5. eval_dynamics.py on the last snapshot gives exactly the metrics of evaluate.py on
   final_checkpoint.pt (--check_final: weights_equal, metrics_equal); a second call skips all
   evaluated snapshots; plot_dynamics.py runs on the result.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from eval_dynamics import canon, init_weights, same_weights  # noqa: E402
from train import parse_snapshots, snapshot_name  # noqa: E402

PY = sys.executable


def run(cmd, **kw):
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, check=True, **kw)


def states_equal(a, b):
    """Bitwise equality of two nested state dicts (tensors, numbers, lists, dicts)."""
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.dtype == b.dtype and torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(states_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(states_equal(x, y) for x, y in zip(a, b))
    return a == b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--work_dir", required=True)
    ap.add_argument("--pair", default="mnist-cifar")
    ap.add_argument("--corr", default="1.0")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--old_evaluate", default=None, help="path of the pre-refactor evaluate.py")
    args = ap.parse_args()

    w = args.work_dir
    shutil.rmtree(w, ignore_errors=True)
    os.makedirs(w)
    T = args.epochs
    snaps = f"0,0.125,0.5,1,{T - 0.5},{T}"
    common = ["--data_root", args.data_root, "--pair", args.pair, "--corr", args.corr, "--seed", "1",
              "--epochs", str(T), "--ckpt_every", "1", "--device", "cpu"]
    train = [PY, os.path.join(HERE, "train.py")]
    t0 = time.time()

    # A: no snapshots; B: snapshots; C: snapshots, killed after the first checkpoint, then resumed
    run(train + common + ["--out_dir", f"{w}/logs/A"], stdout=subprocess.DEVNULL)
    run(train + common + ["--out_dir", f"{w}/logs/dyn_B", "--snapshot_epochs", snaps], stdout=subprocess.DEVNULL)
    c_cmd = train + common + ["--out_dir", f"{w}/logs/dyn_C", "--snapshot_epochs", snaps]
    p = subprocess.Popen(c_cmd, stdout=subprocess.DEVNULL)
    while not os.path.exists(f"{w}/logs/dyn_C/checkpoint.pt"):
        time.sleep(0.2)
        assert p.poll() is None, "run C ended before its first checkpoint"
    p.kill(); p.wait()
    assert not os.path.exists(f"{w}/logs/dyn_C/final_checkpoint.pt")
    run(c_cmd, stdout=subprocess.DEVNULL)
    print(f"training done in {time.time() - t0:.0f} s")

    load = lambda path: torch.load(path, map_location="cpu", weights_only=False)  # noqa: E731
    A, B, C = (load(f"{w}/logs/{r}/final_checkpoint.pt") for r in ("A", "dyn_B", "dyn_C"))
    results = {}
    results["1_snapshots_do_not_change_weights"] = states_equal(A["model"], B["model"])
    results["1_snapshots_do_not_change_optimizer"] = states_equal(A["opt"], B["opt"])
    results["1_snapshots_do_not_change_rng"] = states_equal(A["gen"], B["gen"]) and states_equal(A["cpu_rng"], B["cpu_rng"])
    sdir = f"{w}/logs/dyn_B/snapshots"
    times = parse_snapshots(snaps, T)
    results["2_all_snapshots_written"] = all(os.path.exists(f"{sdir}/{snapshot_name(t)}") for t in times)
    results["2_last_snapshot_equals_final"] = same_weights(load(f"{sdir}/{snapshot_name(float(T))}")["model"], B["model"])
    results["2_epoch0_equals_seed_rebuild"] = same_weights(load(f"{sdir}/{snapshot_name(0.0)}")["model"], init_weights(1))
    results["2_snapshots_differ_over_time"] = not same_weights(load(f"{sdir}/{snapshot_name(0.125)}")["model"],
                                                               load(f"{sdir}/{snapshot_name(0.5)}")["model"])
    results["3_resumed_run_equals_uninterrupted"] = states_equal(B["model"], C["model"]) and states_equal(B["opt"], C["opt"])
    results["3_resumed_snapshots_equal"] = all(
        same_weights(load(f"{sdir}/{snapshot_name(t)}")["model"], load(f"{w}/logs/dyn_C/snapshots/{snapshot_name(t)}")["model"])
        for t in times)

    # 4. refactored evaluate.py vs the previous version, same checkpoint
    old = args.old_evaluate
    if old is None:
        old = f"{w}/old_evaluate.py"
        src = subprocess.run(["git", "show", "79b251c:dominoes/evaluate.py"], cwd=HERE, capture_output=True, text=True, check=True).stdout
        open(old, "w").write(src)
    env = dict(os.environ, PYTHONPATH=HERE)
    run([PY, old, "--run_dir", f"{w}/logs/dyn_B", "--data_root", args.data_root, "--out_dir", f"{w}/old", "--device", "cpu"],
        env=env, stdout=subprocess.DEVNULL)
    run([PY, os.path.join(HERE, "evaluate.py"), "--run_dir", f"{w}/logs/dyn_B", "--data_root", args.data_root,
         "--out_dir", f"{w}/new", "--device", "cpu"], stdout=subprocess.DEVNULL)
    results["4_evaluate_refactor_byte_identical"] = open(f"{w}/old/dyn_B.json").read() == open(f"{w}/new/dyn_B.json").read()

    # 5. eval_dynamics vs evaluate.py, final check, skip on rerun, plots
    ev = [PY, os.path.join(HERE, "eval_dynamics.py"), "--run_dir", f"{w}/logs/dyn_B", "--data_root", args.data_root,
          "--out_dir", f"{w}/dyn", "--epochs", "all", "--check_final", "--device", "cpu"]
    run(ev)
    chk = json.load(open(f"{w}/dyn/dyn_B/final_check.json"))
    results["5_final_check_weights_equal"] = chk.get("weights_equal") is True
    results["5_final_check_metrics_equal"] = chk.get("metrics_equal") is True
    ref = json.load(open(f"{w}/new/dyn_B.json"))
    last = json.load(open(f"{w}/dyn/dyn_B/{snapshot_name(float(T)).replace('.pt', '.json')}"))
    results["5_dynamics_metrics_equal_evaluate_py"] = all(canon(last[k]) == canon(ref[k]) for k in ("train", "original", "coreonly", "decoded"))
    ep0 = json.load(open(f"{w}/dyn/dyn_B/{snapshot_name(0.0).replace('.pt', '.json')}"))
    results["5_epoch0_init_matches_seed_flag"] = ep0.get("init_matches_seed") is True
    out = subprocess.run(ev, capture_output=True, text=True, check=True).stdout
    results["5_rerun_skips_everything"] = f"{len(times)} already evaluated, 0 to do" in out
    run([PY, os.path.join(HERE, "plot_dynamics.py"), "--results_dir", f"{w}/dyn"], stdout=subprocess.DEVNULL)
    results["5_plots_written"] = all(os.path.exists(f"{w}/dyn/{f}") for f in
                                     ("dynamics_wga.png", "dynamics_groups.png", "dynamics_long.csv", "dynamics_t90.csv"))

    print("\n".join(f"{'PASS' if v else 'FAIL'}  {k}" for k, v in results.items()))
    with open(f"{w}/test_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"{sum(results.values())}/{len(results)} checks passed in {time.time() - t0:.0f} s")
    sys.exit(0 if all(results.values()) else 1)


if __name__ == "__main__":
    main()
