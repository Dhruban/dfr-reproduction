"""D9: status of every dynamics run (training, snapshots, evaluation coverage, final check), with the exact
command to resume anything unfinished. Reads only local files; submits nothing.

    python dominoes/dyn_status.py [--schedule e20] [--snap_root $SNAP_ROOT] [--runs dyn_mnist-cifar_p95_seed1 ...]

A run is "complete" when its final checkpoint exists, every epoch of the schedule has an evaluated
ep*.json, and final_check.json reports weights_equal and metrics_equal. Exit status 0 if all listed runs
are complete, 1 otherwise. P0 results (results/dominoes_dynamics/p0) are summarised at the end.
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dyn_schedules import P0, epoch_list  # noqa: E402

PAIRS = ["mnist-mnist", "mnist-fashion", "mnist-cifar"]
TAGS = ["p100", "p99", "p95", "coreonly"]


def snapshot_name(t):
    return f"ep{t:08.3f}.pt"


def run_id(run):
    _, pair, tag, seed = run.split("_")
    return PAIRS.index(pair) * 4 + TAGS.index(tag), int(seed.replace("seed", ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--schedule", default="e20")
    ap.add_argument("--snap_root", default=os.environ.get("SNAP_ROOT"))
    ap.add_argument("--logs", default="logs/dominoes_dynamics")
    ap.add_argument("--results", default="results/dominoes_dynamics")
    ap.add_argument("--runs", nargs="*", default=None)
    args = ap.parse_args()
    want = epoch_list(args.schedule)
    runs = args.runs or sorted(os.path.basename(p) for p in glob.glob(os.path.join(args.logs, "dyn_*")))
    all_ok, resume = True, []
    print(f"{'run':32s} {'trained':8s} {'snaps':>5s} {'eval':>7s} {'final_check':12s} missing epochs ({args.schedule})")
    for run in runs:
        ld, rd = os.path.join(args.logs, run), os.path.join(args.results, run)
        log = os.path.join(ld, "log.txt")
        # final_checkpoint.pt is not in git: a local checkout recognises training by the log's last line
        trained = os.path.exists(os.path.join(ld, "final_checkpoint.pt")) or (
            os.path.exists(log) and f"trained {run}:" in open(log).read())
        targs = json.load(open(os.path.join(ld, "args.json"))) if os.path.exists(os.path.join(ld, "args.json")) else {}
        sdir = os.path.join(args.snap_root, run) if args.snap_root else targs.get("snapshot_dir")
        nsnap = len(glob.glob(os.path.join(sdir, "ep*.pt"))) if sdir and os.path.isdir(sdir) else None
        done = [t for t in want if os.path.exists(os.path.join(rd, snapshot_name(t).replace(".pt", ".json")))]
        missing = [t for t in want if t not in done]
        fc = os.path.join(rd, "final_check.json")
        fcs = "-"
        if os.path.exists(fc):
            c = json.load(open(fc))
            fcs = "ok" if c.get("weights_equal") and c.get("metrics_equal") else "MISMATCH" if "error" not in c else "error"
        ok = trained and not missing and fcs == "ok"
        all_ok &= ok
        print(f"{run:32s} {'yes' if trained else 'NO':8s} {'?' if nsnap is None else nsnap:>5} "
              f"{len(done):>3d}/{len(want):<3d} {fcs:12s} {' '.join(f'{t:g}' for t in missing[:12])}"
              f"{' ...' if len(missing) > 12 else ''}")
        if not ok:
            try:
                rid, seed = run_id(run)
            except (ValueError, IndexError):
                continue
            if not trained:
                resume.append(f"RUNS={rid}:{seed} bash dominoes/dyn_campaign.sh p123     # retrain (resumes) + evaluate")
            else:
                resume.append(f"RUNS={rid}:{seed} bash dominoes/dyn_campaign.sh p123     # evaluate what is missing + final check")
    p0 = sorted(glob.glob(os.path.join(args.results, "p0", "*", "ep*.json")))
    if p0:
        by = {}
        for p in p0:
            by.setdefault(os.path.basename(os.path.dirname(p)), []).append(p)
        print("\nP0: " + "; ".join(f"{r} {len(v)}" + (f"/{len(P0)}" if r.startswith("dyn_") else "") for r, v in sorted(by.items())))
    if resume:
        print("\nto resume (from the repository root, with ACCOUNT / DATA_ROOT / SNAP_ROOT exported as before):")
        print("\n".join(sorted(set(resume))))
    print("\nALL COMPLETE" if all_ok else "\nINCOMPLETE")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
