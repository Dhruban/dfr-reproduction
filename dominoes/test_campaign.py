"""Local regression tests for the P0-P3 tooling (CPU, synthetic data, about a minute; no downloads, no Slurm).

    python dominoes/test_campaign.py [--work_dir <scratch dir>]

Synthetic Dominoes-format data (uint8 [N, 3, 64, 32]; the top half carries the spurious label s, the bottom
half the core label y) and synthetic snapshots (the seed's exact initial weights, then progressively
perturbed) stand in for the real datasets and training; every evaluation path is the real code.
  A  schedules: E20 / P0 are subsets of the dense snapshot set; shards partition a list
  B  P0's decoder equals evaluate.decode exactly when given the run's own split seed
  C  eval_dynamics: two interleaved shards == one unsharded pass on every Figure 2 metric; light extras keep the
     diagnostics only where asked; a finalize pass evaluates what a "timed-out" shard left, final check passes;
     a Core-Only run gets its own decoder at every epoch even without diagnostics
  D  plot_dynamics --epochs / --out_dir; t90 table has Core-Only rows and t50
  E  dyn_p0 on snapshots (reproduces the stored decoded results; resumable; shards) and on features.npz;
     summary tables and figure
  F  dyn_status
  G  dyn_campaign.sh with fake sbatch / squeue / sacctmgr: preflight pass and fail cases, the dependency
     graph (train -> shards -> finalize -> aggregate), options before the script, reuse of trained runs
"""
import argparse
import glob
import json
import os
import shutil
import stat
import subprocess
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import dyn_p0  # noqa: E402
import dyn_schedules as S  # noqa: E402
import eval_dynamics as ED  # noqa: E402
import evaluate as EV  # noqa: E402
from train import DENSE_SNAPSHOTS, parse_snapshots, snapshot_name  # noqa: E402

RES = {}


def check(name, cond, detail=""):
    RES[name] = bool(cond)
    print(f"{'PASS' if cond else 'FAIL'}  {name}{'' if cond else '   ' + str(detail)[-1500:]}", flush=True)


# ------------------------------------------------------------------------------------------------ synthetic data
def synth_split(n_per_group, rng, corr_groups=(1, 1, 1, 1)):
    xs, ys, ss = [], [], []
    for g, n in enumerate(n_per_group):
        y, s = g // 2, g % 2
        x = rng.integers(0, 60, size=(n, 3, 64, 32))
        x[:, :, 4:28, 4:28] += 120 * s + rng.integers(0, 40, size=(n, 1, 1, 1))  # spurious: bright top square
        x[:, 0, 36:60, 4:28] += (90 if y else 30) + rng.integers(0, 70, size=(n, 1, 1))  # core: weaker, noisier
        xs.append(np.clip(x, 0, 255).astype(np.uint8)); ys += [y] * n; ss += [s] * n
    x = torch.from_numpy(np.concatenate(xs))
    y, s = torch.tensor(ys), torch.tensor(ss)
    return dict(x=x, y=y, s=s, g=2 * y + s)


def fake_build(pair, corr, seed, data_root, variant="original"):
    rng = np.random.default_rng(1000 + seed)
    tr = synth_split((60, 3, 3, 60), rng)
    va, te = synth_split((40, 40, 40, 40), rng), synth_split((40, 40, 40, 40), rng)
    if variant == "coreonly":
        from data import core_only
        for d in (tr, va, te):
            d["x"] = core_only(d["x"])
    return dict(train=tr, val=va, test=te)


def make_run(work, run, variant, seed, epochs):
    """args.json, snapshots at `epochs` (exact init at 0, then perturbed), final_checkpoint.pt = last snapshot."""
    ld, sd_dir = os.path.join(work, "logs", run), os.path.join(work, "snap", run)
    os.makedirs(ld); os.makedirs(sd_dir)
    T = max(epochs)
    json.dump(dict(pair="mnist-cifar", corr=0.99, variant=variant, seed=seed, epochs=T, lr=0.01,
                   snapshot_dir=sd_dir), open(os.path.join(ld, "args.json"), "w"))
    init = ED.init_weights(seed)
    g = torch.Generator().manual_seed(seed)
    noise = {k: torch.randn(v.shape, generator=g) if v.is_floating_point() else None for k, v in init.items()}
    for t in epochs:
        sd = {k: (v + 0.02 * t / T * noise[k] * v.std().clamp_min(1e-3) if noise[k] is not None and v.numel() > 1 else v.clone())
              for k, v in init.items()}
        torch.save(dict(model=sd, epoch=t, global_step=int(t * 10), lr=0.01), os.path.join(sd_dir, snapshot_name(t)))
    shutil.copy(os.path.join(sd_dir, snapshot_name(T)), os.path.join(ld, "final_checkpoint.pt"))
    open(os.path.join(ld, "log.txt"), "w").write(f"[x] trained {run}: 0.1 min of training ({T} epochs)\n")
    return ld, sd_dir


def run_eval(argv):
    old = sys.argv
    sys.argv = ["eval_dynamics.py"] + argv
    try:
        ED.main()
    finally:
        sys.argv = old


def metrics(path, keys=("original", "coreonly", "decoded", "train")):
    j = json.load(open(path))
    return {k: ED.canon(j[k]) for k in keys if k in j}


# ------------------------------------------------------------------------------------------------ tests
def test_schedules():
    dense = parse_snapshots(DENSE_SNAPSHOTS, 500)
    check("A_e20_p0_subsets_of_dense", set(S.E20) <= set(dense) and set(S.P0) <= set(dense)
          and set(S.LIGHT_EXTRAS) <= set(S.E20) and len(S.E20) == 29)
    items = sorted(S.E20)
    parts = [S.shard_of(items, f"{k}/4") for k in range(4)]
    check("A_shards_partition", sorted(sum(parts, [])) == items and all(len(p) in (7, 8) for p in parts)
          and S.shard_of(items, None) == items)


def test_decoder_equivalence():
    ok = True
    for seed in (1, 2, 3):
        d = fake_build("x", 0.99, seed, None)
        rng = np.random.default_rng(seed)
        fv = rng.normal(size=(160, 64)) + d["val"]["y"].numpy()[:, None] * 0.3
        ft = rng.normal(size=(160, 64)) + d["test"]["y"].numpy()[:, None] * 0.3
        a = EV.decode(fv, d["val"]["y"].numpy(), d["val"]["g"].numpy(), ft, d["test"]["y"].numpy(), d["test"]["g"].numpy(), seed)
        b, _ = dyn_p0.decode_procedure(fv, d["val"]["y"].numpy(), d["val"]["g"].numpy(), ft, d["test"]["y"].numpy(),
                                       d["test"]["g"].numpy(), seed, seed)
        ok &= all(a[k] == b[k] for k in ("wga", "mean", "group_accs", "C", "tune_wga", "nonzero_coefs"))
    check("B_p0_decoder_equals_evaluate_decode", ok)


def test_eval(work):
    ED.build = fake_build  # eval_dynamics imported build at module level
    eps = [0.0, 1.0, 5.0, 10.0, 20.0, 40.0]
    spec = ",".join(f"{t:g}" for t in eps)
    run = "dyn_mnist-cifar_p99_seed1"
    ld, sd_dir = make_run(work, run, "original", 1, eps)
    full, shard = os.path.join(work, "res_full"), os.path.join(work, "res_shard")
    run_eval(["--run_dir", ld, "--data_root", "-", "--out_dir", full, "--epochs", spec, "--check_final"])
    for k in (0, 1):
        run_eval(["--run_dir", ld, "--data_root", "-", "--out_dir", shard, "--epochs", spec,
                  "--extras_epochs", "0,40", "--shard", f"{k}/2", "--no_curve"])
    names = [snapshot_name(t).replace(".pt", ".json") for t in eps]
    same = all(metrics(os.path.join(full, run, n)) == metrics(os.path.join(shard, run, n)) for n in names)
    check("C_shards_equal_unsharded_figure2_metrics", same)
    has = {t: "spurious_decoded" in json.load(open(os.path.join(shard, run, n))) for t, n in zip(eps, names)}
    check("C_light_extras_only_where_asked", has == {t: t in (0.0, 40.0) for t in eps}, has)
    check("C_shard_mode_writes_no_curve", not os.path.exists(os.path.join(shard, f"{run}_curve.csv")))
    check("C_eval_seconds_recorded", all("eval_seconds" in json.load(open(os.path.join(shard, run, n))) for n in names))
    # a "timed-out" shard: remove two results, then finalize
    for n in names[2:4]:
        os.remove(os.path.join(shard, run, n))
    run_eval(["--run_dir", ld, "--data_root", "-", "--out_dir", shard, "--epochs", spec, "--extras_epochs", "0,40",
              "--check_final"])
    fc = json.load(open(os.path.join(shard, run, "final_check.json")))
    check("C_finalize_fills_gaps_and_final_check", all(os.path.exists(os.path.join(shard, run, n)) for n in names)
          and fc.get("weights_equal") and fc.get("metrics_equal")
          and os.path.exists(os.path.join(shard, f"{run}_curve.csv")), fc)
    # Core-Only run: its own decoder at every epoch, even with no diagnostics
    crun = "dyn_mnist-cifar_coreonly_seed1"
    cld, _ = make_run(work, crun, "coreonly", 1, eps)
    run_eval(["--run_dir", cld, "--data_root", "-", "--out_dir", shard, "--epochs", spec, "--extras_epochs", "none",
              "--check_final"])
    cj = [json.load(open(os.path.join(shard, crun, n))) for n in names]
    check("C_coreonly_decoded_every_epoch", all("decoded" in j and "spurious_decoded" not in j for j in cj))
    return ld, sd_dir, shard, eps


def test_plot(shard, eps):
    out = os.path.join(shard, "e20like")
    p = subprocess.run([sys.executable, os.path.join(HERE, "plot_dynamics.py"), "--results_dir", shard, "--final_epoch", "40",
                        "--epochs", "0,5,20,40", "--out_dir", out, "--repro_summary", ""], capture_output=True, text=True)
    import pandas as pd
    ok = p.returncode == 0 and os.path.exists(os.path.join(out, "dynamics_wga.png"))
    t = pd.read_csv(os.path.join(out, "dynamics_t90.csv")) if ok else None
    check("D_plot_epochs_filter_and_out_dir", ok and set(t.epochs_evaluated) == {4} and not os.path.exists(os.path.join(shard, "dynamics_t90.csv")),
          p.stderr)
    check("D_t90_has_coreonly_rows_and_t50", ok and set(t.variant) == {"original", "coreonly"} and "t50" in t.columns
          and t[t.variant == "coreonly"].early_core_criterion_met.isna().all(), t.to_dict() if t is not None else p.stderr)


def test_p0(work, ld, shard, eps):
    import data
    data.build = fake_build  # dyn_p0 imports build inside run_snapshots
    out = os.path.join(work, "p0")
    base = ["--run_dir", ld, "--data_root", "-", "--results_dir", shard, "--out_dir", out, "--epochs", "0,20,40",
            "--val_boot", "3", "--test_boot", "50", "--workers", "2"]

    def p0(extra):
        old = sys.argv
        sys.argv = ["dyn_p0.py"] + base + extra
        try:
            dyn_p0.main()
        finally:
            sys.argv = old
    p0(["--shard", "0/2"]); p0(["--shard", "1/2"])
    files = sorted(glob.glob(os.path.join(out, os.path.basename(ld), "ep*.json")))
    js = [json.load(open(f)) for f in files]
    check("E_p0_all_epochs_via_shards", len(files) == 3, files)
    check("E_p0_reproduces_stored_decoded", all(j.get("reproduces_stored") is True for j in js), [j.get("reproduces_stored") for j in js])
    check("E_p0_fields", all(len(j["val_boot"]["wga"]) == 3 and j["test_boot"]["B"] == 50 and "cka_to_init" in j["features"]
                             and "w_last_stage" in j["weights"] for j in js)
          and abs(js[0]["features"]["cka_to_init"] - 1) < 1e-6)
    mtimes = [os.path.getmtime(f) for f in files]
    p0([])
    check("E_p0_resumable_skips_done", [os.path.getmtime(f) for f in files] == mtimes)
    # features.npz mode (as evaluate.py saves it for a Figure 2 run)
    ndir = os.path.join(work, "logs_dominoes", "dom_mnist-cifar_p99_seed1")
    os.makedirs(ndir)
    from evaluate import extract
    from resnet20 import ResNet20
    m = ResNet20(); m.load_state_dict(ED.init_weights(1))
    d = fake_build("x", 0.99, 1, None)
    np.savez(os.path.join(ndir, "features.npz"), val_x=extract(m, d["val"]["x"], "cpu"), val_y=d["val"]["y"].numpy(),
             val_g=d["val"]["g"].numpy(), test_x=extract(m, d["test"]["x"], "cpu"), test_y=d["test"]["y"].numpy(),
             test_g=d["test"]["g"].numpy())
    old = sys.argv
    sys.argv = ["dyn_p0.py", "--features_npz", os.path.join(ndir, "features.npz"), "--seed", "1", "--out_dir", out, "--repro_results", work,
                "--val_boot", "3", "--test_boot", "50", "--workers", "2"]
    dyn_p0.main()
    sys.argv = ["dyn_p0.py", "--summarize", "--out_dir", out]
    dyn_p0.main()
    sys.argv = old
    import pandas as pd
    nd = pd.read_csv(os.path.join(out, "p0_decoder_noise.csv"))
    check("E_p0_npz_and_summary", len(nd) == 4 and set(nd.source) == {"snapshot", "features.npz"}
          and os.path.exists(os.path.join(out, "p0_diagnostics.png")) and os.path.exists(os.path.join(out, "p0_features.csv")))
    # the npz at epoch 0 weights equals the snapshot pipeline at epoch 0 (same features, same decoder)
    e0 = nd[(nd.source == "snapshot") & (nd.epoch == 0)].decoded.iloc[0]
    check("E_p0_npz_matches_snapshot_path", np.isclose(nd[nd.source == "features.npz"].decoded.iloc[0], e0))


def test_status(work, shard):
    p = subprocess.run([sys.executable, os.path.join(HERE, "dyn_status.py"), "--logs", os.path.join(work, "logs"),
                        "--results", shard, "--schedule", "0,1,5,10,20,40", "--snap_root", os.path.join(work, "snap")],
                       capture_output=True, text=True)
    check("F_status_complete", p.returncode == 0 and "ALL COMPLETE" in p.stdout, p.stdout + p.stderr)
    p = subprocess.run([sys.executable, os.path.join(HERE, "dyn_status.py"), "--logs", os.path.join(work, "logs"),
                        "--results", shard, "--schedule", "0,1,5,10,20,40,60"], capture_output=True, text=True)
    check("F_status_incomplete_with_resume_command", p.returncode == 1 and "RUNS=9:1 bash dominoes/dyn_campaign.sh p123" in p.stdout,
          p.stdout)


# ------------------------------------------------------------------------------------------------ campaign script
FAKE_SBATCH = r'''#!/usr/bin/env python3
import json, os, re, sys
a = sys.argv[1:]
script = next((i for i, x in enumerate(a) if x.endswith(".sbatch")), None)
if script is None or any(x.startswith("-") for x in a[script + 1:]):
    print("sbatch: options after the script are not options", file=sys.stderr); sys.exit(2)
state = os.environ["FAKE_STATE"]
n = int(open(state + ".id").read()) if os.path.exists(state + ".id") else 500
open(state + ".id", "w").write(str(n + 1))
opts = dict(x.split("=", 1) if "=" in x else (x, "") for x in a[:script])
for d in re.findall(r"\d+", opts.get("--dependency", "")):
    assert int(d) < n + 1 and int(d) >= 500, "dependency on an unknown job"
with open(state + ".log", "a") as f:
    f.write(json.dumps(dict(id=n + 1, script=a[script], opts=opts)) + "\n")
print(n + 1)
'''


def fake_bin(d, versions_ok=True):
    os.makedirs(d, exist_ok=True)

    def w(name, body):
        p = os.path.join(d, name)
        open(p, "w").write(body)
        os.chmod(p, os.stat(p).st_mode | stat.S_IEXEC)
    w("sbatch", FAKE_SBATCH)
    w("squeue", "#!/bin/bash\necho ${FAKE_SQUEUE:-}\n")
    w("sacctmgr", "#!/bin/bash\nif [[ \"$*\" == *format=account* ]]; then echo eecs553f26s001_class; else echo; fi\n")
    env = os.path.join(d, "env", "bin")
    os.makedirs(env, exist_ok=True)
    w("env/bin/python", "#!/bin/bash\necho '%s'\n" % ("2.14.0+cu126 1.7.2" if versions_ok else "2.15.0 1.9.1"))


def test_campaign(work):
    repo = os.path.join(work, "repo")
    shutil.copytree(os.path.join(ROOT, "dominoes"), os.path.join(repo, "dominoes"),
                    ignore=shutil.ignore_patterns("__pycache__"))
    snaps = os.path.join(work, "csnap")
    for r in ("dyn_mnist-cifar_p99_seed1", "dyn_mnist-fashion_p100_seed1", "dyn_mnist-cifar_p100_seed1"):
        os.makedirs(os.path.join(repo, "logs", "dominoes_dynamics", r))
        os.makedirs(os.path.join(snaps, r))
        json.dump(dict(snapshot_dir=os.path.join(snaps, r)), open(os.path.join(repo, "logs", "dominoes_dynamics", r, "args.json"), "w"))
        for t in parse_snapshots(DENSE_SNAPSHOTS, 500):
            open(os.path.join(snaps, r, snapshot_name(t)), "w").close()
    # one P1 run already trained (must be reused, not retrained)
    os.makedirs(os.path.join(repo, "logs", "dominoes_dynamics", "dyn_mnist-cifar_p99_seed2"))
    open(os.path.join(repo, "logs", "dominoes_dynamics", "dyn_mnist-cifar_p99_seed2", "final_checkpoint.pt"), "w").close()
    for d in ("MNIST", "FashionMNIST", "cifar-10-batches-py"):
        os.makedirs(os.path.join(work, "data", "dominoes_src", d))
    os.makedirs(os.path.join(repo, "logs", "dominoes", "dom_mnist-cifar_p100_seed2"))
    open(os.path.join(repo, "logs", "dominoes", "dom_mnist-cifar_p100_seed2", "features.npz"), "w").close()
    fb = os.path.join(work, "fakebin")
    fake_bin(fb)
    state = os.path.join(work, "fake_state")
    env = dict(os.environ, PATH=f"{fb}:{os.environ['PATH']}", ACCOUNT="eecs553f26s001_class",
               DATA_ROOT=os.path.join(work, "data"), SNAP_ROOT=os.path.join(work, "newsnap"),
               DFR_ENV=os.path.join(fb, "env"), FAKE_STATE=state, USER="tester")

    def camp(*args, **kw):
        e = dict(env, **kw)
        return subprocess.run(["bash", os.path.join(repo, "dominoes", "dyn_campaign.sh"), *args], cwd=repo, env=e,
                              capture_output=True, text=True)
    p = camp("preflight")
    check("G_preflight_ready", p.returncode == 0 and "READY" in p.stdout and "NOT READY" not in p.stdout, p.stdout + p.stderr)
    p = camp("preflight", SNAP_ROOT="/proc/not/writable" if os.path.exists("/proc") else "/System/not_writable")
    check("G_preflight_fails_unwritable_snap_root", p.returncode != 0 and "cannot write" in p.stdout, p.stdout)
    fake_bin(os.path.join(work, "fakebin_badenv"), versions_ok=False)
    p = camp("preflight", DFR_ENV=os.path.join(work, "fakebin_badenv", "env"))
    check("G_preflight_fails_version_mismatch", p.returncode != 0 and "differ from the pilot" in p.stdout, p.stdout)
    p = camp("preflight", FAKE_SQUEUE="dyn_train")
    check("G_preflight_refuses_duplicates", p.returncode != 0 and "already queued" in p.stdout, p.stdout)
    p = camp("all", DRY_RUN="1")
    check("G_dry_run_submits_nothing", p.returncode == 0 and not os.path.exists(state + ".log") and "sbatch --parsable" in p.stderr,
          p.stdout + p.stderr)
    p = camp("all")
    jobs = [json.loads(l) for l in open(state + ".log")] if os.path.exists(state + ".log") else []
    by = {}
    for j in jobs:
        by.setdefault(j["script"].split("/")[-1], []).append(j)
    ok = p.returncode == 0
    trains = by.get("dyn_train.sbatch", [])
    evals = by.get("dyn_eval.sbatch", [])
    p0 = by.get("dyn_p0.sbatch", [])
    agg = by.get("dyn_aggregate.sbatch", [])
    check("G_job_counts", ok and len(trains) == 11 and len(evals) == 12 * 5 and len(p0) == 3 * 2 + 1 and len(agg) == 1,
          (p.stdout[-2000:], p.stderr[-1500:], {k: len(v) for k, v in by.items()}))
    exp = lambda j: dict(x.split("=", 1) for x in j["opts"]["--export"].split(",")[1:])  # noqa: E731
    check("G_reused_run_not_retrained", ok and not any(exp(j)["ID"] == "9" and exp(j)["SEED"] == "2" for j in trains)
          and sum(exp(j)["ID"] == "9" and exp(j)["SEED"] == "2" for j in evals) == 5)
    tid = {(exp(j)["ID"], exp(j)["SEED"]): j["id"] for j in trains}
    good = True
    for j in evals:
        e = exp(j)
        dep = j["opts"].get("--dependency", "")
        t = tid.get((e["ID"], e["SEED"]))
        if "SHARD" in e:
            good &= e["EVAL_EPOCHS"] == "e20" and e["EVAL_EXTRAS"] == "light" and e["FINAL"] == "0" \
                and (dep == f"afterok:{t}" if t else dep == "") and j["opts"].get("--cpus-per-task") == "2"
        else:
            good &= e["FINAL"] == "1" and dep.count(":") >= 4 and ("afterany:" in dep) and (f"afterok:{t}" in dep if t else True)
    check("G_dependency_graph_and_settings", ok and good)
    fin = [j["id"] for j in evals if "SHARD" not in exp(j)]
    adep = agg[0]["opts"].get("--dependency", "") if agg else ""
    check("G_aggregate_after_everything", ok and adep.startswith("afterany:")
          and set(map(int, adep.split(":")[1:])) == set(fin) | {j["id"] for j in p0})
    check("G_p0_npz_job_only_for_existing_files", ok and any(exp(j)["MODE"] == "npz" and "dom_mnist-cifar_p100_seed2" in exp(j)["NPZ"]
                                                          for j in p0))
    check("G_train_exports_snapshot_root", ok and all("SNAPSHOTS" in exp(j) for j in trains))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work_dir", default=os.path.join("/tmp", "test_campaign"))
    args = ap.parse_args()
    w = os.path.abspath(args.work_dir)
    shutil.rmtree(w, ignore_errors=True)
    os.makedirs(w)
    torch.set_num_threads(2)
    test_schedules()
    test_decoder_equivalence()
    ld, sd_dir, shard, eps = test_eval(w)
    test_plot(shard, eps)
    test_p0(w, ld, shard, eps)
    test_status(w, shard)
    test_campaign(w)
    print(f"{sum(RES.values())}/{len(RES)} checks passed")
    sys.exit(0 if all(RES.values()) else 1)


if __name__ == "__main__":
    main()
