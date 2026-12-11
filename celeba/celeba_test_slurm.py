"""Local test of the Slurm layer against a fake Slurm (no cluster, no GPU, nothing submitted anywhere).

    python celeba_test_slurm.py --repo <authors' repo> --data <synthetic celeba dir from celeba_test.py> --work_dir <scratch>

The fake `sbatch` parses its arguments as Slurm does (options, then the script, then script arguments; --opt=value
or --opt value; --export=ALL,VAR=value) and validates the account/partition against a fake `sacctmgr`. Submitted jobs
are then run in order by a runner that honours afterany / afterok and --kill-on-invalid-dep, with the environment
Slurm would give them (--export), through the real celeba_train_dfr.sbatch on CPU (DEVICE=cpu PRETRAINED=0).
Scenarios:
  A  pilot: exact sbatch arguments of the 3 jobs; job 1 pauses after epoch 1, job 2 resumes from job 1's full-state
     checkpoint and finishes, DFR writes pickle/JSON/embeddings/table
  B  resubmitting a finished pilot submits nothing
  C  a second chain is refused while the run's jobs are queued
  D  an account that is not the user's, or a partition the account may not use, is refused before submission
  E  stale shell variables (NAME, STAGE, EPOCHS, STOP_AFTER) do not leak into jobs; base/basenm chain arguments
  F  pilot job 1 fails before writing a checkpoint: job 2 fails (no resume possible), DFR is cancelled
  G  base model not finished by the last job of its chain: that job fails, DFR is cancelled; resubmitting resumes
     and completes it, then DFR runs
  H  celeba_preflight.py with the fakes: Slurm checks pass, missing images / weights / version mismatches are FAILs
  I  celeba_setup_env.sh with an existing environment that does not match: refuses, installs nothing
"""
import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ME = os.path.abspath(__file__)
PY = sys.executable
FILES = ["celeba_setup_env.sh", "celeba_train.py", "celeba_dfr.py", "celeba_make_table.py", "celeba_submit.sh", "celeba_train_dfr.sbatch",
         "celeba_preflight.py", "celeba_check_env.py", "celeba_verify.py"]


# ----------------------------------------------------------------------------------------------- fake commands
def state_dir():
    return os.environ["FAKE_STATE"]


def load_jobs():
    p = os.path.join(state_dir(), "jobs.json")
    return json.load(open(p)) if os.path.exists(p) else []


def save_jobs(jobs):
    json.dump(jobs, open(os.path.join(state_dir(), "jobs.json"), "w"), indent=1)


def assoc():
    """FAKE_ASSOC='acct|part;acct2|' -> [(acct, part)]"""
    return [tuple(x.split("|")) for x in os.environ.get("FAKE_ASSOC", "").split(";") if x]


def parse_sbatch(argv):
    opts, flags, i = {}, [], 0
    takes_value = {"account", "partition", "job-name", "time", "dependency", "export", "mail-user", "mail-type",
                   "kill-on-invalid-dep", "gres", "mem", "cpus-per-task", "output"}
    while i < len(argv) and argv[i].startswith("-"):
        a = argv[i][2:] if argv[i].startswith("--") else argv[i][1:]
        if "=" in a:
            k, v = a.split("=", 1)
            opts.setdefault(k, []).append(v)
        elif a in takes_value:
            opts.setdefault(a, []).append(argv[i + 1])
            i += 1
        else:
            flags.append(a)
        i += 1
    if i >= len(argv):
        raise SystemExit("sbatch: error: no batch script given")
    return opts, flags, argv[i], argv[i + 1:]


def fake_sbatch(argv):
    opts, flags, script, script_args = parse_sbatch(argv)
    for k, v in opts.items():
        if len(v) > 1:
            raise SystemExit(f"sbatch: error: option --{k} given twice: {v}")
    opts = {k: v[0] for k, v in opts.items()}
    acct, part = opts.get("account"), opts.get("partition", "gpu")
    ok = any(a == acct and p in ("", part) for a, p in assoc())
    if not ok:
        print(f"sbatch: error: Invalid account or account/partition combination specified ({acct}/{part})", file=sys.stderr)
        sys.exit(1)
    if not os.path.isfile(script):
        print(f"sbatch: error: Unable to open file {script}", file=sys.stderr)
        sys.exit(1)
    exp = opts.get("export", "ALL").split(",")
    env = dict(os.environ) if exp[0] == "ALL" else {}
    env.update(dict(x.split("=", 1) for x in exp[1:]))
    if "test-only" in flags:
        print(f"sbatch: Job 999 to start at 2026-01-01T00:00:00 using 5 processors on nodes gl0000 in partition {part}", file=sys.stderr)
        return
    jobs = load_jobs()
    jid = 1000 + len(jobs) + 1
    jobs.append({"id": jid, "argv": argv, "opts": opts, "flags": flags, "script": script, "script_args": script_args,
                 "env": env, "cwd": os.getcwd(), "state": "PENDING"})
    save_jobs(jobs)
    print(f"{jid}" if "parsable" in flags else f"Submitted batch job {jid}")


def fake_squeue(argv):
    if "-j" in argv:
        print(os.environ.get("FAKE_TIME_LEFT", "UNLIMITED"))
        return
    fmt = argv[argv.index("-o") + 1] if "-o" in argv else "%i"
    for j in load_jobs():
        if j["state"] in ("PENDING", "RUNNING"):
            print(fmt.replace("%i", str(j["id"])).replace("%j", j["opts"].get("job-name", "")).replace("%T", j["state"]))


def fake_sacctmgr(argv):
    acct = next((a.split("=", 1)[1] for a in argv if a.startswith("account=")), None)
    fmt = next((a.split("=", 1)[1] for a in argv if a.startswith("format=")), "account,partition")
    for a, p in assoc():
        if acct is None or a == acct:
            print("|".join({"account": a, "partition": p}[f] for f in fmt.split(",")))


def fake_sinfo(argv):
    part = argv[argv.index("-p") + 1]
    if part in os.environ.get("FAKE_PARTITIONS", "gpu").split(","):
        print(f"{part} up 14-00:00:00 gpu:v100:2")


# ------------------------------------------------------------------------------------------------------- runner
def run_queue(fail_ids=(), per_job_env=None):
    """Run pending jobs in id order with Slurm dependency semantics. Returns {id: state}."""
    jobs = load_jobs()
    states = {j["id"]: j["state"] for j in jobs}
    for j in jobs:
        if j["state"] != "PENDING":
            continue
        dep = j["opts"].get("dependency")
        if dep:
            kind, target = dep.split(":")
            tstate = states[int(target)]
            assert tstate not in ("PENDING", "RUNNING"), f"job {j['id']} depends on unfinished job {target}"
            if kind == "afterok" and tstate != "COMPLETED":
                states[j["id"]] = "CANCELLED" if j["opts"].get("kill-on-invalid-dep") == "yes" else "DEPENDENCY_NEVER_SATISFIED"
                continue
        if j["id"] in fail_ids:      # e.g. a node failure before the job wrote anything
            states[j["id"]] = "NODE_FAIL"
            continue
        env = {**j["env"], "SLURM_JOB_ID": str(j["id"]), "SLURM_SUBMIT_DIR": j["cwd"], **(per_job_env or {}).get(j["id"], {})}
        out = os.path.join(j["cwd"], "slurm_logs", f"{j['opts']['job-name']}_{j['id']}.out")
        with open(out, "w") as f:
            rc = subprocess.run(["bash", j["script"], *j["script_args"]], cwd=j["cwd"], env=env, stdout=f, stderr=subprocess.STDOUT).returncode
        states[j["id"]] = "COMPLETED" if rc == 0 else "FAILED"
    for j in jobs:
        j["state"] = states[j["id"]]
    save_jobs(jobs)
    return states


# -------------------------------------------------------------------------------------------------------- tests
class T:
    def __init__(self):
        self.res = {}

    def check(self, name, cond, detail=""):
        self.res[name] = bool(cond)
        print(f"{'PASS' if cond else 'FAIL'}  {name}{'' if cond else '   ' + str(detail)}", flush=True)


def setup(work, scenario, repo_a, data, py_env):
    w = os.path.join(work, scenario)
    shutil.rmtree(w, ignore_errors=True)
    os.makedirs(os.path.join(w, "repo", "environment"))
    for f in FILES:
        shutil.copy(os.path.join(HERE, f), os.path.join(w, "repo", f))
    shutil.copy(os.path.join(HERE, "environment", "authors_repo_commit.txt"), os.path.join(w, "repo", "environment"))
    os.makedirs(os.path.join(w, "state"))
    fb = os.path.join(w, "bin")
    os.makedirs(fb)
    for cmd in ("sbatch", "squeue", "sacctmgr", "sinfo"):
        with open(os.path.join(fb, cmd), "w") as f:
            f.write(f"#!/bin/sh\nexec {shlex.quote(PY)} {shlex.quote(ME)} --fake {cmd} \"$@\"\n")
    with open(os.path.join(fb, "nvidia-smi"), "w") as f:
        f.write("#!/bin/sh\necho fake-gpu\n")
    with open(os.path.join(fb, "module"), "w") as f:
        f.write("#!/bin/sh\nexit 0\n")
    for c in os.listdir(fb):
        os.chmod(os.path.join(fb, c), 0o755)
    envdir = os.path.join(w, "dfr_env", "bin")
    os.makedirs(envdir)
    with open(os.path.join(envdir, "python"), "w") as f:
        f.write(f"#!/bin/sh\nexec {shlex.quote(py_env)} \"$@\"\n")
    os.chmod(os.path.join(envdir, "python"), 0o755)
    with open(os.path.join(envdir, "activate"), "w") as f:
        f.write(f"export PATH={shlex.quote(envdir)}:$PATH\n")
    env = {k: v for k, v in os.environ.items() if k not in ("NAME", "STAGE", "EPOCHS", "STOP_AFTER", "CHAIN", "TORCH_HOME")}
    env.update({"PATH": f"{fb}:{envdir}:{os.environ['PATH']}", "FAKE_STATE": os.path.join(w, "state"), "USER": "teammate",
                "FAKE_ASSOC": "class_acct|;other_acct|standard", "FAKE_PARTITIONS": "gpu,standard",
                "ACCOUNT": "class_acct", "PARTITION": "gpu", "CELEBA_DIR": data, "REPO": repo_a,
                "DFR_ENV": os.path.dirname(envdir), "DATA_ROOT": os.path.join(w, "data_root"), "SEED": "1",
                "DEVICE": "cpu", "PRETRAINED": "0", "MAIL_USER": "someone@example.invalid",
                "TORCH_HOME": os.path.join(w, "torch_home")})
    return os.path.join(w, "repo"), env


def submit(repo, env, *names, extra_env=None):
    p = subprocess.run(["bash", "celeba_submit.sh", *names], cwd=repo, env={**env, **(extra_env or {})}, capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


def jobs_of(env):
    os.environ["FAKE_STATE"] = env["FAKE_STATE"]
    return load_jobs()


def exported(job):
    return dict(x.split("=", 1) for x in job["opts"]["export"].split(",")[1:])


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--fake":   # fake Slurm command: no argparse (it would eat -h)
        {"sbatch": fake_sbatch, "squeue": fake_squeue, "sacctmgr": fake_sacctmgr, "sinfo": fake_sinfo}[sys.argv[2]](sys.argv[3:])
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo")
    ap.add_argument("--data")
    ap.add_argument("--work_dir")
    args = ap.parse_args()
    work = os.path.abspath(args.work_dir)
    repo_a, data = os.path.abspath(args.repo), os.path.abspath(args.data)
    t = T()
    import torch  # noqa: F401  (the job scripts' python must have torch)

    # ---- A: pilot ------------------------------------------------------------------------------------------
    repo, env = setup(work, "A", repo_a, data, PY)
    rc, out = submit(repo, env, "pilot")
    t.check("A_submit_ok", rc == 0, out)
    jobs = jobs_of(env)
    t.check("A_three_jobs", len(jobs) == 3, [j["opts"].get("job-name") for j in jobs])
    j1, j2, jd = jobs
    for j in jobs:
        t.check(f"A_{j['opts']['job-name']}_one_script_no_args_account_partition",
                j["script"] == "celeba_train_dfr.sbatch" and j["script_args"] == [] and j["opts"]["account"] == "class_acct"
                and j["opts"]["partition"] == "gpu" and j["opts"]["mail-user"] == "someone@example.invalid" and "parsable" in j["flags"],
                j["argv"])
    e1, e2, ed = exported(j1), exported(j2), exported(jd)
    t.check("A_job1_args", j1["opts"]["job-name"] == "celeba_pilot_seed1_train1" and j1["opts"]["time"] == "01:30:00"
            and "dependency" not in j1["opts"]
            and {k: e1[k] for k in ("NAME", "STAGE", "SEED", "EPOCHS", "STOP_AFTER", "EXPECT_RESUME", "REQUIRE_FINISH")}
            == {"NAME": "pilot", "STAGE": "train", "SEED": "1", "EPOCHS": "2", "STOP_AFTER": "1", "EXPECT_RESUME": "0", "REQUIRE_FINISH": "0"}, j1["argv"])
    t.check("A_job2_args", j2["opts"]["job-name"] == "celeba_pilot_seed1_train2" and j2["opts"]["dependency"] == f"afterany:{j1['id']}"
            and (e2["STAGE"], e2["STOP_AFTER"], e2["EXPECT_RESUME"], e2["REQUIRE_FINISH"]) == ("train", "0", "1", "1"), j2["argv"])
    t.check("A_dfr_args", jd["opts"]["job-name"] == "celeba_pilot_seed1_dfr" and jd["opts"]["dependency"] == f"afterok:{j2['id']}"
            and jd["opts"].get("kill-on-invalid-dep") == "yes" and jd["opts"]["time"] == "03:00:00" and ed["STAGE"] == "dfr", jd["argv"])
    states = run_queue()
    t.check("A_all_jobs_completed", list(states.values()) == ["COMPLETED"] * 3, states)
    run = os.path.join(repo, "logs", "celeba", "pilot_seed1")
    log = open(os.path.join(run, "log.txt")).read()
    times = open(os.path.join(run, "epoch_times.csv")).read().splitlines()[1:]
    t.check("A_epoch1_in_job1_epoch2_in_job2", [r.split(",")[0] + ":" + r.split(",")[4] for r in times] == [f"0:{j1['id']}", f"1:{j2['id']}"], times)
    t.check("A_job2_resumed_from_checkpoint", f"at epoch 1 (job {j2['id']})]" in log, log[-400:])
    j1out = open(os.path.join(repo, "slurm_logs", f"celeba_pilot_seed1_train1_{j1['id']}.out")).read()
    t.check("A_job1_paused", "paused" in j1out and "stopping after 1 epoch" in j1out, j1out[-400:])
    res = os.path.join(repo, "results", "celeba")
    t.check("A_dfr_outputs", all(os.path.exists(os.path.join(res, f)) for f in ("pilot_seed1_dfr.pkl", "pilot_seed1_dfr.json", "table9_celeba.csv"))
            and os.path.exists(os.path.join(env["DATA_ROOT"], "celeba_embeddings", "pilot_seed1_valtest.npz")))

    # ---- B: resubmission of a finished pilot ------------------------------------------------------------------
    rc, out = submit(repo, env, "pilot")
    t.check("B_resubmit_submits_nothing", rc == 0 and len(jobs_of(env)) == 3 and "already trained" in out and "DFR already done" in out, out)

    # ---- C: duplicate chain while jobs are queued ----------------------------------------------------------------
    repo, env = setup(work, "C", repo_a, data, PY)
    submit(repo, env, "pilot")
    rc, out = submit(repo, env, "pilot")
    t.check("C_second_chain_refused", rc != 0 and "already queued or running" in out and len(jobs_of(env)) == 3, out)

    # ---- D: account / partition validation --------------------------------------------------------------------------
    repo, env = setup(work, "D", repo_a, data, PY)
    rc, out = submit(repo, env, "pilot", extra_env={"ACCOUNT": "someone_elses_acct"})
    t.check("D_foreign_account_refused", rc != 0 and "no association" in out and not jobs_of(env), out)
    rc, out = submit(repo, env, "pilot", extra_env={"ACCOUNT": "other_acct"})
    t.check("D_disallowed_partition_refused", rc != 0 and "not associated with partition" in out and not jobs_of(env), out)
    rc, out = submit(repo, {k: v for k, v in env.items() if k != "ACCOUNT"}, "pilot")
    t.check("D_missing_account_refused", rc != 0 and "set ACCOUNT" in out, out)

    # ---- E: stale variables, reproduction chain shape -----------------------------------------------------------------
    repo, env = setup(work, "E", repo_a, data, PY)
    rc, out = submit(repo, env, "base", "basenm", extra_env={"NAME": "basenm", "STAGE": "dfr", "EPOCHS": "3", "STOP_AFTER": "5"})
    jobs = jobs_of(env)
    t.check("E_six_jobs", rc == 0 and len(jobs) == 6, out)
    names = [j["opts"]["job-name"] for j in jobs]
    t.check("E_job_names", names == ["celeba_base_seed1_train1", "celeba_base_seed1_train2", "celeba_base_seed1_dfr",
                                     "celeba_basenm_seed1_train1", "celeba_basenm_seed1_train2", "celeba_basenm_seed1_dfr"], names)
    ex = [exported(j) for j in jobs]
    t.check("E_stale_vars_overridden", [e["NAME"] for e in ex] == ["base"] * 3 + ["basenm"] * 3
            and [e["STAGE"] for e in ex] == ["train", "train", "dfr"] * 2 and all(e["EPOCHS"] == "50" and e["STOP_AFTER"] == "0" for e in ex), ex)
    t.check("E_chain_dependencies", [j["opts"].get("dependency") for j in jobs] ==
            [None, f"afterany:{jobs[0]['id']}", f"afterok:{jobs[1]['id']}", None, f"afterany:{jobs[3]['id']}", f"afterok:{jobs[4]['id']}"]
            and [e["REQUIRE_FINISH"] for e in ex] == ["0", "1", "0", "0", "1", "0"]
            and [j["opts"]["time"] for j in jobs] == ["08:00:00", "08:00:00", "03:00:00"] * 2, [j["argv"] for j in jobs])

    # ---- F: pilot job 1 fails before any checkpoint ---------------------------------------------------------------------
    repo, env = setup(work, "F", repo_a, data, PY)
    submit(repo, env, "pilot")
    ids = [j["id"] for j in jobs_of(env)]
    states = run_queue(fail_ids={ids[0]})
    t.check("F_job2_fails_without_checkpoint_dfr_cancelled", [states[i] for i in ids] == ["NODE_FAIL", "FAILED", "CANCELLED"], states)
    out = open(os.path.join(repo, "slurm_logs", f"celeba_pilot_seed1_train2_{ids[1]}.out")).read()
    t.check("F_job2_says_why", "expected to resume" in out, out[-300:])
    t.check("F_no_dfr_results", not os.path.exists(os.path.join(repo, "results", "celeba", "pilot_seed1_dfr.pkl")))

    # ---- G: incomplete training blocks DFR; resubmission resumes ---------------------------------------------------------
    repo, env = setup(work, "G", repo_a, data, PY)
    submit(repo, env, "base", extra_env={"CELEBA_EPOCHS": "3"})
    ids = [j["id"] for j in jobs_of(env)]
    short = {"FAKE_TIME_LEFT": "00:00:05"}   # the time guard stops each job after one epoch
    states = run_queue(per_job_env={ids[0]: short, ids[1]: short})
    t.check("G_incomplete_chain_fails_and_cancels_dfr", [states[i] for i in ids] == ["COMPLETED", "FAILED", "CANCELLED"], states)
    run = os.path.join(repo, "logs", "celeba", "base_seed1")
    out = open(os.path.join(repo, "slurm_logs", f"celeba_base_seed1_train2_{ids[1]}.out")).read()
    t.check("G_last_job_explains", "not finished" in out and "time guard: 0 min left" in out, out[-500:])
    t.check("G_two_epochs_done_no_final", not os.path.exists(os.path.join(run, "final_checkpoint.pt"))
            and len(open(os.path.join(run, "epoch_times.csv")).read().splitlines()) == 3)
    rc, out = submit(repo, env, "base", extra_env={"CELEBA_EPOCHS": "3", "CHAIN": "1"})
    states = run_queue()
    new = [j for j in jobs_of(env) if j["id"] not in ids]
    t.check("G_resubmission_resumes_and_runs_dfr", rc == 0 and [states[j["id"]] for j in new] == ["COMPLETED", "COMPLETED"]
            and os.path.exists(os.path.join(run, "final_checkpoint.pt"))
            and os.path.exists(os.path.join(repo, "results", "celeba", "base_seed1_dfr.pkl"))
            and f"at epoch 2 (job {new[0]['id']})]" in open(os.path.join(run, "log.txt")).read(), (out, states))

    # ---- H: preflight -----------------------------------------------------------------------------------------------------
    repo, env = setup(work, "H", repo_a, data, PY)
    fake_celeba = os.path.join(work, "H", "celeba_meta_only")
    os.makedirs(fake_celeba)
    shutil.copy(os.path.join(repo_a, "celeba_metadata.csv"), os.path.join(fake_celeba, "metadata.csv"))
    p = subprocess.run([PY, "celeba_preflight.py"], cwd=repo, env={**env, "CELEBA_DIR": fake_celeba}, capture_output=True, text=True)
    lines = p.stdout.splitlines()
    status = lambda key: next((ln.split()[0] for ln in lines if key in ln), None)  # noqa: E731
    print("\n".join("      | " + ln for ln in lines))
    t.check("H_exit_1_not_ready", p.returncode == 1 and "NOT READY" in p.stdout, p.stdout[-300:] + p.stderr[-500:])
    t.check("H_slurm_checks_pass", status("is associated with teammate") == "PASS" and status("may use partition gpu") == "PASS"
            and status("partition: gpu") == "PASS" and status("--test-only of the 3 pilot jobs") == "PASS"
            and status("submit dry run pilot") == "PASS" and status("submit dry run base basenm") == "PASS", p.stdout)
    t.check("H_metadata_pass_images_fail", status("is the authors' celeba_metadata.csv") == "PASS" and status(f"0 of 202599 images") == "FAIL")
    t.check("H_weights_fail", status("resnet50-0676ba61.pth") == "FAIL")
    t.check("H_hard_version_mismatch_is_fail", any(ln.startswith("FAIL  python") and "DIFFERS  torch" in ln for ln in lines)
            or status("pinned versions match") == "PASS", p.stdout)
    t.check("H_outputs_and_config", status("logs/celeba/ writable") == "PASS" and status("ACCOUNT=class_acct") == "PASS")
    env2 = {**env, "ACCOUNT": "someone_elses_acct", "CELEBA_DIR": fake_celeba}
    p = subprocess.run([PY, "celeba_preflight.py"], cwd=repo, env=env2, capture_output=True, text=True)
    t.check("H_foreign_account_fails", "FAIL  slurm    account 'someone_elses_acct' is not one of yours" in p.stdout, p.stdout)

    # ---- I: setup leaves an existing, non-matching environment alone ---------------------------------------------------
    repo, env = setup(work, "I", repo_a, data, PY)
    envpy = os.path.join(env["DFR_ENV"], "bin", "python")
    with open(envpy) as f:
        before = f.read()
    marker = os.path.join(work, "I", "pip_called")
    with open(os.path.join(work, "I", "bin", "pip"), "w") as f:   # any pip call would leave a marker
        f.write(f"#!/bin/sh\ntouch {shlex.quote(marker)}\nexit 1\n")
    os.chmod(os.path.join(work, "I", "bin", "pip"), 0o755)
    p = subprocess.run(["bash", "celeba_setup_env.sh"], cwd=repo, env=env, capture_output=True, text=True)
    t.check("I_existing_env_not_modified", p.returncode == 1 and "was NOT modified" in p.stdout and not os.path.exists(marker)
            and "upgrade" not in p.stdout + p.stderr and open(envpy).read() == before, p.stdout[-500:] + p.stderr[-300:])

    print(f"{sum(t.res.values())}/{len(t.res)} checks passed")
    json.dump(t.res, open(os.path.join(work, "slurm_test_results.json"), "w"), indent=2)
    sys.exit(0 if all(t.res.values()) else 1)


if __name__ == "__main__":
    main()
