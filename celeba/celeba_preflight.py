"""Check that everything is in place before submitting CelebA jobs. Submits nothing; changes nothing.

    source celeba_env.sh && python celeba_preflight.py [--full]

Run on a Great Lakes login node, from the repository root. Checks, each PASS / WARN / FAIL:
  config   ACCOUNT, PARTITION, CELEBA_DIR, REPO, DFR_ENV are set
  slurm    the account belongs to $USER (sacctmgr) and may use the partition; the partition exists (sinfo);
           Slurm accepts the pilot's three job requests (sbatch --test-only: account, partition, GPU,
           memory, time; nothing is queued); the submit script builds the pilot and reproduction chains;
           no CelebA jobs are already queued
  paths    data, repository, environment and torch cache are on shared filesystems (visible to compute nodes)
  storage  free space where the data, checkpoints and logs go
  data     metadata.csv is the authors' file (SHA-256), all 202,599 images are present, the attribute and
           partition files exist; celeba_verify.py (names/labels/splits/authors' loader; --full also decodes
           every image, ~10 min)
  python   pinned torch / torchvision / scikit-learn in $DFR_ENV; the authors' modules import
  authors  $REPO is at the pinned commit with the files we run unmodified
  weights  ImageNet ResNet-50 weights cached, correct checksum, load into resnet50
  outputs  logs/, results/, slurm_logs/ writable; state of existing runs
Exit status 1 if anything FAILs.
"""
import argparse
import hashlib
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
META_SHA256 = "e5dc58d9f22ee4e76639b51cd52a528e46b118b27fbe1f7a5d6576039a9e559f"
N_IMAGES = 202599
WEIGHTS = "resnet50-0676ba61.pth"
SHARED = ("/home/", "/scratch/", "/nfs/", "/gpfs/", "/turbo/")
LOCAL = ("/tmp/", "/var/tmp/", "/dev/shm/")
results = []


def report(status, area, msg):
    results.append((status, area, msg))
    print(f"{status:<4}  {area:<8} {msg}", flush=True)


def sh(cmd, **kw):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=kw.pop("timeout", 300), **kw)
        return p.returncode, p.stdout, p.stderr
    except FileNotFoundError:
        return 127, "", f"{cmd[0]}: command not found"
    except subprocess.TimeoutExpired:
        return 124, "", "timed out"


def gb(n):
    return f"{n / 1e9:.1f} GB"


def check_config():
    env = {k: os.environ.get(k, "") for k in ("ACCOUNT", "PARTITION", "CELEBA_DIR", "REPO", "DFR_ENV", "DATA_ROOT")}
    missing = [k for k in ("ACCOUNT", "CELEBA_DIR", "REPO") if not env[k]]
    if missing:
        report("FAIL", "config", f"not set: {', '.join(missing)} (source celeba_env.sh; ACCOUNT=<account> if you have several)")
    else:
        report("PASS", "config", " ".join(f"{k}={v}" for k, v in env.items() if v))
    report("INFO", "config", f"job e-mail: {os.environ.get('MAIL_USER') or 'Slurm default address of ' + os.environ.get('USER', '?')} (set MAIL_USER to change)")
    return not missing


def check_slurm(user, account, partition):
    rc, out, err = sh(["sacctmgr", "-n", "-P", "show", "assoc", f"user={user}", "format=account,partition"])
    if rc != 0:
        report("FAIL", "slurm", f"sacctmgr failed: {err.strip()}")
        return
    rows = [ln.split("|") for ln in out.splitlines() if ln.strip()]
    mine = [r for r in rows if r[0] == account]
    if not mine:
        report("FAIL", "slurm", f"account '{account}' is not one of yours; your accounts: {sorted({r[0] for r in rows})}")
        return
    report("PASS", "slurm", f"account {account} is associated with {user}")
    parts = {r[1] if len(r) > 1 else "" for r in mine}
    if "" in parts or partition in parts:
        report("PASS", "slurm", f"account {account} may use partition {partition}")
    else:
        report("FAIL", "slurm", f"account {account} is limited to partitions {sorted(parts)}, not {partition} (set PARTITION)")
    rc, out, err = sh(["sinfo", "-h", "-p", partition, "-o", "%P %a %l %G"])
    if rc == 0 and out.strip():
        report("PASS", "slurm", f"partition: {out.split(chr(10))[0].strip()} (name avail timelimit gres)")
    else:
        report("FAIL", "slurm", f"partition {partition} not found by sinfo {err.strip()}")
    rc, out, err = sh(["bash", "celeba_submit.sh", "pilot"], cwd=HERE, env={**os.environ, "TEST_ONLY": "1"})
    msg = " | ".join(ln.strip() for ln in (out + err).splitlines() if "sbatch" in ln or "rejected" in ln or "error" in ln.lower())
    report("PASS" if rc == 0 else "FAIL", "slurm",
           f"sbatch --test-only of the 3 pilot jobs {'accepted' if rc == 0 else 'REJECTED'}: {msg[:400] or (out + err).strip()[:400]}")
    for names, expect in ((["pilot"], 3), (["base", "basenm"], 6)):
        rc, out, err = sh(["bash", "celeba_submit.sh", *names], cwd=HERE, env={**os.environ, "DRY_RUN": "1"})
        n = err.count("DRY_RUN:")
        done = out.count("already") + out.count("DFR already")
        ok = rc == 0 and (n == expect or done > 0)
        report("PASS" if ok else "FAIL", "slurm", f"submit dry run {' '.join(names)}: {n} sbatch commands built"
               + ("" if rc == 0 else f" (exit {rc}: {(out + err).strip()[-300:]})"))
    rc, out, _ = sh(["squeue", "-h", "-u", user, "-o", "%i %j %T"])
    mine = [ln for ln in out.splitlines() if " celeba_" in ln]
    report("WARN" if mine else "PASS", "slurm", f"CelebA jobs in the queue: {mine}" if mine else "no CelebA jobs in the queue")


def check_paths(torch_hub):
    for label, p in (("data", os.environ.get("CELEBA_DIR", "")), ("authors' repo", os.environ.get("REPO", "")),
                     ("python env", os.environ.get("DFR_ENV", "")), ("torch cache", torch_hub or ""), ("this repo", HERE)):
        if not p:
            continue
        rp = os.path.realpath(p) + "/"
        if rp.startswith(LOCAL):
            report("FAIL", "paths", f"{label} {p} is node-local ({rp}); compute nodes cannot see it")
        elif rp.startswith(SHARED):
            report("PASS", "paths", f"{label} {p} is on a shared filesystem")
        else:
            report("WARN", "paths", f"{label} {p} -> {rp}: not under {', '.join(SHARED)}; make sure compute nodes mount it")


def free(path):
    while path and not os.path.exists(path):
        path = os.path.dirname(path)
    return shutil.disk_usage(path or "/").free


def count_images(celeba):
    d = os.path.join(celeba, "img_align_celeba")
    if not os.path.isdir(d):
        return 0
    return sum(1 for e in os.scandir(d) if e.name.endswith(".jpg"))


def check_storage_and_data(celeba, full, py):
    n = count_images(celeba) if celeba else 0
    need_data = 4e9 if n != N_IMAGES else 0.5e9
    f = free(celeba)
    report("PASS" if f >= need_data else "FAIL", "storage",
           f"{gb(f)} free at {celeba} (need {gb(need_data)}{' to download and extract' if n != N_IMAGES else ' for embeddings'})")
    f = free(HERE)
    report("PASS" if f >= 2e9 else "WARN", "storage", f"{gb(f)} free for checkpoints/logs at {HERE} (~0.3 GB per run)")
    for tool in ("home-quota", "scratch-quota"):
        if shutil.which(tool):
            report("INFO", "storage", f"`{tool}` is available: run it to see your quota")

    meta = os.path.join(celeba, "metadata.csv")
    if not os.path.exists(meta):
        report("FAIL", "data", f"{meta} missing: run celeba_get_data.sh")
    else:
        h = hashlib.sha256(open(meta, "rb").read()).hexdigest()
        report("PASS" if h == META_SHA256 else "FAIL", "data",
               "metadata.csv is the authors' celeba_metadata.csv" if h == META_SHA256 else f"metadata.csv sha256 {h[:12]}... is not the authors' file")
    report("PASS" if n == N_IMAGES else "FAIL", "data", f"{n} of {N_IMAGES} images in {celeba}/img_align_celeba")
    side = [f for f in ("list_attr_celeba.csv", "list_eval_partition.csv") if not os.path.exists(os.path.join(celeba, f))]
    if side:
        report("WARN", "data", f"missing {side}: celeba_verify.py cannot cross-check labels/splits (training only needs metadata.csv)")
    if n == N_IMAGES and not side and py:
        cmd = [py, os.path.join(HERE, "celeba_verify.py"), "--root", celeba, "--repo", os.environ.get("REPO", "")]
        cmd += ["--workers", "4"] if full else ["--skip_decode"]
        rc, out, err = sh(cmd, timeout=3600)
        report("PASS" if rc == 0 and "ALL CHECKS PASSED" in out else "FAIL", "data",
               f"celeba_verify.py{'' if full else ' --skip_decode'}: " + (out.strip().splitlines() or [err.strip()])[-1])


def check_python(py, repo):
    if not py:
        report("FAIL", "python", f"no python in DFR_ENV={os.environ.get('DFR_ENV')}: run celeba_setup_env.sh")
        return None
    rc, out, err = sh([py, os.path.join(HERE, "celeba_check_env.py")])
    bad = [ln for ln in out.splitlines() if not ln.startswith(("ok", "python"))]
    report({0: "PASS", 2: "WARN"}.get(rc, "FAIL"), "python", (f"{py}: pinned versions match" if rc == 0 else f"{py}: " + "; ".join(bad)) or err)
    rc, out, err = sh([py, "-c", "import sys; sys.path.insert(0, sys.argv[1]); import wb_data, utils, torch, torchvision, sklearn, tensorboard, tqdm, pandas; "
                       "print(torch.hub.get_dir())", repo])
    if rc == 0:
        report("PASS", "python", "the authors' wb_data/utils and all dependencies import")
        return out.strip().splitlines()[-1]
    report("FAIL", "python", f"import failed: {err.strip().splitlines()[-1] if err.strip() else out}")
    return None


def check_authors(repo):
    want = open(os.path.join(HERE, "..", "environment", "authors_repo_commit.txt")).read().strip()    
    rc, out, _ = sh(["git", "-C", repo, "rev-parse", "HEAD"])
    if rc != 0:
        report("FAIL", "authors", f"{repo} is not a git checkout: run celeba_setup_env.sh")
        return
    head = out.strip()
    report("PASS" if head == want else "FAIL", "authors", f"{repo} at {head[:7]}" + ("" if head == want else f", expected {want[:7]}"))
    rc, _, _ = sh(["git", "-C", repo, "diff", "--quiet", "HEAD", "--", "train_classifier.py", "dfr_evaluate_spurious.py", "utils.py", "wb_data.py"])
    report("PASS" if rc == 0 else "FAIL", "authors", "the authors' scripts are unmodified" if rc == 0 else "the authors' scripts have local modifications")


def check_weights(py, torch_hub):
    if not (py and torch_hub):
        report("FAIL", "weights", "cannot locate the torch cache (python environment not usable)")
        return
    p = os.path.join(torch_hub, "checkpoints", WEIGHTS)
    if not os.path.exists(p):
        report("FAIL", "weights", f"{p} missing: run celeba_setup_env.sh on a login node")
        return
    h = hashlib.sha256(open(p, "rb").read()).hexdigest()
    if not h.startswith("0676ba61"):
        report("FAIL", "weights", f"{p} has sha256 {h[:8]}..., not the IMAGENET1K_V1 file; delete it and re-run celeba_setup_env.sh")
        return
    rc, out, err = sh([py, "-c", "import sys, torch, torchvision; m = torchvision.models.resnet50(); "
                       "m.load_state_dict(torch.load(sys.argv[1], map_location='cpu')); print('ok')", p])
    report("PASS" if rc == 0 else "FAIL", "weights", f"{p} (checksum ok){', loads into resnet50' if rc == 0 else ': ' + err.strip()[-200:]}")


def check_outputs():
    for d in ("logs/celeba", "results/celeba", "slurm_logs"):
        path = os.path.join(HERE, d)
        try:
            os.makedirs(path, exist_ok=True)
            t = os.path.join(path, ".preflight_write_test")
            open(t, "w").close()
            os.remove(t)
            report("PASS", "outputs", f"{d}/ writable")
        except OSError as e:
            report("FAIL", "outputs", f"{d}/ not writable: {e}")
    seed = os.environ.get("SEED", "1")
    for name in ("pilot", "base", "basenm"):
        run = os.path.join(HERE, "logs", "celeba", f"{name}_seed{seed}")
        if os.path.exists(os.path.join(run, "final_checkpoint.pt")):
            state = "trained"
        elif os.path.exists(os.path.join(run, "checkpoint.pt")):
            state = "partly trained (the next submission resumes it)"
        else:
            state = "not started"
        dfr = os.path.exists(os.path.join(HERE, "results", "celeba", f"{name}_seed{seed}_dfr.pkl"))
        report("INFO", "outputs", f"{name}_seed{seed}: {state}{', DFR done' if dfr else ''}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="also decode every image (celeba_verify.py, ~10 min)")
    args = ap.parse_args()
    os.chdir(HERE)
    user = os.environ.get("USER", "")
    configured = check_config()
    env_dir = os.environ.get("DFR_ENV", "")
    py = os.path.join(env_dir, "bin", "python") if env_dir and os.path.exists(os.path.join(env_dir, "bin", "python")) else None
    repo = os.environ.get("REPO", "")
    torch_hub = check_python(py, repo)
    if configured:
        check_slurm(user, os.environ["ACCOUNT"], os.environ.get("PARTITION") or "gpu")
    check_paths(torch_hub)
    check_storage_and_data(os.environ.get("CELEBA_DIR", ""), args.full, py)
    if repo:
        check_authors(repo)
    check_weights(py, torch_hub)
    check_outputs()
    fails = [r for r in results if r[0] == "FAIL"]
    warns = [r for r in results if r[0] == "WARN"]
    print(f"\npreflight: {len(fails)} FAIL, {len(warns)} WARN, {sum(r[0] == 'PASS' for r in results)} PASS")
    print("READY: bash celeba_submit.sh pilot" if not fails else "NOT READY: fix the FAIL lines above first")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
