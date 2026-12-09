# CelebA on Great Lakes: handoff guide

This guide covers running the CelebA part of the DFR reproduction (the CelebA column of Table 2 / Table 9 in
Kirichenko et al.) under **your own** Great Lakes account. Nothing in the scripts is tied to another person:
the account, scratch directory, Python environment and e-mail all come from your settings. Methodology and
background are in [`NOTES_C.md`](NOTES_C.md); this page is only about running it.

**What runs.** Each model is a chain of GPU jobs (one GPU, one model, one CUDA process per job):
- training jobs, each resuming exactly where the previous one stopped;
- then one DFR job that runs the authors' `dfr_evaluate_spurious.py`.

The DFR job runs only if training finished. Otherwise Slurm cancels it, and the job e-mails you.

## 1. One-time setup (login node, about 20 min)

```bash
git clone -b celeba https://github.com/Dhruban/dfr-reproduction ~/dfr-celeba
cd ~/dfr-celeba
sacctmgr -n -P show assoc user=$USER format=account,partition    # your Slurm accounts
export ACCOUNT=<your account>          # optional if you have only one account (it is detected)
# optional: export MAIL_USER=<address>  (otherwise Slurm mails your account's default address)
# optional: export SCRATCH_ME=<your scratch dir>   (default /scratch/${ACCOUNT}_root/${ACCOUNT}/$USER)
source celeba_env.sh                   # prints ACCOUNT, DATA_ROOT, REPO, DFR_ENV; warns if scratch is missing
bash celeba_setup_env.sh               # Python env, the authors' repo @9d8d5de, ImageNet ResNet-50 weights
bash celeba_get_data.sh                # CelebA (1.3 GB download) to $DATA_ROOT/celeba + full verification
```

`celeba_setup_env.sh` **never modifies anything that already exists**:
- **An existing `~/dfr_env`** is only checked. If its torch / torchvision / scikit-learn differ from the pins
  (2.14.0+cu126 / 0.29.0+cu126 / 1.7.2), the script stops. Then either use a separate environment:
  `export DFR_ENV=~/dfr_env_celeba`, then re-source `celeba_env.sh` and re-run setup. Or allow it to change
  the existing one with `ALLOW_ENV_CHANGES=1`.
- **An existing `~/deep_feature_reweighting`** at another commit is left alone. Set
  `REPO=~/deep_feature_reweighting_9d8d5de` and re-run.
- **The ImageNet weights** (98 MB, in `~/.cache/torch/hub`) are downloaded only if missing and checked by
  checksum. Compute nodes have no internet, so this step is required.

Home and `/scratch` are mounted on the compute nodes, so the jobs see the repository, the data, the
environment and the weights. `celeba_get_data.sh` needs about 3.5 GB free on scratch. It ends with
`ALL CHECKS PASSED`.

Every new login session: `cd ~/dfr-celeba && source celeba_env.sh` (with the same `ACCOUNT` / `DFR_ENV` / `REPO`
exports if you changed them).

## 2. Preflight (login node, about 1 min; submits nothing)

```bash
python celeba_preflight.py          # add --full to also decode all 202,599 images (~10 min)
```

It checks:
- your account's association and partition access;
- that Slurm accepts the three pilot jobs (`sbatch --test-only`, nothing is queued);
- that the submit script builds the job chains;
- that no CelebA jobs are already queued;
- that all paths are on shared filesystems;
- free storage;
- the dataset (metadata checksum, image count, label/split verification);
- package versions, the authors' commit and unmodified scripts, and the ImageNet weights;
- that output folders are writable.

It ends with `READY` or `NOT READY` and a FAIL line for each problem.

## 3. Pilot (about 1 GPU-hour; do this first)

```bash
DRY_RUN=1 bash celeba_submit.sh pilot     # shows the three sbatch commands; submits nothing
bash celeba_submit.sh pilot
```

| job | what it does |
|---|---|
| `celeba_pilot_seed1_train1` | trains epoch 1 of 2, saves the full state, stops |
| `celeba_pilot_seed1_train2` | (afterany) **must** resume from that state, then finishes epoch 2; it fails if it can't resume |
| `celeba_pilot_seed1_dfr` | (afterok, cancelled if job 2 failed) DFR + table |

**Monitoring:**
```bash
squeue -u $USER
tail -f slurm_logs/celeba_pilot_seed1_train1_<jobid>.out
cat logs/celeba/pilot_seed1/epoch_times.csv     # one row per finished epoch: seconds, job id
```

**Expected after the pilot:**
- `logs/celeba/pilot_seed1/log.txt` contains `[resumed from ... at epoch 1 (job <id of train2>)]`.
- `logs/celeba/pilot_seed1/epoch_times.csv` has two rows, one per job. The `train_s` column is the real
  epoch time. If 50 × train_s + about 10 min of evaluation exceeds 2 × 8 h, use `CHAIN=3` below.
- `logs/celeba/pilot_seed1/walltime.txt` shows `paused` (job 1), `finished` (job 2) and the DFR minutes.
  Peak GPU memory is in `gpu_usage_*.csv`.
- `results/celeba/pilot_seed1_dfr.json` holds the base-model and DFR test accuracies. After only 2 epochs
  the numbers are not comparable to the paper, but DFR's worst-group accuracy should be far above the base model's.

## 4. Reproduction

```bash
bash celeba_submit.sh base basenm       # seed 1; per model: 2 training jobs (8 h each) -> DFR (l1, paper)
SEED=2 bash celeba_submit.sh base       # more seeds if time allows (the paper used 5)
```

Seed 1 of both models is about 14–19 GPU-hours. Jobs run one after another if the account allows one GPU at
a time. After every DFR job, `results/celeba/table9_celeba.csv` shows our numbers next to the paper's.

Settings: `CHAIN` (training jobs per model, default 2) and `TRAIN_TIME` (default 08:00:00; raise it if your
account allows more). Don't change `CELEBA_EPOCHS` / `EVAL_FREQ` / `SEED` for a run that already started:
the training refuses to resume with different settings.

## 4b. L1 vs L2 regularizer (DFR only; no retrain)

The paper's CelebA column uses **l1** (the authors' default `REG`). To compare **l2**, re-run DFR on the
existing `final_checkpoint.pt` files. `celeba_dfr.py --penalty l2` patches `REG` in a temporary copy of
their script; their checkout stays unmodified. Results go to `*_dfr_l2*.pkl` so the Table 9 l1 pickles
are not overwritten.

If CelebA lives under home (not scratch), set the path after sourcing env, as usual:
`export DATA_ROOT=$HOME/dfr_data CELEBA_DIR=$HOME/dfr_data/celeba`.

**Interactive / one-off (login node is fine for a short GPU job; prefer an interactive or sbatch GPU):**
```bash
cd ~/dfr-celeba && source celeba_env.sh
# export DATA_ROOT=... CELEBA_DIR=...   # if data is not on the default scratch path

python celeba_dfr.py --repo "$REPO" --data_dir "$CELEBA_DIR" --seed 1 --penalty l2 \
  --ckpt_path logs/celeba/base_seed1/final_checkpoint.pt \
  --result_path results/celeba/base_seed1_dfr_l2.pkl --tune_class_weights_dfr_train

python celeba_dfr.py --repo "$REPO" --data_dir "$CELEBA_DIR" --seed 1 --penalty l2 \
  --ckpt_path logs/celeba/basenm_seed1/final_checkpoint.pt \
  --result_path results/celeba/basenm_seed1_dfr_l2.pkl --tune_class_weights_dfr_train

python celeba_dfr.py --repo "$REPO" --data_dir "$CELEBA_DIR" --seed 1 --penalty l2 \
  --ckpt_path logs/celeba/basenm_seed1/final_checkpoint.pt \
  --result_path results/celeba/basenm_seed1_dfr_l2_noclassweights.pkl
```

**Or via Slurm** (DFR stage only; needs `final_checkpoint.pt` already):
```bash
PENALTY=l2 NAME=base   STAGE=dfr SEED=1 \
  sbatch --account="$ACCOUNT" --partition="${PARTITION:-gpu}" --job-name=celeba_base_seed1_dfr_l2 \
  --export=ALL,NAME,STAGE,SEED,PENALTY --time=03:00:00 celeba_train_dfr.sbatch

PENALTY=l2 NAME=basenm STAGE=dfr SEED=1 \
  sbatch --account="$ACCOUNT" --partition="${PARTITION:-gpu}" --job-name=celeba_basenm_seed1_dfr_l2 \
  --export=ALL,NAME,STAGE,SEED,PENALTY --time=03:00:00 celeba_train_dfr.sbatch
```

Check `"penalty": "l2"` in the new JSONs and compare `test_worst` / group accs to the existing `*_dfr.json`
(l1) files. `celeba_make_table.py` still builds Table 9 from the l1 pickles only.

## 5. Troubleshooting

| symptom | meaning / fix |
|---|---|
| `ACCOUNT not set and you have several Slurm accounts` | `export ACCOUNT=<one of them>` and re-source `celeba_env.sh` |
| `no association for user` / `not associated with partition` | the account or partition isn't yours; check `sacctmgr` (§1) or set `PARTITION` |
| `WARNING: ... does not exist` (scratch) | find your scratch folder (`ls /scratch/*_root/*/ \| grep $USER`), `export SCRATCH_ME=...`, re-source |
| setup stops with `exists but does not match` | use a separate env (`DFR_ENV=~/dfr_env_celeba`) or `ALLOW_ENV_CHANGES=1` (§1) |
| `ImageNet weights: ... MISSING` in a job | run `celeba_setup_env.sh` on a login node |
| `CUDA available: False` | the env has a CPU-only torch; re-create it with `celeba_setup_env.sh` |
| train2 fails: `expected to resume ... checkpoint.pt does not exist` | train1 failed; read `slurm_logs/celeba_pilot_seed1_train1_*.out`, fix, resubmit |
| last training job fails: `not finished; the DFR job will be cancelled` | the time ran out. Run the same `celeba_submit.sh` command again (add `CHAIN=1` or more); it resumes from the checkpoint |
| DFR job shows `CANCELLED` | training didn't finish (row above); resubmitting also resubmits DFR |
| `jobs are already queued or running` | a chain for that run is in the queue; wait, or `scancel` it first |
| `refusing to resume ... with different settings` | use the original settings, or start over by moving `logs/celeba/<run>` aside |
| `No space left on device` during data | free scratch space; `celeba_get_data.sh` resumes and removes partial extractions |
| a job killed at its time limit mid-epoch | at most that epoch is lost; the next job resumes from the last full checkpoint |

## 6. Getting the results back

Small files go in git. Checkpoints (`*.pt`) and embeddings (`*.npz`) are ignored by `.gitignore` and stay on
the cluster.

```bash
cd ~/dfr-celeba
git add results/celeba logs/celeba slurm_logs/celeba_*
git status --short          # expect .json/.csv/.tex/.pkl/.txt/.out files only, no .pt or .npz
git commit -m "CelebA <pilot|seed N> results" && git push origin celeba
```

If you can't push, copy them instead:
`scp -r <uniqname>@greatlakes.arc-ts.umich.edu:~/dfr-celeba/{results/celeba,logs/celeba} .`
(`logs/celeba/*/*.pt` are large; exclude them with `rsync --exclude '*.pt'`).
