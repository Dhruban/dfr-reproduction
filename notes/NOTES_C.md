# Workstream C: CelebA (Table 2 / Table 9, CelebA column)

Status (2026-12-03): the implementation is complete and tested locally on CPU with synthetic data.
**No CelebA GPU job has been run, and there are no CelebA results yet.** Next: the pilot (§6), then the
reproduction.

## 1. What the paper reports (the targets)

Table 9 (Table 2 has the same Base / DFR_Tr^Val numbers). Worst-group / mean test accuracy %, mean ± std over 5 runs:

| method | worst | mean |
|---|---|---|
| Base (ERM) | 46.9 ± 2.8 | 95.3 ± 0.0 |
| DFR_Tr^Tr | 80.7 ± 2.4 | 90.6 ± 0.7 |
| DFR_Tr^Val | 88.3 ± 1.1 | 91.3 ± 0.3 |
| Base (ERM), trained without the minority group | 21.7 ± 3.2 | 95.2 ± 0.1 |
| DFR_Tr-NM^Tr | 89.0 ± 1.1 | 91.6 ± 0.4 |

The mean weights group accuracies by their training-set proportions (Table 2 caption). The authors'
README checkpoints give 88.02 ± 1.6 worst-group accuracy for DFR_Tr^Val.

## 2. Methodology (paper, Appendix C, checked against the authors' code at commit 9d8d5de)

- **Data:** CelebA, aligned and cropped, 202,599 images. The target y is Blond_Hair; the spurious attribute
  ("place" in the code) is Male. Groups are g = 2y + place:
  - 0: non-blond woman
  - 1: non-blond man
  - 2: blond woman
  - 3: blond man (the minority)

  The standard splits come from the authors' `celeba_metadata.csv`, which we checked locally: the
  SHA-256 matches `celeba_get_data.sh`, and the 12 group counts match Fig. 6 and `celeba_verify.py`.

  | split | non-blond woman | non-blond man | blond woman | blond man |
  |---|---|---|---|---|
  | train | 71,629 | 66,874 | 22,880 | 1,387 |
  | val | 8,535 | 8,276 | 2,874 | 182 |
  | test | 9,767 | 7,535 | 2,480 | 180 |

- **Base model:** `torchvision.models.resnet50(pretrained=True)` (ImageNet IMAGENET1K_V1), trained with:
  - a new 2-way final layer;
  - RandomResizedCrop(224, scale (0.7, 1), ratio (3/4, 4/3)) and horizontal flips;
  - SGD with momentum 0.9 and a constant learning rate of 1e-3;
  - weight decay 1e-4, batch size 128, 50 epochs, and no early stopping.

  This is the README command, and it matches the paper.
- **NM model:** the same, with `--num_minority_groups_remove=1`. This drops the smallest training group, the 1,387 blond men.
- **DFR:** the authors' `dfr_evaluate_spurious.py`. It extracts penultimate (2048-d) embeddings with no
  augmentation, standardises them, and fits ℓ1 logistic regression (liblinear) with C ∈ {1, 0.7, 0.3, 0.1, 0.07, 0.03, 0.01}.
  - **DFR_Tr^Val:** tunes C on half of the validation set, using a group-balanced subsample of the other
    half (91 per group). It then refits on group-balanced subsamples of the whole validation set (182 per
    group), 20 times, and averages the weights.
  - **DFR_Tr^Tr:** fits on group-balanced subsamples of the training set (1,387 per group). With
    `--tune_class_weights_dfr_train` it also tunes the class weights over {1, 2, 3, 10, 100, 300, 1000}
    for either class. It selects on worst-group validation accuracy, then refits 10 times and averages.
  - **DFR_Tr-NM^Tr:** the same as DFR_Tr^Tr, on the NM model's features. Its reweighting set is a balanced
    subsample of the full training set, which includes blond men, as the paper describes.

  The script's active C and class-weight grids are the paper's. A commented-out "CelebA" grid in the
  script is not used, and neither the paper nor the README asks for it.

## 3. What the teammate's branch had, and the problems found

The branch (`celeba`, commits d59c750 and 3928cfb) had five files:
- `celeba_env.sh`
- `celeba_setup_env.sh` (venv, pinned packages, the authors' repository)
- `celeba_get_data.sh`: the WILDS CelebA archive from a pinned Hugging Face commit, a size check, the
  authors' metadata with a hash check, and recovery from partial extraction and full disks
- `celeba_verify.py`: group counts, labels against the attribute file, splits, every image decoded, and the authors' loader
- `celeba_train_dfr.sbatch`: the authors' unmodified scripts, as for Waterbirds

The data preparation and verification are careful, and we kept them. There were no CelebA logs or
results. The last commit handles "No space left on device" during extraction, so the data step on
scratch is probably where the work stalled.

Problems found:
1. **The training could not be resumed correctly.** 50 epochs at the CelebA scale take about 7–9 h on a
   V100, close to the 8-hour limit, so the plan was two 25-epoch jobs with `--resume`. The authors'
   `--resume` loads weights only and starts again at epoch 0:
   - the SGD momentum is reset;
   - `set_seed` re-seeds every RNG, so part 2 repeats part 1's shuffling and augmentations exactly.

   The result is not equivalent to 50 epochs.
2. **The ImageNet weights would not be available.** `resnet50(pretrained=True)` downloads the weights on
   first use, and compute nodes have no internet. The Waterbirds jobs ran under another account (its own
   torch cache), so a fresh account's first training job would crash at model creation.
3. **The DFR stage is not reproducible.** The authors' script never seeds NumPy, so each run gives different numbers.
4. **Nothing aggregates the results.** `07_make_table9.py` hard-codes the Waterbirds groups and paper numbers.
5. **Missing pieces:** no email notifications, no tests, and docs that pointed at `~/dfr-reproduction`.

## 4. What we changed (building on that work)

| file | change |
|---|---|
| `celeba_train.py` (new) | The authors' training loop, with their dataset, transforms, loaders, minority removal, model, optimiser, metrics and log format, imported from their unmodified repository or copied line for line. Adds a full-state checkpoint after every epoch, automatic resume, `epoch_times.csv`, and a time guard that stops between epochs when the next one wouldn't fit in the job. It refuses to resume with changed settings. Writes `final_checkpoint.pt` in the authors' format. |
| `celeba_dfr.py` (new) | Runs the unmodified `dfr_evaluate_spurious.py` (via `runpy`) with NumPy, torch and random seeded. `--penalty l1|l2` overrides their hard-coded `REG` via a temporary copy (checkout untouched). Also writes a readable JSON summary and, optionally, the val/test embeddings. |
| `celeba_make_table.py` (new) | Builds the CelebA Table 9 next to the paper's (CSV, LaTeX, JSON): worst-group, training-weighted mean and per-group accuracy, with mean ± std over seeds. Pilot runs are kept out of the table. |
| `celeba_submit.sh` (new) | Per model, a chain of GPU training jobs (`afterany`, each resuming) and then a DFR job (`afterok`, `--kill-on-invalid-dep=yes`). The last training job fails if the model isn't finished, so DFR never runs on an incomplete model; pilot job 2 fails unless it really resumed. Checks the account and partition against `sacctmgr` and refuses a second chain for a run already in the queue. Job variables are passed with `--export=ALL,VAR=...`. Skips finished stages. Supports `DRY_RUN=1` and `TEST_ONLY=1` (`sbatch --test-only`). |
| `celeba_train_dfr.sbatch` | Uses the two wrappers. Adds `NAME=pilot`, `--mail-type=END,FAIL`, a check for the ImageNet weights, and per-job GPU-memory logs. Removes `PART`/`RESUME`, which resume handles now. |
| `celeba_setup_env.sh` | Also caches the ImageNet ResNet-50 weights (98 MB, checksum-verified) on the login node. It never modifies an existing environment (unless `ALLOW_ENV_CHANGES=1`) or an existing authors' checkout. |
| `celeba_env.sh` | No hard-coded account or paths. `ACCOUNT` is set by the user or detected when `sacctmgr` lists exactly one. `PARTITION`, `SCRATCH_ME`, `DATA_ROOT`, `REPO`, `DFR_ENV` and `MAIL_USER` are all overridable. |
| `celeba_preflight.py`, `celeba_check_env.py` (new) | Pre-submission checks: Slurm association, partition, `sbatch --test-only`, shared paths, storage, data, versions, authors' commit, weights, outputs. They submit and change nothing. |
| `celeba_test.py`, `celeba_test_slurm.py` (new) | Local CPU tests (§5). |

Run names are now `<NAME>_seed<SEED>` (`base`, `basenm`, `pilot`), in `logs/celeba/` and `results/celeba/`.

## 5. Local tests (CPU, synthetic CelebA-format data; no GPU, no download)

`python celeba_test.py --repo <authors' repo> --work_dir <scratch>`:
- `celeba_train.py` ends with weights bit-identical to the authors' unmodified `train_classifier.py`, with
  identical `log.txt` lines. This holds for the standard and the NM model.
- A run stopped by the time guard and resumed is bit-identical to an uninterrupted one.
- A finished run is skipped, and changed settings are refused.
- The DFR pickle is complete and deterministic for a given seed, the summary JSON agrees with it, and the
  embeddings are saved.
- The table's worst-group and weighted means agree with an independent recomputation, and pilots stay out of the table.

`python celeba_test_slurm.py --repo <authors' repo> --data <synthetic data> --work_dir <scratch>` uses a fake
Slurm: `sbatch` parses arguments as Slurm does (options, script, script arguments; `--export`), and a runner
enforces afterany / afterok / `--kill-on-invalid-dep`. The jobs run through the real job script on CPU. Scenarios:
- the pilot's exact per-job arguments, with resume and DFR outputs;
- resubmission;
- refusing a duplicate chain;
- refusing a foreign account, a disallowed partition or a missing `ACCOUNT`;
- stale shell variables not leaking into jobs, and the reproduction chain's arguments;
- pilot job 1 failing: job 2 fails and DFR is cancelled;
- incomplete training: the last job fails and DFR is cancelled, then resubmission resumes and finishes;
- preflight results;
- setup leaving an existing environment untouched.

Results: see §8 (log).

What the local tests can't cover:
- GPU determinism: the authors set `cudnn.deterministic=True`, so a resumed GPU run should match too, but this isn't verified.
- Real CelebA images and the real throughput.
- The ImageNet weights.
- Whether the WILDS archive contains `list_attr_celeba.csv` and `list_eval_partition.csv`, which
  `celeba_verify.py` reads. If it doesn't, the verification fails loudly, and the authors' metadata is still correct.

The pilot covers these.

## 6. Compute, storage and the plan

**Estimates.** The CelebA training set is 162,770 images, or 1,272 steps of 128.
- Waterbirds on the same V100-PCIE-16GB ran at about 266 img/s (batch 32,
  `slurm_logs/table9_65536069_0.out`). Batch 128 is typically about 330–380 img/s.
- So one CelebA epoch takes about 7.5–10 min. Evaluating val and test (39.8k images) every 10th epoch adds about 1 min each time.

| item | GPU time | wall-clock |
|---|---|---|
| pilot (2 epochs over 2 jobs + DFR) | ~0.7 GPU-h | ~1 h + queue |
| one 50-epoch model | ~6.5–8.5 GPU-h | 1–2 chained jobs |
| DFR on one model (base) | ~0.3–0.5 GPU-h | — |
| DFR on the NM model (with and without class-weight tuning) | ~0.6–1 GPU-h | — |
| **seed 1: base + basenm + DFR** | **~14–19 GPU-h** | **~15–20 h serial** (the account runs one GPU at a time) + queue |
| each extra seed (base + basenm) | ~14–19 GPU-h | ~15–20 h |

The pilot measures the real epoch time (`epoch_times.csv`); replace these estimates with it.

**Storage.**

| item | size | where |
|---|---|---|
| CelebA images | 1.7 GB (peak ~3.5 GB while the 1.3 GB archive is extracted) | scratch |
| `final_checkpoint.pt` | 94 MB per run | logs (gitignored) |
| `checkpoint.pt` (weights + momentum + RNG) | ~190 MB per run | logs (gitignored) |
| val/test embeddings | ~330 MB per run | scratch |
| pickles, JSON, CSV, logs | under 1 MB per run | committed |

**Plan.**
1. Pilot.
2. Seed 1, `base basenm`. This gives every row of the table.
3. More base seeds if time allows (the paper uses 5).

## 7. Deviations from the paper or the README, and their likely effect

- **Evaluation every 10 epochs, not every epoch (README `--eval_freq=1`).** Evaluation only logs; there is
  no early stopping, so the final model doesn't depend on it. Creating each evaluation DataLoader draws
  worker seeds from the global RNG, so the shuffling sequence differs from an `eval_freq=1` run, like a
  different seed. Saves about 1 GPU-h per model. Set `EVAL_FREQ=1` to match the README exactly.
- **Resumable copy of the training loop instead of `train_classifier.py` itself.** It's bit-identical on CPU (§5), so no effect is expected.
- **Seeded DFR.** The authors' DFR is unseeded. Seeding picks one draw of the random subsets; it doesn't change the method.
- **Code vs paper text, kept as the code does it (also noted for Waterbirds):**
  - DFR_Tr^Val averages 20 refits (paper: 10; their Table 10 shows 10 vs 20 differ by < 0.4 points on CelebA).
  - The final DFR_Tr^Val fit is standardised with training-set statistics (paper: reweighting data).
  - The DFR_Tr^Tr tuning fits use `max_iter=20`.
- **Mean accuracy.** We report the training-proportion-weighted mean, as the paper does. The plain mean the
  script prints is kept in the JSON. On CelebA the two are close, because val/test have similar proportions.
- **Seeds.** The paper uses 5 runs; we plan 1 first, then more as time allows, and report n with every number.
- **Data source.** The WILDS mirror of the aligned and cropped CelebA images, with the authors' metadata
  file. These are the same images as the official release (counts and names verified by `celeba_verify.py`).
- **Software.** torch 2.14 / torchvision 0.29 / CUDA 12.6 / scikit-learn 1.7.2 (the authors don't pin
  versions). `pretrained=True` still maps to the same IMAGENET1K_V1 weights.

## 8. Log

- **2026-12-03.** Reviewed the branch, the paper (Sec. 6, App. C, Tables 2/6/8/9/10) and the authors' code.
  Implemented §4 and ran the local tests. Nothing has been submitted to Great Lakes.
  - `celeba_test.py`: **19/19 checks passed** (228 s, CPU), torch 2.15 / torchvision 0.29.2 / sklearn 1.9.1
    locally (the cluster has 2.14 / 0.29.0 / 1.7.2). The final weights and `log.txt` are bit-identical to
    the authors' unmodified `train_classifier.py`, for both the standard and the NM model. The resumed run
    is bit-identical to the uninterrupted one. DFR is deterministic per seed and uses the paper's grids
    (C ∈ {1, …, 0.01}, ℓ1). The table's numbers agree with an independent recomputation.
  - `celeba_test_slurm.sh` (replaced on 2026-12-04 by `celeba_test_slurm.py`): **all checks passed**. Pilot chain: job 1 paused after epoch 1, job 2 resumed
    and finished, the DFR job wrote the pickle, JSON, embeddings and table. Resubmission skips finished
    stages, and the base/basenm chains queue as train → train (afterany) → DFR (afterok).
  - Problems found while testing:
    - The authors' scripts have no `__main__` guard. Under spawn or forkserver multiprocessing, every
      DataLoader worker re-runs the script. `celeba_dfr.py` therefore forces fork, Linux's default on Python 3.10.
    - In the job script, a `grep` in a pipeline could fail the job under `pipefail`; it's now `sed`.
- **2026-12-04, submission-readiness review** (before handing over to a teammate's account). Findings and fixes:
  - `submit()` passed its arguments as `--job-name="$@"`. That happened to expand correctly (bash attaches
    the prefix only to the first word), but it was obscure, and the job variables relied on temporary shell
    assignments. Rewritten with explicit options and `--export=ALL,VAR=...`.
  - The fake-sbatch test now parses arguments. It caught a bug in the first rewrite: `--parsable` came after
    the script path, which would have passed it to the script and broken every dependency. Now all options
    precede the script, and the submit script checks that a numeric job id came back.
  - The account (in `celeba_env.sh` and the `#SBATCH` header) and the `~/dfr_env` path were hard-coded. All are
    configurable now, and the account is verified with `sacctmgr`.
  - `celeba_setup_env.sh` reinstalled and upgraded packages in an existing `~/dfr_env` and checked out a commit
    in an existing authors' repo. It now only checks them, unless allowed explicitly.
  - DFR could start after an unfinished training chain (it would then fail). Now the last training job fails,
    and `--kill-on-invalid-dep=yes` cancels DFR. Pilot job 2 verifies that it resumed.
  - `celeba_train.py` crashed on unparsable `squeue` output; it now disables the time guard with a message,
    and logs whether the guard is on.
  - `celeba_check_env.py` reported a torch mismatch as WARN when other packages also differed; now FAIL.
  - Tests: `celeba_test.py` 19/19 (rerun after the changes), `celeba_test_slurm.py` 37/37.

## 9. Great Lakes commands

See [`CELEBA_HANDOFF.md`](CELEBA_HANDOFF.md). It's standalone, for whoever runs the jobs on their own account,
and covers setup, preflight, pilot, monitoring, expected outputs, troubleshooting and returning results.
