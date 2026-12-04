# Extension D9: when does the network learn the core feature?

**Status (2026-12-03): implemented and tested locally on CPU; nothing run on Great Lakes yet. Pilot = IDs 4, 8, 9 (MNIST-CIFAR 99% added on 2026-12-03, see §11 item 1).** The pilot commands are in §9 and the open concerns in §10. No Figure 2 reproduction file was changed.

**Research question.** Does a network learn robust (core) features early in training, even while its classifier continues to rely on the spurious feature?

**Operational question.** Along a single 500-epoch run that uses exactly the reproduction's recipe, how do these quantities change with the epoch t?

| quantity | definition |
|---|---|
| **Original(t)** | worst-group, mean and per-group test accuracy of the snapshot's own classifier on Original test images |
| **Core-Only(t)** | the same on test images with the top half blacked out |
| **Decoded(t)** | DFR: ℓ1 logistic regression on the snapshot's 64-d penultimate features, fit on the group-balanced validation set, C ∈ {0.1, 10, 100, 1000} chosen on a validation half; scored on Original test images |
| **Optimal(t)** | the snapshot at epoch t of a model trained on Core-Only data, scored on Core-Only test images |

**Diagnostics** (not in Figure 2):
- train per-group accuracy (memorisation);
- **spurious decodability** (the same decoder with the top digit as target);
- the decoder's test accuracy for every C (C is never chosen on test; this only shows whether the curve is driven by changes of the selected C).

---

## 1. The reproduction we build on (commit `d4eb920`), verified

**Complete: 36 of 36 runs.** That is 3 pairs × {100%, 99%, 95%, Core-Only} × seeds 1–3, checked by script on 2026-12-03:
- every `results/dominoes/dom_*_seed*.json` has `epochs_trained = 500`;
- every `args.json` has the paper's settings (500 epochs, lr 1e-2, weight decay 1e-3, batch 32, momentum 0.9) and the right seed;
- every `log.txt` has one start, no resume and 51 validation lines (epoch 1, then every 10), and every `stdout.txt` ends with `done`;
- all runs were on a Tesla V100-PCIE-16GB;
- `runs.csv` has 27 rows (3 seeds × 9 settings) with no missing Optimal, and `summary.csv` has `n_seeds = 3` everywhere.

**Measured training time** (`walltime.txt`, one model per job):

| pair | training time per model | time per epoch |
|---|---|---|
| MNIST-CIFAR | 14.2–15.2 min (mean 14.7) | 1.7–1.8 s |
| MNIST-Fashion | 17.0–18.4 min (mean 17.7) | 2.0–2.2 s |
| MNIST-MNIST | 17.2–18.7 min (mean 17.9) | 2.0–2.2 s |

The total is 603.6 GPU-min for all 36 runs. A whole job, including data building and the Figure 2 evaluation, took about 18.5 min for MNIST-MNIST (job 152492).

**Only the 5-epoch timing job failed.** It ran four models at once on one GPU, and two of them failed with `CUDA-capable device(s) is/are busy or unavailable`. This confirms that the GPUs accept one CUDA process at a time. Every D9 GPU job trains exactly one model with one process.

The `log.txt` files are now in git. Stage 0 (§8) turns them into free validation curves.

## 2. What the existing runs kept, and what can be reused

| artefact | status | use in D9 |
|---|---|---|
| intermediate weights (0 < t < 500) | **not kept**: `checkpoint.pt` is overwritten every 10 epochs; checkpoints stay on the cluster | must be re-created by rerunning with snapshots |
| `final_checkpoint.pt` / `features.npz` (epoch 500) | on the cluster only | not needed; each D9 run has its own epoch 500 |
| `log.txt` validation lines (epoch 1, 10, …, 500) | in git | **stage 0**: free Original-validation curves for all 36 runs (`dyn_stage0.py --logs`) |
| epoch-0 weights | rebuilt exactly from the seed | **stage 0**: random-feature baselines for all 36 runs (`dyn_stage0.py --epoch0`) |
| 5-epoch timing runs | different schedule (`T_max=5`) | not used (requirement: no short-schedule substitutes) |
| `results/dominoes/*.json`, `summary.csv` | in git | epoch-500 reference markers and the comparison in `final_check.json` |

## 3. Does the paper already study this? (unchanged from the design)

**No.** Figure 2 (§4.2) and every DFR table report only the final model. The closest related experiments:
- **App. B.2:** transfer from a top-half-only model (decodability without core training).
- **App. C.1, Table 6:** pretrained vs from-scratch feature extractors.
- **App. C.1, Table 8:** base-model hyper-parameters. It states that DFR "does not require early stopping" without measuring intermediate checkpoints.

Our extension holds the recipe fixed and varies only the training time.

**To do before the report:** check the authors' follow-up (Izmailov et al., NeurIPS 2022) for an epoch-wise analysis before claiming novelty.

## 4. Implementation

| file | role |
|---|---|
| `dominoes/train.py` | New opt-in flags `--snapshot_epochs` / `--snapshot_dir`; **default off**, so the reproduction path is unchanged. Weights-only snapshots during the normal 500-epoch cosine run. Integer t is taken after the scheduler step that ends epoch t (t = 500 equals `final_checkpoint.pt`). Fractional t (inside epoch 1) is taken after round(frac × steps/epoch) optimiser steps. Writes are atomic (`.tmp` + rename). On resume, earlier snapshots are kept and re-trained epochs rewrite their own. |
| `dominoes/evaluate.py` | Body refactored into `evaluate_model()`, with **no change in computation**: the JSON is byte-identical (test 4). |
| `dominoes/eval_dynamics.py` | Per-run CPU evaluator. Imports `evaluate_model` / `decode` unchanged. Writes one JSON per snapshot (skipped if present, so it is resumable) and `<run>_curve.csv` (long format: epoch × metric with wga, mean and the four group accuracies, plus C). `--check_final` writes `final_check.json` (see the checks below). `--reconstruct_epoch0` serves stage 0. |
| `dominoes/plot_dynamics.py` | Writes `dynamics_long.csv`, `dynamics_summary.csv` (mean/std/n over seeds), `dynamics_t90.csv` (pre-registered summary, §6), `dynamics_wga.{pdf,png}` and `dynamics_groups.{pdf,png}`. |
| `dominoes/dyn_stage0.py` / `.sbatch` | Stage 0: validation curves from the reproduction logs; epoch-0 baselines (CPU). |
| `dominoes/dyn_train.sbatch` | **One model per GPU job**, training only, `SNAPSHOTS=dense` by default, 1 h limit (measured runs: 14–19 min). |
| `dominoes/dyn_eval.sbatch` | CPU partition, 8 cores, evaluates every snapshot by default (`EVAL_EPOCHS=all`), then refreshes the plots. |
| `dominoes/dyn_submit.sh` | For each ID: GPU training job, then a CPU eval job with `--dependency=afterok`. It does not resubmit training if `final_checkpoint.pt` exists. |
| `dominoes/test_dynamics.py` | Local CPU checks (§7). |

**Outputs are separate from Figure 2.**
- Training logs: `logs/dominoes_dynamics/dyn_<pair>_<tag>_seed<k>/`.
- Snapshots: `$DATA_ROOT/dominoes_dynamics_snapshots/<run>/` (scratch, not git).
- Results: `results/dominoes_dynamics/`.
- Run names start with `dyn_`, never `dom_`.

**The final check** (`final_check.json`):
1. The last snapshot and `final_checkpoint.pt` have bit-identical weights.
2. The Figure 2 evaluator (`evaluate_model`) on `final_checkpoint.pt` gives exactly the metrics stored for the epoch-500 snapshot.
3. A comparison with the independent reproduction run of the same pair, p and seed:
   - whether the validation log lines are identical (that would mean GPU training is deterministic);
   - otherwise, the max and mean validation-WGA difference over the 51 logged epochs;
   - the epoch-500 test WGA difference (this run minus the reproduction).

## 5. Snapshot and evaluation schedule

`SNAPSHOTS=dense` = `0, 0.125, 0.25, 0.5, 0.75, 1–10 (every epoch), 12–20 (every 2), 25–50 (every 5), 60–500 (every 10)`:
- **71 snapshots per run**, 1.11 MB each (measured), about 79 MB per run.
- This covers the requested points 0, 1, 5, 10, 20, 50, 100, 200, 300, 400 and 500, plus:
  - four points inside epoch 1 (the smoke tests and stage 0 suggest early changes are fast);
  - every epoch up to 10;
  - every 10 epochs later.
- **The later points are not optional.** Stage 0 shows that the classifier's own validation WGA can change by 50–90 points between neighbouring logged epochs, which are 10 epochs apart (largest change: MNIST-MNIST 99% 90.6, MNIST-MNIST 95% 77.9, MNIST-Fashion 95% 71.0, MNIST-Fashion 99% 59.7, MNIST-CIFAR 95% 50.0). A sparse schedule would mistake this noise for trends.

**Evaluation:**
- All 71 snapshots by default.
- `EVAL_EPOCHS=primary` evaluates 20 points instead: 0, ⅛, ¼, ½, ¾, 1, 2, 3, 5, 10, 20, 50, 100, 150, 200, 250, 300, 400, 450, 500.

**Held fixed across epochs, so only the weights vary:**
- the data and splits (built once per run from the seed, exactly as in the reproduction);
- the DFR reweighting data (the run's balanced validation set);
- the validation half split used to choose C (`np.random.default_rng(seed)`);
- the solver (liblinear, `random_state=seed`), the standardisation and the C grid.

## 6. Pre-registered analysis (fixed before any D9 result)

- **Normalised gain.** G(t) = (Decoded(t) − Decoded(0)) / (Decoded(500) − Decoded(0)).
- **t₉₀** = the first evaluated epoch with G(t) ≥ 0.9.
- **"Early core learning"** holds for a run if Decoded(t₉₀) − Original(t₉₀) ≥ 20 points, or, at p = 1.00, if Original(t₉₀) ≤ 5%. It is reported per seed, and claimed for a setting only if it holds in all three seeds.
- **Also reported:** the first epoch from which Original(t) stays within 5 points of Original(500).
- **Added before any D9 result, because of the stage-0 volatility (§5):**
  - **t₉₀,stable** = the first epoch with G ≥ 0.9 at it and the next 3 evaluated snapshots. Reported next to t₉₀.
  - The descriptive **peak** of Decoded(t), its epoch, and its gain over Decoded(0). t₉₀ is undefined when Decoded(500) ≤ Decoded(0), which the local epoch-0 check suggests happens at p = 1.00 (§11).
- No epoch is selected by test accuracy; every evaluated epoch is reported.
- `plot_dynamics.py` writes all of this to `dynamics_t90.csv`.

## 7. Local verification (CPU, MNIST-CIFAR, p = 1.00, seed 1, 2-epoch runs)

`python dominoes/test_dynamics.py --data_root <src> --work_dir <tmp>`. Results in §11.

## 8. Stage 0 (no GPU)

`dyn_stage0.py --logs` was run locally on the 36 committed logs. It needs no environment-specific computation, so its outputs are committed in `results/dominoes_dynamics/stage0/val_curves.{csv,pdf,png}`. What it shows:
- **p = 1.00:** validation Original WGA is about 0% at every logged epoch for every pair and seed.
- **MNIST-MNIST, 99% / 95%:** it reaches about 95–99% by epoch 10, with isolated drops (as low as about 28%) at single later epochs.
- **MNIST-Fashion 99% and MNIST-CIFAR 95%:** it rises slowly and noisily over the whole run (Fashion 99%: about 0 → 50–65%; CIFAR 95%: about 0 → 50–60%).
- **MNIST-CIFAR 99%:** it stays near 0 throughout.

So the classifier's own reliance on the spurious feature changes over hundreds of epochs. The pilot tests whether the *decodable* core feature appears much earlier.

**Epoch-0 baselines** (`dyn_stage0.py --epoch0`) must run on the cluster (`dyn_stage0.sbatch`, CPU, about 25–40 min), because the local torch and scikit-learn versions differ from the cluster's (§10).

## 9. Great Lakes commands (pilot: MNIST-Fashion 100%, MNIST-CIFAR 100% and 99%, seed 1)

See `dominoes/README.md` (section "D9") for the exact commands. Pilot = IDs 4, 8 and 9, seed 1:
- three GPU jobs (about 18 + 15 + 15 min, measured for the same training without snapshots);
- three dependent CPU jobs;
- one optional CPU stage-0 job.

## 10. Costs (from measured runtimes)

| item | pilot (3 runs) | core matrix: Fashion + CIFAR, 4 models × 3 seeds (24 runs) | all 36 runs |
|---|---|---|---|
| GPU training (measured times; snapshot overhead about 71 × 1 MB writes, seconds) | about 48 GPU-min | about 6.5 GPU-h | about 10.1 GPU-h |
| CPU evaluation, all 71 snapshots (estimate from the local per-snapshot time, §11) | about 3 × 40–70 min on 8 cores | about 16–28 CPU-job-h | about 24–42 CPU-job-h |
| CPU evaluation, 20 primary points | about 3 × 12–20 min | about 5–8 h | about 7–12 h |
| scratch storage (snapshots) | about 240 MB | about 1.9 GB | about 2.8 GB |
| git (per-snapshot JSON ≈ 2 KB measured, plus curve CSV) | about 0.6 MB | about 5 MB | about 8 MB |

- The evaluation jobs are independent, so their wall-clock time is set by how many CPU jobs the account may run at once, not by the sum.
- **Optional after the pilot:**
  - **Optimal(t):** the Core-Only runs for the pilot pairs (IDs 7 and 11), about 33 GPU-min more. Without them the plots show the reproduction's final Optimal value as a dotted line.
  - **The rest of the matrix:** `SEED=k bash dominoes/dyn_submit.sh 4 5 6 7 8 9 10 11` per seed.

## 11. Open concerns (read before launching), and local test results

**Methodological**
1. **At p = 1.00, random features decode about as well as the trained model.** A provisional local check (torch 2.15 / scikit-learn 1.9, not the cluster's versions) evaluated the exact epoch-0 weights of the two pilot runs:

   | pilot run | Decoded(0), untrained | Decoded(500) in the reproduction (3 seeds) | Original(0) | spurious decodability (0) |
   |---|---|---|---|---|
   | MNIST-CIFAR p100, seed 1 | 62.6% | 58.9 ± 3.9% | 0% | 97.2% |
   | MNIST-Fashion p100, seed 1 | 86.8% | 92.9 ± 1.4% | 0% | 96.6% |

   The paper's MNIST-CIFAR 100% bar (62%) is the same as the untrained network. At p = 1.00 the pilot can still show:
   - whether decodability rises above epoch 0 at some point and then falls back (peak_gain, epoch_of_peak);
   - that Original stays at 0.

   But t₉₀ may be undefined. The settings that test the research question best are 99% and 95%, where the reproduction's Decoded(500) is well above the random-feature level. For example MNIST-CIFAR 99% decodes at 86.8 ± 0.9% after training, against about 62% for random features at 100% (the 99% epoch-0 value has not been measured yet).

   **Decision (2026-12-03):** MNIST-CIFAR 99% (ID 9) was added to the pilot, about 15 GPU-min more.
2. **Single snapshots are noisy at high learning rate.** The stage-0 validation WGA changes by up to 50–90 points between logged epochs 10 apart. Therefore:
   - all 71 snapshots are evaluated;
   - t₉₀,stable is reported next to t₉₀;
   - three seeds are needed before claiming anything.
3. **The reruns are not bit-identical to the reproduction on GPU** (cuDNN autotuning and atomics). `final_check.json` measures the difference: identical validation log lines, or the size of the differences, and the epoch-500 WGA difference. The rerun's own epoch 500 is the curve's endpoint. The reproduction's values are plotted only as references.
4. **BatchNorm running statistics are barely updated at t ≤ 1** (design C3). The snapshots are evaluated as they are. Recomputing the BN statistics as a sensitivity check is **not implemented**; it can be added to `eval_dynamics.py` if the early points look odd.
5. **Spurious decodability is about 97% already at epoch 0.** Random features carry the top digit linearly, so this diagnostic can only show a loss of spurious information, not a gain.
6. **Original(0) = 0% with a mean of 50%:** the untrained network predicts one class for everything. Early Original/Core-Only worst-group values say little until the classifier has moved.

**Practical**
7. **Access to the CPU partition (`standard`) by the class account is unverified.** Check it with `sacctmgr` (README). If it isn't available, `dyn_submit.sh` would stop at the first evaluation submission, so use the GPU fallback in the README (evaluation as its own one-process GPU job).
8. **Dependency chain.** If a training job hits its time limit, its evaluation job stays pending with `DependencyNeverSatisfied`. `scancel` it and rerun the same `dyn_submit.sh` line: training resumes from its last checkpoint.
9. **Local vs cluster environment.** The tests ran locally on CPU with torch 2.15 / scikit-learn 1.9. The cluster has torch 2.14 / scikit-learn 1.7.2, where `evaluate.fit_lr` takes the `penalty="l1"` branch. The epoch-0 values above are therefore provisional; `init_matches_seed` in each `ep0000.000.json` confirms the reconstruction on the cluster.

**Local test results:** see `notes/NOTES_D.md`, 2026-12-03 (implementation).
