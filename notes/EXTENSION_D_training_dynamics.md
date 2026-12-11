# Extension D9: when does the network learn the core feature?

**Status (2026-12-06): pilot complete (IDs 4, 8, 9, seed 1; 71/71 snapshots each, all checks passed); preliminary findings in §12. P0–P3 approved; implemented and tested locally (§13), not yet submitted. P4/P5 deferred until P1–P3 are analysed.** Design and implementation are in §1–§11. No Figure 2 reproduction file was changed.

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

## 12. Pilot results (2026-12-06): preliminary, one seed per setting

All numbers come from committed files and are recomputed by `python dominoes/dyn_pilot_analysis.py`
(reads `results/` and `slurm_logs/` only). WGA = worst-group test accuracy, in %. "pp" = percentage points.
**Each pilot setting is one seed (one training run).** The only multi-seed evidence below is the epoch-0 vs
epoch-500 comparison in §12.2, which uses the Figure 2 reproduction's 3 seeds and the stage-0 baselines.

### 12.1 Completeness and consistency

| check | MNIST-CIFAR 99% | MNIST-Fashion 100% | MNIST-CIFAR 100% |
|---|---|---|---|
| snapshots evaluated | 71/71 | 71/71 | 71/71 |
| epoch-0 weights = weights rebuilt from the seed (`init_matches_seed`) | yes | yes | yes |
| epoch-0 metrics = stage-0 reconstruction (byte-identical JSON) | yes | yes | yes |
| last snapshot = `final_checkpoint.pt` (weights; metrics) | yes; yes | yes; yes | yes; yes |
| max \|val WGA difference\| vs the Figure 2 run of the same seed (51 logged epochs) | 2.4 pp | 0.33 pp | 0.2 pp |
| epoch-500 test WGA, this run − Figure 2 run: Original / Core-Only / Decoded | 0 / −0.6 / +0.4 | 0 / 0 / −0.6 | 0 / 0 / **−10.8** |

- Single environment throughout (torch 2.14.0+cu126, scikit-learn 1.7.2, recorded in every snapshot JSON).
- The evaluation jobs hit their time limits several times (261500, 261502, 356408); resumption skipped
  finished snapshots as designed, and every snapshot was evaluated exactly once.
- The plots and tables in git were regenerated locally with the fixed `plot_dynamics.py` and are
  byte-identical to the committed ones.
- **The −10.8 pp row matters.** The two MNIST-CIFAR 100% seed-1 runs share data, initialisation and
  hyper-parameters, and differ only by GPU non-determinism. Their classifiers are indistinguishable
  (identical Original, Core-Only and train accuracy at epoch 500; validation WGA within 0.2 pp over training),
  yet decoding their features gives 51.2% and 62.0%. So at p = 1.00 on MNIST-CIFAR, **Decoded has a
  run-to-run spread of the order of 10 pp even at a fixed seed**. It is a property of the representation
  that the classifier's own accuracy does not reveal. A single trajectory is one sample from this spread.

### 12.2 How much of Decoded is already there at initialisation? (3 seeds, no new runs)

Decoded WGA at epoch 0 (stage 0, the exact initial weights) vs epoch 500 (Figure 2 reproduction):

| pair | p | Decoded(0) | Decoded(500) | gain, mean ± sd | gain range (3 seeds) | Original(500) |
|---|---|---|---|---|---|---|
| MNIST-CIFAR | 0.95 | 58.3 ± 5.1 | 91.1 ± 0.2 | +32.7 ± 4.9 | +29.8 … +38.4 | 55.5 |
| MNIST-CIFAR | 0.99 | 59.9 ± 4.4 | 86.8 ± 0.9 | +26.9 ± 4.7 | +22.0 … +31.4 | 0.1 |
| MNIST-CIFAR | 1.00 | 59.0 ± 3.6 | 58.9 ± 3.9 | **−0.1 ± 4.6** | −4.4 … +4.8 | 0.0 |
| MNIST-Fashion | 0.95 | 87.6 ± 1.0 | 94.9 ± 0.8 | +7.3 ± 1.3 | +5.8 … +8.2 | 84.7 |
| MNIST-Fashion | 0.99 | 88.5 ± 1.0 | 93.1 ± 0.7 | +4.6 ± 1.4 | +3.4 … +6.2 | 57.1 |
| MNIST-Fashion | 1.00 | 88.1 ± 1.6 | 92.9 ± 1.4 | +4.9 ± 2.9 | +1.6 … +7.2 | 0.0 |
| MNIST-MNIST | 0.95 | 87.8 ± 4.4 | 99.5 ± 0.4 | +11.7 ± 4.0 | +8.1 … +16.1 | 99.5 |
| MNIST-MNIST | 0.99 | 88.4 ± 4.3 | 99.3 ± 0.4 | +10.9 ± 3.9 | +6.9 … +14.7 | 99.1 |
| MNIST-MNIST | 1.00 | 87.8 ± 4.1 | 99.6 ± 0.3 | +11.8 ± 3.8 | +8.3 … +15.9 | 0.0 |

Reading (3 seeds, endpoints only):
- **Random features already decode a lot:** ~59% (CIFAR car/truck) and ~88% (Fashion, MNIST) of the
  Figure 2 Decoded bar exists before any training. Every Decoded claim must be stated as a gain over epoch 0.
- **Genuine gains, in every seed:** MNIST-CIFAR 95% and 99% (+22 to +38), MNIST-MNIST at all p (+7 to +16),
  MNIST-Fashion at all p (+1.6 to +8.2, smaller and closer to noise).
- **No detectable net gain at MNIST-CIFAR 100%:** −0.1 ± 4.6, signs mixed. The paper's 62% bar for this
  setting is what an untrained ResNet-20 gives. Including the pilot rerun (not independent of seed 1)
  the four endpoint gains are −11.4, −0.6, −4.4, +4.8.
- **At p = 1.00, the gain depends on the pair:** +11.8 (MNIST-MNIST) > +4.9 (Fashion) > −0.1 (CIFAR). This
  ordering matches how much the core images resemble the spurious MNIST digit (see §12.4, hypothesis H3).

### 12.3 Trajectories (pilot, one seed each)

Median Decoded WGA in windows of evaluated epochs:

| epochs | CIFAR 99% | Fashion 100% | CIFAR 100% |
|---|---|---|---|
| [0, 1] | 63.3 | 85.6 | 62.8 |
| [1, 10] | 65.1 | 88.1 | 62.9 |
| [10, 50] | 69.0 | 90.0 | 61.8 |
| [50, 100] | 75.6 | 89.9 | 58.0 |
| [100, 200] | 78.0 | 90.4 | 55.6 |
| [200, 300] | 82.8 | 91.2 | 55.8 |
| [300, 400] | 85.2 | 92.4 | 54.4 |
| [400, 500] | 86.4 | 93.6 | 53.2 |

Pre-registered summaries (`dynamics_t90.csv`), plus t50 (first epoch with G ≥ 0.5, descriptive):

| run | Decoded 0 → 500 | t50 | t90 | t90,stable | Original WGA over training |
|---|---|---|---|---|---|
| CIFAR 99% | 64.0 → 86.4 (+22.4) | 60 | 240 | 350 | ≤ 3.0 at every snapshot |
| Fashion 100% | 86.8 → 93.4 (+6.6) | 18 | 370 | 370 | ≤ 4.6 at every snapshot |
| CIFAR 100% | 62.6 → 51.2 (−11.4) | – | undefined | undefined | ≤ 0.4 |

Observations (single seed; treat as hypotheses for the multi-seed runs):
1. **Core decodability rises while the classifier stays at ~0 worst-group accuracy throughout** (CIFAR 99%,
   Fashion 100%). This is the paper's endpoint claim, now seen along the whole run: the decodable core
   information grows while the classifier never uses it.
2. **The learning is gradual and late, not early.** For CIFAR 99%, half of the gain is reached by about epoch
   60, and 90% only at epoch 240 (stable from 350). Fashion 100% gets half its (small) gain by epoch 18
   but 90% only at 370. With the cosine schedule, lr(t) = 0.005 (1 + cos(πt/500)), so lr ≈ 5.3e-3 at
   epoch 240 and ≈ 1.6–2.1e-3 at 350–370: most of the final gain arrives in the second half of the
   schedule. The pre-registered "early core learning" criterion is formally met for both rising runs, but
   only because Original stays ≈ 0 everywhere; with t90 at 240–370 of 500 epochs, the pilot gives **no
   support for "early" learning**. What it supports is "learning without use".
3. **The spurious feature is never lost.** Spurious decodability is 96.6–97.2% at epoch 0 and ≥ 99.4%
   from epoch 5 on, in all three runs.
4. **CIFAR 99%: core decodability keeps rising after the minority training examples are fitted.** Train
   accuracy on the two minority groups (40 images each) reaches 100% by epoch 30 (with relapses at 35, 40,
   130, 190 and 210), while Decoded keeps rising from ~70 to 86. Isolated dips in Decoded (epochs 100, 130,
   190: 5–8 pp below their neighbours) coincide with training instabilities, where train accuracy briefly
   drops below 99.5%. They are not trends, which is why t90,stable exists.
5. **CIFAR 100%: a within-run decline that is robust within this run.**
   - Decoded falls from ~63 (epochs 0–30) to ~53 (epochs 400–500).
   - The fall appears at every C ≥ 10 refit on the full validation set (62.6 → 51.6 / 52.4 / 51.2), so
     it is not a C-selection artefact.
   - It also appears in the decoder's mean accuracy (66.9 → 61.5), so it is not only the minimum over groups.
   - It is concentrated in the car class: groups (y0, s0) 62.6 → 51.2 and (y0, s1) 65.4 → 57.8, while both
     truck groups stay at 67–72.
   - From epoch 50 on, the strongest regularisation (C = 0.1) zeroes every coefficient (WGA 0): no single
     feature carries the core label strongly any more.
   - But across runs the decline is not established: the endpoint gains of the other seeds are −4.4 to
     +4.8 (§12.2), and the same-seed rerun ends 10.8 pp higher. **What is supported is "no net core
     learning at CIFAR 100%"**. The size, and even the sign, of the within-run change needs more seeds.
6. **The decoder's choice of C does not drive the curves.** Decoders refit at a fixed C ∈ {10, 100, 1000}
   agree within about 1–2 pp at every snapshot of every run. The selected C switches often between
   neighbouring snapshots, which adds about 1 pp of jitter.

### 12.4 Why do CIFAR 99% and 100% diverge? Hypotheses, ranked by current support

- **H1: no gradient towards the core feature at p = 1.00 (supported, not proven).**
  - At p = 1.00 the top MNIST digit separates the training set perfectly. Train accuracy is ≥ 99.8% by
    epoch 0.5, and the training loss is ~5e-4 for most of the run.
  - Nothing in the loss rewards encoding car vs truck beyond what helps fit the digit. At 99% the 80
    minority images can be fitted only by core information (or memorisation), and they keep a gradient on it.
  - Prediction: the gain at p = 0.99 should grow with the number of minority images (95% > 99%), which the
    3-seed endpoints show (+32.7 vs +26.9).
- **H2: weight decay erodes features the classifier does not use (plausible, untested).**
  - With weight decay 1e-3 for 500 epochs and almost zero data gradient, directions that the classifier
    ignores are shrunk, and BatchNorm re-standardises what is left. Random-init CIFAR information could
    be gradually lost.
  - This would explain a within-run decline (§12.3, item 5) rather than just a flat line.
  - Test: penultimate-feature diagnostics on the existing snapshots (CPU), and a no-weight-decay ablation (§12.6, P4).
- **H3: shared low-level features (pair-dependent, supported by the 3-seed endpoints).**
  - Learning to read the MNIST digit improves grey-scale stroke and edge features that also describe the
    core image when it looks similar: MNIST-MNIST +11.8 > Fashion +4.9 > CIFAR (colour natural images) −0.1
    at p = 1.00.
  - This would explain why Fashion 100% gains while CIFAR 100% does not. But the pairs also differ in task
    difficulty and ceiling, so this is a correlation across three pairs, not a test.
- **H4: noise only (cannot be excluded for the size of the decline).** The run-to-run spread at fixed seed is
  ~10 pp at p = 1.00 (§12.1), and the endpoint gains straddle zero. The direction "flat or down" is consistent
  across 4 runs (mean −2.9 pp); the magnitude is not.

### 12.5 Limitations and possible confounds

1. **One seed per pilot setting.** Plus the fixed-seed spread of ~10 pp at CIFAR 100%. No trajectory shape,
   t50 or t90 is a result yet.
2. **Measurement noise of Decoded at one snapshot.**
   - Test groups have 500 images, so one group's accuracy has a binomial SE of about 1.6–2.2 pp, and the
     minimum over four groups is biased downward.
   - The selected C switches between neighbouring snapshots.
   - Snapshot-to-snapshot jitter is 1–3 pp even at lr ≈ 0 (epochs 480–500).
   - **The peak is the maximum of 71 noisy values.** It is biased upward; for example "CIFAR 100% peak +2.2
     at epoch 30" is within noise.
3. **Epoch and learning rate are confounded.** With one cosine schedule, "late" is also "low lr" and "after
   the training loss has converged". The pilot cannot tell whether core learning needs time, a small lr, or
   margin growth after fitting.
4. **The pre-registered criterion is uninformative here.** "Early core learning" (Original(t90) ≤ 5% at
   p = 1.00, or a gap ≥ 20 pp) is met whenever Original stays ≈ 0, which it does in all three pilot settings
   at every epoch. It says nothing about earliness. Report t50, t90 and t90,stable as epoch numbers instead.
5. **Probe limits.** Decoded is one specific linear probe: ℓ1 logistic regression, 64-d features, 2,000
   balanced validation images, standardised. "Not decodable" means not by this probe. A stronger probe or
   more probe data might find more information, especially at CIFAR's ~60% level.
6. **BatchNorm statistics at t ≤ 1** are barely updated (§11 item 4). The early points are flat, so this
   does not change any conclusion here, but they are the least reliable.
7. **The 99% and 100% datasets differ in more than p.** Each (pair, p, seed) builds its own split, so
   Decoded(0) differs between them even at the same initialisation (CIFAR seed 1: 64.0 vs 62.6). Comparisons
   across p should use gains over each run's own epoch 0, as done here.
8. **Novelty is unchecked.** Izmailov et al. (NeurIPS 2022) must be read before any claim that this analysis
   is new (§3).

### 12.6 Proposed next experiments (for approval; nothing launched)

**Measured costs.**
- **GPU training is cheap:** 14.5–17.4 min per run; dense snapshots add seconds and 105 MB.
- **CPU evaluation is the real cost**, far above the §10 estimate. Summed per-snapshot times on 8 cores:
  1.7 h (CIFAR 99%), 3.2 h (Fashion 100%) and 10.9 h (CIFAR 100%).
- Late CIFAR-100% snapshots took 14–17 min each, early ones about 25 s. The liblinear fits on poorly
  separable features converge slowly, and each snapshot runs about 14 fits: tuning, refit, 4 diagnostic
  fixed-C refits and the spurious decoder.

**Reduced evaluation schedule.** Each dense pilot curve was subsampled and its summaries recomputed:

| schedule | points | CIFAR 99%: t50 / t90 / t90,stable | Fashion 100%: t50 / t90 / t90,stable | eval time (CIFAR 99% / Fashion 100% / CIFAR 100%) |
|---|---|---|---|---|
| dense (pilot) | 71 | 60 / 240 / 350 | 18 / 370 / 370 | 1.7 / 3.2 / 10.9 h |
| primary (§5) | 20 | 150 / 300 / 300 | 150 / 400 / 400 | 0.4 / 0.6 / 2.1 h |
| R25 | 25 | 60 / 300 / 300 | 30 / 400 / 400 | 0.6 / 1.0 / 3.7 h |
| **E20**: 0, 1, 5, 10, then every 20 to 500 | 29 | 60 / 240 / 360 | 40 / 380 / 380 | 0.8 / 1.5 / 5.4 h |

- "Primary" misses t50 by 90–130 epochs: it has no point between 50 and 100, and its epoch-100 point is
  an instability dip.
- **E20** reproduces the dense t50 / t90 / t90,stable to within 22 epochs (about one grid step) at about 45% of
  the cost.
- **Recommendation:**
  - keep saving all 71 snapshots (cheap), so that any window can be densified later;
  - evaluate E20;
  - for new runs, compute the spurious decoder and the fixed-C refits only at epochs 0, 100, 250 and 500.
    They were stable and uninformative in the pilot (§12.3, items 3 and 6). Their exact cost share is
    unmeasured, so time one snapshot first.
  - The metrics used in the analysis (Original, Core-Only, Decoded, train) stay exactly as in the pilot.

**Priorities** (GPU = one model per job, as before; CPU = 8-core evaluation jobs, run in parallel):

| prio | experiment | why | runs | GPU | CPU (E20, sum) |
|---|---|---|---|---|---|
| **P0** | Decoder-noise and feature diagnostics on the **existing** pilot snapshots: refit the decoder with ~10 different validation half-splits and bootstrap the test set at ~10 epochs per run; feature norm, effective rank and linear CKA to epoch 0 | puts error bars on every snapshot; tests H2 without training | 0 | 0 | ~2–4 h (new CPU code needed) |
| **P1** | Seeds 2 and 3 of the pilot settings (IDs 4, 8, 9) | minimum for any trajectory claim (t50/t90 spread; CIFAR 100% decline vs flat) | 6 | ~1.6 h | ~15 h (two CIFAR-100% runs ≈ 11 h) |
| **P2** | MNIST-CIFAR 95% (ID 10), 3 seeds | largest gain (+32.7); tests "more minority images ⇒ earlier / larger gain" (H1) against 99% | 3 | ~0.8 h | ~3 h |
| **P3** | MNIST-CIFAR Core-Only (ID 11), 3 seeds: Optimal(t) and its own decoded curve | reference speed of core learning when the core is the only signal; shows whether 99% is slow because of the spurious feature or because car/truck is slow to learn | 3 | ~0.8 h | ~3 h |
| P4 | Ablations, labelled as such and outside the paper's recipe: CIFAR 100% with weight decay 0; CIFAR 99% with constant lr (no cosine) | tests H2 and separates epoch from lr (confound 3) | 2 × 3 | ~1.6 h | ~10 h |
| P5 | MNIST-Fashion 99% / 95% | completes the Fashion row; gains are small (+4.6 to +7.3) and close to noise, so low information per CPU-hour | 6 | ~1.8 h | ~9 h |

- MNIST-MNIST is not proposed: Decoded ends near 99.5% at every p, and the gain is already clear from
  the endpoints.
- **Suggested order:**
  - **P0 first**, because it is CPU-only on data that exists and sets the noise level for everything else;
  - then **P1** (the decision point);
  - then **P2 and P3** together;
  - P4 only if the CIFAR-100% decline replicates in P1 (for weight decay), or if t90 stays late across seeds
    (for constant lr).
- **Total for P1–P3:** about 3.2 GPU-h and about 21 CPU-job-h, with up to 12 evaluation jobs in parallel.

## 13. P0–P3: scope, implementation and costs (approved 2026-12-06; not yet submitted)

P4 (ablations) and P5 (the rest of the Fashion row) are deferred until P1–P3 have been analysed. Everything
below is submitted by one script, `dominoes/dyn_campaign.sh`, and tested locally by `dominoes/test_campaign.py`
(30/30 checks, synthetic data, fake Slurm).

### 13.1 P0: exact scope (CPU only; no training, no new snapshots)

| item | definition |
|---|---|
| runs | the three pilot runs: `dyn_mnist-cifar_p99_seed1`, `dyn_mnist-fashion_p100_seed1`, `dyn_mnist-cifar_p100_seed1` |
| epochs | **P0** = 0, 1, 10, 30, 60, 100, 200, 300, 400, 500 (10 per run). These are in the dense snapshot set, cover the CIFAR-100% early plateau (to 30) and its decline, and include the CIFAR-99% t50 (60) and t90 region |
| snapshots | read from where the pilot wrote them (`snapshot_dir` in each `args.json`, i.e. `$HOME/dominoes_dynamics_snapshots`) |
| reference | the unchanged Figure 2 decoder; `reproduces_stored` checks it against the stored `decoded` result of the same snapshot (exact WGA, C and group accuracies) |
| decoder-fit noise | R = 10 refits of the **whole** decoder procedure (half split, C chosen on the second half, refit on all) on group-stratified bootstrap resamples of the balanced validation set, i.e. the reweighting data. Varying the half split alone only changes the chosen C, whose effect `decoded_by_C` already shows (§12.3, item 6), so the resampling is of the validation set itself |
| evaluation noise | B = 2,000 group-stratified bootstrap resamples of the test set, scoring the reference decoder (95% interval and sd of the WGA) |
| total noise | each of the R refits scored on its own independent test resample |
| feature diagnostics (validation features) | mean L2 norm; effective rank (exp of the spectral entropy of the centred features) and participation ratio; dead dimensions; mean fraction of each dimension's variance explained by the core label y and by the spurious label s (y and s are independent on the balanced validation set); linear CKA to the same run's epoch-0 features |
| weights | L2 norm of all trainable parameters, of the last (64-channel) stage and of the linear head |
| timing | seconds of every liblinear fit, to explain the slow late CIFAR-100% evaluations and plan later costs |
| Figure 2 epoch-500 features (optional) | the same decoder-noise and feature analysis for `logs/dominoes/dom_<pilot setting>_seed{1,2,3}/features.npz`, the features saved by `evaluate.py` on the cluster (not in git), for whichever of the 9 files exist. They give the decoder noise at epoch 500 for 3 independent seeds per setting, and a direct test of whether the 10.8-point fixed-seed gap at CIFAR 100% (§12.1) exceeds the decoder noise |

**What P0 answers:**
- the error bar of every decoded point;
- whether the CIFAR-100% decline (~10 points) and the dips are larger than the decoder noise;
- whether the representation collapses or loses core-label variance while weight norms shrink (H2, §12.4).

**What P0 does not answer:** anything about other seeds' trajectories (that is P1), or about stronger probes.

**Outputs** (in git): `results/dominoes_dynamics/p0/<run>/ep*.json`, `p0_decoder_noise.csv`, `p0_features.csv`,
`p0_diagnostics.{png,pdf}`.

**Jobs.** 2 shards per run × 3 runs, plus 1 job for the `features.npz` files (if any). Each job has 8 CPUs
and 16 GB. The refits run in parallel processes, because each liblinear fit is single-threaded.

### 13.2 P1–P3: what is trained

| part | runs (ID:SEED) | purpose |
|---|---|---|
| P1 | 4:2 4:3, 8:2 8:3, 9:2 9:3 (Fashion 100%, CIFAR 100%, CIFAR 99%; seeds 2, 3) | three seeds per pilot setting, with seed 1 reused |
| P2 | 10:1 10:2 10:3 (CIFAR 95%) | does the gain come earlier or grow larger with more minority images (H1)? |
| P3 | 11:1 11:2 11:3 (CIFAR Core-Only) | Optimal(t) and the Core-Only model's own decoder ("optimal_decoded"): the reference speed of core learning |

**Comparability with the pilot is kept by:**
- the same recipe and code path (`train.py`, unchanged; 500 epochs, cosine schedule, one model per GPU job);
- the same dense snapshot set;
- the same evaluator for the Figure 2 metrics;
- the same environment, which preflight requires to be torch 2.14.0+cu126 and scikit-learn 1.7.2;
- every run, including the pilot, being compared on the same **E20** epochs.

All seeds 1–3 of these settings also have a Figure 2 run, so each `final_check.json` again measures the
run-to-run difference.

### 13.3 Efficiency, resumability, storage, timeouts

**Evaluation schedule: E20** = 0, 1, 5, 10, then every 20 epochs to 500 (29 points).
- It is a subset of the dense snapshots, which are still all saved (105 MB per run), so any window can be
  densified later without retraining.
- On the pilot it reproduces the dense t50/t90/t90,stable within 22 epochs (§12.6).
- `plot_dynamics.py --epochs e20 --out_dir results/dominoes_dynamics/e20` compares all seeds on these
  common epochs. The pilot's E20 points are already evaluated and are reused as they are.

**Diagnostics only where needed** (`--extras_epochs light`): spurious decodability and the fixed-C refits are
computed at epochs 0, 100, 260 and 500 only. They were flat (spurious ≥ 99.4% from epoch 5 on) or within
1–2 points of the selected decoder in the pilot. The Figure 2 metrics are identical with or without them
(tested). A Core-Only run's own decoder is always computed, because it is P3's main curve.

**Parallel CPU shards.** liblinear is single-threaded, so the pilot's 8-CPU evaluation jobs used mostly one
core.
- Each run is now evaluated by 4 shards of 2 CPUs. A shard takes every 4th epoch of E20, so the expensive
  late snapshots are spread evenly.
- Shards are cut from the full schedule, so shards that start at different times never overlap or leave gaps.
  A bug in the first version did exactly that; the test found it.

**Timeouts.** The pilot's evaluations hit their 2-hour limits three times.
- Each shard now gets 4 hours, about 3× its expected time even for CIFAR 100%.
- Every snapshot result is written atomically on its own. A killed job loses at most the snapshot in progress.
- A **finalize** job per run (afterok training, afterany its shards) evaluates whatever a timed-out shard
  left, then runs the final check and writes the curve CSV.
- One **aggregate** job (afterany everything) refreshes all tables and figures, summarises P0, and runs
  `dyn_status.py`. That command lists any incomplete run with the exact command that resumes it.

**Storage.** The class scratch volume was full at the pilot's first submission ("No space left on device"),
so the pilot's snapshots went to `$HOME/dominoes_dynamics_snapshots`.
- The campaign defaults `SNAP_ROOT` to that directory. Preflight writes a 50 MB test file there and requires
  about 150 MB per new run.
- Each training job also stops before training if `SNAP_ROOT` cannot take a 4 MB test write or has less
  than 500 MB free.

**Reuse.**
- Finished training runs are detected (`final_checkpoint.pt`) and not retrained.
- Evaluated snapshots are skipped, and the pilot's E20 points are reused.
- The epoch-0 results must equal the stage-0 baselines (`dyn_pilot_analysis.py` checks this).
- The Figure 2 runs' saved epoch-500 features feed P0.

**Safety.**
- Preflight checks: account and partition access; data; environment versions; storage; the P0 inputs; that
  no `dyn_*` jobs are already queued.
- `DRY_RUN=1` prints every `sbatch` command without submitting.
- Training failures cancel their evaluation jobs (`--kill-on-invalid-dep=yes`).
- Jobs run the checkout's code when they start, so **do not `git pull` in that checkout until every `dyn_*`
  job has ended.**

### 13.4 Estimated costs

The estimates come from the pilot's measured times. Evaluation estimates are upper bounds: they use the
pilot's E20 cost with all diagnostics at every epoch.

| | jobs | GPU time | CPU time (job-hours; ×2 for core-hours, ×8 for P0) | new storage |
|---|---|---|---|---|
| P0 | 6 + 1 if Figure 2 features exist | 0 | about 1.5–3 h (CIFAR 100% dominates; measured by P0 itself) | < 1 MB (git) |
| P1: 6 runs | 6 train, 30 eval | about 1.6 GPU-h | ≤ 2 × (5.4 + 0.8 + 1.5) ≈ 15 h | 0.65 GB snapshots |
| P2: 3 runs | 3 train, 15 eval | about 0.8 GPU-h | about 2.5 h (similar to CIFAR 99%) | 0.3 GB |
| P3: 3 runs | 3 train, 15 eval | about 0.8 GPU-h | 2.5–16 h (unknown; Core-Only decoding has not been timed) | 0.3 GB |
| total | 79–80 jobs (incl. 1 aggregate) | about 3.2 GPU-h | about 22–37 job-h | about 1.3 GB in `$HOME` + about 3 MB in git |

**Wall-clock time**, if the queue runs jobs as they become eligible:
- training takes about 15–20 min per run, with all 12 in parallel if the account allows;
- the slowest evaluation shard (CIFAR 100%) takes about 1.5 h;
- finalize and aggregate take about 10 min;
- so about **2.5–3 h** in total, plus queue waits. If GPU jobs run one at a time, add about 3 h.

## 14. Final results (P0–P3 complete, 3fccc26; analysed 2026-12-07, no new runs)

The full analysis, the answers to the research questions, and the presentation notes are in
`notes/D9_FINAL_RESULTS_AND_PRESENTATION.md`.

Headline numbers: MNIST–CIFAR, 3 seeds, E20 schedule, Decoded WGA %, mean ± sd.

| setting | Decoded(0) → Decoded(500) | gain | t90 |
|---|---|---|---|
| Core-Only | 62.0 → 93.3 | +31.3 ± 3.1 | 13 ± 6 |
| 95% | 58.3 → 89.5 | +31.1 ± 3.9 | 53 ± 12 |
| 99% | 59.9 → 86.8 | +26.9 ± 4.6 | 260 ± 35 |
| 100% | 59.0 → 56.2 | −2.8 ± 7.5 | n/a |

- MNIST–Fashion 100%: +5.0 ± 2.3 (t90 ≈ 373).
- Decoder noise (P0, total sd): 1–3 pp.
- Same-seed reruns agree within 3 pp, except at CIFAR 100% (−10.8, +7.0 and −4.4 pp). There, the core variance fraction has collapsed to about 1e-5, against 0.013 at 99%.
- This resolves §12's 51.2 vs 62.0 discrepancy: it is run-to-run sensitivity, not a pipeline error. All `final_check.json` files show `weights_equal` and `metrics_equal` true.
- The slide figure is drawn by `dominoes/make_slide_figures.py`, with outputs in `results/dominoes_dynamics/slides/`.
