# Extension D9 (proposal): when does the network learn the core feature?

**Status: design only.** Nothing here has been implemented or run on Great Lakes. No existing result has been changed. Written 2026-12-03.

**Research question.** Does a network learn robust (core) features early in training, even while its classifier continues to rely on the spurious feature?

**Operational question.** Along a single 500-epoch run that uses exactly the reproduction's recipe, how do these four quantities change with the epoch t?

| quantity | definition |
|---|---|
| **Original(t)** | worst-group test accuracy of the snapshot's own classifier on Original test images |
| **Core-Only(t)** | worst-group test accuracy of the snapshot's own classifier on test images with the top half blacked out |
| **Decoded(t)** | worst-group test accuracy of an ℓ1 logistic regression fit on the snapshot's 64-d penultimate features of the group-balanced validation set (DFR, our "Decoded" bar) |
| **Optimal(t)** | worst-group test accuracy of the Core-Only-trained model's snapshot at the same epoch, on Core-Only test images |

**Caveat.** The three-seed reproduction, and any later script changes such as the one-model-per-job Slurm script, are **not on GitHub**. `origin/dominoes` still ends at commit `5a8f00e` (2026-12-01). This analysis therefore uses the pushed code. Points marked **[check against cluster copy]** must be re-checked once the latest `dominoes/` and `logs/dominoes/` are pushed.

---

## 1. What the existing code does

### `dominoes/train.py` (training)
- The data is built once per run. Batches are sliced from GPU-resident uint8 tensors.
- SGD with momentum 0.9 and weight decay 1e-3.
- `CosineAnnealingLR(T_max=epochs)`, stepped once per epoch. With 500 epochs the learning rate used during epoch e is 0.01 · (1 + cos(π(e−1)/500)) / 2:

  | epoch | 1 | 100 | 250 | 400 | 450 | 500 |
  |---|---|---|---|---|---|---|
  | learning rate | 1.0e-2 | 9.1e-3 | 5.0e-3 | 9.7e-4 | 2.6e-4 | ≈1e-7 |

- **Data RNG.** The data comes from private generators seeded by `seed` (`data.py`; the train/val split does not depend on p).
- **Init and shuffle RNG.** `torch.manual_seed(seed)` runs before `ResNet20()` is built on the CPU. Shuffling uses its own generator, `Generator().manual_seed(seed)`.
- **Validation log.** At epoch 1 and every 10 epochs, `log.txt` records the train loss and accuracy and the **validation** worst-group, mean and per-group accuracy of the model's own classifier on Original images.

### Checkpointing in `train.py`
- `checkpoint.pt` is written every `--ckpt_every`=10 epochs via `torch.save(... + ".tmp")` + `os.replace`. **It is overwritten each time.** It holds the model, optimiser, scheduler and both RNG states, about 2.2 MB.
- `final_checkpoint.pt` is written once at epoch 500.
- **Nothing else is kept.** At the end of a run, `checkpoint.pt` and `final_checkpoint.pt` both hold the epoch-500 state.

### `dominoes/evaluate.py` (evaluation)
- **Original and Core-Only** use `score(...)` on the test split, giving per-group, worst-group and mean accuracy.
- **Decoded** (`decode(...)`):
  - features from `model.features()`, the 64-d globally pooled output of the last stage;
  - group-stratified half split of the validation set (`np.random.default_rng(seed)`);
  - `StandardScaler` fit on the first half;
  - ℓ1 logistic regression (liblinear) for each C ∈ {0.1, 10, 100, 1000};
  - the C with the best worst-group accuracy on the second half is kept, then refit on the whole standardised validation set and scored on test.
- **Optimal** is a `--variant coreonly` run, so its "Original" score is already Core-Only.
- **Features** (`features.npz`): validation and test features of the **final** model only. No train features, no intermediate epochs.

### `dominoes/train_dominoes.sbatch` (pushed version)
- Runs several models **concurrently** on one GPU.
- This is the behaviour Great Lakes rejected. The cluster workaround (one model per job) is not pushed **[check against cluster copy]**.
- Nothing in this proposal uses concurrency.

## 2. Which intermediate checkpoints exist

| artefact | kept? | contents at end of run |
|---|---|---|
| `logs/dominoes/<run>/checkpoint.pt` | periodic, **overwritten** every 10 epochs | epoch 500 |
| `logs/dominoes/<run>/final_checkpoint.pt` | written once | epoch 500 |
| historical weights at epochs < 500 | **none** | — |
| `features.npz` | final model only | epoch-500 val/test features |
| `log.txt` | **append-only history** | Original-image validation accuracy at epochs 1, 10, 20, …, 500 |
| `results/dominoes/short/*_ep5_*` (timing runs) | final model only | trained with `T_max=5`, a different schedule (see §3) |

**Conclusion.** No historical checkpoints survive, so the weight trajectory cannot be recovered from the existing runs.

## 3. What can be reused without retraining

| reusable | what it gives | limits |
|---|---|---|
| **`log.txt` of every reproduction run** | Original(t) on the *validation* set, plus train loss and accuracy, at epochs 1, 10, 20, …, 500 for all pairs × p × 3 seeds, at no cost | Validation, not test. Own classifier only: no Core-Only, Decoded or Optimal. Epoch 1 then every 10, so nothing between 1 and 10. **[check that the cluster copy still logs this, and push `logs/dominoes/`]** |
| **Epoch 0 (random initialisation)** | exact epoch-0 weights for every run, on CPU, with no GPU | `torch.manual_seed(seed)` → data building (private generators only) → `ResNet20()` on the CPU, so the init is a pure function of the seed (verified on CPU: identical weights with and without building the data first). The pilot should confirm this by comparing the reconstructed init with the rerun's saved epoch-0 snapshot. |
| **Epoch-500 checkpoints and `features.npz`** | the endpoint of each curve, and a consistency check for the reruns | The reruns will not be bit-identical (see §6, C9). |
| 5-epoch timing runs | nothing | Trained with `CosineAnnealingLR(T_max=5)`: a short-schedule model, which requirement 7 rules out. |

**Retraining is required for 0 < t < 500.** It reuses the exact recipe, seeds and data, and only adds weight snapshots.

## 4. Does the paper already study this?

**No.** The paper reports features **only for the final model** of each run. The related parts are:

- **§4.2 / Figure 2 (Dominoes):** Original, Core-Only, Decoded and Optimal for the **epoch-500** model only. Our proposal plots the same four bars as functions of t.
- **App. B.2, "transfer from simple to complex features":**
  - A model trained on the *top half only*, decoded on Dominoes, reaches 92.5% (MNIST-MNIST), 92.1% (Fashion) and 61.4% (CIFAR).
  - This is the paper's only control for "features not learned from the core feature", and it shows that decodability is not zero without core learning.
  - Our epoch-0 (random-feature) point is a cheaper control in the same spirit, and should be reported next to it.
- **App. C.1, Table 6:** DFR with feature extractors trained from scratch vs ImageNet-pretrained, and pretrained without fine-tuning. This is about feature quality as a function of *how* the extractor was trained, not *when* in training.
- **App. C.1, Table 8:** robustness of DFR to base-model hyper-parameters (learning rate, weight decay, batch size, augmentation) on Waterbirds/CelebA.
  - These are again final models only.
  - The paper states that DFR "does not require early stopping", but never measures DFR at intermediate checkpoints.
- **Related work cited by the paper:** SGD dynamics and simplicity bias (Shah et al. 2020; Pezeshki et al. 2021; Nagarajan et al. 2020). Not cited for this question, but relevant: methods such as JTT (Liu et al. 2021) rely on spurious features being fit early.

**What is new in our extension:**
1. Same models and recipe; the axis is training time.
2. Features are probed along one fixed schedule.
3. The probe is DFR's own last-layer retraining.
4. The three Dominoes difficulty levels separate "spurious learned first" from "core learned later or never".

I have not checked whether the authors' follow-up work (Izmailov et al., NeurIPS 2022, *On Feature Learning in the Presence of Spurious Correlations*) contains an epoch-wise analysis. **Read it before claiming novelty in the report.**

## 5. Proposed experiment

**Runs**
- Same `pair`, `corr`, `variant`, `seed` (1–3), data splits, ResNet-20, optimiser, learning-rate schedule (`T_max=500`), batch size and weight decay as the reproduction.
- The only change is that weights-only snapshots (`model.state_dict()`, 1.11 MB measured) are written at chosen points.
- The snapshot is written after `sched.step()` at the end of the epoch, so "epoch t" means the model after t full epochs, matching `final_checkpoint.pt` at t = 500.
- Snapshot saving uses no RNG and does not touch model state, so the training trajectory is unchanged apart from GPU non-determinism (C9).
- One model per Slurm job, no concurrent CUDA processes.

**Measurements per snapshot.** These are the existing `evaluate.py` functions, imported unchanged:
1. Original(t), Core-Only(t): worst-group, mean and per-group test accuracy.
2. Decoded(t): `decode()` with the same C grid, the same val half split (seed), the same scaler and the same refit. C is re-selected at every snapshot, exactly as for the final model. The chosen C is recorded.
3. For Core-Only-variant runs: Optimal(t).
4. **Secondary** (cheap, recommended):
   - train per-group accuracy, to see when minority examples are memorised;
   - **spurious decodability**: the same `decode()` with the top digit s as the target, to see whether the spurious feature stays linearly present;
   - the norm of the classifier's weight on the decoded core direction (optional).

**References on every plot**
- Decoded at t = 0 (random features).
- The paper's Figure 2 bar (final).
- Our reproduction's epoch-500 mean ± std.
- The App. B.2 transfer number.

### Recommended epochs (change to item 6)
The proposed set {0, 1, 5, 10, 20, 50, 100, 200, 300, 400, 500} is a good backbone. I recommend:

- **Add sub-epoch points inside epoch 1** (at ¼ and ½ of an epoch, i.e. about 62/125 steps on MNIST-CIFAR and about 76/153 on MNIST-MNIST).
  - In the local smoke test (Mac, not a result), a 2-epoch MNIST-MNIST p = 1.00 model already decoded at 87.9%, and a 3-epoch p = 0.99 model at 98.2%.
  - If core features appear, it happens in the first epoch or two, and the backbone has only t = 0 and t = 1 there.
- **Add 2 and 3**, the same reason.
- **Add 150 and 250**, so the middle of the cosine schedule (where the learning rate halves) is sampled more evenly.
- **Add 450**, because the learning rate falls from 9.7e-4 to about 0 over 400 → 500, which is when late memorisation of the few minority images (40–50 per class at p = 0.99) would show up in Original(t).
- **Save more snapshots than you evaluate.** Save every epoch 0–10 and every 10th epoch 10–500, plus the two sub-epoch points: 63 snapshots, about 70 MB per run. Evaluate the primary list first. A snapshot not saved during the run is lost for good; one saved but not evaluated costs nothing.

**Primary evaluation list (18 points):** 0, ¼, ½, 1, 2, 3, 5, 10, 20, 50, 100, 150, 200, 250, 300, 400, 450, 500.
The x-axis is symlog in epochs. A second axis shows the learning rate.

### Which runs, in what order
| stage | runs | purpose |
|---|---|---|
| **0 (no GPU)** | parse `log.txt` of all 36 reproduction runs; compute Decoded(0) and Original/Core-Only(0) from the reconstructed initial weights | free first evidence: does validation Original(t) stay low while the run goes on? Random-feature baseline for every pair and seed |
| **1 pilot** | MNIST-CIFAR, p = 0.99, seed 1 (1 job) | check snapshots, timing, the epoch-500 match with the reproduction (C9) and exact epoch-0 reconstruction |
| **2 core** | MNIST-CIFAR and MNIST-Fashion × {p100, p99, p95, coreonly} × seeds 1–3 (24 jobs, including the pilot) | the two pairs where the paper's Original and Decoded differ most (CIFAR 99%: 0 vs 81; Fashion 99%: 72 vs 94) and dynamics are slower |
| **3 optional** | MNIST-MNIST × 4 × 3 (12 jobs) | the easiest pair; likely saturates within epoch 1, and the random-feature baseline is already 86% |

### Pre-registered analysis
Write these down before seeing the curves:

- **Headline quantity.** Normalised core gain G(t) = (Decoded(t) − Decoded(0)) / (Decoded(500) − Decoded(0)).
- **t₉₀** = the first evaluated epoch with G(t) ≥ 0.9.
- **The answer is "yes" for a (pair, p)** if, at t₉₀, Original(t₉₀) ≤ Decoded(t₉₀) − 20 points (or Original stays near 0 for p = 1.00) in all three seeds.
- **Report per (pair, p):**
  - t₉₀;
  - Decoded − Original at each t;
  - the epoch at which Original(t) first reaches within 5 points of Original(500).
- No snapshot is chosen by test accuracy. Every evaluated epoch is reported.
- Uncertainty: mean ± std over 3 seeds. A worst-group accuracy on 500 test images per group has a binomial SE of about 1.3 points at 90% and about 2.2 points at 70%.

## 6. Confounders and how to handle them

| | confounder | handling |
|---|---|---|
| C1 | **Random features are already decodable.** A randomly initialised ResNet-20 (seed 1) gives Decoded = **85.7%** on MNIST-MNIST and **52.4%** on MNIST-CIFAR at p = 0.99 (measured locally, CPU, `decode()` unchanged). High Decoded(t) early is not by itself evidence of learning. | Always report Decoded(0) and the normalised gain G(t). Compare with the paper's App. B.2 transfer numbers. Optionally add a raw-pixel logistic-regression baseline (CPU, minutes). |
| C2 | **Time and learning rate are confounded.** Early snapshots are taken at a high learning rate and are not converged models. | This is inherent and wanted (requirement 7). State it, and plot the learning rate on a second axis. Never compare against short-schedule models. |
| C3 | **BatchNorm running statistics lag.** At t ≤ 1 the running mean and variance have had few updates (momentum 0.1), so eval-mode features at t = 0 use mean 0 and variance 1. | Report as-is (it is the model as it would be deployed). Sensitivity check on the pilot only: recompute BN statistics on the training data before probing, and report the difference. |
| C4 | **Core-Only is out of distribution.** A black top half can push predictions toward one class (the paper says so in §4.2), especially early. | Report per-group and mean accuracy next to worst-group. Interpret Core-Only(t) together with Decoded(t). |
| C5 | **C is re-tuned per snapshot.** Decoded(t) mixes feature quality with C selection on 1,220 validation images. | Keep it, since that is the reproduction's method. Also log the WGA for every C on the val half (`tune_wga` is already stored) to show the curve is not driven by C jumps. |
| C6 | **Minority memorisation late in training** (p = 0.99/0.95) can raise Original(t) late without new core features. | Record train per-group accuracy per snapshot. |
| C7 | **Decoding reuses the validation set**, the same 20% split as the reproduction. | No change: it is the reproduction's DFR data. The test set is never used for any choice. |
| C8 | **Noise in worst-group accuracy** (a minimum over 4 groups of about 500 images). | Use 3 seeds, show per-seed lines faintly, and use the thresholds pre-registered above. |
| C9 | **The reruns are not bit-identical to the reproduction.** `cudnn.benchmark=True` and GPU kernels are non-deterministic, so the rerun's epoch-500 model will differ slightly from the reproduction's, even with the same seed and data. | Treat the reruns as new replicates. Report the rerun's epoch 500 against the reproduction's epoch 500 (they should agree within the seed spread). Do **not** switch on deterministic kernels: that changes the code path relative to the reproduction. |
| C10 | **Data loading at snapshot points.** Writing snapshots must not alter training. | `torch.save(model.state_dict())` uses no RNG. A unit test on CPU (deterministic) will check that weights after k epochs are identical with and without snapshotting. |

## 7. Cost estimates

**Measured on the Mac:**
- weights-only snapshot: **1.11 MB** (269,202 parameters plus BN buffers);
- full resume checkpoint: 2.2 MB;
- evaluation of one snapshot on the **Mac CPU**: about 35 s (forward passes on test, Core-Only test, train and val ≈ 31–34 s, plus decode ≈ 2 s).

**Estimated (V100 not measured by me):**

| item | per run | stage 2 (24 runs) | all 36 runs |
|---|---|---|---|
| training, 500 epochs, one model per job | T_run = the reproduction's own `walltime.txt` (fill in); my estimate 25–50 min | 24 × T_run ≈ 10–20 GPU-h | 15–30 GPU-h |
| extra training time from snapshots | 63 × about 10 ms ≈ negligible | negligible | negligible |
| evaluating 18 snapshots | GPU: about 1–2 min appended to the same job; or CPU: about 10–15 min | GPU about 0.5–1 h, or CPU about 4–6 h | GPU about 1 h, or CPU about 6–9 h |
| snapshot storage, scratch (63 per run) | 70 MB | 1.7 GB | 2.5 GB |
| storage, 11-point minimum only | 13 MB | 0.3 GB | 0.5 GB |
| saved features, optional (val+test 64-d, 18 points) | about 20 MB | 0.5 GB | 0.7 GB |
| git (CSV/JSON only) | about 30 KB | < 1 MB | < 1 MB |

- Replace "25–50 min" with the measured `walltime.txt` of the three-seed runs before planning. MNIST-CIFAR has 8,000 training images, Fashion 9,600 and MNIST 9,774, so epoch time scales roughly with these.
- Evaluation can run on the CPU partition, which spends no GPU budget and cannot collide with the one-CUDA-process restriction. Or it can run sequentially in the same GPU job after training ends.

## 8. Implementation plan (not started)

1. **Prerequisite:** push the cluster versions of `dominoes/`, `logs/dominoes/` and `results/dominoes/` (three-seed reproduction) so that this work builds on them.
2. **`train.py`:** add an opt-in `--snapshot_epochs` (comma list or `dense`) and `--snapshot_fracs` (for example `0.25,0.5`).
   - Snapshots are written to `<out_dir>/snapshots/ep{t}.pt`.
   - Default off, so the reproduction's behaviour and outputs are unchanged.
   - On resume, existing snapshots are kept and re-trained epochs overwrite their own snapshots.
3. **CPU unit test** (`dominoes/test_snapshots.py`):
   - 3 epochs with and without snapshots give identical weights;
   - the reconstructed epoch-0 weights equal the saved epoch-0 snapshot;
   - the `ep500` snapshot equals `final_checkpoint.pt`.
4. **`evaluate.py`:** refactor the body of `main()` into `evaluate_model(model, data, targs)` with **no change in computation**, and re-run it on one existing epoch-500 checkpoint to confirm byte-identical JSON. Add the optional spurious-decoding target.
5. **`dominoes/train_dynamics.sbatch`:** one model per job (`ID` = 0–11, `SEED`), copying the cluster's working one-model-per-job script. Outputs go to `logs/dominoes_dynamics/<run>/` and `results/dominoes_dynamics/`, so existing results are never touched.
6. **`dominoes/eval_dynamics.py`:** loop over the snapshots of a run and write `results/dominoes_dynamics/<run>_curve.csv`. Runs on CPU or after training in the same job.
7. **`dominoes/plot_dynamics.py`:**
   - a grid of pair × p, with lines for Original, Core-Only, Decoded, Optimal(t) and spurious-decodability;
   - reference lines for Decoded(0), the reproduction's epoch 500 and the paper's bars;
   - a learning-rate twin axis;
   - mean ± std over seeds;
   - plus a t₉₀ table.
8. **Stage 0 script** (`dominoes/logcurves.py`): parse the existing `log.txt` files and compute the epoch-0 baselines on CPU.
9. Then stage 1 pilot, stage 2 and the optional stage 3, each logged in `notes/NOTES_D.md`.
