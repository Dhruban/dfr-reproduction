# Notes: workstream D (Dominoes, paper's Figure 2)

Owner: Raj. Branch: `dominoes`. The report's "easy / difficult / compute / Gen AI" sections are written from this file.

## Paper source
- Section 4.2, Figure 2, Appendix B.2 (Figure 4 shows example images).
- The paper's numbers are printed on the bars of Figure 2 and copied into `dominoes/paper_figure2.csv`.

**What the paper does not say** (missing details for the report):
- image size, padding and channels
- normalisation
- SGD momentum
- data augmentation
- split sizes, and whether validation and test are separate from the 20% reweighting split
- how C is selected for decoding, and feature standardisation
- the ResNet-20 shortcut type
- the number of seeds and any error bars for Figure 2

**One inconsistency in the paper:**
- Section 4.2 says decoding uses the "final convolutional layer"; App. B.2 says the "penultimate layer". After global average pooling in ResNet-20 these are the same 64-d vector, and that is what we use.

**One value worth watching:**
- Figure 2 shows MNIST-CIFAR at 99% with 0% Original but 62% Core-Only worst-group accuracy. We should compare against this when our numbers arrive.

## Our choices
C1 to C11 are listed in `dominoes/README.md` and in the docstrings of `data.py`, `train.py` and `evaluate.py`.

## Log

### 2026-12-01: code written and smoke-tested locally (not on Great Lakes)
**What was done**
- Wrote `dominoes/{data,resnet20,train,evaluate,make_figure}.py` and `train_dominoes.sbatch` with Claude (Claude Code, Opus 5.5).

**Data check, seed 1** (measured; output of `python dominoes/data.py --check`). Group counts are [y0_s0, y0_s1, y1_s0, y1_s1]:

| pair | train p=1.00 | train p=0.99 | train p=0.95 | val | test |
|---|---|---|---|---|---|
| MNIST-MNIST | [5045, 0, 0, 4729] | [4995, 50, 47, 4682] | [4793, 252, 236, 4493] | 610 per group | 504 per group |
| MNIST-Fashion | 4800 / 0 / 0 / 4800 | 4752 / 48 / 48 / 4752 | 4560 / 240 / 240 / 4560 | 600 per group | 500 per group |
| MNIST-CIFAR | 4000 / 0 / 0 / 4000 | 3960 / 40 / 40 / 3960 | 3800 / 200 / 200 / 3800 | 500 per group | 500 per group |

- The empirical correlation equals p to 4 decimals.
- The Core-Only top half is all zeros.
- The example grids `results/dominoes/examples_*.png` were checked by eye. Every group shows the right top digit and bottom class, and the images match the paper's Figure 4.

**Smoke tests on a MacBook (Apple MPS GPU)** (measured, not representative of the V100):
- About 9 to 11 s/epoch for one model on about 9.8k MNIST-MNIST training images.
- Two runs with the same seed give identical epochs.
- A run killed after its epoch-2 checkpoint resumed at epoch 2 and continued the cosine schedule correctly. This caught one bug, now fixed: the RNG state was loaded onto the GPU.
- The ℓ1 logistic regression is sparse: 5 of 64 coefficients non-zero at C = 0.01.
- Under scikit-learn 1.9 the code uses `l1_ratio=1`. Great Lakes has 1.7.2, so it uses `penalty="l1"` there.
- 2-epoch MNIST-MNIST p = 1.00 model (not a result, only a sanity check): Original 0.4%, Core-Only 0.0%, Decoded 87.9% worst-group. This already shows the qualitative effect of Figure 2.

**Next steps**
- D1/D2 on Great Lakes: environment and `--download --check`.
- D4 timing job, then D5.

**GPU-time estimate for D5** (an estimate, not measured on V100):
- 500 epochs is about 153k steps per model.
- If a V100 does about 4 to 6 s/epoch, that is 35 to 50 min per model alone.
- Four models share one GPU in a single job. The D4 timing job replaces this estimate.

### 2026-12-03: design of extension D9 (training dynamics), no runs
- Wrote `notes/EXTENSION_D_training_dynamics.md`: does the network learn core features early while its classifier still uses the spurious feature?
- **No historical checkpoints exist.** `checkpoint.pt` is overwritten every 10 epochs, and only epoch 500 survives, so intermediate epochs need reruns with weight snapshots. Free data that already exists: the validation curves in `log.txt` (epoch 1, then every 10) and the exact epoch-0 initial weights, which can be rebuilt on CPU from the seed.
- **Measured locally (Mac CPU, seed 1, p = 0.99):** an untrained ResNet-20 already gives Decoded = 85.7% (MNIST-MNIST) and 52.4% (MNIST-CIFAR). The extension must report gains relative to epoch 0.
- The three-seed results and the one-model-per-job script are not on GitHub yet; they need pushing before implementation.

### 2026-12-03: D9 implementation (training dynamics), tested locally, not run on Great Lakes

**Reproduction audit** (commit `d4eb920`):
- 36 of 36 runs complete: 500 epochs, the paper's settings, seeds 1–3, no resumes, all on a V100.
- 3 seeds for every setting in `runs.csv` and `summary.csv`.
- Measured training time per model: MNIST-CIFAR 14.2–15.2 min; Fashion 17.0–18.4 min; MNIST 17.2–18.7 min. Total 603.6 GPU-min.
- The only failures were in the 5-epoch timing job: four models on one GPU gave `CUDA-capable device(s) is/are busy or unavailable`. One CUDA process per GPU job is the rule from now on.

**Code**
- `train.py` has opt-in `--snapshot_epochs`/`--snapshot_dir`. With the flags off, the reproduction path is unchanged.
- `evaluate.py` was refactored into `evaluate_model()` (byte-identical output).
- New files:
  - `eval_dynamics.py`, `plot_dynamics.py`, `dyn_stage0.py`
  - `dyn_train.sbatch` (one model per GPU job), `dyn_eval.sbatch` (CPU), `dyn_stage0.sbatch` (CPU), `dyn_submit.sh`
  - `test_dynamics.py`
- Outputs: `logs/dominoes_dynamics/`, `results/dominoes_dynamics/`, and snapshots under `$DATA_ROOT/dominoes_dynamics_snapshots/`.

**Stage 0 (logs only, committed)**
- `results/dominoes_dynamics/stage0/val_curves.*`.
- At p = 1.00, Original validation WGA is about 0 at every logged epoch.
- At 99% and 95%, MNIST-Fashion and MNIST-CIFAR rise slowly over hundreds of epochs, and the change between logged epochs (10 apart) reaches 50–90 points.

**Provisional local epoch-0 check** (not committed; local torch 2.15 / sklearn 1.9). Decoded(0) on the pilot runs is 62.6% (MNIST-CIFAR p100) and 86.8% (MNIST-Fashion p100). That is about the same as the reproduction's trained Decoded(500): 58.9 ± 3.9 and 92.9 ± 1.4.

**Pre-registration additions** (made before any D9 result): t₉₀,stable, and the peak gain with its epoch.

**Local verification** (`dominoes/test_dynamics.py`, CPU, MNIST-CIFAR p = 1.00, seed 1, 2-epoch runs; run twice). The second run passed **16 of 16** checks:
- **Snapshots don't change training.** Weights, optimiser state and RNG states are bit-identical with and without snapshots.
- **Snapshots are exact.** The last snapshot equals `final_checkpoint.pt`, and the epoch-0 snapshot equals the weights rebuilt from the seed.
- **Resume is exact.** A run killed after its first checkpoint and resumed ends bit-identical to the uninterrupted run, with identical snapshots.
- **The refactor changed nothing.** The refactored `evaluate.py` writes a JSON byte-identical to the previous version.
- **The evaluators agree.** `eval_dynamics.py` gives exactly the metrics of `evaluate.py` on the same checkpoint (`final_check`: weights and metrics equal).
- **Finished work is skipped.** A rerun skips all evaluated snapshots, and the plots are written.

The first run failed one check, a bug in the check itself: at p = 1.00 the empty training groups give NaN, and NaN != NaN. The comparison now uses canonical JSON.

**Job scripts.** `dyn_train.sbatch` and `dyn_eval.sbatch` ran end to end locally with cluster stand-ins (2 epochs). A second training submission exited as already finished, and `final_check` gave weights and metrics equal. `dyn_submit.sh`, dry-run with a fake `sbatch`, submits a GPU job, then a CPU job with `--dependency=afterok:<id>` per ID, and rejects IDs outside 0–11.

**Local evaluation cost.** 33–49 s per snapshot on 4 threads when the machine was otherwise idle; up to 12 min when it was heavily loaded (load average about 20).

### 2026-12-03: pilot scope
- MNIST-CIFAR 99% (ID 9) added to the pilot, so the pilot is IDs 4, 8 and 9, seed 1, about 48 GPU-min. Reason: at p = 1.00 the untrained network already decodes about as well as the trained one, so the 100% runs alone cannot show early core learning.

## 2026-12-05: D9 plotting fix for incomplete matrices

The pilot's combined plot failed with `ValueError: cannot convert float NaN to integer` in
`plot_dynamics.py`. The 2 × 2 grid (Fashion/CIFAR × 100%/99%) has no Fashion-99% run, so the seed count was the
`max()` of an empty selection (NaN), and `NaN or 0` is still NaN. Fixes in `dominoes/plot_dynamics.py`:
- **Seed counts and coverage** now come from the runs themselves (`coverage()`). Panels never run say "not
  run (D9)"; partly evaluated settings are labelled "evaluated to epoch X so far".
- **`t90_table`** reads missing metrics as NaN instead of raising `KeyError`; the old code crashed whenever
  Original was missing at the last epoch.
- **Partly evaluated runs** (last epoch < `--final_epoch`, default 500) get `complete=False`, their evaluated
  range and a note, but no t90 or criterion. The old code silently computed G(t) against the last evaluated
  epoch: a run evaluated to epoch 90 got t90 = 60. New columns: `first_epoch`, `complete`.
- **Smaller fixes:** the x-axis is guarded when only epoch 0 exists; figures are skipped, not crashed, when
  only Core-Only runs exist; the seed label moved above each panel so it no longer covers the curves.
- **Unchanged:** for a complete matrix the summary CSV is byte-identical and every existing t90 column
  equals the old output (`dominoes/test_plot_dynamics.py`, 17/17).

No results, training code, evaluation or Figure 2 files changed; no jobs launched. When the remaining
CIFAR-100% evaluation (job 364927) finishes, `dyn_eval.sbatch` reruns `plot_dynamics.py`; a manual
`python dominoes/plot_dynamics.py --results_dir results/dominoes_dynamics` also works at any time.

## 2026-12-06: D9 pilot analysis (preliminary, one seed per setting)

Full write-up: `notes/EXTENSION_D_training_dynamics.md` §12. Numbers: `python dominoes/dyn_pilot_analysis.py`.

- **Pilot complete.** IDs 4, 8, 9 (seed 1) each have 71/71 snapshots evaluated. Epoch 0 equals the seed
  reconstruction and stage 0, and epoch 500 equals `final_checkpoint.pt` (weights and metrics).
- **Fixed-seed spread.** The MNIST-CIFAR 100% rerun matches the Figure 2 run of the same seed in every
  classifier metric, but decodes 10.8 pp lower (51.2 vs 62.0). At p = 1.00, Decoded varies by about 10 pp
  between GPU reruns of the same seed.
- **3-seed endpoints (no new runs):**
  - Random-init features already give ~59% (CIFAR) and ~88% (Fashion, MNIST) Decoded.
  - Gains over epoch 0: CIFAR 95/99% +32.7 / +26.9; MNIST-MNIST +11–12; Fashion +4.6–7.3.
  - CIFAR 100%: −0.1 ± 4.6. No net core learning; the paper's 62% bar equals an untrained network.
- **Pilot trajectories:**
  - CIFAR 99% and Fashion 100%: core decodability rises while Original WGA stays ≤ 5% throughout.
  - The rise is gradual and late (CIFAR 99%: t50 = 60, t90 = 240, t90,stable = 350), so "early" learning is
    not supported.
  - CIFAR 100%: Decoded falls ~63 → ~53 within the run, at every C and in mean accuracy, mostly in the car
    class. Across seeds the endpoint gain straddles zero, so the decline itself is not established.
- **Hypotheses:**
  - H1: no gradient towards the core at p = 1.00;
  - H2: weight decay erodes unused features;
  - H3: features shared with the MNIST digit (MNIST > Fashion > CIFAR at p = 1.00);
  - H4: noise.
- **Evaluation cost.** Evaluation, not training, dominates: 1.7 / 3.2 / 10.9 CPU-job-h for the three pilot
  runs. Evaluating every 20 epochs (29 points, E20) reproduces the dense t50/t90 within 22 epochs at about
  45% of the cost; the 20-point "primary" schedule does not.
- **Proposed (not launched):**
  - P0: decoder-noise and feature diagnostics on the existing snapshots (CPU);
  - P1: seeds 2–3 of the pilot;
  - P2: CIFAR 95%;
  - P3: CIFAR Core-Only;
  - P4: weight-decay and constant-lr ablations, only if warranted;
  - P5: the rest of the Fashion row.
  - P1–P3 total about 3.2 GPU-h and about 21 CPU-job-h.
- **Still open:** the novelty check against Izmailov et al. (NeurIPS 2022).

## 2026-12-06: P0–P3 implementation (approved; tested locally, not submitted)

Details: `notes/EXTENSION_D_training_dynamics.md` §13. P4 and P5 are deferred until P1–P3 are analysed.

- **P0** (`dominoes/dyn_p0.py`, `dyn_p0.sbatch`). Runs on the three pilot runs × 10 epochs (0, 1, 10, 30, 60,
  100, 200, 300, 400, 500), plus the Figure 2 epoch-500 `features.npz` files where they exist:
  - decoder-fit noise: 10 refits on validation-set bootstraps;
  - test-set bootstrap noise (B = 2,000), and the two combined;
  - feature diagnostics: norm, effective rank, dead dimensions, core/spurious variance fractions, CKA to epoch 0;
  - weight norms and liblinear fit times.
  - Its reference decoder is proven equal to `evaluate.decode`.
- **P1–P3** (`dominoes/dyn_campaign.sh`). 12 new training runs: P1 = IDs 4, 8, 9 with seeds 2–3; P2 = ID 10;
  P3 = ID 11, with seeds 1–3 each. Same recipe and dense snapshots as the pilot. Evaluation:
  - the E20 epochs (29);
  - diagnostics only at epochs 0, 100, 260 and 500;
  - 4 parallel 2-CPU shards per run, then a finalize job (leftovers, final check, curve), then one
    aggregate job (plots, `e20/` comparison, P0 summary, `dyn_status.py`).
- **Fixes and additions:**
  - **Shard bug** (found by the new tests before any use): shards are cut from the full schedule, not
    from what is still pending.
  - `plot_dynamics.py` has `--epochs`/`--out_dir`; its t90 table adds `variant`, `t50` and Core-Only rows.
    The other output is unchanged on the pilot (curve, summary and long CSVs byte-identical; 17/17 old tests).
  - `eval_dynamics.py` has `--extras_epochs`, `--shard`, `--no_curve`, `eval_seconds` and atomic curve writes.
  - The training job checks for free storage before training; the default snapshot directory is
    `$HOME/dominoes_dynamics_snapshots`, because scratch was full at the pilot.
  - New status tool: `dominoes/dyn_status.py`.
- **Tests:** `dominoes/test_campaign.py` 30/30 (synthetic data, fake Slurm); `test_plot_dynamics.py` 17/17.
  `test_dynamics.py` was not rerun: the local datasets were deleted, and the code it covers (`train.py`,
  `evaluate.py`) is unchanged.
- **Estimated cost:** about 3.2 GPU-h, about 22–37 CPU job-hours, about 1.3 GB in `$HOME`; about 2.5–3 h of
  wall-clock time plus queue waits.

## 2026-12-07: D9 final analysis and slides

- All 15 dynamics runs and P0 are complete (3fccc26).
- Final analysis: `notes/D9_FINAL_RESULTS_AND_PRESENTATION.md`; summary in EXTENSION_D §14.
- New script `dominoes/make_slide_figures.py` draws the multi-seed dynamics figure (a text-free SVG plus pinned labels for the Slides deck) from the E20 CSVs.
- Slides 2–3 of the Dominoes Slides artifact were updated with the multi-seed results. Slide 1's visible content is unchanged.
- No experiments were run, and existing results were not modified.
