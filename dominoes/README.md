# Workstream D: Dominoes (the paper's Figure 2)

The paper's Section 4.2 and Figure 2 make the following claim. A ResNet-20 trained on Dominoes images, where a simple spurious top half is strongly correlated with the label, still learns the core bottom half. This holds even when the trained model scores 0% worst-group accuracy. The authors released no code for this experiment, so everything here is written from Section 4.2 and Appendix B.2.

| file | what it does |
|---|---|
| `data.py` | Builds the three Dominoes pairs at any correlation level, the Core-Only variant, and balanced validation and test sets. `--download` fetches MNIST, Fashion-MNIST and CIFAR-10. `--check` prints group counts. `--examples` saves an image grid. |
| `resnet20.py` | Standard CIFAR ResNet-20 (He et al., 2016) with option-A shortcuts. `features()` returns the 64-d penultimate layer. |
| `train.py` | ERM training with the App. B.2 recipe. The data stays on the GPU. Writes a checkpoint every 10 epochs and resumes on rerun. |
| `evaluate.py` | The bars of Figure 2: Original, Core-Only and Decoded (ℓ1 logistic regression) worst-group test accuracy. For a Core-Only model it gives the Optimal bar. |
| `make_figure.py` | Writes `results/dominoes/runs.csv`, `summary.csv` and `figure2_ours.{pdf,png}`, with the paper's row above ours. |
| `paper_figure2.csv` | The paper's numbers, printed on the bars of its Figure 2. |
| `train_dominoes.sbatch` | Slurm job. Trains several models at once on the one GPU, evaluates them and refreshes the figure. |

## Run on Great Lakes

```bash
# once, on a login node (compute nodes have no internet): about 250 MB
export DATA_ROOT=/scratch/<...>/dfr_data
source ~/dfr_env/bin/activate
python dominoes/data.py --data_root $DATA_ROOT/dominoes_src --download --check
python dominoes/data.py --data_root $DATA_ROOT/dominoes_src --pair mnist-fashion --check
python dominoes/data.py --data_root $DATA_ROOT/dominoes_src --pair mnist-cifar --check

mkdir -p slurm_logs
export ACCOUNT=eecs553f26s001_class
# D4 timing: 5 epochs; one model alone, then four models sharing the GPU
EPOCHS=5 IDS="1"       sbatch --account=$ACCOUNT --time=00:30:00 dominoes/train_dominoes.sbatch
EPOCHS=5 IDS="0 1 2 3" sbatch --account=$ACCOUNT --time=00:30:00 dominoes/train_dominoes.sbatch
# D5: MNIST-MNIST at 100/99/95% + the Optimal model, seed 1, 500 epochs
SEED=1 IDS="0 1 2 3" sbatch --account=$ACCOUNT dominoes/train_dominoes.sbatch
# D7: the other pairs
SEED=1 IDS="4 5 6 7"   sbatch --account=$ACCOUNT dominoes/train_dominoes.sbatch   # MNIST-Fashion
SEED=1 IDS="8 9 10 11" sbatch --account=$ACCOUNT dominoes/train_dominoes.sbatch   # MNIST-CIFAR
```

- Submit everything from the repository root.
- If a job is killed at the 8-hour limit, resubmit the same command. Each model resumes from its last checkpoint, and finished models are skipped.
- Timing runs (`EPOCHS` other than 500) are written to `results/dominoes/short/` and never mix with the real results.

## Paper settings and our choices

**Paper settings (App. B.2):**
- randomly initialised ResNet-20
- 500 epochs of SGD, batch size 32, weight decay 1e-3
- learning rate 1e-2 with cosine annealing
- correlation levels 100%, 99% and 95%
- 20% of the training data reserved as a group-balanced validation set
- balanced test groups
- decoding with ℓ1 logistic regression on penultimate features, C ∈ {0.1, 10, 100, 1000}

**Our choices (the paper is silent on these; all listed in `notes/NOTES_D.md` and to go in the report):**
- **C1.** MNIST and Fashion-MNIST are zero-padded from 28 to 32 px and copied to 3 channels. Pixels are in [0, 1] with no normalisation.
- **C2.** Train and validation come from the torchvision train splits, test from the test splits.
- **C3.** The correlation is exact per class: round((1−p)·n) minority images.
- **C4.** The validation set holds 20% of the bottom-image pool, an equal number per group. The train/validation split depends only on the seed, not on p, so all levels and the Optimal model share the same bottom images.
- **C5.** The test set uses the largest balanced subset of each test split.
- **C6.** Top digits are drawn without replacement and reused when the pool runs out.
- **C7.** ResNet-20 uses option-A shortcuts.
- **C8.** SGD momentum is 0.9.
- **C9.** No data augmentation.
- **C10.** The cosine schedule is stepped once per epoch, down to 0, and we use the final checkpoint.
- **C11.** Decoding chooses C on a stratified half of the validation set by worst-group accuracy, then refits on the whole validation set, as in the authors' DFR code. Features are standardised.

The Core-Only model is trained, validated and tested on images whose top half is black. Its worst-group test accuracy is the Optimal bar.

## D9 extension: training dynamics (beyond the paper)

**Question.** Does the network learn the core feature early in training, even while its classifier still relies on the spurious one? The design, checks, costs and open concerns are in `notes/EXTENSION_D_training_dynamics.md`.

**How it works**
- Same recipe as above, with no change to the 500-epoch cosine schedule.
- `train.py --snapshot_epochs dense` keeps 71 weights-only snapshots: 4 inside epoch 1, every epoch to 10, then sparser up to every 10 epochs.
- Each GPU job trains **one** model. A separate **CPU** job evaluates the snapshots with the unchanged Figure 2 evaluator: Original, Core-Only and Decoded worst-group, mean and per-group accuracy, plus Optimal(t) for Core-Only runs.
- All outputs are kept apart from Figure 2: `logs/dominoes_dynamics/`, `results/dominoes_dynamics/`, and snapshots under `$DATA_ROOT/dominoes_dynamics_snapshots/`. Run names start with `dyn_`.

| file | role |
|---|---|
| `dyn_train.sbatch` | one model per GPU job (`ID` 0–11, `SEED`); training and snapshots only |
| `dyn_eval.sbatch` | CPU job: `eval_dynamics.py` (resumable) + `plot_dynamics.py` |
| `dyn_submit.sh` | per ID: training job + CPU eval job that waits for it (`afterok`); skips finished training |
| `eval_dynamics.py` | per-snapshot JSON, `<run>_curve.csv`, `final_check.json` |
| `plot_dynamics.py` | `dynamics_{long,summary,t90}.csv`, `dynamics_wga.{pdf,png}`, `dynamics_groups.{pdf,png}` |
| `dyn_stage0.py` / `dyn_stage0.sbatch` | free validation curves from the reproduction logs; epoch-0 baselines |
| `test_dynamics.py` | local CPU checks (bit-identical trajectory, resume, evaluator agreement) |

### Pilot on Great Lakes: MNIST-Fashion 100%, MNIST-CIFAR 100% and 99%, seed 1 (IDs 4, 8, 9)

MNIST-CIFAR 99% (ID 9) is in the pilot because at 100% the untrained network already decodes about as well as the trained one (see the concerns in `notes/EXTENSION_D_training_dynamics.md`). At 99% the trained model decodes well above that level, so it is the pilot setting where "early core learning" can actually be measured.

Run everything from the repository root on a login node:

```bash
git fetch origin && git checkout dominoes && git pull --ff-only
source ~/dfr_env/bin/activate
export DATA_ROOT=/scratch/<...>/dfr_data ACCOUNT=eecs553f26s001_class
mkdir -p slurm_logs
```

Then:

1. **Check that the class account can use the CPU partition.** The output should list `standard`, or be blank, which means every partition is allowed. If neither, use the GPU fallback under "Recovery" below:

   ```bash
   sacctmgr -n show assoc user=$USER account=$ACCOUNT format=partition%30
   ```

2. **Pilot:** three GPU jobs (one model each, about 15–18 min), each followed by a CPU evaluation job:

   ```bash
   SEED=1 bash dominoes/dyn_submit.sh 4 8 9
   ```

3. **Optional, CPU only:** stage-0 epoch-0 baselines for all 36 reproduction runs:

   ```bash
   sbatch --account=$ACCOUNT dominoes/dyn_stage0.sbatch
   ```

4. **Monitor:**

   ```bash
   squeue -u $USER
   tail -f slurm_logs/dyn_train_*.out
   ```

**After the jobs finish, check:**

```bash
cat results/dominoes_dynamics/dyn_mnist-*_seed1/final_check.json | grep -E '"(weights_equal|metrics_equal|log_identical_to_reproduction|val_wga_abs_diff_max)"'
```

```bash
ls $DATA_ROOT/dominoes_dynamics_snapshots/dyn_mnist-cifar_p100_seed1 | wc -l
```

The second command should print 71.

```bash
column -s, -t results/dominoes_dynamics/dynamics_t90.csv
```

**What to expect:**
- `weights_equal` and `metrics_equal` should be `true`.
- `log_identical_to_reproduction` is `true` only if GPU training is deterministic. Otherwise, read `val_wga_abs_diff_*` and `wga_this_minus_reproduction` as run-to-run variation.

**Then commit:**

```bash
git add logs/dominoes_dynamics results/dominoes_dynamics slurm_logs && git commit -m "D9 pilot: dyn_mnist-fashion_p100, dyn_mnist-cifar_p100, dyn_mnist-cifar_p99 (seed 1)"
```

```bash
git pull --rebase && git push
```

**Recovery:**
- **If a training job hits its 1-hour limit:** rerun the same `dyn_submit.sh` line. Training resumes from its last 10-epoch checkpoint, and evaluation skips snapshots already done.
- **If the CPU partition is not available:** run the evaluation as a sequential step on a GPU node (still one process):

  ```bash
  ID=8 SEED=1 DEVICE=cuda sbatch --account=$ACCOUNT --partition=gpu --gres=gpu:1 dominoes/dyn_eval.sbatch
  ```

### P0–P3 campaign (approved 2026-12-06): one submission

Design, exact P0 scope and costs: `notes/EXTENSION_D_training_dynamics.md` §13. From the repository root on a login node:

```bash
git checkout dominoes && git pull --ff-only
export ACCOUNT=eecs553f26s001_class DATA_ROOT=/scratch/eecs553f26s001_class_root/eecs553f26s001_class/$USER/dfr_data
bash dominoes/dyn_campaign.sh preflight            # must end with READY
DRY_RUN=1 bash dominoes/dyn_campaign.sh all        # optional: print the 79-80 sbatch commands
bash dominoes/dyn_campaign.sh all                  # submit P0 + P1-P3 + aggregation
```

- **Monitor:** `squeue -u $USER` and `python dominoes/dyn_status.py`.
- **Resume after any failure:** `RUNS=<ID:SEED> bash dominoes/dyn_campaign.sh p123`. `dyn_status.py` prints the exact line.
- **Don't `git pull` in this checkout until every `dyn_*` job has ended.**

| file | role |
|---|---|
| `dyn_campaign.sh` | preflight + the whole job graph (train → 4 eval shards → finalize → aggregate; P0 jobs) |
| `dyn_p0.py` / `dyn_p0.sbatch` | P0 decoder-noise and feature diagnostics on existing snapshots / Figure 2 features |
| `dyn_aggregate.sbatch` | all plots, `results/dominoes_dynamics/e20/` (all seeds on common epochs), P0 summary, status |
| `dyn_status.py` | per-run training / snapshot / evaluation / final-check status and resume commands |
| `dyn_schedules.py` | E20, P0 and primary epoch lists; shard assignment |
| `test_campaign.py` | local tests of all of the above (synthetic data, fake Slurm) |

### Larger matrix (after the pilot; not launched)

```bash
SEED=1 bash dominoes/dyn_submit.sh 7 11             # Optimal(t) for the pilot pairs
```

```bash
SEED=1 bash dominoes/dyn_submit.sh 5 6 10           # remaining 99% and 95% runs
```

```bash
for s in 2 3; do SEED=$s bash dominoes/dyn_submit.sh 4 5 6 7 8 9 10 11; done
```

Measured training time is 14–19 min per model, so the 24 Fashion + CIFAR runs take about 6.5 GPU-h.
