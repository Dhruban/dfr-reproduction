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
