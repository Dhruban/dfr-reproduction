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
