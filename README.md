# Reproducing *Last Layer Re-Training is Sufficient for Robustness to Spurious Correlations*

Kirichenko, Izmailov & Wilson, ICLR 2023 ([arXiv:2204.02937](https://arxiv.org/abs/2204.02937); authors' code: [PolinaKirichenko/deep_feature_reweighting](https://github.com/PolinaKirichenko/deep_feature_reweighting), commit in `environment/authors_repo_commit.txt`).

EECS 553 (Fall 2026, University of Michigan) reproducibility project. Team: Himanish Kolli, Dhruba Nandi and Raj Tiller.

The paper's method, Deep Feature Reweighting (DFR), keeps the feature extractor of a network trained by ERM and retrains only its last layer, as an ℓ1-regularised logistic regression on a small group-balanced set.

## The three parts

| dataset | what is reproduced | where the code is | where the results are |
|---|---|---|---|
| **Waterbirds** (Dhruba Nandi) | Table 1, and the Waterbirds column of Table 2 / Table 9 | the numbered scripts in the repository root | `results/table1`, `results/table9`, `results/beyond`, `results/ablations_draw`, `results/ablations` |
| **CelebA** (Himanish Kolli) | the CelebA column of Table 2 / Table 9 | `celeba/` | `results/celeba`, `results/beyond_celeba` |
| **Dominoes** (Raj Tiller) | Figure 2 | `dominoes/` (with its own [README](dominoes/README.md)) | `results/dominoes`, `results/dominoes_dynamics` |

What comes from the authors and what is ours:

- **Waterbirds.** Every network is trained with the authors' unmodified `train_classifier.py`, and every DFR number in Table 2 / 9 comes from their unmodified `dfr_evaluate_spurious.py`. Our scripts add what their repository does not have: data preparation aligned with the public Waterbirds release, cluster job scripts, a two-test-set evaluator, table builders and the analyses beyond the paper.
- **CelebA.** Networks are trained with `celeba/celeba_train.py`, the authors' training loop with a full-state checkpoint after every epoch so that a run can continue across the 8-hour job limit. DFR numbers come from the authors' unmodified `dfr_evaluate_spurious.py`, run through `celeba/celeba_dfr.py`, a wrapper that fixes the random seed and then executes their script file as it is.
- **Dominoes.** The authors released no code for this experiment. The data construction, the ResNet-20, the training and the DFR evaluation in `dominoes/` are written from Section 4.2 and Appendix B.2 of the paper.

Beyond the paper:

- **Waterbirds and CelebA:** DFR_Tr^Val as a function of the size of the group-labelled validation set, with the paper's ℓ1 penalty and with ℓ2.
- **Waterbirds:** other linear classifiers as the last layer in place of ℓ1 logistic regression.
- **Dominoes:** DFR evaluated at saved checkpoints during training (how early the core feature becomes decodable).

## Repository layout

```
Waterbirds (repository root)
00_download_data.sh             Waterbirds tarball (if reachable), CUB-200-2011 + masks, Places365 (4 categories)
00b_waterbirds_from_hf.py       rebuild the standard Waterbirds folder from the Hugging Face mirror; verifies group counts
wb_compose.py                   compositing helpers ported from group_DRO/dataset_scripts/dataset_utils.py
01_make_fg_only.py              FG-Only images (bird on grey 150), aligned 1:1 with the public release
02_make_balanced.py             Balanced (50%) training set: minimal random background flips (paper, App. B.1)
03_train_table1.sbatch          Table 1 models (App. B.1 recipe), one Slurm array task per row; evaluates each when done
04_eval_table1.py               per-group / worst-group / mean accuracy of a checkpoint on both test sets; embedding cache
05_make_table.py                Table 1 side by side with the paper (LaTeX + CSV), averaged over the seeds present
06_train_dfr_table9.sbatch      Table 9 base models (App. C recipe) + authors' DFR script + evaluation + table
07_make_table9.py               Table 2 / 9 Waterbirds column side by side with the paper, averaged over the seeds present
08_size_sweep.py                validation-set size sweep on one base model (CPU only, uses the cached embeddings)
09_last_layer_ablations.py      last-layer analyses on all base models (CPU only): size sweep, other classifiers,
09_last_layer_ablations.sbatch    number of refits (paper Table 10), fixed-C sensitivity
10_fig_classifiers_slide.py     the classifier figure used in the report and slides (plots five rows of the 09 summary)
PIPELINE.md                     file-by-file notes on the Waterbirds pipeline and its run order

Other datasets
celeba/                         CelebA: environment, data download and verification, training, DFR, job submission, table
dominoes/                       Dominoes: data, ResNet-20, training, evaluation, figures, training-dynamics experiment; README.md
notes/                          working notes for CelebA (NOTES_C.md) and Dominoes (NOTES_D.md and two more)

Outputs
results/table1, table9          Waterbirds: per-seed result JSONs, DFR pickles, tables (.csv/.tex/.json)
results/beyond                  Waterbirds size sweep: size_sweep_all.* (five base models), size_sweep.* (base model seed 1)
results/ablations_draw          Waterbirds last-layer analyses used in the report; classifiers_slide.* is the report figure
results/ablations               the same analyses with the other feature standardisation (see Fidelity notes)
results/celeba, beyond_celeba   CelebA: per-seed DFR results and table; size sweep per seed and over five seeds
results/dominoes                Dominoes: per-run JSONs, runs.csv, summary.csv, figure2_ours.*
results/dominoes_dynamics       Dominoes training dynamics: per-checkpoint curves, summaries, figures
results/example_tiles.*         example Waterbirds images by group (figure and the list of images shown)
logs/                           one folder per training run: log.txt, args.json, command.sh, walltime.txt
slurm_logs/                     Slurm job logs
environment/                    pip freeze, library versions, authors' repo commit
```

Checkpoints (`*.pt`) and embedding caches (`*.npz`) are not in git because of their size. The job scripts regenerate them.

## How to reproduce

Tested on the U-M Great Lakes cluster (V100 nodes, account limit of one GPU at a time). Python 3.10, `torch 2.14.0+cu126`, `torchvision 0.29.0`. The CUDA 12.6 build is required on V100s; exact versions are in `environment/requirements_lock.txt`.

### Waterbirds

```bash
# environment
python -m venv ~/dfr_env && source ~/dfr_env/bin/activate
pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cu126
pip install scikit-learn pandas tensorboard tqdm pillow huggingface_hub pyarrow matplotlib
git clone https://github.com/PolinaKirichenko/deep_feature_reweighting ~/deep_feature_reweighting
export REPO=~/deep_feature_reweighting DATA_ROOT=/scratch/<...>/dfr_data ACCOUNT=<slurm account>

# data (login node; compute nodes have no outbound access on Great Lakes)
bash 00_download_data.sh $DATA_ROOT large          # CUB + full-resolution Places; Waterbirds tarball if nlp.stanford.edu is up
python -c "from huggingface_hub import snapshot_download; snapshot_download('grodino/waterbirds', repo_type='dataset', local_dir='$DATA_ROOT/hf_waterbirds')"
python 00b_waterbirds_from_hf.py --hf_dir $DATA_ROOT/hf_waterbirds --out_dir $DATA_ROOT/waterbirds --cub_dir $DATA_ROOT/CUB_200_2011
python 01_make_fg_only.py --wb_dir $DATA_ROOT/waterbirds --cub_dir $DATA_ROOT/CUB_200_2011 --out_dir $DATA_ROOT/waterbirds_fg --workers 8
python 02_make_balanced.py --wb_dir $DATA_ROOT/waterbirds --cub_dir $DATA_ROOT/CUB_200_2011 --places_dir $DATA_ROOT/places/data_large --out_dir $DATA_ROOT/waterbirds_balanced_hires --seed 0
# only for the 256-px Balanced ablation (array index 2 below)
bash 00_download_data.sh $DATA_ROOT small
python 02_make_balanced.py --wb_dir $DATA_ROOT/waterbirds --cub_dir $DATA_ROOT/CUB_200_2011 --places_dir $DATA_ROOT/places/data_256 --out_dir $DATA_ROOT/waterbirds_balanced --seed 0

mkdir -p slurm_logs
for S in 1 2 3 4 5; do
  # Table 1: array index 0 = Original 95%, 1 = Original 100%, 2 = Balanced with 256-px Places (ablation), 3 = FG-Only, 4 = Balanced (full-res)
  SEED=$S sbatch --account=$ACCOUNT --array=0-4 03_train_table1.sbatch
  # Table 2 / 9: task 0 = standard base model, task 1 = base model trained without the minority groups
  SEED=$S sbatch --account=$ACCOUNT 06_train_dfr_table9.sbatch
done

# beyond the paper (CPU only; needs the embeddings that the Table 9 jobs cache)
sbatch --account=$ACCOUNT 09_last_layer_ablations.sbatch                             # results/ablations/ and results/beyond/size_sweep_all.*
ARGS="--standardise draw" sbatch --account=$ACCOUNT 09_last_layer_ablations.sbatch   # results/ablations_draw/
python 10_fig_classifiers_slide.py                                                   # results/ablations_draw/classifiers_slide.*
```

Each job rewrites its table when it finishes, and the table scripts average all seeds present. Run every `sbatch` from the repository root (the job scripts locate `logs/` and `results/` through `$SLURM_SUBMIT_DIR`).

### CelebA

The steps and their options are documented at the top of each script in `celeba/`. In order: `celeba_env.sh` (sourced in every session), `celeba_setup_env.sh` (environment and the authors' repository), `celeba_get_data.sh` and `celeba_verify.py` (data), `celeba_preflight.py` (checks before submitting), `celeba_submit.sh base basenm` with `SEED` set (training chain and DFR for one seed) and `celeba_make_table.py` (the table). The scripts were moved into `celeba/` when the branches were merged, and the paths in their headers still refer to the earlier layout.

### Dominoes

See [`dominoes/README.md`](dominoes/README.md).

## Results

Accuracies are test accuracies in %. "Worst" is the lowest accuracy over the four groups; "mean" weights the group accuracies by their training-set proportions, as the paper does. Ours is mean ± standard deviation over seeds unless stated otherwise.

### Waterbirds

**Table 1** (worst-group accuracy on the Original test set / on the FG-Only test set):

| training data | paper (one run) | ours (5 seeds) |
|---|---|---|
| Balanced (50%), full-resolution Places backgrounds | 91.9 / 94.7 | 89.1 ± 1.4 / 90.2 ± 1.4 |
| Balanced (50%), 256-px Places backgrounds (our ablation) | — | 87.5 ± 2.9 / 90.4 ± 4.3 |
| Original (95%) | 73.8 / 93.7 | 70.5 ± 6.6 / 93.1 ± 0.9 |
| Original (100%) | 38.4 / 94.0 | 36.4 ± 2.0 / 91.9 ± 1.6 |
| FG-Only | 75.2 / 95.5 | 69.4 ± 11.1 / 93.3 ± 1.2 |

**Table 2 / Table 9, Waterbirds** (worst / mean):

| method | paper (5 runs) | ours (5 seeds) |
|---|---|---|
| Base (ERM) | 74.9 ± 2.4 / 98.1 ± 0.1 | 72.9 ± 3.9 / 98.1 ± 0.1 |
| DFR_Tr^Tr | 90.2 ± 0.8 / 97.0 ± 0.3 | 90.4 ± 1.1 / 96.8 ± 0.6 |
| DFR_Tr^Val | 92.9 ± 0.2 / 94.2 ± 0.4 | 92.8 ± 0.4 / 94.3 ± 1.0 |
| Base (ERM), trained without minority groups | 31.9 ± 3.6 / 96.0 ± 0.2 | 30.4 ± 3.8 / 96.0 ± 0.1 |
| DFR_Tr-NM^Tr | 89.9 ± 0.6 / 94.3 ± 0.5 | 89.6 ± 0.8 / 93.6 ± 1.3 |
| DFR_Tr-NM^Tr, class weights not tuned (our ablation) | — | 88.4 ± 1.4 / 92.7 ± 0.6 |

**Validation-set size sweep** (beyond the paper). DFR_Tr^Val on validation sets shrunk to *n* images per minority group with the group proportions kept; worst-group accuracy, mean ± standard deviation over 5 base models × 10 random shrinkages. The ERM base models score 72.9.

| n per minority group (images available) | 5 (46) | 10 (90) | 20 (180) | 35 (316) | 50 (451) | 75 (676) | 100 (901) | 133 (1199) |
|---|---|---|---|---|---|---|---|---|
| ℓ1 (the paper's penalty) | 85.9 ± 4.1 | 88.2 ± 2.1 | 89.8 ± 1.8 | 90.7 ± 1.1 | 91.0 ± 1.3 | 91.8 ± 0.9 | 92.0 ± 0.7 | 92.6 ± 0.5 |
| ℓ2 | 87.1 ± 3.7 | 89.0 ± 1.8 | 91.1 ± 1.1 | 91.1 ± 1.4 | 92.5 ± 0.8 | 92.7 ± 0.7 | 93.1 ± 0.5 | 93.3 ± 0.4 |

Files: `results/beyond/size_sweep_all_summary.csv` (with mean accuracy), figure `results/beyond/size_sweep_all.pdf`.

**Other last-layer classifiers** (beyond the paper). DFR_Tr^Val with the last layer replaced by another linear classifier, under the same tuning protocol; mean ± standard deviation over 5 base models × 10 repetitions. These numbers come from our re-implementation of the DFR_Tr^Val procedure in `09_last_layer_ablations.py`, not from the authors' script.

| last-layer classifier | worst-group / mean test accuracy (%) |
|---|---|
| ℓ1 logistic regression (DFR, the paper's method) | 92.7 ± 0.5 / 95.5 ± 0.7 |
| ℓ2 logistic regression | 93.1 ± 0.4 / 94.9 ± 0.8 |
| linear SVM, ℓ2 penalty | 93.1 ± 0.4 / 95.0 ± 1.0 |
| linear SVM, ℓ1 penalty | 92.7 ± 0.7 / 95.3 ± 0.9 |
| regularised LDA | 92.8 ± 0.4 / 96.1 ± 0.4 |

Files: `results/ablations_draw/ablations_summary.csv` (all ten classifiers, the number-of-refits ablation and the fixed-C runs), figure `results/ablations_draw/classifiers_slide.pdf`.

### CelebA

**Table 2 / Table 9, CelebA** (worst / mean):

| method | paper (5 runs) | ours (5 seeds) |
|---|---|---|
| Base (ERM) | 46.9 ± 2.8 / 95.3 ± 0.0 | 42.2 ± 2.9 / 95.2 ± 0.0 |
| DFR_Tr^Tr | 80.7 ± 2.4 / 90.6 ± 0.7 | 81.3 ± 1.6 / 90.1 ± 0.8 |
| DFR_Tr^Val | 88.3 ± 1.1 / 91.3 ± 0.3 | 88.3 ± 0.7 / 91.1 ± 0.3 |
| Base (ERM), trained without the minority group | 21.7 ± 3.2 / 95.2 ± 0.1 | 21.7 ± 4.7 / 95.2 ± 0.2 |
| DFR_Tr-NM^Tr | 89.0 ± 1.1 / 91.6 ± 0.4 | 88.4 ± 1.7 / 91.4 ± 0.9 |
| DFR_Tr-NM^Tr, class weights not tuned (our ablation) | — | 88.3 ± 2.2 / 91.6 ± 0.6 |

**Validation-set size sweep** (beyond the paper). As for Waterbirds; worst-group accuracy, mean ± standard deviation over the 5 base models.

| n per minority group (images available) | 5 (545) | 10 (1092) | 20 (2183) | 35 (3821) | 50 (5459) | 75 (8186) | 100 (10916) | 182 (19867) |
|---|---|---|---|---|---|---|---|---|
| ℓ1 (the paper's penalty) | 81.9 ± 0.8 | 85.6 ± 0.7 | 86.1 ± 0.6 | 86.0 ± 1.0 | 87.4 ± 0.6 | 87.9 ± 0.7 | 88.2 ± 0.7 | 88.6 ± 1.0 |
| ℓ2 | 83.9 ± 1.0 | 85.7 ± 0.7 | 85.3 ± 0.9 | 87.4 ± 0.5 | 87.4 ± 0.8 | 87.9 ± 0.4 | 88.3 ± 0.5 | 89.1 ± 0.8 |

Files: `results/celeba/table9_celeba.csv`, `results/beyond_celeba/size_sweep_5seeds_summary.csv`.

### Dominoes

**Figure 2** (worst-group accuracy; ours is mean ± standard deviation over 3 seeds, the paper's value read from its figure is in parentheses). Original and Core-Only are the trained model evaluated on the original test images and on test images whose spurious half is blacked out, Decoded is DFR on that model's features, and Optimal is a model trained on core-only data.

| pair | spurious correlation | Original | Core-Only | Decoded | Optimal |
|---|---|---|---|---|---|
| MNIST-MNIST | 100% | 0.0 ± 0.0 (0) | 0.0 ± 0.0 (0) | 99.6 ± 0.3 (99) | 99.7 ± 0.1 (100) |
| MNIST-MNIST | 99% | 99.1 ± 0.5 (99) | 99.3 ± 0.4 (99) | 99.3 ± 0.4 (99) | 99.7 ± 0.1 (100) |
| MNIST-MNIST | 95% | 99.5 ± 0.4 (99) | 99.7 ± 0.1 (100) | 99.5 ± 0.4 (99) | 99.7 ± 0.1 (100) |
| MNIST-Fashion | 100% | 0.0 ± 0.0 (0) | 0.0 ± 0.0 (0) | 92.9 ± 1.4 (90) | 95.9 ± 0.8 (97) |
| MNIST-Fashion | 99% | 57.1 ± 7.7 (72) | 56.9 ± 31.5 (78) | 93.1 ± 0.7 (94) | 95.9 ± 0.8 (97) |
| MNIST-Fashion | 95% | 84.7 ± 1.6 (83) | 93.4 ± 1.6 (92) | 94.9 ± 0.8 (95) | 95.9 ± 0.8 (97) |
| MNIST-CIFAR | 100% | 0.0 ± 0.0 (0) | 0.0 ± 0.0 (0) | 58.9 ± 3.9 (62) | 93.2 ± 0.4 (90) |
| MNIST-CIFAR | 99% | 0.1 ± 0.1 (0) | 0.2 ± 0.3 (62) | 86.8 ± 0.9 (81) | 93.2 ± 0.4 (90) |
| MNIST-CIFAR | 95% | 55.5 ± 3.4 (82) | 62.7 ± 11.7 (85) | 91.1 ± 0.2 (90) | 93.2 ± 0.4 (90) |

Files: `results/dominoes/summary.csv`, figure `results/dominoes/figure2_ours.pdf`. The training-dynamics results are in `results/dominoes_dynamics/` (`dynamics_summary.csv`, `dynamics_t90.csv`, figures).

## Compute and time

All networks were trained on one NVIDIA V100 at a time.

- **Waterbirds.** Table 1 models: 13–21 min each (50 epochs, 25 runs). Table 9 base models: 27–33 min each (100 epochs, 10 runs), except one run that took 145 min; the authors' DFR script adds 0–3 min. The two `09` jobs took about 10 and 8 min on 8 CPUs. Per-run wall-clock times are in `logs/table1/*/walltime.txt` and `logs/table9/*/walltime.txt`.
- **CelebA and Dominoes.** Per-run logs are in `logs/` and `slurm_logs/`; `logs/dominoes*/*/walltime.txt` has the Dominoes times.
- The report gives the per-epoch times and the total for all three datasets (about 95 GPU-hours).

## Fidelity notes

- **Waterbirds data.** The public Waterbirds release (Sagawa et al., 2020), obtained from the Hugging Face mirror `grodino/waterbirds` because `nlp.stanford.edu` was unreachable; all 12 split/label/background group counts were verified against the official release. For Table 1 the authors regenerated Waterbirds themselves (App. B.1), which the group_DRO README states does not reproduce the released dataset. Their regenerated set is not public, so FG-Only and Balanced are derived here from the public release following App. B.1.
- **Balanced set.** Built as described in App. B.1 (1,657 landbirds land→water, 500 waterbirds water→land), once with the full-resolution Places release and once with the 256-px release. Both are in the Table 1 results above.
- **Code vs paper text.** The authors' DFR script averages 20 refits for DFR_Tr^Val (paper: 10) and standardises the final DFR_Tr^Val fit with training-set statistics (paper: reweighting data). `09_last_layer_ablations.py` can do either (`--standardise train|draw`): `results/ablations/` is the run with training-set statistics and `results/ablations_draw/` the run with the statistics of each balanced draw. The classifier figure in the report comes from `results/ablations_draw/`, and the size sweep also standardises on each draw.
- **Mean accuracy.** Computed by weighting group accuracies by their training-set proportions, as the paper states. The authors' script prints the plain average, which we do not report.
- **Class weights for DFR_Tr-NM^Tr.** The paper describes class-weight tuning for DFR_Tr^Tr only, and the authors' README leaves the flag optional for the NM model. We run both. The table rows use tuning; the rows without it are marked as our ablation.
- **Software.** torch 2.14 / CUDA 12.6 / V100, 2026. The authors do not pin versions (repository dated April 2022, notebooks run with Python 3.8.5).
- **Notes folder.** The files in `notes/` are working notes written during the project; some status lines in them predate the final results.

## Use of generative AI

Anthropic's Claude wrote most of our job scripts, assisted in debugging, and helped with adapting the authors' code when necessary; we ran every job on the cluster ourselves and checked the reported numbers against the result files. The use of generative AI across the whole project is described in the "Use of Gen AI" section of the report.
