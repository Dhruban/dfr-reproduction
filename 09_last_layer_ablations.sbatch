#!/bin/bash
# Last-layer analyses on the cached features: paper Table 10 and three results beyond the paper.
# CPU only (no GPU).  Uses every results/table9/base_seed<N>_embeddings.npz that exists.
#
#   cd ~/dfr-reproduction
#   sbatch --account=eecs553f26s001_class 09_last_layer_ablations.sbatch
#
# Optional: ARGS="--reps 20" sbatch ...   (extra arguments for 09_last_layer_ablations.py)
#SBATCH --job-name=dfr_ablations
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=slurm_logs/ablations_%j.out
set -euo pipefail

module load python3.10-anaconda/2023.03
source ~/dfr_env/bin/activate

cd "$SLURM_SUBMIT_DIR"
echo "[$(date)] start on $(hostname) with $SLURM_CPUS_PER_TASK CPUs"
python 09_last_layer_ablations.py --jobs "$SLURM_CPUS_PER_TASK" ${ARGS:-}
echo "[$(date)] done"
