#!/bin/bash
# D9 stage 0 on CPU (no GPU, no training): validation curves from the 36 Figure 2 reproduction
# logs, and the epoch-0 (random-initialisation) baseline of every reproduction run, rebuilt from
# its seed and evaluated with the same evaluator as the snapshots.  Resumable (skips done runs).
#
#   ACCOUNT=eecs553f26s001_class; sbatch --account=$ACCOUNT dominoes/dyn_stage0.sbatch
#
# Writes results/dominoes_dynamics/stage0/{val_curves.csv,.pdf,.png, epoch0.csv, epoch0/*.json}.
#SBATCH --job-name=dyn_stage0
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --mail-type=FAIL
#SBATCH --output=slurm_logs/dyn_stage0_%j.out
set -euo pipefail
: "${DATA_ROOT:?set DATA_ROOT}"

module load python3.10-anaconda/2023.03
source ~/dfr_env/bin/activate
cd "$SLURM_SUBMIT_DIR"
torch_threads=${SLURM_CPUS_PER_TASK:-8}
echo "[$(date)] job $SLURM_JOB_ID on $(hostname), $torch_threads CPUs"
OMP_NUM_THREADS=$torch_threads python dominoes/dyn_stage0.py --logs --epoch0 --data_root "$DATA_ROOT/dominoes_src" \
  --out_dir results/dominoes_dynamics/stage0
echo "[$(date)] done"
