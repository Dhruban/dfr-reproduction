#!/bin/bash
# D9 training-dynamics extension: evaluate the snapshots of ONE run on CPU (no GPU requested).
# Skips snapshots that were already evaluated, so it can be resubmitted after a timeout.
#
#   ID=8 SEED=1 sbatch --account=$ACCOUNT dominoes/dyn_eval.sbatch
#   EVAL_EPOCHS=primary ID=8 SEED=1 sbatch ...   # only the 20 primary epochs (default: all snapshots, 71 with SNAPSHOTS=dense)
#
# Writes results/dominoes_dynamics/<run>/ep*.json, <run>_curve.csv, final_check.json
# (last snapshot vs final_checkpoint.pt: identical weights and identical metrics).
# If the class account cannot use the CPU partition, override it on the command line, e.g.
#   sbatch --partition=gpu --gres=gpu:1 ... (then add DEVICE=cuda); see notes/EXTENSION_D_training_dynamics.md.
#SBATCH --job-name=dyn_eval
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --mail-type=FAIL
#SBATCH --output=slurm_logs/dyn_eval_%j.out
set -euo pipefail

: "${DATA_ROOT:?set DATA_ROOT}"; : "${ID:?set ID (0-11)}"
SEED=${SEED:-1}; EVAL_EPOCHS=${EVAL_EPOCHS:-all}; DEVICE=${DEVICE:-cpu}
SNAP_ROOT=${SNAP_ROOT:-$DATA_ROOT/dominoes_dynamics_snapshots}

module load python3.10-anaconda/2023.03
source ~/dfr_env/bin/activate
cd "$SLURM_SUBMIT_DIR"

PAIRS=(mnist-mnist mnist-fashion mnist-cifar)
TAGS=(p100 p99 p95 coreonly)
run=dyn_${PAIRS[$((ID / 4))]}_${TAGS[$((ID % 4))]}_seed${SEED}

echo "[$(date)] job $SLURM_JOB_ID on $(hostname), $SLURM_CPUS_PER_TASK CPUs; run=$run epochs=$EVAL_EPOCHS device=$DEVICE"
python dominoes/eval_dynamics.py --run_dir "logs/dominoes_dynamics/$run" --data_root "$DATA_ROOT/dominoes_src" \
  --snapshot_dir "$SNAP_ROOT/$run" --out_dir results/dominoes_dynamics --epochs "$EVAL_EPOCHS" \
  --check_final --device "$DEVICE"
python dominoes/plot_dynamics.py --results_dir results/dominoes_dynamics
echo "[$(date)] done $run"
