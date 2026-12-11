#!/bin/bash
# D9 training-dynamics extension: train ONE Dominoes model (one CUDA process, one GPU) with the
# reproduction's exact 500-epoch recipe and cosine schedule, keeping weights-only snapshots.
# No evaluation here: snapshots are evaluated on CPU by dyn_eval.sbatch (submit both with
# dominoes/dyn_submit.sh).
#
#   ID  pair           model                 run name
#   0-3   mnist-mnist   p100, p99, p95, Core-Only (Optimal)   dyn_mnist-mnist_<tag>_seed<SEED>
#   4-7   mnist-fashion same order
#   8-11  mnist-cifar   same order
#
#   export DATA_ROOT=/scratch/<...>/dfr_data           # contains dominoes_src/
#   ID=8 SEED=1 sbatch --account=$ACCOUNT dominoes/dyn_train.sbatch
#
# Snapshots go to $SNAP_ROOT/<run>/ (default $DATA_ROOT/dominoes_dynamics_snapshots; dyn_campaign.sh uses
# $HOME/dominoes_dynamics_snapshots because the class scratch volume filled up during the pilot;
# measured 105 MB per run with SNAPSHOTS=dense); logs and resume checkpoints to logs/dominoes_dynamics/<run>/.
# The job stops before training if SNAP_ROOT cannot take a test write or has < MIN_FREE_MB (default 500) free.
# Resubmitting the same command resumes from the last 10-epoch checkpoint; a finished run exits at once.
# Measured reproduction runtime of the same training without snapshots: 14-19 min per model on a V100.
#SBATCH --job-name=dyn_train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --mail-type=FAIL
#SBATCH --output=slurm_logs/dyn_train_%j.out
set -euo pipefail

: "${DATA_ROOT:?set DATA_ROOT}"; : "${ID:?set ID (0-11)}"
SEED=${SEED:-1}; SNAPSHOTS=${SNAPSHOTS:-dense}
SNAP_ROOT=${SNAP_ROOT:-$DATA_ROOT/dominoes_dynamics_snapshots}
DFR_ENV=${DFR_ENV:-$HOME/dfr_env}; MIN_FREE_MB=${MIN_FREE_MB:-500}

module load python3.10-anaconda/2023.03
source "$DFR_ENV/bin/activate"
cd "$SLURM_SUBMIT_DIR"

PAIRS=(mnist-mnist mnist-fashion mnist-cifar)
TAGS=(p100 p99 p95 coreonly)
CORRS=(1.00 0.99 0.95 0.95)   # identical to train_dominoes.sbatch
pair=${PAIRS[$((ID / 4))]}; tag=${TAGS[$((ID % 4))]}; corr=${CORRS[$((ID % 4))]}
variant=original; [ "$tag" = coreonly ] && variant=coreonly
run=dyn_${pair}_${tag}_seed${SEED}
out=logs/dominoes_dynamics/$run
mkdir -p "$out" "$SNAP_ROOT/$run"
# storage guard (the pilot's first submission failed with "No space left on device" on scratch)
free_mb=$(df -Pm "$SNAP_ROOT" | awk 'NR == 2 {print $4}')
if ! dd if=/dev/zero of="$SNAP_ROOT/$run/.write_test" bs=1048576 count=4 2>/dev/null || [ "${free_mb:-0}" -lt "$MIN_FREE_MB" ]; then
  rm -f "$SNAP_ROOT/$run/.write_test"
  echo "ERROR: $SNAP_ROOT is not writable or has only ${free_mb:-?} MB free (need $MIN_FREE_MB); set SNAP_ROOT elsewhere"; exit 1
fi
rm -f "$SNAP_ROOT/$run/.write_test"

echo "[$(date)] job $SLURM_JOB_ID on $(hostname), GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "run=$run pair=$pair corr=$corr variant=$variant seed=$SEED snapshots=$SNAPSHOTS -> $SNAP_ROOT/$run"
python dominoes/train.py --data_root "$DATA_ROOT/dominoes_src" --pair "$pair" --corr "$corr" --variant "$variant" \
  --seed "$SEED" --epochs 500 --out_dir "$out" \
  --snapshot_epochs "$SNAPSHOTS" --snapshot_dir "$SNAP_ROOT/$run" 2>&1 | tee -a "$out/stdout.txt"
echo "[$(date)] snapshots: $(ls "$SNAP_ROOT/$run" | grep -c '\.pt$') files, $(du -sh "$SNAP_ROOT/$run" | cut -f1)"
