#!/bin/bash
# D9 training-dynamics extension: evaluate the snapshots of ONE run on CPU (no GPU requested).
# Skips snapshots that were already evaluated, so it can be resubmitted after a timeout, and several
# copies can run in parallel on disjoint shards of the same run.
#
#   ID=8 SEED=1 sbatch --account=$ACCOUNT dominoes/dyn_eval.sbatch              # pilot behaviour (defaults)
#   EVAL_EPOCHS=primary ID=8 SEED=1 sbatch ...   # only the 20 primary epochs (default: all snapshots, 71 with SNAPSHOTS=dense)
#
# P1-P3 (dominoes/dyn_campaign.sh submits these; notes/EXTENSION_D_training_dynamics.md §13):
#   EVAL_EPOCHS=e20 EVAL_EXTRAS=light SHARD=k/n FINAL=0 PLOT=0   one shard: evaluate only, no final check/plots
#   EVAL_EPOCHS=e20 EVAL_EXTRAS=light FINAL=1 PLOT=0             finalize: evaluate whatever the shards left
#                                                                 (e.g. after a timeout), final check, curve CSV
# Settings (environment):
#   EVAL_EPOCHS  all | primary | e20 | comma list          (default all)
#   EVAL_EXTRAS  all | light | none: where the diagnostics spurious_decoded / decoded_by_C are computed
#                (default all = pilot; light = epochs 0, 100, 260, 500); the Figure 2 metrics are unaffected
#   SHARD        k/n (default: none = every pending snapshot)
#   FINAL        1 = --check_final and write <run>_curve.csv (default 1); 0 = shard mode (neither)
#   PLOT         1 = refresh results/dominoes_dynamics plots afterwards (default 1)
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
EVAL_EXTRAS=${EVAL_EXTRAS:-all}; SHARD=${SHARD:-}; FINAL=${FINAL:-1}; PLOT=${PLOT:-1}
SNAP_ROOT=${SNAP_ROOT:-$DATA_ROOT/dominoes_dynamics_snapshots}
DFR_ENV=${DFR_ENV:-$HOME/dfr_env}

if [ -z "${D9_LOCAL_TEST:-}" ]; then
  module load python3.10-anaconda/2023.03
  source "$DFR_ENV/bin/activate"
fi
cd "${SLURM_SUBMIT_DIR:-.}"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-2}

PAIRS=(mnist-mnist mnist-fashion mnist-cifar)
TAGS=(p100 p99 p95 coreonly)
run=dyn_${PAIRS[$((ID / 4))]}_${TAGS[$((ID % 4))]}_seed${SEED}
extra=(--extras_epochs "$EVAL_EXTRAS")
[ -n "$SHARD" ] && extra+=(--shard "$SHARD")
if [ "$FINAL" = 1 ]; then extra+=(--check_final); else extra+=(--no_curve); fi

echo "[$(date)] job ${SLURM_JOB_ID:-local} on $(hostname), ${SLURM_CPUS_PER_TASK:-?} CPUs; run=$run epochs=$EVAL_EPOCHS" \
     "extras=$EVAL_EXTRAS shard=${SHARD:-all} final=$FINAL device=$DEVICE snapshots=$SNAP_ROOT/$run"
python dominoes/eval_dynamics.py --run_dir "logs/dominoes_dynamics/$run" --data_root "$DATA_ROOT/dominoes_src" \
  --snapshot_dir "$SNAP_ROOT/$run" --out_dir results/dominoes_dynamics --epochs "$EVAL_EPOCHS" \
  --device "$DEVICE" "${extra[@]}"
if [ "$PLOT" = 1 ]; then
  python dominoes/plot_dynamics.py --results_dir results/dominoes_dynamics
fi
echo "[$(date)] done $run${SHARD:+ shard $SHARD}"
