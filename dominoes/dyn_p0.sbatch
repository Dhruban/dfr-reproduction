#!/bin/bash
# D9 P0: decoder-noise and feature diagnostics on existing snapshots (CPU only; dominoes/dyn_p0.py).
#   MODE=snap RUN=dyn_mnist-cifar_p100_seed1 SHARD=0/2 sbatch --account=$ACCOUNT dominoes/dyn_p0.sbatch
#   MODE=npz  NPZ="logs/dominoes/dom_mnist-cifar_p100_seed1/features.npz ..." sbatch ... dominoes/dyn_p0.sbatch
#   MODE=summary sbatch ... dominoes/dyn_p0.sbatch
# Resumable: finished (run, epoch) results are skipped, so a timed-out job can simply be resubmitted.
#SBATCH --job-name=dyn_p0
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --mail-type=FAIL
#SBATCH --output=slurm_logs/dyn_p0_%j.out
set -euo pipefail
MODE=${MODE:-snap}; SHARD=${SHARD:-}
DFR_ENV=${DFR_ENV:-$HOME/dfr_env}
if [ -z "${D9_LOCAL_TEST:-}" ]; then
  module load python3.10-anaconda/2023.03
  source "$DFR_ENV/bin/activate"
fi
cd "${SLURM_SUBMIT_DIR:-.}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1   # parallelism = joblib processes
W=${SLURM_CPUS_PER_TASK:-4}
echo "[$(date)] job ${SLURM_JOB_ID:-local} on $(hostname), $W CPUs; mode=$MODE run=${RUN:-} shard=${SHARD:-all}"
case "$MODE" in
  snap)
    : "${DATA_ROOT:?set DATA_ROOT}"; : "${RUN:?set RUN}"
    python dominoes/dyn_p0.py --run_dir "logs/dominoes_dynamics/$RUN" --data_root "$DATA_ROOT/dominoes_src" \
      ${P0_SNAP_ROOT:+--snapshot_dir "$P0_SNAP_ROOT/$RUN"} --out_dir results/dominoes_dynamics/p0 --workers "$W" \
      ${SHARD:+--shard "$SHARD"} ;;
  npz)
    : "${NPZ:?set NPZ}"
    for f in $NPZ; do python dominoes/dyn_p0.py --features_npz "$f" --out_dir results/dominoes_dynamics/p0 --workers "$W"; done ;;
  summary)
    python dominoes/dyn_p0.py --summarize --out_dir results/dominoes_dynamics/p0 ;;
  *) echo "unknown MODE=$MODE"; exit 1 ;;
esac
echo "[$(date)] done"
