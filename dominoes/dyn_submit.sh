#!/bin/bash
# Submit the D9 training-dynamics jobs for a list of model IDs: for each ID one GPU training job
# (dyn_train.sbatch, one model, one CUDA process) and one CPU evaluation job that starts only
# after that training job succeeded (--dependency=afterok).  Already finished training runs are
# not resubmitted; their evaluation job is submitted directly (it skips evaluated snapshots).
#
#   export DATA_ROOT=/scratch/<...>/dfr_data ACCOUNT=eecs553f26s001_class
#   SEED=1 bash dominoes/dyn_submit.sh 4 8 9        # pilot: MNIST-Fashion 100%, MNIST-CIFAR 100% and 99%
#   SEED=2 bash dominoes/dyn_submit.sh 4 5 6 7 8 9 10 11
#
# IDs: 0-3 mnist-mnist, 4-7 mnist-fashion, 8-11 mnist-cifar; within each: p100, p99, p95, coreonly.
set -euo pipefail
: "${DATA_ROOT:?set DATA_ROOT}"; : "${ACCOUNT:?set ACCOUNT}"
SEED=${SEED:-1}
[ $# -ge 1 ] || { echo "usage: SEED=<k> bash dominoes/dyn_submit.sh <id> [<id> ...]"; exit 1; }
cd "$(dirname "$0")/.."
mkdir -p slurm_logs
PAIRS=(mnist-mnist mnist-fashion mnist-cifar)
TAGS=(p100 p99 p95 coreonly)

for id in "$@"; do
  [[ $id =~ ^([0-9]|1[01])$ ]] || { echo "bad id $id"; exit 1; }
  run=dyn_${PAIRS[$((id / 4))]}_${TAGS[$((id % 4))]}_seed${SEED}
  if [ -f "logs/dominoes_dynamics/$run/final_checkpoint.pt" ]; then
    ejob=$(ID=$id SEED=$SEED sbatch --parsable --account="$ACCOUNT" --export=ALL dominoes/dyn_eval.sbatch)
    echo "$run: already trained; eval job $ejob"
  else
    tjob=$(ID=$id SEED=$SEED sbatch --parsable --account="$ACCOUNT" --export=ALL dominoes/dyn_train.sbatch)
    ejob=$(ID=$id SEED=$SEED sbatch --parsable --account="$ACCOUNT" --export=ALL \
      --dependency=afterok:"$tjob" dominoes/dyn_eval.sbatch)
    echo "$run: train job $tjob (GPU), eval job $ejob (CPU, after $tjob)"
  fi
done
