#!/bin/bash
# Submit CelebA jobs: for each NAME, a chain of GPU training jobs (each resumes where the previous stopped;
# --dependency=afterany) followed by one GPU DFR job (--dependency=afterok on the last training job).
# Every job holds one GPU and runs one model in one CUDA process. Finished stages are not resubmitted.
#
#   cd ~/dfr-celeba && source celeba_env.sh && mkdir -p slurm_logs
#   SEED=1 bash celeba_submit.sh pilot            # validation run: 2 epochs over 2 jobs, then DFR (~1 GPU-hour)
#   SEED=1 bash celeba_submit.sh base basenm      # the reproduction (Table 2 / Table 9, CelebA column)
#
# NAME: pilot | base | basenm. Environment: SEED (default 1), CHAIN (training jobs per model; default 2,
# pilot always 2), MAIL_USER (optional; Slurm otherwise mails the account's default address),
# DRY_RUN=1 (print the sbatch commands only).
set -euo pipefail
: "${CELEBA_DIR:?run: source celeba_env.sh}"; : "${REPO:?run: source celeba_env.sh}"; : "${ACCOUNT:?run: source celeba_env.sh}"
SEED=${SEED:-1}; export SEED
[ $# -ge 1 ] || { echo "usage: SEED=<k> bash celeba_submit.sh pilot|base|basenm [...]"; exit 1; }
cd "$(dirname "$0")"
mkdir -p slurm_logs

SB=(sbatch --parsable --account="$ACCOUNT" --export=ALL ${MAIL_USER:+--mail-user="$MAIL_USER"})
submit() {  # submit <job name> <extra sbatch args...> -- prints the job id
  if [ "${DRY_RUN:-0}" = 1 ]; then echo "DRY_RUN: ${SB[*]} --job-name=$*" >&2; echo "DRY$RANDOM"; return; fi
  "${SB[@]}" --job-name="$@"
}

for NAME in "$@"; do
  case "$NAME" in pilot|base|basenm) ;; *) echo "unknown NAME '$NAME'"; exit 1 ;; esac
  RUN=${NAME}_seed${SEED}
  export NAME
  dep=""
  if [ -f "logs/celeba/$RUN/final_checkpoint.pt" ]; then
    echo "$RUN: already trained"
  elif [ "$NAME" = pilot ]; then
    # job 1 stops after epoch 1 of 2; job 2 resumes from the full-state checkpoint and finishes
    j1=$(STAGE=train STOP_AFTER=1 submit "celeba_${RUN}_train1" --time=01:30:00 celeba_train_dfr.sbatch)
    j2=$(STAGE=train STOP_AFTER= submit "celeba_${RUN}_train2" --time=01:30:00 --dependency=afterany:"$j1" celeba_train_dfr.sbatch)
    echo "$RUN: train jobs $j1 -> $j2"
    dep="--dependency=afterok:$j2"
  else
    prev=""
    for k in $(seq 1 "${CHAIN:-2}"); do
      j=$(STAGE=train submit "celeba_${RUN}_train$k" ${prev:+--dependency=afterany:$prev} celeba_train_dfr.sbatch)
      echo "$RUN: train job $k: $j${prev:+ (after $prev)}"
      prev=$j
    done
    dep="--dependency=afterok:$prev"
  fi
  if [ -f "results/celeba/${RUN}_dfr.pkl" ]; then
    echo "$RUN: DFR already done (results/celeba/${RUN}_dfr.pkl)"
  else
    d=$(STAGE=dfr submit "celeba_${RUN}_dfr" --time=03:00:00 $dep celeba_train_dfr.sbatch)
    echo "$RUN: DFR job $d${dep:+ ($dep)}"
  fi
done
echo "watch: squeue -u \$USER ; progress: tail logs/celeba/<run>/epoch_times.csv"
