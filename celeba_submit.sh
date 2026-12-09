#!/bin/bash
# Submit CelebA jobs. For each NAME:
#   a chain of GPU training jobs, where each resumes where the previous one stopped (--dependency=afterany),
#   then one GPU DFR job (--dependency=afterok on the last training job, --kill-on-invalid-dep=yes).
# Every job holds one GPU and runs one model in one CUDA process. Finished stages are not resubmitted.
# The last training job of a chain FAILS if the model is not finished, so DFR never runs on an
# incomplete model (Slurm cancels it). Resubmitting the same command continues the training.
#
#   source celeba_env.sh && bash celeba_preflight.sh     # checks everything, submits nothing
#   bash celeba_submit.sh pilot             # validation: 2 one-epoch training jobs (resume) -> DFR
#   bash celeba_submit.sh base basenm       # the reproduction (Table 2 / Table 9, CelebA column)
#
# Configuration (from celeba_env.sh or the environment):
#   ACCOUNT, PARTITION   Slurm account and GPU partition; checked against `sacctmgr` for $USER before submitting
#   SEED (1)  CHAIN (2: training jobs per model; the pilot always uses 2)  TRAIN_TIME (08:00:00)  DFR_TIME (03:00:00)
#   CELEBA_EPOCHS        override the epoch count (default 50; pilot 2). Named so a stale EPOCHS can't leak in.
#   EVAL_FREQ (10)  MAIL_USER (optional; Slurm otherwise mails the account's default address)
#   DRY_RUN=1   print the sbatch commands, submit nothing
#   TEST_ONLY=1 run each sbatch with --test-only (Slurm validates account/partition/GPU/time; nothing is queued)
set -euo pipefail
: "${CELEBA_DIR:?run: source celeba_env.sh}"; : "${REPO:?run: source celeba_env.sh}"
: "${ACCOUNT:?set ACCOUNT (your Slurm account; see: sacctmgr -n show assoc user=\$USER format=account,partition)}"
PARTITION=${PARTITION:-gpu}; SEED=${SEED:-1}; CHAIN=${CHAIN:-2}; EVAL_FREQ=${EVAL_FREQ:-10}
TRAIN_TIME=${TRAIN_TIME:-08:00:00}; DFR_TIME=${DFR_TIME:-03:00:00}
DRY_RUN=${DRY_RUN:-0}; TEST_ONLY=${TEST_ONLY:-0}
[ $# -ge 1 ] || { echo "usage: bash celeba_submit.sh pilot|base|basenm [...]"; exit 1; }
[[ $CHAIN =~ ^[1-9][0-9]*$ ]] || { echo "CHAIN must be a positive integer"; exit 1; }
cd "$(dirname "$0")"
SCRIPT=celeba_train_dfr.sbatch
mkdir -p slurm_logs

# ---- the account and partition must belong to this user ------------------------------------------------
if [ "$DRY_RUN" != 1 ]; then
  ASSOC=$(sacctmgr -n -P show assoc user="$USER" account="$ACCOUNT" format=account,partition 2>/dev/null || true)
  if [ -z "$ASSOC" ]; then
    echo "account '$ACCOUNT' has no association for user $USER. Your accounts:"
    sacctmgr -n -P show assoc user="$USER" format=account,partition 2>/dev/null | sort -u || true
    exit 1
  fi
  # an empty partition field means the association is not limited to particular partitions
  if ! echo "$ASSOC" | awk -F'|' -v p="$PARTITION" '$2 == "" || $2 == p { ok = 1 } END { exit !ok }'; then
    echo "account '$ACCOUNT' is not associated with partition '$PARTITION' for $USER: $(echo "$ASSOC" | tr '\n' ' ')"
    exit 1
  fi
fi

submit() {  # submit <job name> <comma-separated VAR=value list> [extra sbatch options...]; prints the job id
  # All options go BEFORE the script path: sbatch passes anything after it to the script as arguments.
  local name=$1 vars=$2; shift 2
  local opts=(--account="$ACCOUNT" --partition="$PARTITION" --job-name="$name" --export="ALL,$vars"
              ${MAIL_USER:+--mail-user="$MAIL_USER"})
  local a
  if [ "$DRY_RUN" = 1 ]; then
    printf 'DRY_RUN: sbatch' >&2; printf ' %q' "${opts[@]}" "$@" "$SCRIPT" >&2; echo >&2
    echo "DRY$((RANDOM % 9000 + 1000))"
  elif [ "$TEST_ONLY" = 1 ]; then
    # --test-only validates account, partition, GPU, memory and time without queueing; dependencies on
    # not-yet-existing jobs cannot be tested, so they are left out here
    for a in "$@"; do case "$a" in --dependency=*|--kill-on-invalid-dep=*) ;; *) opts+=("$a") ;; esac; done
    sbatch --test-only "${opts[@]}" "$SCRIPT" >&2 || { echo "sbatch --test-only rejected $name" >&2; return 1; }
    echo "TEST$((RANDOM % 9000 + 1000))"
  else
    local id
    id=$(sbatch --parsable "${opts[@]}" "$@" "$SCRIPT" | cut -d';' -f1)
    [[ $id =~ ^[0-9]+$ ]] || { echo "sbatch did not return a job id for $name: '$id'" >&2; return 1; }
    echo "$id"
  fi
}

for NAME in "$@"; do
  case "$NAME" in
    pilot)       EPOCHS=${CELEBA_EPOCHS:-2} ;;
    base|basenm) EPOCHS=${CELEBA_EPOCHS:-50} ;;
    *) echo "unknown NAME '$NAME' (pilot, base or basenm)"; exit 1 ;;
  esac
  RUN=${NAME}_seed${SEED}
  COMMON="NAME=$NAME,SEED=$SEED,EPOCHS=$EPOCHS,EVAL_FREQ=$EVAL_FREQ"
  if [ "$DRY_RUN" != 1 ] && [ "$TEST_ONLY" != 1 ]; then
    if squeue -h -u "$USER" -o '%j' 2>/dev/null | grep -q "^celeba_${RUN}_"; then
      echo "$RUN: jobs are already queued or running (squeue -u $USER); not submitting a second chain into the same run folder"
      exit 1
    fi
  fi
  dep=()
  if [ -f "logs/celeba/$RUN/final_checkpoint.pt" ]; then
    echo "$RUN: already trained"
  elif [ "$NAME" = pilot ]; then
    # job 1 trains epoch 1 of 2 and stops; job 2 must resume from job 1's full-state checkpoint and finish
    j1=$(submit "celeba_${RUN}_train1" "$COMMON,STAGE=train,STOP_AFTER=1,EXPECT_RESUME=0,REQUIRE_FINISH=0" --time=01:30:00)
    j2=$(submit "celeba_${RUN}_train2" "$COMMON,STAGE=train,STOP_AFTER=0,EXPECT_RESUME=1,REQUIRE_FINISH=1" --time=01:30:00 \
               --dependency=afterany:"$j1")
    echo "$RUN: train jobs $j1 -> $j2 (afterany)"
    dep=(--dependency=afterok:"$j2" --kill-on-invalid-dep=yes)
  else
    prev=""
    for k in $(seq 1 "$CHAIN"); do
      last=0; [ "$k" = "$CHAIN" ] && last=1
      j=$(submit "celeba_${RUN}_train$k" "$COMMON,STAGE=train,STOP_AFTER=0,EXPECT_RESUME=0,REQUIRE_FINISH=$last" \
                 --time="$TRAIN_TIME" ${prev:+--dependency=afterany:"$prev"})
      echo "$RUN: train job $k/$CHAIN: $j${prev:+ (afterany:$prev)}"
      prev=$j
    done
    dep=(--dependency=afterok:"$prev" --kill-on-invalid-dep=yes)
  fi
  if [ -f "results/celeba/${RUN}_dfr.pkl" ]; then
    echo "$RUN: DFR already done (results/celeba/${RUN}_dfr.pkl)"
  else
    d=$(submit "celeba_${RUN}_dfr" "$COMMON,STAGE=dfr,STOP_AFTER=0,EXPECT_RESUME=0,REQUIRE_FINISH=0" --time="$DFR_TIME" ${dep[@]+"${dep[@]}"})
    echo "$RUN: DFR job $d${dep:+ (${dep[*]})}"
  fi
done
[ "$DRY_RUN" = 1 ] || [ "$TEST_ONLY" = 1 ] || echo "monitor: squeue -u \$USER ; tail logs/celeba/<run>/epoch_times.csv"
