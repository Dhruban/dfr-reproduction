#!/bin/bash
# Workstream C (CelebA): one Slurm job = one model on one GPU (one CUDA process). Two stages:
#   STAGE=train  celeba_train.py: the authors' train_classifier.py loop with full-state checkpoints. It
#                stops cleanly between epochs before the job's time limit; the next job (same settings)
#                resumes from logs/celeba/<run>/checkpoint.pt. 50 CelebA epochs take about 7-9 h on a V100,
#                so celeba_submit.sh chains two training jobs per model.
#   STAGE=dfr    celeba_dfr.py: the authors' unmodified dfr_evaluate_spurious.py, seeded, on
#                final_checkpoint.pt (Base, DFR_Tr^Tr, DFR_Tr^Val), then celeba_make_table.py.
# Submit through celeba_submit.sh, which passes --account, --partition, --job-name, --time, the
# dependencies and these variables with --export. No account or partition is hard-coded here.
#
# Variables (from --export=ALL,... plus `source celeba_env.sh`): CELEBA_DIR, REPO, DFR_ENV, DATA_ROOT, and
#   NAME            base | basenm (adds --num_minority_groups_remove=1) | pilot (base recipe, 2 epochs)
#   STAGE           train | dfr
#   SEED, EPOCHS, EVAL_FREQ
#   STOP_AFTER      N > 0: stop after N epochs in this job (pilot job 1 uses 1); 0: no such stop
#   EXPECT_RESUME   1: fail unless this job resumes from an existing checkpoint (pilot job 2)
#   REQUIRE_FINISH  1: fail unless the model is finished at the end of this job (last job of a chain),
#                   so the DFR job (afterok) never runs on an incomplete model
#   PENALTY         l1 (default, paper) | l2 (writes *_dfr_l2*.pkl; does not overwrite Table 9 pickles)
#   DEVICE=cpu PRETRAINED=0   local dry runs of this script only (celeba_test_slurm.py); never on the cluster
#
# Outputs: logs/celeba/<NAME>_seed<SEED>/ (log.txt, args.json, command.sh, epoch_times.csv, gpu_usage_<job>.csv,
#          walltime.txt, checkpoint.pt, final_checkpoint.pt), results/celeba/<NAME>_seed<SEED>_dfr{,_l2}{,_noclassweights}.{pkl,json},
#          results/celeba/table9_celeba.{csv,tex,json} (l1 only), slurm_logs/<job name>_<id>.out
#SBATCH --job-name=celeba
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --output=slurm_logs/%x_%j.out
set -euo pipefail

: "${CELEBA_DIR:?run: source celeba_env.sh}"; : "${REPO:?run: source celeba_env.sh}"
: "${NAME:?submit with celeba_submit.sh}"; : "${STAGE:?submit with celeba_submit.sh}"
SEED=${SEED:-1}; EVAL_FREQ=${EVAL_FREQ:-10}; DFR_ENV=${DFR_ENV:-$HOME/dfr_env}
STOP_AFTER=${STOP_AFTER:-0}; EXPECT_RESUME=${EXPECT_RESUME:-0}; REQUIRE_FINISH=${REQUIRE_FINISH:-0}
DEVICE=${DEVICE:-cuda}; PRETRAINED=${PRETRAINED:-1}
case "$NAME" in
  base)   EXTRA=""; EPOCHS=${EPOCHS:-50} ;;
  basenm) EXTRA="--num_minority_groups_remove=1"; EPOCHS=${EPOCHS:-50} ;;
  pilot)  EXTRA=""; EPOCHS=${EPOCHS:-2} ;;
  *) echo "unknown NAME '$NAME' (base, basenm or pilot)"; exit 1 ;;
esac
cd "$SLURM_SUBMIT_DIR"
RUN=${NAME}_seed${SEED}
OUT=$SLURM_SUBMIT_DIR/logs/celeba/$RUN
RESULTS=$SLURM_SUBMIT_DIR/results/celeba
mkdir -p "$OUT" "$RESULTS"

module load python3.10-anaconda/2023.03
source "$DFR_ENV/bin/activate"

GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
if [ "$DEVICE" = cuda ]; then
python - <<'EOF'
import sys, torch
print("torch", torch.__version__, "| CUDA available:", torch.cuda.is_available())
sys.exit(0 if torch.cuda.is_available() else 1)
EOF
fi
test -f "$CELEBA_DIR/metadata.csv" || { echo "no $CELEBA_DIR/metadata.csv: run celeba_get_data.sh on a login node"; exit 1; }

if [ "$STAGE" = train ]; then
  if [ -f "$OUT/final_checkpoint.pt" ]; then
    echo "[$(date)] job $SLURM_JOB_ID: $RUN is already finished; nothing to do"; exit 0
  fi
  if [ "$EXPECT_RESUME" = 1 ] && [ ! -f "$OUT/checkpoint.pt" ]; then
    echo "job $SLURM_JOB_ID: expected to resume $RUN, but $OUT/checkpoint.pt does not exist (did the previous job fail? see slurm_logs/)"
    exit 1
  fi
  PRE=--pretrained_model; [ "$PRETRAINED" = 1 ] || PRE=""
  if [ "$PRETRAINED" = 1 ]; then
  # Compute nodes have no internet: the ImageNet ResNet-50 weights must already be in the torch cache.
  python - <<'EOF'
import os, sys, torch
p = os.path.join(torch.hub.get_dir(), "checkpoints", "resnet50-0676ba61.pth")
print("ImageNet weights:", p, "found" if os.path.exists(p) else "MISSING")
sys.exit(0 if os.path.exists(p) else "run celeba_setup_env.sh on a login node first (it downloads them)")
EOF
  fi
  STOP_ARG=""; [ "$STOP_AFTER" != 0 ] && STOP_ARG="--stop_after_epochs=$STOP_AFTER"
  echo "[$(date)] job $SLURM_JOB_ID: train $RUN ($EPOCHS epochs; stop_after=$STOP_AFTER expect_resume=$EXPECT_RESUME require_finish=$REQUIRE_FINISH) on $(hostname), GPU: $GPU"
  nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader,nounits -l 30 > "$OUT/gpu_usage_$SLURM_JOB_ID.csv" &
  SMI_PID=$!
  trap 'kill $SMI_PID 2>/dev/null || true' EXIT
  START=$(date +%s)
  # The authors' README command for CelebA: pretrained ResNet-50, augmentation, 50 epochs, wd 1e-4, batch 128, lr 1e-3.
  python celeba_train.py --repo "$REPO" \
    --output_dir="$OUT" --data_dir="$CELEBA_DIR" --test_wb_dir="$CELEBA_DIR" \
    $PRE --augment_data --device="$DEVICE" \
    --num_epochs="$EPOCHS" --weight_decay=1e-4 --batch_size=128 --init_lr=1e-3 \
    --eval_freq="$EVAL_FREQ" --seed="$SEED" $EXTRA $STOP_ARG
  END=$(date +%s)
  PEAK=$(awk -F', ' '{ if ($2+0 > m) m = $2+0 } END { print m+0 }' "$OUT/gpu_usage_$SLURM_JOB_ID.csv")
  STATE=$([ -f "$OUT/final_checkpoint.pt" ] && echo "finished" || echo "paused (the next job resumes)")
  echo "[$(date)] job $SLURM_JOB_ID: $RUN $STATE; $(( (END-START)/60 )) min in this job on $GPU, peak GPU memory $PEAK MiB" | tee -a "$OUT/walltime.txt"
  tail -3 "$OUT/epoch_times.csv" 2>/dev/null || true
  if [ "$EXPECT_RESUME" = 1 ] && ! grep -q "(job $SLURM_JOB_ID)\]" "$OUT/log.txt"; then
    echo "job $SLURM_JOB_ID: expected a '[resumed from ...]' line from this job in $OUT/log.txt; resumption did not happen"; exit 1
  fi
  if [ "$REQUIRE_FINISH" = 1 ] && [ ! -f "$OUT/final_checkpoint.pt" ]; then
    echo "job $SLURM_JOB_ID: last training job of the chain, but $RUN is not finished; the DFR job will be cancelled."
    echo "Resubmit the same celeba_submit.sh command: training resumes from $OUT/checkpoint.pt."
    exit 1
  fi

elif [ "$STAGE" = dfr ]; then
  CKPT=$OUT/final_checkpoint.pt
  test -f "$CKPT" || { echo "no $CKPT: training has not finished (see logs/celeba/$RUN/log.txt and walltime.txt)"; exit 1; }
  PENALTY=${PENALTY:-l1}
  case "$PENALTY" in l1|l2) ;; *) echo "PENALTY must be l1 or l2 (got '$PENALTY')"; exit 1 ;; esac
  # l1 = paper Table 9 paths; l2 writes *_dfr_l2*.pkl so it does not overwrite the paper pickles / table.
  if [ "$PENALTY" = l1 ]; then SUFFIX=""; else SUFFIX="_l2"; fi
  echo "[$(date)] job $SLURM_JOB_ID: DFR (penalty=$PENALTY) on $CKPT on $(hostname), GPU: $GPU"
  START=$(date +%s)
  # Appendix C setting: class weights tuned for DFR_Tr^Tr. Embeddings of val/test kept on scratch for later analyses.
  python celeba_dfr.py --repo "$REPO" --data_dir="$CELEBA_DIR" --ckpt_path="$CKPT" --seed="$SEED" --device="$DEVICE" \
    --penalty="$PENALTY" --result_path="$RESULTS/${RUN}_dfr${SUFFIX}.pkl" --tune_class_weights_dfr_train \
    --save_embeddings="${DATA_ROOT:-$(dirname "$CELEBA_DIR")}/celeba_embeddings/${RUN}_valtest${SUFFIX}.npz" 2>&1 | tee "$OUT/dfr${SUFFIX}_log.txt" | sed '/^\[/d' | tail -15
  if [ "$NAME" = basenm ]; then
    # the README leaves class-weight tuning optional for DFR_Tr-NM^Tr: run it both ways, as for Waterbirds
    python celeba_dfr.py --repo "$REPO" --data_dir="$CELEBA_DIR" --ckpt_path="$CKPT" --seed="$SEED" --device="$DEVICE" \
      --penalty="$PENALTY" --result_path="$RESULTS/${RUN}_dfr${SUFFIX}_noclassweights.pkl" 2>&1 | tee "$OUT/dfr${SUFFIX}_noclassweights_log.txt" | sed '/^\[/d' | tail -15
  fi
  END=$(date +%s)
  echo "[$(date)] job $SLURM_JOB_ID: DFR (penalty=$PENALTY) for $RUN on $GPU: $(( (END-START)/60 )) min" | tee -a "$OUT/walltime.txt"
  if [ "$PENALTY" = l1 ]; then
    python celeba_make_table.py --results_dir "$RESULTS"
  else
    echo "skipped celeba_make_table.py (PENALTY=$PENALTY; table uses the paper's l1 pickles only)"
  fi

else
  echo "unknown STAGE '$STAGE' (train or dfr)"; exit 1
fi
