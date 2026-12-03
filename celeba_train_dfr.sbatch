#!/bin/bash
# Workstream C (CelebA): timing job, base models and the DFR script, with the authors' UNMODIFIED
# train_classifier.py and dfr_evaluate_spurious.py. Adapted from 06_train_dfr_table9.sbatch:
# CelebA data directory, 50 epochs, weight decay 1e-4, batch size 128, no FG-Only test set,
# --eval_freq=10 (evaluates and saves tmp_checkpoint.pt every 10 epochs, so a job that hits the
# 8-hour limit loses at most 10 epochs), and the training and DFR steps are separate jobs because
# training alone can take up to the 8-hour limit.
#
# Needs, from `source celeba_env.sh`: CELEBA_DIR, REPO, SEED. Run `mkdir -p slurm_logs` once and
# submit every job from the repository root. Options are environment variables:
#   NAME    base (default) | basenm (adds --num_minority_groups_remove=1) | timing
#   STAGE   train (default) | dfr
#   EPOCHS  50 (default). The timing job uses EPOCHS=1.
#   PART    optional, e.g. 1 or 2: output goes to ..._p1 / ..._p2 (two 25-epoch jobs, see below)
#   RESUME  optional: checkpoint to start from (--resume; restores weights only, so the SGD momentum restarts)
#   CKPT    optional: checkpoint the dfr stage scores (default logs/celeba/celeba_<NAME>_seed<SEED>/final_checkpoint.pt)
#
# C4  timing job (1 epoch):
#   NAME=timing EPOCHS=1 sbatch --job-name=celeba_timing --time=01:00:00 celeba_train_dfr.sbatch
# C5  base model, one job (if 50 x the epoch time is under 7 hours):
#   NAME=base sbatch --job-name=celeba_base celeba_train_dfr.sbatch
#     ...or two 25-epoch jobs otherwise:
#   NAME=base EPOCHS=25 PART=1 sbatch --job-name=celeba_base_p1 celeba_train_dfr.sbatch
#   NAME=base EPOCHS=25 PART=2 RESUME=$PWD/logs/celeba/celeba_base_seed1_p1/final_checkpoint.pt \
#       sbatch --job-name=celeba_base_p2 --dependency=afterok:<job id of part 1> celeba_train_dfr.sbatch
# C6  DFR on the base model (Base, DFR_Tr^Tr, DFR_Tr^Val); add CKPT=... if the model was trained in two parts:
#   NAME=base STAGE=dfr sbatch --job-name=celeba_base_dfr --time=03:00:00 celeba_train_dfr.sbatch
# C7  no-minority model, then its DFR runs (with and without --tune_class_weights_dfr_train):
#   NAME=basenm sbatch --job-name=celeba_basenm celeba_train_dfr.sbatch
#   NAME=basenm STAGE=dfr sbatch --job-name=celeba_basenm_dfr --time=03:00:00 celeba_train_dfr.sbatch
#
# Outputs: logs/celeba/<run>/ (log.txt, args.json, command.sh, gpu_usage.csv, walltime.txt, checkpoints),
#          results/celeba/<run>_dfr.pkl (and <run>_dfr_noclassweights.pkl for basenm), slurm_logs/<job name>_<id>.out
#SBATCH --job-name=celeba
#SBATCH --account=eecs553f26s001_class
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --output=slurm_logs/%x_%j.out
set -euo pipefail

: "${CELEBA_DIR:?run: source celeba_env.sh}"; : "${REPO:?run: source celeba_env.sh}"
SEED=${SEED:-1}; NAME=${NAME:-base}; STAGE=${STAGE:-train}; EPOCHS=${EPOCHS:-50}

module load python3.10-anaconda/2023.03
source ~/dfr_env/bin/activate

EXTRA=""
if [ "$NAME" = basenm ]; then EXTRA="--num_minority_groups_remove=1"; fi

RESULTS=$SLURM_SUBMIT_DIR/results/celeba
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)

python - <<'EOF'
import sys, torch
print("torch", torch.__version__, "| CUDA available:", torch.cuda.is_available())
sys.exit(0 if torch.cuda.is_available() else 1)
EOF

if [ "$STAGE" = train ]; then
  RUN=celeba_${NAME}_seed${SEED}${PART:+_p$PART}
  OUT=$SLURM_SUBMIT_DIR/logs/celeba/$RUN
  mkdir -p "$OUT"
  echo "[$(date)] job $SLURM_JOB_ID: train $RUN ($EPOCHS epochs) on $(hostname), GPU: $GPU"

  # GPU memory and utilisation every 10 s; the peak is printed at the end (needed for the timing job).
  nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader,nounits -l 10 > "$OUT/gpu_usage.csv" &
  SMI_PID=$!
  trap 'kill $SMI_PID 2>/dev/null || true' EXIT

  RESUME_ARG=""
  if [ -n "${RESUME:-}" ]; then RESUME_ARG="--resume=$RESUME"; fi

  START=$(date +%s)
  cd "$REPO"
  # The authors' README command for CelebA (weight decay 1e-4, batch 128, lr 1e-3, augmentation, pretrained).
  python train_classifier.py \
    --output_dir="$OUT" \
    --data_dir="$CELEBA_DIR" \
    --test_wb_dir="$CELEBA_DIR" \
    --pretrained_model --augment_data \
    --num_epochs="$EPOCHS" --weight_decay=1e-4 --batch_size=128 --init_lr=1e-3 \
    --eval_freq=10 --seed="$SEED" $EXTRA $RESUME_ARG
  END=$(date +%s)

  PEAK=$(awk -F', ' '{ if ($2+0 > m) m = $2+0 } END { print m+0 }' "$OUT/gpu_usage.csv")
  echo "[$(date)] job $SLURM_JOB_ID: trained $RUN, $EPOCHS epochs on $GPU: $((END-START)) s ($(( (END-START)/60 )) min) wall-clock, peak GPU memory sampled by nvidia-smi: $PEAK MiB" | tee "$OUT/walltime.txt"
  echo "per-epoch training time: look at the tqdm line '1272/1272 [mm:ss<...' in slurm_logs/ (162,770 images / 128 = 1272 steps)"

elif [ "$STAGE" = dfr ]; then
  RUN=celeba_${NAME}_seed${SEED}
  OUT=$SLURM_SUBMIT_DIR/logs/celeba/$RUN
  CKPT=${CKPT:-$OUT/final_checkpoint.pt}
  mkdir -p "$OUT" "$RESULTS"
  test -f "$CKPT" || { echo "checkpoint not found: $CKPT"; exit 1; }
  echo "[$(date)] job $SLURM_JOB_ID: DFR on $CKPT ($RUN) on $(hostname), GPU: $GPU"
  START=$(date +%s)
  cd "$REPO"
  # As in 06_train_dfr_table9.sbatch: class-weight tuning for DFR_Tr^Tr, the Appendix C setting.
  python dfr_evaluate_spurious.py --data_dir="$CELEBA_DIR" \
    --ckpt_path="$CKPT" --result_path="$RESULTS/${RUN}_dfr.pkl" \
    --tune_class_weights_dfr_train 2>&1 | tee "$OUT/dfr_log.txt" | tail -25
  if [ "$NAME" = basenm ]; then
    # the no-minority model is also run without class-weight tuning, as for Waterbirds
    python dfr_evaluate_spurious.py --data_dir="$CELEBA_DIR" \
      --ckpt_path="$CKPT" --result_path="$RESULTS/${RUN}_dfr_noclassweights.pkl" 2>&1 \
      | tee "$OUT/dfr_noclassweights_log.txt" | tail -25
  fi
  END=$(date +%s)
  echo "[$(date)] job $SLURM_JOB_ID: DFR for $RUN on $GPU: $(( (END-START)/60 )) min wall-clock" | tee -a "$OUT/walltime.txt"

else
  echo "unknown STAGE '$STAGE' (use train or dfr)"; exit 1
fi
