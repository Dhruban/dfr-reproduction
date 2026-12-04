#!/bin/bash
# Workstream C (CelebA): one Slurm job = one model on one GPU (one CUDA process). Two stages:
#   STAGE=train  celeba_train.py: the authors' train_classifier.py loop with full-state checkpoints. It
#                stops cleanly between epochs before the job's time limit; the next job (same command)
#                resumes from logs/celeba/<run>/checkpoint.pt. 50 CelebA epochs take about 7-9 h on a V100,
#                so celeba_submit.sh chains two training jobs per model.
#   STAGE=dfr    celeba_dfr.py: the authors' unmodified dfr_evaluate_spurious.py, seeded, on
#                final_checkpoint.pt (Base, DFR_Tr^Tr, DFR_Tr^Val), then celeba_make_table.py.
# Submit through celeba_submit.sh (it chains train -> train -> dfr); by hand, from the repository root:
#   NAME=base STAGE=train sbatch --account=$ACCOUNT --job-name=celeba_base_s1 celeba_train_dfr.sbatch
#
# Environment (from `source celeba_env.sh`): CELEBA_DIR, REPO, SEED. Options (environment variables):
#   NAME        base (default) | basenm (adds --num_minority_groups_remove=1) | pilot (base recipe, 2 epochs)
#   STAGE       train (default) | dfr
#   EPOCHS      50 (default; pilot: 2)
#   STOP_AFTER  optional: stop after this many epochs in this job (the pilot uses 1 to exercise resumption)
#   EVAL_FREQ   10 (default): test/val evaluation every EVAL_FREQ epochs (the README uses 1; see notes)
#   DEVICE=cpu PRETRAINED=0  local dry runs of this script only (celeba_test_slurm.sh); never on the cluster
#
# Outputs: logs/celeba/<NAME>_seed<SEED>/ (log.txt, args.json, command.sh, epoch_times.csv, gpu_usage_<job>.csv,
#          walltime.txt, checkpoint.pt, final_checkpoint.pt), results/celeba/<NAME>_seed<SEED>_dfr{,_noclassweights}.{pkl,json},
#          results/celeba/table9_celeba.{csv,tex,json}, slurm_logs/<job name>_<id>.out
#SBATCH --job-name=celeba
#SBATCH --account=eecs553f26s001_class
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --output=slurm_logs/%x_%j.out
set -euo pipefail

: "${CELEBA_DIR:?run: source celeba_env.sh}"; : "${REPO:?run: source celeba_env.sh}"
SEED=${SEED:-1}; NAME=${NAME:-base}; STAGE=${STAGE:-train}; EVAL_FREQ=${EVAL_FREQ:-10}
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
source ~/dfr_env/bin/activate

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
  echo "[$(date)] job $SLURM_JOB_ID: train $RUN ($EPOCHS epochs${STOP_AFTER:+, at most $STOP_AFTER in this job}) on $(hostname), GPU: $GPU"
  nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader,nounits -l 30 > "$OUT/gpu_usage_$SLURM_JOB_ID.csv" &
  SMI_PID=$!
  trap 'kill $SMI_PID 2>/dev/null || true' EXIT
  START=$(date +%s)
  # The authors' README command for CelebA: pretrained ResNet-50, augmentation, 50 epochs, wd 1e-4, batch 128, lr 1e-3.
  python celeba_train.py --repo "$REPO" \
    --output_dir="$OUT" --data_dir="$CELEBA_DIR" --test_wb_dir="$CELEBA_DIR" \
    $PRE --augment_data --device="$DEVICE" \
    --num_epochs="$EPOCHS" --weight_decay=1e-4 --batch_size=128 --init_lr=1e-3 \
    --eval_freq="$EVAL_FREQ" --seed="$SEED" $EXTRA ${STOP_AFTER:+--stop_after_epochs=$STOP_AFTER}
  END=$(date +%s)
  PEAK=$(awk -F', ' '{ if ($2+0 > m) m = $2+0 } END { print m+0 }' "$OUT/gpu_usage_$SLURM_JOB_ID.csv")
  STATE=$([ -f "$OUT/final_checkpoint.pt" ] && echo "finished" || echo "paused (resumes in the next job)")
  echo "[$(date)] job $SLURM_JOB_ID: $RUN $STATE; $(( (END-START)/60 )) min in this job on $GPU, peak GPU memory $PEAK MiB" | tee -a "$OUT/walltime.txt"
  tail -3 "$OUT/epoch_times.csv" 2>/dev/null || true

elif [ "$STAGE" = dfr ]; then
  CKPT=$OUT/final_checkpoint.pt
  test -f "$CKPT" || { echo "no $CKPT: training has not finished (see logs/celeba/$RUN/log.txt and walltime.txt)"; exit 1; }
  echo "[$(date)] job $SLURM_JOB_ID: DFR on $CKPT on $(hostname), GPU: $GPU"
  START=$(date +%s)
  # Appendix C setting: class weights tuned for DFR_Tr^Tr. Embeddings of val/test kept on scratch for later analyses.
  python celeba_dfr.py --repo "$REPO" --data_dir="$CELEBA_DIR" --ckpt_path="$CKPT" --seed="$SEED" --device="$DEVICE" \
    --result_path="$RESULTS/${RUN}_dfr.pkl" --tune_class_weights_dfr_train \
    --save_embeddings="${DATA_ROOT:-$(dirname "$CELEBA_DIR")}/celeba_embeddings/${RUN}_valtest.npz" 2>&1 | tee "$OUT/dfr_log.txt" | sed '/^\[/d' | tail -15
  if [ "$NAME" = basenm ]; then
    # the README leaves class-weight tuning optional for DFR_Tr-NM^Tr: run it both ways, as for Waterbirds
    python celeba_dfr.py --repo "$REPO" --data_dir="$CELEBA_DIR" --ckpt_path="$CKPT" --seed="$SEED" --device="$DEVICE" \
      --result_path="$RESULTS/${RUN}_dfr_noclassweights.pkl" 2>&1 | tee "$OUT/dfr_noclassweights_log.txt" | sed '/^\[/d' | tail -15
  fi
  END=$(date +%s)
  echo "[$(date)] job $SLURM_JOB_ID: DFR for $RUN on $GPU: $(( (END-START)/60 )) min" | tee -a "$OUT/walltime.txt"
  python celeba_make_table.py --results_dir "$RESULTS"

else
  echo "unknown STAGE '$STAGE' (train or dfr)"; exit 1
fi
