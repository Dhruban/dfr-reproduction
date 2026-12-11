#!/bin/bash
# Dominoes (paper's Figure 2): train ResNet-20 models, evaluate each, refresh the figure.
#
# A ResNet-20 with batch size 32 uses a small fraction of a V100, and the course account allows
# one GPU at a time, so this job trains SEVERAL models CONCURRENTLY on its one GPU (one process
# per model).  Choose the models with IDS (space-separated):
#
#   id  pair            model                 run name
#   0   mnist-mnist     p = 1.00              dom_mnist-mnist_p100_seed<SEED>
#   1   mnist-mnist     p = 0.99              dom_mnist-mnist_p99_seed<SEED>
#   2   mnist-mnist     p = 0.95              dom_mnist-mnist_p95_seed<SEED>
#   3   mnist-mnist     Core-Only (Optimal)   dom_mnist-mnist_coreonly_seed<SEED>
#   4-7   mnist-fashion  same order
#   8-11  mnist-cifar    same order
#
# Run every sbatch from the repository root (paths use $SLURM_SUBMIT_DIR):
#   export DATA_ROOT=/scratch/<...>/dfr_data          # dominoes_src/ inside it (dominoes/data.py --download)
#   mkdir -p slurm_logs
#   # timing job (D4): 5 epochs, 1 model alone, then 4 models together
#   EPOCHS=5 IDS="1"       sbatch --account=$ACCOUNT --time=00:30:00 dominoes/train_dominoes.sbatch
#   EPOCHS=5 IDS="0 1 2 3" sbatch --account=$ACCOUNT --time=00:30:00 dominoes/train_dominoes.sbatch
#   # D5: MNIST-MNIST, all four bars, seed 1, full 500 epochs
#   SEED=1 IDS="0 1 2 3"   sbatch --account=$ACCOUNT dominoes/train_dominoes.sbatch
#
# If the job hits the time limit, submit the SAME command again: each model resumes from its last
# checkpoint (every 10 epochs), finished models are skipped, and evaluation runs for all of them.
# Runs with EPOCHS != 500 get an _ep<EPOCHS> suffix and their results go to results/dominoes/short/,
# so timing runs never mix with the real ones.
#
# Outputs: logs/dominoes/<run>/{log.txt,args.json,command.sh,walltime.txt,stdout.txt}  (checkpoints
# and features.npz stay there too but are git-ignored); results/dominoes/<run>.json; runs.csv,
# summary.csv, figure2_ours.{pdf,png} refreshed at the end.
#SBATCH --job-name=dominoes
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --output=slurm_logs/dominoes_%j.out
set -uo pipefail

: "${DATA_ROOT:?set DATA_ROOT}"
SEED=${SEED:-1}; EPOCHS=${EPOCHS:-500}; IDS=${IDS:-"0 1 2 3"}

module load python3.10-anaconda/2023.03
source ~/dfr_env/bin/activate

cd "$SLURM_SUBMIT_DIR"
SRC=$DATA_ROOT/dominoes_src
PAIRS=(mnist-mnist mnist-fashion mnist-cifar)
TAGS=(p100 p99 p95 coreonly)
CORRS=(1.00 0.99 0.95 0.95)   # the Core-Only model ignores the top half, so its corr is irrelevant
SUFFIX=""; RESULTS=results/dominoes
if [ "$EPOCHS" != "500" ]; then SUFFIX="_ep${EPOCHS}"; RESULTS=results/dominoes/short; fi
mkdir -p "$RESULTS" logs/dominoes

echo "[$(date)] job $SLURM_JOB_ID on $(hostname), GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "SEED=$SEED EPOCHS=$EPOCHS IDS=\"$IDS\""

run_one() {  # train then evaluate one model; output to its own log folder
  local id=$1
  local pair=${PAIRS[$((id / 4))]} tag=${TAGS[$((id % 4))]} corr=${CORRS[$((id % 4))]}
  local variant=original; [ "$tag" = coreonly ] && variant=coreonly
  local run=dom_${pair}_${tag}${SUFFIX}_seed${SEED}
  local out=logs/dominoes/$run
  mkdir -p "$out"
  {
    echo "[$(date)] start $run (job $SLURM_JOB_ID)"
    python dominoes/train.py --data_root "$SRC" --pair "$pair" --corr "$corr" --variant "$variant" \
      --seed "$SEED" --epochs "$EPOCHS" --out_dir "$out" &&
    python dominoes/evaluate.py --run_dir "$out" --data_root "$SRC" --out_dir "$RESULTS" &&
    echo "[$(date)] done $run"
  } >> "$out/stdout.txt" 2>&1
}

pids=(); names=()
for id in $IDS; do
  run_one "$id" & pids+=($!); names+=("$id")
  sleep 20   # stagger start-up (dataset building reads the raw files)
done

fail=0
for i in "${!pids[@]}"; do
  if wait "${pids[$i]}"; then echo "id ${names[$i]}: ok"; else echo "id ${names[$i]}: FAILED (see logs/dominoes/*/stdout.txt)"; fail=1; fi
done
nvidia-smi --query-gpu=memory.used,memory.total --format=csv

for id in $IDS; do
  run=dom_${PAIRS[$((id / 4))]}_${TAGS[$((id % 4))]}${SUFFIX}_seed${SEED}
  echo "== $run"; grep -E "s/epoch|trained|resumed" "logs/dominoes/$run/log.txt" | tail -3
done

python dominoes/make_figure.py --results_dir "$RESULTS"
echo "[$(date)] job finished (fail=$fail)"
exit $fail
