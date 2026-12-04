#!/bin/bash
# Local dry run of the Slurm path (no cluster, no GPU): celeba_submit.sh pilot submits to a fake sbatch,
# and the queued jobs then run in order through the real celeba_train_dfr.sbatch, on CPU, without
# ImageNet weights (DEVICE=cpu PRETRAINED=0), on a synthetic CelebA folder made by celeba_test.py.
#
#   bash celeba_test_slurm.sh <authors' repo> <synthetic celeba dir> <scratch dir>
#
# Checks: the submit script queues train1 (STOP_AFTER=1) -> train2 -> dfr with the right dependencies and
# environment; job 1 pauses after epoch 1, job 2 resumes and finishes, the DFR job writes the pickle and the
# table; resubmitting finds everything done; the reproduction chain (base basenm) is queued as expected.
set -euo pipefail
REPO_A=$(cd "$1" && pwd); DATA=$(cd "$2" && pwd); W=$3
HERE=$(cd "$(dirname "$0")" && pwd)
PYTHON=${PYTHON:-$(command -v python3)}
rm -rf "$W"; mkdir -p "$W/bin" "$W/home/dfr_env/bin" "$W/queue"
W=$(cd "$W" && pwd)
# a copy of the repository files the jobs use, so logs/ and results/ land in the scratch dir
mkdir -p "$W/repo" && cp "$HERE"/celeba_*.py "$HERE"/celeba_*.sh "$HERE"/celeba_train_dfr.sbatch "$W/repo/"

cat > "$W/bin/sbatch" <<EOF
#!/bin/bash
n=\$(( \$(cat "$W/queue/next" 2>/dev/null || echo 100) + 1 )); echo \$n > "$W/queue/next"
{ echo "export NAME='\${NAME:-}' STAGE='\${STAGE:-}' STOP_AFTER='\${STOP_AFTER:-}' SEED='\${SEED:-}'"; echo "ARGS='\$*'"; } > "$W/queue/\$n"
echo "sbatch NAME=\${NAME:-} STAGE=\${STAGE:-} STOP_AFTER=\${STOP_AFTER:-} \$*" >> "$W/queue/log"
echo \$n
EOF
printf '#!/bin/sh\necho fake-gpu\n' > "$W/bin/nvidia-smi"
printf '#!/bin/sh\nexit 0\n' > "$W/bin/module"
printf '#!/bin/sh\nexec "%s" "$@"\n' "$PYTHON" > "$W/bin/python"
chmod +x "$W/bin/"*
echo "export PATH=\"$W/bin:\$PATH\"" > "$W/home/dfr_env/bin/activate"

export PATH="$W/bin:$PATH" HOME="$W/home" CELEBA_DIR="$DATA" REPO="$REPO_A" ACCOUNT=fake DATA_ROOT="$W/data_root" SEED=1
cd "$W/repo"
bash celeba_submit.sh pilot
cat "$W/queue/log"
grep -q "STAGE=train STOP_AFTER=1 .*--job-name=celeba_pilot_seed1_train1" "$W/queue/log"
grep -q "STAGE=train STOP_AFTER= .*--dependency=afterany:101" "$W/queue/log"
grep -q "STAGE=dfr .*--dependency=afterok:102" "$W/queue/log"

for id in 101 102 103; do   # run the queue in dependency order
  ( source "$W/queue/$id"; export SLURM_SUBMIT_DIR="$W/repo" SLURM_JOB_ID=$id DEVICE=cpu PRETRAINED=0
    echo "=== job $id: NAME=$NAME STAGE=$STAGE STOP_AFTER=$STOP_AFTER"
    bash celeba_train_dfr.sbatch > "$W/queue/$id.out" 2>&1 ) || { echo "job $id failed:"; tail -30 "$W/queue/$id.out"; exit 1; }
  if [ $id = 101 ]; then
    test ! -f logs/celeba/pilot_seed1/final_checkpoint.pt && grep -q "paused" logs/celeba/pilot_seed1/walltime.txt
    echo "job 101 paused after epoch 1 as intended"
  fi
done
grep -q "resumed from" logs/celeba/pilot_seed1/log.txt
test -f logs/celeba/pilot_seed1/final_checkpoint.pt
test -f results/celeba/pilot_seed1_dfr.pkl && test -f results/celeba/pilot_seed1_dfr.json
test -f "$W/data_root/celeba_embeddings/pilot_seed1_valtest.npz"
grep -q "pilot pilot_seed1_dfr.pkl" "$W/queue/103.out"
cat logs/celeba/pilot_seed1/walltime.txt logs/celeba/pilot_seed1/epoch_times.csv

: > "$W/queue/log"
bash celeba_submit.sh pilot | tee "$W/queue/resubmit.txt"
grep -q "already trained" "$W/queue/resubmit.txt" && grep -q "DFR already done" "$W/queue/resubmit.txt" && test ! -s "$W/queue/log"

bash celeba_submit.sh base basenm
cat "$W/queue/log"
test "$(grep -c 'STAGE=train' "$W/queue/log")" = 4 && test "$(grep -c 'STAGE=dfr .*--time=03:00:00 --dependency=afterok' "$W/queue/log")" = 2
grep -q "NAME=basenm STAGE=train .*--dependency=afterany" "$W/queue/log"
echo "SLURM DRY RUN: ALL CHECKS PASSED"
