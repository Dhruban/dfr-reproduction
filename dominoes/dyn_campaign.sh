#!/bin/bash
# D9 campaign after the pilot: P0 (CPU diagnostics on the pilot snapshots) and P1-P3 (new training runs),
# as one dependency graph of Slurm jobs. Scope and costs: notes/EXTENSION_D_training_dynamics.md §13.
#
#   bash dominoes/dyn_campaign.sh preflight     # checks only; submits nothing
#   DRY_RUN=1 bash dominoes/dyn_campaign.sh all # prints every sbatch command; submits nothing
#   bash dominoes/dyn_campaign.sh all           # preflight, then P0 + P1-P3 + final aggregation
#   bash dominoes/dyn_campaign.sh p0 | p123     # one part only (each ends with its own aggregation job)
#   RUNS="8:2" bash dominoes/dyn_campaign.sh p123   # resume / redo selected runs (ID:SEED), e.g. after a timeout
#
# Required: ACCOUNT, DATA_ROOT (contains dominoes_src/). Optional (defaults in brackets):
#   SNAP_ROOT  [$HOME/dominoes_dynamics_snapshots]  where new snapshots go (the pilot's are there too)
#   DFR_ENV    [$HOME/dfr_env]   NSHARDS [4]   SHARD_CPUS [2]   SHARD_TIME [04:00:00]   TRAIN_TIME [01:00:00]
#   P0_SHARDS  [2]   P0_CPUS [8]   P0_TIME [06:00:00]   MAIL_USER [Slurm default]
#   RUNS       [P1-P3: "4:2 4:3 8:2 8:3 9:2 9:3 10:1 10:2 10:3 11:1 11:2 11:3"]
#   FORCE=1    submit even if dyn_* jobs are already queued
#   ALLOW_VERSION_MISMATCH=1   accept torch / scikit-learn versions that differ from the pilot's
#
# Per run (ID:SEED; IDs 0-3 mnist-mnist, 4-7 mnist-fashion, 8-11 mnist-cifar; p100, p99, p95, coreonly):
#   train     GPU, one model, one process (skipped if final_checkpoint.pt exists: finished runs are reused)
#   eval k/N  N CPU shards, afterok:train, E20 epochs, diagnostics only at epochs 0/100/260/500
#   finalize  afterok:train + afterany:shards: evaluates whatever a timed-out shard left, final check, curve CSV
# then one aggregate job (afterany: all finalize and P0 jobs): plots, E20 comparison, P0 summary, status.
# Every step skips finished work, so rerunning the same command after a failure only redoes what is missing.
set -euo pipefail
cd "$(dirname "$0")/.."
WHAT=${1:-all}
case "$WHAT" in preflight|p0|p123|all) ;; *) echo "usage: bash dominoes/dyn_campaign.sh [preflight|p0|p123|all]"; exit 1 ;; esac

: "${ACCOUNT:?export ACCOUNT=<slurm account>}"; : "${DATA_ROOT:?export DATA_ROOT=<dir containing dominoes_src>}"
SNAP_ROOT=${SNAP_ROOT:-$HOME/dominoes_dynamics_snapshots}
DFR_ENV=${DFR_ENV:-$HOME/dfr_env}
NSHARDS=${NSHARDS:-4}; SHARD_CPUS=${SHARD_CPUS:-2}; SHARD_TIME=${SHARD_TIME:-04:00:00}; TRAIN_TIME=${TRAIN_TIME:-01:00:00}
P0_SHARDS=${P0_SHARDS:-2}; P0_CPUS=${P0_CPUS:-8}; P0_TIME=${P0_TIME:-06:00:00}
RUNS=${RUNS:-"4:2 4:3 8:2 8:3 9:2 9:3 10:1 10:2 10:3 11:1 11:2 11:3"}
P0_RUNS="dyn_mnist-cifar_p99_seed1 dyn_mnist-fashion_p100_seed1 dyn_mnist-cifar_p100_seed1"
PAIRS=(mnist-mnist mnist-fashion mnist-cifar)
TAGS=(p100 p99 p95 coreonly)
export SNAP_ROOT DFR_ENV DATA_ROOT
mkdir -p slurm_logs

MAIL=()
[ -n "${MAIL_USER:-}" ] && MAIL=(--mail-user="$MAIL_USER")
FAKE_ID=1000
sb() {  # sb <sbatch options...> <script>: submit (options before the script), print the job id
  if [ -n "${DRY_RUN:-}" ]; then
    FAKE_ID=$((FAKE_ID + 1))
    echo "sbatch --parsable --account=$ACCOUNT ${MAIL[*]+${MAIL[*]}} $*" >&2
    echo "$FAKE_ID"
    return
  fi
  local id
  id=$(sbatch --parsable --account="$ACCOUNT" ${MAIL[@]+"${MAIL[@]}"} "$@")
  id=${id%%;*}
  [[ $id =~ ^[0-9]+$ ]] || { echo "ERROR: sbatch did not return a job id: $id" >&2; exit 1; }
  echo "$id"
}
run_name() { echo "dyn_${PAIRS[$(($1 / 4))]}_${TAGS[$(($1 % 4))]}_seed$2"; }

# ------------------------------------------------------------------------------------------------ preflight
preflight() {
  local fail=0 warn=""
  ok()   { echo "  ok    $*"; }
  bad()  { echo "  FAIL  $*"; fail=1; }
  note() { echo "  WARN  $*"; warn=1; }
  echo "preflight (submits nothing)"
  # Slurm association: the pilot used the gpu and standard partitions with this account
  if command -v sacctmgr >/dev/null; then
    local parts
    parts=$(sacctmgr -n -P show assoc user="$USER" account="$ACCOUNT" format=partition 2>/dev/null | sort -u | tr '\n' ' ')
    if [ -z "$(sacctmgr -n -P show assoc user="$USER" account="$ACCOUNT" format=account 2>/dev/null)" ]; then
      bad "no Slurm association for user $USER and account $ACCOUNT"
    elif [ -z "${parts// /}" ] || [[ " $parts " == *" gpu "* && " $parts " == *" standard "* ]]; then
      ok "account $ACCOUNT can use gpu and standard (${parts:-all partitions})"
    else
      bad "account $ACCOUNT partitions: $parts (need gpu and standard)"
    fi
  else
    note "sacctmgr not found (not on a Great Lakes login node?)"
  fi
  # the jobs run the code of THIS checkout when they start: it must not change while they are queued
  if [ -n "$(git status --porcelain -- dominoes 2>/dev/null)" ]; then
    note "uncommitted changes in dominoes/: queued jobs will run them; do not git pull until all dyn_* jobs ended"
  else
    ok "dominoes/ is clean at $(git rev-parse --short HEAD 2>/dev/null) (do not git pull until all dyn_* jobs ended)"
  fi
  # data
  local d
  for d in MNIST FashionMNIST cifar-10-batches-py; do
    [ -d "$DATA_ROOT/dominoes_src/$d" ] && ok "data $DATA_ROOT/dominoes_src/$d" || bad "missing $DATA_ROOT/dominoes_src/$d"
  done
  # Python environment: same numerics as the pilot (torch 2.14.0+cu126, scikit-learn 1.7.2)
  if [ -x "$DFR_ENV/bin/python" ]; then
    local v
    v=$("$DFR_ENV/bin/python" -c "import torch, sklearn, joblib, pandas, matplotlib; print(torch.__version__, sklearn.__version__)" 2>&1) \
      || { bad "$DFR_ENV cannot import torch/sklearn/joblib/pandas/matplotlib: $v"; v=""; }
    if [ -n "$v" ]; then
      if [ "$v" = "2.14.0+cu126 1.7.2" ]; then ok "env $DFR_ENV: torch/sklearn $v (= pilot)"
      elif [ -n "${ALLOW_VERSION_MISMATCH:-}" ]; then note "env versions $v differ from the pilot's (2.14.0+cu126 1.7.2); allowed"
      else bad "env versions $v differ from the pilot's (2.14.0+cu126 1.7.2): results would not be comparable"; fi
    fi
  else
    bad "no Python environment at $DFR_ENV (set DFR_ENV)"
  fi
  # storage: the pilot's first submission failed with "No space left on device" on the class scratch volume
  local need_mb=$((150 * $(echo $RUNS | wc -w) + 200))
  if mkdir -p "$SNAP_ROOT" 2>/dev/null && dd if=/dev/zero of="$SNAP_ROOT/.campaign_write_test" bs=1048576 count=50 2>/dev/null; then
    rm -f "$SNAP_ROOT/.campaign_write_test"
    local free_mb
    free_mb=$(df -Pm "$SNAP_ROOT" | awk 'NR == 2 {print $4}')
    [ "${free_mb:-0}" -ge "$need_mb" ] && ok "SNAP_ROOT $SNAP_ROOT writable, ${free_mb} MB free (need ~${need_mb} MB)" \
      || bad "SNAP_ROOT $SNAP_ROOT has ${free_mb} MB free, need ~${need_mb} MB"
  else
    rm -f "$SNAP_ROOT/.campaign_write_test" 2>/dev/null || true
    bad "cannot write 50 MB to SNAP_ROOT=$SNAP_ROOT (full or not writable?)"
  fi
  if command -v home-quota >/dev/null && [[ $SNAP_ROOT == $HOME* ]]; then home-quota 2>/dev/null | sed 's/^/        /' || true; fi
  # P0 inputs: the pilot snapshots, wherever the pilot wrote them (args.json snapshot_dir)
  local r sdir n
  for r in $P0_RUNS; do
    sdir=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('snapshot_dir',''))" "logs/dominoes_dynamics/$r/args.json" 2>/dev/null || true)
    n=$(ls "$sdir" 2>/dev/null | grep -c '\.pt$' || true)
    [ "$n" -ge 71 ] && ok "P0 input $r: $n snapshots in $sdir" || bad "P0 input $r: ${n:-0} snapshots in ${sdir:-?} (need 71)"
  done
  local npz
  npz=$(p0_npz_files)
  [ -n "$npz" ] && ok "P0 Figure 2 features.npz found: $(echo $npz | wc -w) of 9" \
    || note "no Figure 2 features.npz under logs/dominoes/ (P0 skips the epoch-500 reproduction part)"
  # duplicates
  if command -v squeue >/dev/null; then
    local q
    q=$(squeue -h -u "$USER" -o "%j" 2>/dev/null | grep -c '^dyn_' || true)
    if [ "$q" -gt 0 ] && [ -z "${FORCE:-}" ]; then bad "$q dyn_* jobs already queued/running (wait, scancel, or FORCE=1)"
    else ok "no dyn_* jobs in the queue${FORCE:+ (FORCE=1)}"; fi
  fi
  # what will be (re)used
  local id seed
  for spec in $RUNS; do
    id=${spec%%:*}; seed=${spec##*:}
    [[ $id =~ ^([0-9]|1[01])$ && $seed =~ ^[0-9]+$ ]] || { bad "bad RUNS entry $spec (want ID:SEED, ID 0-11)"; continue; }
    r=$(run_name "$id" "$seed")
    if [ -f "logs/dominoes_dynamics/$r/final_checkpoint.pt" ]; then ok "$r: already trained (reused; only missing evaluations run)"; fi
  done
  [ $fail = 0 ] && echo "READY${warn:+ (with warnings)}" || echo "NOT READY"
  return $fail
}

p0_npz_files() {
  local s r f
  for r in mnist-cifar_p99 mnist-fashion_p100 mnist-cifar_p100; do
    for s in 1 2 3; do
      f=logs/dominoes/dom_${r}_seed$s/features.npz
      [ -f "$f" ] && echo "$f"
    done
  done
  return 0
}

# ------------------------------------------------------------------------------------------------ P0
P0_JOBS=()
submit_p0() {
  local r k j npz
  for r in $P0_RUNS; do
    for ((k = 0; k < P0_SHARDS; k++)); do
      j=$(sb --job-name=dyn_p0 --cpus-per-task="$P0_CPUS" --mem=16G --time="$P0_TIME" \
             --export=ALL,MODE=snap,RUN="$r",SHARD="$k/$P0_SHARDS" dominoes/dyn_p0.sbatch)
      P0_JOBS+=("$j"); echo "P0 $r shard $k/$P0_SHARDS: job $j"
    done
  done
  npz=$(p0_npz_files | tr '\n' ' ')
  if [ -n "${npz// /}" ]; then
    j=$(sb --job-name=dyn_p0 --cpus-per-task="$P0_CPUS" --mem=16G --time="$P0_TIME" \
           --export=ALL,MODE=npz,NPZ="$npz" dominoes/dyn_p0.sbatch)
    P0_JOBS+=("$j"); echo "P0 Figure 2 epoch-500 features ($(echo $npz | wc -w) files): job $j"
  fi
}

# ------------------------------------------------------------------------------------------------ P1-P3
FIN_JOBS=()
submit_p123() {
  local spec id seed r t k j dep shards
  for spec in $RUNS; do
    id=${spec%%:*}; seed=${spec##*:}
    [[ $id =~ ^([0-9]|1[01])$ && $seed =~ ^[0-9]+$ ]] || { echo "bad RUNS entry $spec"; exit 1; }
    r=$(run_name "$id" "$seed")
    t=""
    if [ -f "logs/dominoes_dynamics/$r/final_checkpoint.pt" ]; then
      echo "$r: already trained, reused"
    else
      t=$(sb --job-name=dyn_train --time="$TRAIN_TIME" \
             --export=ALL,ID="$id",SEED="$seed",SNAPSHOTS=dense dominoes/dyn_train.sbatch)
    fi
    dep=()
    [ -n "$t" ] && dep=(--dependency=afterok:"$t" --kill-on-invalid-dep=yes)
    shards=""
    for ((k = 0; k < NSHARDS; k++)); do
      j=$(sb --job-name=dyn_eval --cpus-per-task="$SHARD_CPUS" --mem=8G --time="$SHARD_TIME" ${dep[@]+"${dep[@]}"} \
             --export=ALL,ID="$id",SEED="$seed",EVAL_EPOCHS=e20,EVAL_EXTRAS=light,SHARD="$k/$NSHARDS",FINAL=0,PLOT=0 \
             dominoes/dyn_eval.sbatch)
      shards+=":$j"
    done
    if [ -n "$t" ]; then dep=(--dependency=afterok:"$t",afterany"$shards" --kill-on-invalid-dep=yes)
    else dep=(--dependency=afterany"$shards"); fi
    j=$(sb --job-name=dyn_eval --cpus-per-task="$SHARD_CPUS" --mem=8G --time="$SHARD_TIME" "${dep[@]}" \
           --export=ALL,ID="$id",SEED="$seed",EVAL_EPOCHS=e20,EVAL_EXTRAS=light,FINAL=1,PLOT=0 dominoes/dyn_eval.sbatch)
    FIN_JOBS+=("$j")
    echo "$r: train ${t:-(reused)} -> eval shards ${shards#:} -> finalize $j"
  done
}

submit_aggregate() {
  local all=("$@")
  [ ${#all[@]} -gt 0 ] || return 0
  local list
  list=$(IFS=:; echo "${all[*]}")
  j=$(sb --job-name=dyn_aggregate --dependency=afterany:"$list" dominoes/dyn_aggregate.sbatch)
  echo "aggregate (plots, E20 tables, P0 summary, status) after all of the above: job $j"
}

if [ "$WHAT" = preflight ]; then preflight; exit $?; fi
if [ -z "${DRY_RUN:-}" ]; then
  preflight || { echo "fix the FAIL lines above (or see notes/EXTENSION_D_training_dynamics.md §13); nothing submitted"; exit 1; }
fi
echo "submitting ($WHAT)${DRY_RUN:+ [DRY RUN: nothing is submitted]}"
case "$WHAT" in
  p0)   submit_p0 ;;
  p123) submit_p123 ;;
  all)  submit_p0; submit_p123 ;;
esac
submit_aggregate ${P0_JOBS[@]+"${P0_JOBS[@]}"} ${FIN_JOBS[@]+"${FIN_JOBS[@]}"}
echo "monitor: squeue -u \$USER -o '%.10i %.14j %.8T %.10M %.12l %R'   status: python dominoes/dyn_status.py"
