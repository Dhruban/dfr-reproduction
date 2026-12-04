# Source this at the start of every Great Lakes login session (do not run it with bash):
#
#   cd <this repository> && source celeba_env.sh
#
# Sets the variables the CelebA scripts read and activates the Python environment. Nothing here is tied
# to one person: every value can be set before sourcing, e.g.
#   ACCOUNT=<your_slurm_account> source celeba_env.sh
#
#   ACCOUNT     Slurm account. Default: your only Slurm account, if `sacctmgr` lists exactly one; otherwise set it.
#   PARTITION   GPU partition (default gpu)
#   SCRATCH_ME  your scratch directory (default /scratch/${ACCOUNT}_root/${ACCOUNT}/$USER, the Great Lakes layout)
#   DATA_ROOT   data directory (default $SCRATCH_ME/dfr_data); CELEBA_DIR = $DATA_ROOT/celeba
#   REPO        the authors' repository (default ~/deep_feature_reweighting)
#   DFR_ENV     Python virtual environment (default ~/dfr_env)
#   MAIL_USER   optional; job e-mails go to the account's default address otherwise
#   SEED        default 1
if [ -z "${ACCOUNT:-}" ] && command -v sacctmgr >/dev/null 2>&1; then
  _accts=$(sacctmgr -n -P show assoc user="$USER" format=account 2>/dev/null | sort -u | sed '/^$/d')
  if [ "$(printf '%s\n' "$_accts" | sed '/^$/d' | wc -l)" -eq 1 ]; then
    export ACCOUNT=$_accts
    echo "ACCOUNT not set: using your only Slurm account, $ACCOUNT"
  else
    echo "ACCOUNT not set and you have several Slurm accounts; pick one and re-source:"
    printf '  %s\n' $_accts
    echo "  ACCOUNT=<account> source celeba_env.sh"
  fi
  unset _accts
fi
export ACCOUNT=${ACCOUNT:-}
export PARTITION=${PARTITION:-gpu}
if [ -n "$ACCOUNT" ]; then
  export SCRATCH_ME=${SCRATCH_ME:-/scratch/${ACCOUNT}_root/${ACCOUNT}/$USER}
fi
export DATA_ROOT=${DATA_ROOT:-${SCRATCH_ME:+$SCRATCH_ME/dfr_data}}
export CELEBA_DIR=${CELEBA_DIR:-${DATA_ROOT:+$DATA_ROOT/celeba}}
export REPO=${REPO:-$HOME/deep_feature_reweighting}
export DFR_ENV=${DFR_ENV:-$HOME/dfr_env}
export SEED=${SEED:-1}

module load python3.10-anaconda/2023.03 2>/dev/null || echo "WARNING: 'module load python3.10-anaconda/2023.03' failed"
if [ -f "$DFR_ENV/bin/activate" ]; then
  source "$DFR_ENV/bin/activate"
else
  echo "NOTE: no Python environment at $DFR_ENV yet (celeba_setup_env.sh creates it)"
fi
echo "ACCOUNT=$ACCOUNT PARTITION=$PARTITION DATA_ROOT=$DATA_ROOT CELEBA_DIR=$CELEBA_DIR REPO=$REPO DFR_ENV=$DFR_ENV SEED=$SEED${MAIL_USER:+ MAIL_USER=$MAIL_USER}"
if [ -n "${SCRATCH_ME:-}" ] && [ ! -d "$SCRATCH_ME" ]; then
  echo "WARNING: $SCRATCH_ME does not exist. Find your scratch directory (ls /scratch/*_root/*/ | grep $USER) and set SCRATCH_ME or DATA_ROOT."
fi
