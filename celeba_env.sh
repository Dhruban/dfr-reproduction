# Source this at the start of every Great Lakes login session (do not run it with bash):
#
#   cd <this repository> && source celeba_env.sh
#
# It sets the variables the CelebA scripts read and activates the environment built by celeba_setup_env.sh.
export ACCOUNT=${ACCOUNT:-eecs553f26s001_class}
export SCRATCH_ME=/scratch/${ACCOUNT}_root/${ACCOUNT}/$USER
export DATA_ROOT=$SCRATCH_ME/dfr_data
export CELEBA_DIR=$DATA_ROOT/celeba
export REPO=$HOME/deep_feature_reweighting      # the authors' repository
export SEED=${SEED:-1}

module load python3.10-anaconda/2023.03
if [ -f "$HOME/dfr_env/bin/activate" ]; then
  source "$HOME/dfr_env/bin/activate"
fi
echo "ACCOUNT=$ACCOUNT  DATA_ROOT=$DATA_ROOT  CELEBA_DIR=$CELEBA_DIR  REPO=$REPO  SEED=$SEED"
ls -d "$SCRATCH_ME" >/dev/null 2>&1 || echo "WARNING: $SCRATCH_ME does not exist; check the scratch path with: ls /scratch/eecs553f26s001_class_root/eecs553f26s001_class/"
