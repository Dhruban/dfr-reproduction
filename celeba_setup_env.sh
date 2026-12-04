#!/bin/bash
# One-time setup on a Great Lakes LOGIN node (compute nodes have no internet). Safe to re-run, and it
# never modifies something that already exists without being asked:
#
#   cd <this repository> && source celeba_env.sh && bash celeba_setup_env.sh
#
#   1. Python environment at $DFR_ENV (default ~/dfr_env) on module python3.10-anaconda/2023.03.
#      - absent: created, and the pinned packages installed (torch 2.14.0 + torchvision 0.29.0 for
#        CUDA 12.6, which V100s need; the rest pinned as in environment/requirements_lock.txt).
#      - present: only CHECKED (celeba_check_env.py). Nothing is installed or upgraded in it unless you
#        pass ALLOW_ENV_CHANGES=1. Use another environment instead with DFR_ENV=~/dfr_env_celeba.
#   2. The authors' repository at $REPO, commit environment/authors_repo_commit.txt.
#      - absent: cloned and checked out at that commit.
#      - present: checked (commit, and that the files we run are unmodified); never checked out or reset.
#   3. The ImageNet ResNet-50 weights in the torch cache (default ~/.cache/torch/hub; $TORCH_HOME if set),
#      downloaded only if missing, and verified by checksum.
# Home directories and /scratch are mounted on the compute nodes, so all three are visible to the jobs.
set -euo pipefail

cd "$(dirname "$0")"
REPO=${REPO:-$HOME/deep_feature_reweighting}
DFR_ENV=${DFR_ENV:-$HOME/dfr_env}
COMMIT=$(tr -d '[:space:]' < environment/authors_repo_commit.txt)
HERE=$PWD

module load python3.10-anaconda/2023.03

# ---- 1. Python environment --------------------------------------------------------------------------------
NEW_ENV=0
if [ ! -x "$DFR_ENV/bin/python" ]; then
  echo "creating $DFR_ENV"
  python -m venv "$DFR_ENV"
  NEW_ENV=1
fi
source "$DFR_ENV/bin/activate"
set +e; python celeba_check_env.py; ENV_STATUS=$?; set -e
if [ "$ENV_STATUS" = 0 ]; then
  echo "environment $DFR_ENV: all pinned versions present, nothing installed"
elif [ "$NEW_ENV" = 1 ] || [ "${ALLOW_ENV_CHANGES:-0}" = 1 ]; then
  # The anaconda module ships an old pip that rejects some current wheels ("inconsistent Name"). Upgrade
  # pip (in this environment only) and use the PyTorch index as an EXTRA index; the explicit +cu126 pins
  # select the CUDA 12.6 builds.
  python -m pip install --upgrade pip
  SPECS=$(python -c "import celeba_check_env as c; print(' '.join(c.PIP_SPECS))")
  pip install $SPECS --extra-index-url https://download.pytorch.org/whl/cu126
  python celeba_check_env.py
elif [ "$ENV_STATUS" = 2 ]; then
  echo "environment $DFR_ENV: torch / torchvision / scikit-learn match; other packages differ (listed above)."
  echo "Left unchanged. This should not affect results; ALLOW_ENV_CHANGES=1 would align them."
else
  echo
  echo "environment $DFR_ENV exists but does not match the required versions (above). It was NOT modified."
  echo "Either use a separate environment:   DFR_ENV=\$HOME/dfr_env_celeba bash celeba_setup_env.sh"
  echo "                                     (and export DFR_ENV=\$HOME/dfr_env_celeba before sourcing celeba_env.sh)"
  echo "or allow changes to this one:        ALLOW_ENV_CHANGES=1 bash celeba_setup_env.sh"
  exit 1
fi

# ---- 2. the authors' repository -------------------------------------------------------------------------------
if [ ! -e "$REPO" ]; then
  git clone https://github.com/PolinaKirichenko/deep_feature_reweighting "$REPO"
  git -C "$REPO" checkout --quiet "$COMMIT"
fi
HEAD=$(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo none)
if [ "$HEAD" != "$COMMIT" ]; then
  echo "$REPO is at $HEAD, not the pinned $COMMIT. It was NOT changed."
  echo "Use a separate checkout:  REPO=\$HOME/deep_feature_reweighting_${COMMIT:0:7} bash celeba_setup_env.sh"
  echo "(and export the same REPO before sourcing celeba_env.sh)"
  exit 1
fi
if ! git -C "$REPO" diff --quiet HEAD -- train_classifier.py dfr_evaluate_spurious.py utils.py wb_data.py celeba_metadata.csv; then
  echo "$REPO has local modifications to the files we run (git -C $REPO diff). The methodology needs them unmodified."
  exit 1
fi
echo "authors' repo: $REPO at $HEAD, unmodified"

# ---- 3. ImageNet ResNet-50 weights ----------------------------------------------------------------------------
python - <<'EOF'
import hashlib, os, torch, torchvision
p = os.path.join(torch.hub.get_dir(), "checkpoints", "resnet50-0676ba61.pth")
if not os.path.exists(p):
    print("downloading the ImageNet ResNet-50 weights (IMAGENET1K_V1, 98 MB) to", p)
    torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1)
h = hashlib.sha256(open(p, "rb").read()).hexdigest()
assert h.startswith("0676ba61"), f"{p}: sha256 {h[:8]}... is not the IMAGENET1K_V1 file; delete it and re-run"
print(f"ImageNet ResNet-50 weights: {p} ({os.path.getsize(p)} bytes, sha256 {h[:8]}..., ok)")
for bad in ("/tmp", "/var/tmp", "/dev/shm"):
    assert not p.startswith(bad), f"the torch cache {p} is node-local; unset TORCH_HOME so jobs can see it"
EOF
echo "Next: bash celeba_get_data.sh (if the data is not there yet), then bash celeba_preflight.sh"
