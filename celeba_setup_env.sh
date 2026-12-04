#!/bin/bash
# Task C1: one-time environment build on a Great Lakes LOGIN node (the plan measured about 6 minutes).
# Compute nodes have no internet, so this cannot run inside a job.
#
#   cd <this repository> && bash celeba_setup_env.sh   (safe to re-run: it skips what exists)
#
# What it does, following the work plan:
#   1. venv at ~/dfr_env on top of module python3.10-anaconda/2023.03
#   2. torch 2.14.0 + torchvision 0.29.0 built for CUDA 12.6 (the default build fails on V100s)
#   3. the other packages, pinned to the versions in environment/requirements_lock.txt
#   4. the authors' repository at the commit in environment/authors_repo_commit.txt
#   5. the ImageNet ResNet-50 weights, cached for the compute nodes
set -euo pipefail

cd "$(dirname "$0")"
REPO=${REPO:-$HOME/deep_feature_reweighting}
COMMIT=$(tr -d '[:space:]' < environment/authors_repo_commit.txt)

module load python3.10-anaconda/2023.03

if [ ! -d "$HOME/dfr_env" ]; then
  python -m venv "$HOME/dfr_env"
fi
source "$HOME/dfr_env/bin/activate"

# The anaconda module ships an old pip that rejects some current wheels ("inconsistent Name") and then
# tries to build from source, which fails when only the PyTorch index is visible. So: upgrade pip, and
# use the PyTorch index as an EXTRA index (PyPI still supplies the ordinary dependencies). The explicit
# +cu126 pins make sure the CUDA 12.6 builds are chosen, not PyPI's default build.
python -m pip install --upgrade pip
pip install torch==2.14.0+cu126 torchvision==0.29.0+cu126 --extra-index-url https://download.pytorch.org/whl/cu126
pip install scikit-learn==1.7.2 pandas==2.3.3 tensorboard==2.21.0 tqdm==4.70.1 pillow==12.3.0 \
            matplotlib==3.10.9 numpy==2.2.6 scipy==1.15.3

if [ ! -d "$REPO/.git" ]; then
  git clone https://github.com/PolinaKirichenko/deep_feature_reweighting "$REPO"
fi
git -C "$REPO" checkout --quiet "$COMMIT"
echo "authors' repo: $(git -C "$REPO" rev-parse HEAD)  ($REPO)"

# Compute nodes have no internet, and resnet50(pretrained=True) downloads the ImageNet weights on first
# use. Fetch them here into the torch cache the jobs read (~/.cache/torch/hub/checkpoints/
# resnet50-0676ba61.pth, 98 MB: the IMAGENET1K_V1 weights that pretrained=True selects).
# celeba_train_dfr.sbatch refuses to start training without them.
python -c "import torchvision; torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1)"
python -c "import os, torch; p = os.path.join(torch.hub.get_dir(), 'checkpoints', 'resnet50-0676ba61.pth'); print('ImageNet ResNet-50 weights:', p, os.path.getsize(p), 'bytes')"

echo "expected (environment/versions.txt): $(cat environment/versions.txt)"
python -c "import torch, torchvision, sklearn, numpy; print('installed: torch', torch.__version__, '| torchvision', torchvision.__version__, '| sklearn', sklearn.__version__, '| numpy', numpy.__version__)"
echo "Login nodes have no GPU, so CUDA is checked at the start of every job (see celeba_train_dfr.sbatch)."
