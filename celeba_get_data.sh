#!/bin/bash
# Task C2: download CelebA to scratch, unpack it, add the authors' metadata, and verify it.
# Run on a LOGIN node (compute nodes have no internet).
#
#   cd ~/dfr-reproduction && source celeba_env.sh && bash celeba_get_data.sh
#
# Source of the images: the WILDS "celebA" v1.0 archive on Hugging Face (the aligned, cropped Kaggle
# release of CelebA that Sagawa et al. used), pinned to a commit. The plan allows a mirror when the
# CelebA project page's Google Drive link is quota-limited, provided the counts and names are
# verified; verify_celeba.py does that. The archive is 1,309,066,631 bytes and holds
# img_align_celeba/000001.jpg ... 202599.jpg plus the attribute and partition files.
# The metadata is the authors' celeba_metadata.csv, copied as metadata.csv (their README instruction).
#
# If data/celeba exists in this folder (it comes along when the whole repository folder is copied
# with scp), it is moved to $CELEBA_DIR on scratch and nothing is downloaded. Either way the
# folder is verified at the end.
set -euo pipefail

: "${CELEBA_DIR:?run: source celeba_env.sh}"
: "${REPO:?run: source celeba_env.sh}"
cd "$(dirname "$0")"

URL="https://huggingface.co/datasets/pangwei/wilds-celeba/resolve/37429ebc202f69ba04a527ee8d7b6675c83d6202/celebA_v1.0.tar.gz"
ARCHIVE_BYTES=1309066631
META_SHA256=e5dc58d9f22ee4e76639b51cd52a528e46b118b27fbe1f7a5d6576039a9e559f   # authors' celeba_metadata.csv

# The archive (1.2 GB) plus the extracted images (1.7 GB) need about 3.5 GB free on the scratch
# filesystem. "No space left on device" during tar means that filesystem (or its quota) is full.
mkdir -p "$(dirname "$CELEBA_DIR")"
FREE_GB=$(df -BG --output=avail "$(dirname "$CELEBA_DIR")" | tail -1 | tr -dc '0-9')
echo "free space on $(df --output=target "$(dirname "$CELEBA_DIR")" | tail -1): ${FREE_GB} GB"
if [ "${FREE_GB:-0}" -lt 4 ]; then
  echo "less than 4 GB free; check: df -h \$DATA_ROOT ; scratch-quota ; and clear old files before retrying"; exit 1
fi

# A complete extraction has all 202,599 JPEGs. An interrupted one (e.g. "No space left on device")
# leaves a partial folder, which must not be mistaken for a finished one: remove it and extract again.
count_jpg() { find "$1/img_align_celeba" -maxdepth 1 -name '*.jpg' 2>/dev/null | wc -l; }
if [ -d "$CELEBA_DIR/img_align_celeba" ] && [ "$(count_jpg "$CELEBA_DIR")" -ne 202599 ]; then
  echo "[$(date)] partial extraction found ($(count_jpg "$CELEBA_DIR") of 202599 images); removing it"
  rm -rf "$CELEBA_DIR/img_align_celeba"
fi
if [ ! -d "$CELEBA_DIR/img_align_celeba" ] && [ -d data/celeba/img_align_celeba ]; then
  # CelebA came along inside the scp'd repository folder (data/celeba). Datasets belong on scratch,
  # not in the 80 GB home quota, so move it there instead of downloading again.
  echo "[$(date)] moving data/celeba from the repository folder to $CELEBA_DIR"
  mv data/celeba "$CELEBA_DIR"
fi
mkdir -p "$CELEBA_DIR"
if [ ! -d "$CELEBA_DIR/img_align_celeba" ]; then
  echo "[$(date)] downloading the CelebA archive (1.2 GB)"
  wget -c -O "$CELEBA_DIR/celebA_v1.0.tar.gz" "$URL"
  test "$(stat -c %s "$CELEBA_DIR/celebA_v1.0.tar.gz")" -eq "$ARCHIVE_BYTES" \
    || { echo "archive size differs from $ARCHIVE_BYTES bytes; delete it and retry"; exit 1; }
  echo "[$(date)] extracting"
  # the archive is kept if extraction fails, so a retry does not download again
  tar -xzf "$CELEBA_DIR/celebA_v1.0.tar.gz" -C "$CELEBA_DIR"
  rm -f "$CELEBA_DIR/celebA_v1.0.tar.gz"
fi
if [ "$(count_jpg "$CELEBA_DIR")" -ne 202599 ]; then
  echo "extraction incomplete: $(count_jpg "$CELEBA_DIR") of 202599 images; see the tar error above"; exit 1
fi

cp "$REPO/celeba_metadata.csv" "$CELEBA_DIR/metadata.csv"
GOT=$(sha256sum "$CELEBA_DIR/metadata.csv" | cut -d' ' -f1)
test "$GOT" = "$META_SHA256" || { echo "metadata.csv ($GOT) is not the authors' file; is REPO at the pinned commit?"; exit 1; }
echo "metadata.csv matches the authors' celeba_metadata.csv"

echo "[$(date)] verifying (counts, labels, splits, every image)"
python celeba_verify.py --root "$CELEBA_DIR" --repo "$REPO" --workers 2
du -sh "$CELEBA_DIR"
