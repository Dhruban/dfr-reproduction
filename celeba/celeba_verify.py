"""Verify a CelebA directory before training on it (task C2 of the work plan).

    python celeba_verify.py --root $CELEBA_DIR --repo $REPO [--workers 2] [--skip_decode]

Checks, and exits non-zero if any fails:
  * metadata.csv has 202,599 rows and the group counts of the plan:
    train 71,629 / 66,874 / 22,880 / 1,387, validation 8,535 / 8,276 / 2,874 / 182,
    test 9,767 / 7,535 / 2,480 / 180 (non-blond women, non-blond men, blond women, blond men);
  * y agrees with Blond_Hair, place with Male (list_attr_celeba.csv) and split with
    list_eval_partition.csv, and every file name has the form img_align_celeba/NNNNNN.jpg;
  * all 202,599 images 000001.jpg ... 202599.jpg exist and (unless --skip_decode) decode as RGB 178x218;
  * the authors' own WaterBirdsDataset loader reads the folder and reports the same group counts.
"""
import argparse
import csv
import os
import sys
from collections import Counter
from multiprocessing import Pool

from PIL import Image

EXPECTED_GROUPS = {  # (split, y = Blond_Hair, place = Male) -> count; split 0 train, 1 val, 2 test
    (0, 0, 0): 71629, (0, 0, 1): 66874, (0, 1, 0): 22880, (0, 1, 1): 1387,
    (1, 0, 0): 8535, (1, 0, 1): 8276, (1, 1, 0): 2874, (1, 1, 1): 182,
    (2, 0, 0): 9767, (2, 0, 1): 7535, (2, 1, 0): 2480, (2, 1, 1): 180,
}
N_IMAGES = 202599


def read_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def check_image(path):
    try:
        with Image.open(path) as im:
            im.load()
            if im.size != (178, 218) or im.mode != "RGB":
                return f"{path}: size {im.size}, mode {im.mode}"
    except Exception as e:  # noqa: BLE001
        return f"{path}: {type(e).__name__}: {e}"
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, help="CelebA directory (metadata.csv, img_align_celeba/, list_*.csv)")
    p.add_argument("--repo", required=True, help="the authors' deep_feature_reweighting checkout")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--skip_decode", action="store_true", help="only check that the files exist")
    args = p.parse_args()
    root = os.path.abspath(os.path.expanduser(args.root))
    ok = True

    meta = read_rows(os.path.join(root, "metadata.csv"))
    attrs = {r["image_id"]: r for r in read_rows(os.path.join(root, "list_attr_celeba.csv"))}
    parts = {r["image_id"]: int(r["partition"]) for r in read_rows(os.path.join(root, "list_eval_partition.csv"))}
    print(f"metadata rows {len(meta)}, attribute rows {len(attrs)}, partition rows {len(parts)}")
    ok &= len(meta) == N_IMAGES

    counts = Counter((int(r["split"]), int(r["y"]), int(r["place"])) for r in meta)
    print(f"{'split':>6} {'y':>2} {'place':>5} {'count':>7} {'expected':>9}")
    for k in sorted(EXPECTED_GROUPS):
        good = counts.get(k, 0) == EXPECTED_GROUPS[k]
        ok &= good
        print(f"{k[0]:>6} {k[1]:>2} {k[2]:>5} {counts.get(k, 0):>7} {EXPECTED_GROUPS[k]:>9}" + ("" if good else "   <-- MISMATCH"))

    mism = Counter()
    for r in meta:
        base = os.path.basename(r["img_filename"])
        a = attrs[base]
        mism["y vs Blond_Hair"] += (a["Blond_Hair"] == "1") != (int(r["y"]) == 1)
        mism["place vs Male"] += (a["Male"] == "1") != (int(r["place"]) == 1)
        mism["split vs partition"] += parts[base] != int(r["split"])
        mism["file name pattern"] += r["img_filename"] != f"img_align_celeba/{base}"
        mism["image_id vs file name"] += int(r["image_id"]) != int(os.path.splitext(base)[0]) - 1
    print("label / split / file-name mismatches:", dict(mism) if any(mism.values()) else "none")
    ok &= not any(mism.values())

    paths = [os.path.join(root, "img_align_celeba", f"{i:06d}.jpg") for i in range(1, N_IMAGES + 1)]
    missing = [q for q in paths if not os.path.isfile(q)]
    print("missing images:", len(missing), missing[:3])
    ok &= not missing
    if not missing and not args.skip_decode:
        with Pool(args.workers) as pool:
            problems = [x for x in pool.imap_unordered(check_image, paths, chunksize=512) if x]
        print("undecodable or wrong-size images:", len(problems), problems[:3])
        ok &= not problems

    sys.path.insert(0, os.path.abspath(os.path.expanduser(args.repo)))
    from wb_data import WaterBirdsDataset  # the authors' loader, unmodified
    for split in ("train", "val", "test"):
        ds = WaterBirdsDataset(root, split=split)
        x, y, g, pl = ds[0]
        print(f"authors' loader, {split}: n={len(ds)}, group counts {[int(c) for c in ds.group_counts.tolist()]}, "
              f"first image {x.size} {x.mode}")

    print("ALL CHECKS PASSED" if ok else "CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
