"""Dominoes datasets of Kirichenko et al. (ICLR 2023), Section 4.2 and Appendix B.2.

Each image is 3 x 64 x 32: the top 32 x 32 half is an MNIST digit from {0, 1} (the simple, spurious
feature) and the bottom 32 x 32 half carries the label (the core feature):

    mnist-mnist    bottom = MNIST {7, 9}                      label 0 = 7,    1 = 9
    mnist-fashion  bottom = Fashion-MNIST {coat, dress}       label 0 = coat, 1 = dress
    mnist-cifar    bottom = CIFAR-10 {automobile, truck}      label 0 = car,  1 = truck

Spurious attribute s = the top digit (0 or 1).  The "matching" pairing is s == y.  Groups
g = 2*y + s, so g in {0, 3} are the majority groups and g in {1, 2} the minority groups (top and
bottom halves do not match).

What the paper specifies (App. B.2) and how it is implemented here:
  * spurious correlation p in {1.00, 0.99, 0.95} between top half and label on train;
  * 20% of the training data is reserved for a validation / reweighting set "where each group is
    equally represented";
  * validation and test groups are balanced (Sec. 4.2).

Choices of ours (the paper does not say; listed in notes/NOTES_D.md and the report):
  * C1. MNIST and Fashion-MNIST images (28 x 28, grey) are zero-padded by 2 px to 32 x 32 and
    copied to 3 channels; CIFAR-10 images are used as they are.  Pixels are scaled to [0, 1] with
    no further normalisation, so a black (Core-Only) top half is exactly 0.
  * C2. Train/validation come from the torchvision *train* splits, test from the *test* splits.
  * C3. Correlation is exact, not sampled: in each class round((1 - p) * n_class) training images
    get the mismatched top digit.  At p = 1.00 there are no minority images at all.
  * C4. The validation set is 20% of the bottom-half training pool, n_val/4 images per group
    (n_val/2 per class, half matched, half mismatched).  The bottom-half split into train and
    validation depends only on the seed, not on p, so all correlation levels and the Core-Only
    ("Optimal") model of one seed use the same bottom images.
  * C5. The test set uses the larger balanced subset of each test split: for each class the same
    number m of images (m = smaller class count, made even), half matched and half mismatched.
  * C6. Top-half MNIST {0, 1} digits are drawn without replacement from a shuffled pool and the
    pool is reshuffled and reused when it runs out (MNIST has ~5.9k zeros, ~6.7k ones in train).
    Train and validation share the train pool; test uses MNIST test digits only.

    python dominoes/data.py --data_root $DATA_ROOT/dominoes_src --pair mnist-mnist --check \
        [--examples results/dominoes/examples_mnist-mnist.png]
"""
import argparse

import torch
import torch.nn.functional as F

PAIRS = {
    # pair: (torchvision dataset of the bottom half, (source class for label 0, for label 1))
    "mnist-mnist": ("mnist", (7, 9)),
    "mnist-fashion": ("fashion", (4, 3)),  # FashionMNIST: 4 = coat, 3 = dress
    "mnist-cifar": ("cifar10", (1, 9)),  # CIFAR-10: 1 = automobile, 9 = truck
}
TOP_DIGITS = (0, 1)
GROUP_NAMES = ["y0_s0 (maj)", "y0_s1 (min)", "y1_s0 (min)", "y1_s1 (maj)"]  # g = 2*y + s
CORRS = (1.0, 0.99, 0.95)


def _load(name, train, root, download=False):
    """Return (x uint8 [N, 3, 32, 32], targets int64 [N]) for a torchvision dataset."""
    from torchvision import datasets

    cls = {"mnist": datasets.MNIST, "fashion": datasets.FashionMNIST, "cifar10": datasets.CIFAR10}[name]
    ds = cls(root, train=train, download=download)
    x = torch.as_tensor(ds.data)
    y = torch.as_tensor(ds.targets, dtype=torch.long)
    if x.ndim == 3:  # grey 28 x 28 -> pad to 32 x 32, 3 channels (choice C1)
        x = F.pad(x, (2, 2, 2, 2)).unsqueeze(1).expand(-1, 3, -1, -1).contiguous()
    else:  # CIFAR: N, 32, 32, 3
        x = x.permute(0, 3, 1, 2).contiguous()
    return x, y


def download_all(root):
    for name in ("mnist", "fashion", "cifar10"):
        for train in (True, False):
            _load(name, train, root, download=True)


class _TopSampler:
    """Draw MNIST digits of a given class without replacement, reshuffling when exhausted (C6)."""

    def __init__(self, x, y, gen):
        self.gen = gen
        self.pool = {d: x[y == d] for d in TOP_DIGITS}
        self.order = {d: self._perm(d) for d in TOP_DIGITS}
        self.pos = {d: 0 for d in TOP_DIGITS}

    def _perm(self, d):
        return torch.randperm(len(self.pool[d]), generator=self.gen)

    def draw(self, d, n):
        out = []
        while n > 0:
            if self.pos[d] == len(self.order[d]):
                self.order[d], self.pos[d] = self._perm(d), 0
            k = min(n, len(self.order[d]) - self.pos[d])
            out.append(self.order[d][self.pos[d]:self.pos[d] + k])
            self.pos[d] += k
            n -= k
        idx = torch.cat(out) if out else torch.empty(0, dtype=torch.long)
        return self.pool[d][idx]


def _compose(bottom, y, s, tops):
    """Stack top digits (chosen by s) over bottom images.  Returns x uint8 [N, 3, 64, 32]."""
    top = torch.empty_like(bottom)
    for d in TOP_DIGITS:
        m = s == d
        top[m] = tops.draw(d, int(m.sum()))
    return torch.cat([top, bottom], dim=2)


def _assign_spurious(n, n_mismatch, label, gen):
    """s for n images of class `label`: n_mismatch of them (random positions) get the other digit."""
    s = torch.full((n,), label, dtype=torch.long)
    s[torch.randperm(n, generator=gen)[:n_mismatch]] = 1 - label
    return s


def core_only(x):
    """Replace the spurious top half by a black image (Core-Only data)."""
    x = x.clone()
    x[:, :, :32, :] = 0
    return x


def build(pair, corr, seed, data_root, val_frac=0.2, variant="original"):
    """Build one Dominoes dataset.

    Returns {"train"|"val"|"test": dict(x=uint8 [N,3,64,32], y=[N], s=[N], g=[N])}.
    variant="coreonly" blacks out the top half of every split (data for the Optimal model).
    """
    assert pair in PAIRS, pair
    assert 0.5 <= corr <= 1.0, corr
    bottom_name, classes = PAIRS[pair]
    # separate random streams so the bottom-half split does not depend on corr (C4)
    g_split = torch.Generator().manual_seed(1000 * seed + 1)
    g_corr = torch.Generator().manual_seed(1000 * seed + 2 + int(round(corr * 1000)))
    g_test = torch.Generator().manual_seed(1000 * seed + 3)

    splits = {}
    # ---- train + validation, from the train split of each source dataset ----
    xb, yb = _load(bottom_name, True, data_root)
    xt, yt = _load("mnist", True, data_root)
    tops = _TopSampler(xt, yt, g_corr)
    per_class = [torch.nonzero(yb == c).squeeze(1) for c in classes]
    per_class = [ix[torch.randperm(len(ix), generator=g_split)] for ix in per_class]
    n_total = sum(len(ix) for ix in per_class)
    n_vg = int(val_frac * n_total) // 4  # validation images per group

    parts = {"train": [], "val": []}
    for label, ix in enumerate(per_class):
        val_ix, tr_ix = ix[:2 * n_vg], ix[2 * n_vg:]
        # validation: n_vg matched + n_vg mismatched per class
        s_val = torch.full((2 * n_vg,), label, dtype=torch.long)
        s_val[n_vg:] = 1 - label
        parts["val"].append((val_ix, torch.full((2 * n_vg,), label), s_val))
        # train: exactly round((1-corr) * n) mismatched (C3)
        n_min = int(round((1.0 - corr) * len(tr_ix)))
        parts["train"].append((tr_ix, torch.full((len(tr_ix),), label), _assign_spurious(len(tr_ix), n_min, label, g_corr)))

    for split in ("train", "val"):
        ix = torch.cat([p[0] for p in parts[split]])
        y = torch.cat([p[1] for p in parts[split]]).long()
        s = torch.cat([p[2] for p in parts[split]]).long()
        x = _compose(xb[ix], y, s, tops)
        splits[split] = dict(x=x, y=y, s=s, g=2 * y + s)

    # ---- test, from the test splits, balanced groups (C5) ----
    xb, yb = _load(bottom_name, False, data_root)
    xt, yt = _load("mnist", False, data_root)
    tops = _TopSampler(xt, yt, g_test)
    per_class = [torch.nonzero(yb == c).squeeze(1) for c in classes]
    m = min(len(ix) for ix in per_class) // 2 * 2
    xs, ys, ss = [], [], []
    for label, ix in enumerate(per_class):
        ix = ix[torch.randperm(len(ix), generator=g_test)[:m]]
        s = torch.full((m,), label, dtype=torch.long)
        s[m // 2:] = 1 - label
        xs.append(xb[ix]); ys.append(torch.full((m,), label, dtype=torch.long)); ss.append(s)
    y, s = torch.cat(ys), torch.cat(ss)
    splits["test"] = dict(x=_compose(torch.cat(xs), y, s, tops), y=y, s=s, g=2 * y + s)

    if variant == "coreonly":
        for d in splits.values():
            d["x"] = core_only(d["x"])
    elif variant != "original":
        raise ValueError(variant)
    return splits


def group_counts(splits):
    return {k: torch.bincount(v["g"], minlength=4).tolist() for k, v in splits.items()}


def save_examples(splits, path, n_per_group=4):
    """Grid of example images: one row per group, train split (minority rows may be empty at p=1)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(4, 2 * n_per_group, figsize=(2 * n_per_group * 0.9, 4 * 1.6))
    for g in range(4):
        for j, split in enumerate(("train", "test")):
            d = splits[split]
            ix = torch.nonzero(d["g"] == g).squeeze(1)[:n_per_group]
            for k in range(n_per_group):
                ax = axes[g, j * n_per_group + k]
                ax.axis("off")
                if k < len(ix):
                    ax.imshow(d["x"][ix[k]].permute(1, 2, 0).numpy())
                if k == 0:
                    ax.set_title(f"{split} {GROUP_NAMES[g]}", fontsize=6, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--download", action="store_true", help="download MNIST, Fashion-MNIST and CIFAR-10 (login node)")
    ap.add_argument("--pair", default="mnist-mnist", choices=list(PAIRS))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--check", action="store_true", help="print group counts at 100%%, 99%%, 95%% and Core-Only")
    ap.add_argument("--examples", default=None, help="save an example grid (p = 0.95) to this png")
    args = ap.parse_args()

    if args.download:
        download_all(args.data_root)
        print(f"downloaded to {args.data_root}")
    if args.check:
        print(f"pair={args.pair} seed={args.seed}; group counts [y0_s0, y0_s1, y1_s0, y1_s1] (g = 2*y + s)")
        for corr in CORRS:
            sp = build(args.pair, corr, args.seed, args.data_root)
            c = group_counts(sp)
            tr = sp["train"]
            emp = float((tr["s"] == tr["y"]).float().mean())
            print(f"  p={corr:.2f}  train {c['train']} (empirical corr {emp:.4f})  val {c['val']}  test {c['test']}  "
                  f"shape {tuple(tr['x'].shape)}")
        sp = build(args.pair, 0.95, args.seed, args.data_root, variant="coreonly")
        print(f"  coreonly  top-half max pixel = {int(sp['train']['x'][:, :, :32].max())} (must be 0)")
    if args.examples:
        save_examples(build(args.pair, 0.95, args.seed, args.data_root), args.examples)


if __name__ == "__main__":
    main()
