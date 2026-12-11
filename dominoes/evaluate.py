"""Evaluate a trained Dominoes model: the bars of Figure 2 (Kirichenko et al., Sec. 4.2).

All numbers are worst-group test accuracy (minimum over the four balanced test groups):
  Original   the model on the Original test images;
  Core-Only  the model on the test images with the top half replaced by black;
  Decoded    an l1 logistic regression (sklearn, liblinear) on the model's 64-d penultimate
             features of the Original images, trained on the group-balanced validation set;
  Optimal    a model trained *and* evaluated on Core-Only data: for a --variant coreonly run the
             "Original" test set is already Core-Only, so its worst-group accuracy is the Optimal bar.

Decoding (App. B.2: l1 penalty, C in {0.1, 10, 100, 1000}).  The paper does not say how C is
chosen; we follow the authors' DFR code (App. C): split the validation set in half (stratified by
group), standardise on the first half, fit each C on it, keep the C with the best worst-group
accuracy on the second half, then refit with that C on the whole validation set (standardised on
it) and score the test set (choice C11).  Mean accuracy (test groups are balanced, so plain test
accuracy) is stored too.

    python dominoes/evaluate.py --run_dir logs/dominoes/dom_mnist-mnist_p99_seed1 \
        --data_root $DATA_ROOT/dominoes_src --out_dir results/dominoes

Writes <out_dir>/<run>.json and <run_dir>/features.npz (val/test features, not in git).
"""
import argparse
import json
import os
import sys
import warnings

import numpy as np
import sklearn
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import build, core_only  # noqa: E402
from resnet20 import ResNet20  # noqa: E402
from train import group_acc, pick_device, predict  # noqa: E402

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=FutureWarning)  # sklearn >= 1.8 deprecates `penalty`
C_GRID = [0.1, 10.0, 100.0, 1000.0]


@torch.no_grad()
def extract(model, x_u8, device, bs=1024):
    model.eval()
    return torch.cat([model.features(x_u8[i:i + bs].to(device).float().div_(255)).cpu()
                      for i in range(0, len(x_u8), bs)]).numpy()


def wga_np(pred, y, g):
    accs = [float((pred[g == k] == y[g == k]).mean()) for k in range(4) if (g == k).any()]
    return min(accs), accs


_SK = tuple(int(v) for v in sklearn.__version__.split(".")[:2])


def fit_lr(x, y, C, seed):
    # l1 penalty: scikit-learn >= 1.8 deprecates `penalty` in favour of l1_ratio
    l1 = dict(l1_ratio=1.0) if _SK >= (1, 8) else dict(penalty="l1")
    return LogisticRegression(C=C, solver="liblinear", max_iter=1000, random_state=seed, **l1).fit(x, y)


def decode(fv, yv, gv, ft, yt, gt, seed):
    rng = np.random.default_rng(seed)
    first = np.zeros(len(yv), dtype=bool)
    for k in range(4):  # stratified half split
        ix = rng.permutation(np.nonzero(gv == k)[0])
        first[ix[: len(ix) // 2]] = True
    sc = StandardScaler().fit(fv[first])
    tune = {}
    for C in C_GRID:
        clf = fit_lr(sc.transform(fv[first]), yv[first], C, seed)
        tune[C], _ = wga_np(clf.predict(sc.transform(fv[~first])), yv[~first], gv[~first])
    best_c = max(C_GRID, key=lambda c: (tune[c], -c))  # ties -> stronger regularisation
    sc = StandardScaler().fit(fv)
    clf = fit_lr(sc.transform(fv), yv, best_c, seed)
    pred = clf.predict(sc.transform(ft))
    wga, accs = wga_np(pred, yt, gt)
    return dict(wga=wga, mean=float((pred == yt).mean()), group_accs=accs, C=best_c,
                tune_wga={str(k): v for k, v in tune.items()}, nonzero_coefs=int((clf.coef_ != 0).sum()))


def evaluate_model(model, data, variant, seed, device):
    """The Figure 2 metrics of one model on one Dominoes dataset (shared with eval_dynamics.py).

    Returns ({"train", "original"[, "coreonly", "decoded"]: dict(wga, mean, group_accs, ...)},
    (val_features, test_features) or None).  For a coreonly model "original" is already the
    Core-Only test set, i.e. the Optimal bar.
    """
    te, va, tr = data["test"], data["val"], data["train"]

    def score(x, split):
        pred = predict(model, x, device).argmax(1)
        accs, wga, mean = group_acc(pred, split["y"], split["g"])
        return dict(wga=wga, mean=mean, group_accs=accs)

    res = {}
    res["train"] = score(tr["x"], tr)
    res["original"] = score(te["x"], te)  # for a coreonly run this is already Core-Only data = Optimal
    if variant != "original":
        return res, None
    res["coreonly"] = score(core_only(te["x"]), te)
    fv, ft = extract(model, va["x"], device), extract(model, te["x"], device)
    res["decoded"] = decode(fv, va["y"].numpy(), va["g"].numpy(), ft, te["y"].numpy(), te["g"].numpy(), seed)
    return res, (fv, ft)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--ckpt", default="final_checkpoint.pt")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    run = os.path.basename(os.path.normpath(args.run_dir))
    with open(os.path.join(args.run_dir, "args.json")) as f:
        targs = json.load(f)
    device = pick_device(args.device)
    ck = torch.load(os.path.join(args.run_dir, args.ckpt), map_location=device, weights_only=False)
    model = ResNet20().to(device)
    model.load_state_dict(ck["model"])

    data = build(targs["pair"], targs["corr"], targs["seed"], args.data_root, variant=targs["variant"])
    te, va = data["test"], data["val"]
    res = dict(run=run, pair=targs["pair"], corr=targs["corr"], variant=targs["variant"], seed=targs["seed"],
               epochs_trained=ck["epoch"], epochs_planned=targs["epochs"], train_minutes=round(ck.get("elapsed", 0) / 60, 1),
               group_counts={k: torch.bincount(v["g"], minlength=4).tolist() for k, v in data.items()})

    metrics, feats = evaluate_model(model, data, targs["variant"], targs["seed"], device)
    res.update(metrics)
    if feats is not None:
        fv, ft = feats
        np.savez_compressed(os.path.join(args.run_dir, "features.npz"), val_x=fv, val_y=va["y"].numpy(),
                            val_g=va["g"].numpy(), test_x=ft, test_y=te["y"].numpy(), test_g=te["g"].numpy())

    os.makedirs(args.out_dir, exist_ok=True)
    out = os.path.join(args.out_dir, f"{run}.json")
    with open(out, "w") as f:
        json.dump(res, f, indent=2)
    summary = {k: round(100 * res[k]["wga"], 1) for k in ("original", "coreonly", "decoded") if k in res}
    print(f"{run}: worst-group test acc (%) {summary}; wrote {out}")


if __name__ == "__main__":
    main()
