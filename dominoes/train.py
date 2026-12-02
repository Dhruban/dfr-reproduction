"""Train a ResNet-20 ERM classifier on a Dominoes dataset (Kirichenko et al., App. B.2 recipe).

Paper settings: random initialisation, 500 epochs, SGD, batch size 32, weight decay 1e-3,
initial learning rate 1e-2, cosine annealing.  Our choices where the paper is silent:
momentum 0.9 (C8), no data augmentation (C9), cosine schedule stepped once per epoch down to 0
over the full run (C10), last partial batch kept, final checkpoint used (no early stopping).

The whole dataset is kept on the GPU as a uint8 tensor and batches are sliced from it, so there is
no data-loader overhead.  A checkpoint (model, optimiser, scheduler, RNG states) is written every
--ckpt_every epochs; rerunning the same command resumes from it, so a job killed by the 8-hour
limit loses at most --ckpt_every epochs.

    python dominoes/train.py --data_root $DATA_ROOT/dominoes_src --pair mnist-mnist --corr 0.99 \
        --seed 1 --out_dir logs/dominoes/dom_mnist-mnist_p99_seed1
    # Optimal model: --variant coreonly (trained and evaluated on Core-Only data)

Writes to --out_dir: args.json, command.sh, log.txt (appended), checkpoint.pt (resume),
final_checkpoint.pt, walltime.txt.
"""
import argparse
import json
import math
import os
import shlex
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import PAIRS, build  # noqa: E402
from resnet20 import ResNet20  # noqa: E402


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def predict(model, x_u8, device, bs=1024):
    """Logits for a uint8 image tensor (on any device)."""
    model.eval()
    out = []
    for i in range(0, len(x_u8), bs):
        out.append(model(x_u8[i:i + bs].to(device).float().div_(255)).cpu())
    return torch.cat(out)


def group_acc(pred, y, g):
    accs = [float((pred[g == k] == y[g == k]).float().mean()) if (g == k).any() else float("nan") for k in range(4)]
    finite = [a for a in accs if not math.isnan(a)]
    return accs, min(finite), float((pred == y).float().mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--pair", required=True, choices=list(PAIRS))
    ap.add_argument("--corr", type=float, required=True, help="spurious correlation on train, e.g. 0.99")
    ap.add_argument("--variant", default="original", choices=["original", "coreonly"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--weight_decay", type=float, default=1e-3)
    ap.add_argument("--momentum", type=float, default=0.9)
    ap.add_argument("--ckpt_every", type=int, default=10)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_path = os.path.join(args.out_dir, "checkpoint.pt")
    final_path = os.path.join(args.out_dir, "final_checkpoint.pt")
    if os.path.exists(final_path):
        print(f"{final_path} exists: training already finished, nothing to do")
        return
    log_f = open(os.path.join(args.out_dir, "log.txt"), "a")

    def log(msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_f.write(line + "\n"); log_f.flush()

    with open(os.path.join(args.out_dir, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    with open(os.path.join(args.out_dir, "command.sh"), "w") as f:
        f.write("python " + " ".join(shlex.quote(a) for a in sys.argv) + "\n")

    device = pick_device(args.device)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        log(f"GPU: {torch.cuda.get_device_name(0)}; torch {torch.__version__}")

    data = build(args.pair, args.corr, args.seed, args.data_root, variant=args.variant)
    xtr = data["train"]["x"].to(device)
    ytr = data["train"]["y"].to(device)
    counts = {k: torch.bincount(v["g"], minlength=4).tolist() for k, v in data.items()}
    log(f"data {args.pair} corr={args.corr} variant={args.variant} seed={args.seed}: group counts {counts}")

    model = ResNet20().to(device)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    gen = torch.Generator().manual_seed(args.seed)
    start_epoch, elapsed_prev = 0, 0.0

    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        gen.set_state(ck["gen"]); torch.set_rng_state(ck["cpu_rng"])
        start_epoch, elapsed_prev = ck["epoch"], ck.get("elapsed", 0.0)
        log(f"resumed from {ckpt_path} at epoch {start_epoch}")

    def save(epoch, elapsed, path):
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        gen=gen.get_state(), cpu_rng=torch.get_rng_state(), epoch=epoch, elapsed=elapsed,
                        args=vars(args)), path + ".tmp")
        os.replace(path + ".tmp", path)

    n = len(ytr)
    t0 = time.time()
    t_epoch, last_logged = time.time(), start_epoch
    for epoch in range(start_epoch, args.epochs):
        model.train()
        perm = torch.randperm(n, generator=gen).to(device)
        tot_loss, tot_correct = torch.zeros((), device=device), torch.zeros((), device=device)
        for i in range(0, n, args.batch_size):
            idx = perm[i:i + args.batch_size]
            xb = xtr[idx].float().div_(255)
            yb = ytr[idx]
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot_loss += loss.detach() * len(idx)
            tot_correct += (logits.argmax(1) == yb).sum()
        sched.step()
        done = epoch + 1
        if done % args.ckpt_every == 0 or done == args.epochs or done == start_epoch + 1:
            sec = (time.time() - t_epoch) / (done - last_logged)
            pv = predict(model, data["val"]["x"], device).argmax(1)
            vaccs, vwga, vmean = group_acc(pv, data["val"]["y"], data["val"]["g"])
            log(f"epoch {done}/{args.epochs} lr {opt.param_groups[0]['lr']:.2e} train loss "
                f"{float(tot_loss) / n:.4f} acc {float(tot_correct) / n:.4f} | val worst {vwga:.4f} mean {vmean:.4f} "
                f"groups {[round(a, 3) for a in vaccs]} | {sec:.2f} s/epoch")
            if done % args.ckpt_every == 0 or done == args.epochs:
                save(done, elapsed_prev + time.time() - t0, ckpt_path)
            t_epoch, last_logged = time.time(), done

    elapsed = elapsed_prev + time.time() - t0
    save(args.epochs, elapsed, final_path)
    msg = f"trained {os.path.basename(os.path.normpath(args.out_dir))}: {elapsed / 60:.1f} min of training ({args.epochs} epochs)"
    with open(os.path.join(args.out_dir, "walltime.txt"), "w") as f:
        f.write(msg + "\n")
    log(msg)


if __name__ == "__main__":
    main()
