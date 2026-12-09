"""Train a CelebA base model exactly as the authors' train_classifier.py does, but resumably.

    python celeba_train.py --repo $REPO --output_dir logs/celeba/base_seed1 --data_dir $CELEBA_DIR \
        --pretrained_model --augment_data --num_epochs 50 --weight_decay 1e-4 --batch_size 128 \
        --init_lr 1e-3 --eval_freq 10 --seed 1 [--num_minority_groups_remove 1]

Why this file exists. 50 CelebA epochs of ResNet-50 on one V100 take roughly 7-9 hours, about the
8-hour Slurm limit. The authors' script cannot be resumed: its --resume loads weights only and starts
again at epoch 0, with fresh SGD momentum and the RNG reset to the seed (so a second job would repeat the
first job's shuffling and augmentation). This script is the authors' training loop, line for line,
plus a full-state checkpoint (weights, SGD momentum, epoch, all RNG states) after every epoch.
Run the same command again and it continues where it stopped. The run is bit-identical to an
uninterrupted one (checked on CPU by celeba_test.py).

What is the authors' and what is ours:
  * the dataset class, transforms, loaders, minority-group removal, model, optimiser, loss, seed
    handling, metrics (utils.evaluate / update_dict / get_results) and the log.txt format are the
    authors', imported from their unmodified repository (--repo) or copied verbatim;
  * ours: checkpoint.pt (full state), resume, epoch_times.csv, the time-limit guard (stops cleanly
    between epochs when the next epoch would not fit in the Slurm job), --stop_after_epochs (tests),
    and --device cpu (local tests only; it maps the authors' .cuda() calls to no-ops).
  * not reproduced: the authors' TensorBoard image grid and the multitask/predict_place options,
    which the CelebA experiments do not use. TensorBoard scalars are still written.
final_checkpoint.pt is model.state_dict(), the authors' format, so dfr_evaluate_spurious.py reads it.
"""
import argparse
import csv
import json
import os
import random
import subprocess
import sys
import time
from functools import partial

import numpy as np
import torch
import torchvision
import tqdm


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Resumable copy of the authors' train_classifier.py (CelebA).")
    p.add_argument("--repo", default=os.environ.get("REPO"), help="the authors' deep_feature_reweighting checkout")
    # the authors' options used by the CelebA commands (same names and defaults)
    p.add_argument("--data_dir", type=str, default=None)
    p.add_argument("--test_wb_dir", type=str, default=None, help="defaults to --data_dir")
    p.add_argument("--output_dir", type=str, default="logs/")
    p.add_argument("--pretrained_model", action="store_true")
    p.add_argument("--reweight_classes", action="store_true")
    p.add_argument("--reweight_places", action="store_true")
    p.add_argument("--reweight_groups", action="store_true")
    p.add_argument("--augment_data", action="store_true")
    p.add_argument("--scheduler", action="store_true")
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--num_epochs", type=int, default=300)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--momentum_decay", type=float, default=0.9)
    p.add_argument("--init_lr", type=float, default=0.001)
    p.add_argument("--eval_freq", type=int, default=1)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--num_minority_groups_remove", type=int, default=0)
    # ours
    p.add_argument("--num_workers", type=int, default=4, help="the authors hard-code 4")
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"], help="cpu: local tests only")
    p.add_argument("--stop_after_epochs", type=int, default=None,
                   help="stop after this many epochs in THIS invocation (tests / pilot of the resume path)")
    p.add_argument("--time_left", default=None,
                   help="time left in the job, Slurm format ([D-]HH:MM:SS); default: asked from squeue "
                        "when SLURM_JOB_ID is set, else no limit")
    p.add_argument("--safety_minutes", type=float, default=10.0,
                   help="stop when the next epoch would end less than this many minutes before the limit")
    args = p.parse_args(argv)
    if args.test_wb_dir is None:
        args.test_wb_dir = args.data_dir
    if not args.repo:
        p.error("--repo (or $REPO) is required")
    return args


def slurm_seconds(s):
    """'1-02:03:04', '02:03:04', '03:04' or '04' -> seconds."""
    days = 0
    if "-" in s:
        d, s = s.split("-", 1)
        days = int(d)
    parts = [int(x) for x in s.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0)
    h, m, sec = parts
    return days * 86400 + h * 3600 + m * 60 + sec


def job_deadline(args):
    left = args.time_left
    if left is None and os.environ.get("SLURM_JOB_ID"):
        try:
            left = subprocess.run(["squeue", "-h", "-j", os.environ["SLURM_JOB_ID"], "-o", "%L"],
                                  capture_output=True, text=True, timeout=30).stdout.strip()
        except Exception as e:  # noqa: BLE001
            print(f"could not read the job's time limit from squeue ({e}); no time guard")
            left = None
    if not left or left in ("UNLIMITED", "NOT_SET", "INVALID"):
        return None
    try:
        return time.time() + slurm_seconds(left.splitlines()[0].strip())
    except (ValueError, IndexError):
        print(f"could not parse the job's time left ({left[:80]!r}); no time guard")
        return None


def save_atomic(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def rng_state(device):
    st = {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate()}
    if device == "cuda":
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def set_rng_state(st, device):
    torch.set_rng_state(st["torch"])
    np.random.set_state(st["numpy"])
    random.setstate(st["python"])
    if device == "cuda" and "cuda" in st:
        torch.cuda.set_rng_state_all(st["cuda"])


def cpu_cuda_noop():
    """--device cpu: the authors' utils.evaluate calls .cuda(); make it a no-op (local tests only)."""
    torch.Tensor.cuda = lambda self, *a, **k: self
    torch.nn.Module.cuda = lambda self, *a, **k: self


def main(argv=None):
    args = parse_args(argv)
    if args.device == "cpu":
        cpu_cuda_noop()
    sys.path.insert(0, os.path.abspath(os.path.expanduser(args.repo)))
    from torch.utils.tensorboard import SummaryWriter
    from wb_data import WaterBirdsDataset, get_loader, get_transform_cub, log_data  # authors'
    from utils import Logger, AverageMeter, set_seed, evaluate, get_y_p, update_dict, get_results, write_dict_to_tb  # authors'

    assert args.reweight_groups + args.reweight_classes <= 1
    out = args.output_dir
    ckpt_path = os.path.join(out, "checkpoint.pt")
    final_path = os.path.join(out, "final_checkpoint.pt")
    if os.path.exists(final_path):
        print(f"{final_path} exists: training already finished, nothing to do")
        return 0
    resuming = os.path.exists(ckpt_path)
    deadline = job_deadline(args)
    t_job = time.time()
    if deadline is None:
        print("time guard: off (no time limit known); a job killed at its limit loses at most the current epoch")
    else:
        print(f"time guard: {(deadline - t_job) / 60:.0f} min left in this job; stops between epochs "
              f"{args.safety_minutes:.0f} min early")

    # ---- as in train_classifier.py --------------------------------------------------------------------
    print("Preparing directory %s" % out)
    os.makedirs(out, exist_ok=True)
    if not resuming:
        with open(os.path.join(out, "command.sh"), "w") as f:
            f.write(" ".join(sys.argv) + "\n")
        with open(os.path.join(out, "args.json"), "w") as f:
            f.write(json.dumps(vars(args)))
    else:  # the run's settings must not change between jobs
        saved = json.load(open(os.path.join(out, "args.json")))
        keys = ["data_dir", "pretrained_model", "augment_data", "scheduler", "batch_size", "num_epochs", "weight_decay",
                "momentum_decay", "init_lr", "eval_freq", "seed", "num_minority_groups_remove", "num_workers",
                "reweight_groups", "reweight_classes", "reweight_places"]
        diff = {k: (saved.get(k), getattr(args, k)) for k in keys if saved.get(k) != getattr(args, k)}
        if diff:
            raise SystemExit(f"refusing to resume {out} with different settings (saved, now): {diff}")

    set_seed(args.seed)

    writer = SummaryWriter(log_dir=out)
    logger = Logger(os.path.join(out, "log.txt"), mode="a" if resuming else "w")

    target_resolution = (224, 224)
    train_transform = get_transform_cub(target_resolution=target_resolution, train=True, augment_data=args.augment_data)
    test_transform = get_transform_cub(target_resolution=target_resolution, train=False, augment_data=args.augment_data)

    trainset = WaterBirdsDataset(basedir=args.data_dir, split="train", transform=train_transform)
    testset_dict = {
        "wb": WaterBirdsDataset(basedir=args.test_wb_dir, split="test", transform=test_transform),
        "wb_val": WaterBirdsDataset(basedir=args.test_wb_dir, split="val", transform=test_transform),
    }

    if args.num_minority_groups_remove > 0:
        print("Removing minority groups")
        print("Initial groups", np.bincount(trainset.group_array))
        group_counts = trainset.group_counts
        minority_groups = np.argsort(group_counts.numpy())[:args.num_minority_groups_remove]
        idx = np.where(np.logical_and.reduce(
            [trainset.group_array != g for g in minority_groups], initial=True))[0]
        trainset.y_array = trainset.y_array[idx]
        trainset.group_array = trainset.group_array[idx]
        trainset.confounder_array = trainset.confounder_array[idx]
        trainset.filename_array = trainset.filename_array[idx]
        trainset.metadata_df = trainset.metadata_df.iloc[idx]
        print("Final groups", np.bincount(trainset.group_array))

    loader_kwargs = {"batch_size": args.batch_size, "num_workers": args.num_workers, "pin_memory": True}
    train_loader = get_loader(
        trainset, train=True, reweight_groups=args.reweight_groups,
        reweight_classes=args.reweight_classes, reweight_places=args.reweight_places, **loader_kwargs)
    test_loader_dict = {}
    for test_name, testset_v in testset_dict.items():
        test_loader_dict[test_name] = get_loader(
            testset_v, train=False, reweight_groups=None, reweight_classes=None, reweight_places=None, **loader_kwargs)

    get_yp_func = partial(get_y_p, n_places=trainset.n_places)
    if not resuming:
        log_data(logger, trainset, testset_dict["wb"], get_yp_func=get_yp_func)

    n_classes = trainset.n_classes
    model = torchvision.models.resnet50(pretrained=args.pretrained_model)
    d = model.fc.in_features
    model.fc = torch.nn.Linear(d, n_classes)
    dev = torch.device(args.device)
    model.to(dev)

    optimizer = torch.optim.SGD(
        model.parameters(), lr=args.init_lr, momentum=args.momentum_decay, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.num_epochs) if args.scheduler else None
    criterion = torch.nn.CrossEntropyLoss()

    # ---- ours: resume ---------------------------------------------------------------------------------------
    start_epoch = 0
    if resuming:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        if scheduler is not None:
            scheduler.load_state_dict(ck["scheduler"])
        set_rng_state(ck["rng"], args.device)
        start_epoch = ck["epoch"] + 1
        logger.write(f"[resumed from {ckpt_path} at epoch {start_epoch} (job {os.environ.get('SLURM_JOB_ID', '-')})]\n")
        print(f"resuming at epoch {start_epoch} of {args.num_epochs}")
    logger.flush()

    times_path = os.path.join(out, "epoch_times.csv")
    new_times = not os.path.exists(times_path)
    times_f = open(times_path, "a", newline="")
    times_w = csv.writer(times_f)
    if new_times:
        times_w.writerow(["epoch", "train_s", "eval_s", "total_s", "job_id", "finished_at"])
    epoch_secs = []
    done_here = 0

    # ---- train loop: the authors' -------------------------------------------------------------------------
    for epoch in range(start_epoch, args.num_epochs):
        t0 = time.time()
        model.train()
        loss_meter = AverageMeter()
        acc_groups = {g_idx: AverageMeter() for g_idx in range(trainset.n_groups)}

        for batch in tqdm.tqdm(train_loader):
            x, y, g, p = batch
            x, y, p = x.to(dev), y.to(dev), p.to(dev)

            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            loss_meter.update(loss, x.size(0))
            update_dict(acc_groups, y, g, logits)

        if args.scheduler:
            scheduler.step()
        logger.write(f"Epoch {epoch}\t Loss: {loss_meter.avg}\n")
        results = get_results(acc_groups, get_yp_func)
        logger.write("Train results \n")
        logger.write(str(results) + "\n")
        write_dict_to_tb(writer, results, "train/", epoch)
        t1 = time.time()

        if epoch % args.eval_freq == 0:
            for test_name, test_loader in test_loader_dict.items():
                results = evaluate(model, test_loader, get_yp_func, False, False)
                tag = "wb_birds" if test_name == "wb" else test_name
                write_dict_to_tb(writer, results, "test_{}/".format(tag), epoch)
                logger.write("Test results \n")
                logger.write(str(results))
        logger.write("\n")
        logger.flush()
        t2 = time.time()

        # ---- ours: full-state checkpoint after every epoch ------------------------------------------------
        save_atomic({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                     "scheduler": scheduler.state_dict() if scheduler is not None else None,
                     "epoch": epoch, "rng": rng_state(args.device), "args": vars(args)}, ckpt_path)
        t3 = time.time()
        times_w.writerow([epoch, round(t1 - t0, 1), round(t2 - t1, 1), round(t3 - t0, 1),
                          os.environ.get("SLURM_JOB_ID", "-"), time.strftime("%Y-%m-%d %H:%M:%S")])
        times_f.flush()
        epoch_secs.append(t3 - t0)
        done_here += 1

        if epoch + 1 < args.num_epochs:
            if args.stop_after_epochs is not None and done_here >= args.stop_after_epochs:
                print(f"stopping after {done_here} epoch(s) in this invocation (--stop_after_epochs); rerun to resume")
                return 0
            if deadline is not None:
                # the next epoch may also evaluate; budget for the slowest epoch seen so far, plus a margin
                need = 1.15 * max(epoch_secs) + 60 * args.safety_minutes
                if time.time() + need > deadline:
                    msg = (f"[stopping after epoch {epoch}: {(deadline - time.time()) / 60:.0f} min left in the job, "
                           f"the next epoch needs about {need / 60:.0f} min; the next job resumes at epoch {epoch + 1}]\n")
                    logger.write(msg)
                    logger.flush()
                    return 0

    torch.save(model.state_dict(), final_path)
    logger.write(f"[finished {args.num_epochs} epochs; this job ran {done_here} epoch(s) in {(time.time() - t_job) / 60:.0f} min]\n")
    logger.flush()
    times_f.close()
    writer.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
