"""Train an age model (Algorithm 1). Run from the project root, e.g.

    python -m src.train --arch resnet50 --epochs 20 --name resnet50
    python -m src.train --arch custom --epochs 25 --lr 1e-3 --name custom

Saves models/<name>.pt (best val MAE), outputs/<name>_history.csv and
outputs/<name>_preds.npz (val+test softmax probabilities with flip-TTA) so the notebook
can evaluate without re-running the GPU.
"""
import argparse
import json
import math
import time

import numpy as np
import pandas as pd
import torch

from . import config as C
from .data import balanced_sampler, gpu_preprocess, load_cache
from .models import age_loss, build_model, dex_outputs, head_params, predict_probs


def seed_everything(seed):
    import random
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def batches(cache, rows, batch_size, device):
    """Yield uint8 GPU batches of cache[rows] in the given order."""
    for i in range(0, len(rows), batch_size):
        idx = rows[i:i + batch_size]
        order = np.argsort(idx)                      # memmap reads are faster in sorted order
        x = np.empty((len(idx), 200, 200, 3), np.uint8)
        x[order] = cache[idx[order]]
        yield torch.from_numpy(x).to(device, non_blocking=True)


@torch.no_grad()
def collect_probs(model, cache, rows, device, tta=True, batch_size=128):
    model.eval()
    out = []
    for xb in batches(cache, rows, batch_size, device):
        x = gpu_preprocess(xb, train=False)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            out.append(predict_probs(model, x, tta=tta).cpu())
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="resnet50")
    ap.add_argument("--name", default=None)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=1, help="epochs with frozen backbone (head only)")
    ap.add_argument("--lr", type=float, default=1e-4, help="backbone LR; head uses 10x")
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--sigma", type=float, default=0.0, help="0 = plain CE (DEX), >0 = Gaussian label distribution")
    ap.add_argument("--l1", type=float, default=0.0, help="weight of L1 loss on the expected age (DLDL-v2)")
    ap.add_argument("--sampler", choices=["sqrt", "balanced", "none"], default="sqrt")
    ap.add_argument("--batch", type=int, default=C.BATCH_SIZE)
    args = ap.parse_args()
    name = args.name or args.arch.split(".")[0]
    seed_everything(C.SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    splits = pd.read_csv(C.SPLITS_CSV)
    cache = load_cache(splits)                       # rows of the cache == rows of splits.csv
    tr_rows, va_rows, te_rows = (np.flatnonzero(splits.split.to_numpy() == s) for s in ("train", "val", "test"))
    ages = torch.tensor(splits.age.to_numpy(), dtype=torch.long)
    groups = splits.group.to_numpy()
    sampler = None if args.sampler == "none" else balanced_sampler(
        groups[tr_rows], power=0.5 if args.sampler == "sqrt" else 1.0)

    model = build_model(args.arch, pretrained=args.arch != "custom").to(device)  # NB: channels_last was 11x slower on this torch 2.14 + cuDNN 9.10 build
    head = head_params(model)
    head_ids = {id(p) for p in head}
    backbone = [p for p in model.parameters() if id(p) not in head_ids]
    opt = torch.optim.AdamW([{"params": backbone, "lr": args.lr}, {"params": head, "lr": args.lr * 10}],
                            weight_decay=args.wd)
    base_lrs = [g["lr"] for g in opt.param_groups]
    steps_per_epoch = len(tr_rows) // args.batch
    total = args.epochs * steps_per_epoch
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    val_ages = ages[va_rows].float()

    best_mae, history, step = math.inf, [], 0
    ckpt = C.MODELS_DIR / f"{name}.pt"
    for epoch in range(1, args.epochs + 1):
        frozen = epoch <= args.warmup and args.arch != "custom"
        for p in backbone:
            p.requires_grad_(not frozen)
        model.train()
        t0, run_loss, n = time.time(), 0.0, 0
        order = np.fromiter(iter(sampler), int) if sampler else np.random.permutation(len(tr_rows))
        rows = tr_rows[order[:steps_per_epoch * args.batch]]       # drop the last incomplete batch
        for b, xb in enumerate(batches(cache, rows, args.batch, device)):
            # cosine LR schedule over all steps (per-step)
            f = 0.5 * (1 + math.cos(math.pi * step / total))
            for g, base in zip(opt.param_groups, base_lrs):
                g["lr"] = base * f
            x = gpu_preprocess(xb, train=True)
            age = ages[rows[b * args.batch:(b + 1) * args.batch]].to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                loss = age_loss(model(x), age, args.sigma, args.l1)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            run_loss += loss.item() * len(x); n += len(x); step += 1

        probs = collect_probs(model, cache, va_rows, device, tta=False)
        pred_age, group_p = dex_outputs(probs)
        val_mae = (pred_age - val_ages).abs().mean().item()
        val_acc = (group_p.argmax(1).numpy() == groups[va_rows]).mean()
        history.append(dict(epoch=epoch, train_loss=run_loss / n, val_mae=val_mae, val_acc=val_acc,
                            lr=opt.param_groups[0]["lr"], secs=time.time() - t0))
        print(json.dumps(history[-1]), flush=True)
        if val_mae < best_mae:
            best_mae = val_mae
            torch.save({"arch": args.arch, "state_dict": model.state_dict(), "args": vars(args), "epoch": epoch}, ckpt)

    pd.DataFrame(history).to_csv(C.OUTPUTS_DIR / f"{name}_history.csv", index=False)
    model.load_state_dict(torch.load(ckpt, map_location=device)["state_dict"])
    np.savez_compressed(C.OUTPUTS_DIR / f"{name}_preds.npz",
                        val=collect_probs(model, cache, va_rows, device).numpy(),
                        test=collect_probs(model, cache, te_rows, device).numpy())
    print(f"done: best val MAE {best_mae:.3f} -> {ckpt}")


if __name__ == "__main__":
    main()
