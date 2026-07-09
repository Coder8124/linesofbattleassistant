"""scripts/bc_train_driver.py — minimal, robust behavioural-cloning trainer.

The stock BehavioralCloningTrainer hits a nondeterministic all-NaN state on
MPS with the CV-parsed video data; this stripped-down loop (plus a finite-grad
guard) trains reliably. Saves a checkpoint in the same format
(`{"model_state": ...}`) that CheckpointBot / evaluate.py expect.

    python -m scripts.bc_train_driver --epochs 30 --out checkpoints/bc_final.pt
"""
from __future__ import annotations

import argparse

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from config import MODEL_CFG, DEVICE
from models.lob_net import LoBNet
from training.behavioral_clone import ReplayDataset, compute_bc_loss


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/datasets")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--out", default="checkpoints/bc_final.pt")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    dev = DEVICE
    train_ds = ReplayDataset(args.data_dir, split="train")
    val_ds   = ReplayDataset(args.data_dir, split="val")
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_dl   = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    model = LoBNet(MODEL_CFG).to(dev)
    opt   = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.01)
    feat_keys = ["terrain_grid", "own_units", "enemy_units",
                 "own_mask", "enemy_mask", "global_feat"]
    print(f"[bc] {len(train_ds)} train / {len(val_ds)} val on {dev}", flush=True)

    best_val = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        tot = n = skipped = 0.0
        for batch in train_dl:
            inp = {k: batch[k].to(dev) for k in feat_keys}
            out = model(inp)
            loss, _ = compute_bc_loss(out, {k: batch[k].to(dev) for k in batch})
            if not torch.isfinite(loss):
                skipped += 1
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(gnorm):
                opt.zero_grad(set_to_none=True)
                skipped += 1
                continue
            opt.step()
            tot += float(loss); n += 1
        sched.step()

        # validation (kept in train() mode — MPS BatchNorm eval is flaky and we
        # only want a rough generalisation signal, not exact stats)
        with torch.no_grad():
            vtot = vn = 0.0
            for batch in val_dl:
                inp = {k: batch[k].to(dev) for k in feat_keys}
                loss, _ = compute_bc_loss(model(inp), {k: batch[k].to(dev) for k in batch})
                if torch.isfinite(loss):
                    vtot += float(loss); vn += 1
        val_loss = vtot / max(vn, 1)
        # Early-stopping: keep the best-generalising weights. The CV labels are
        # noisy, so training loss → 0 is memorisation; val loss is the signal.
        star = ""
        if val_loss < best_val:
            best_val = val_loss
            torch.save({"epoch": epoch, "model_state": model.state_dict()}, args.out)
            star = "  *saved(best)"
        print(f"[bc] epoch {epoch:2d}  train={tot/max(n,1):.4f}  "
              f"val={val_loss:.4f}  skipped={int(skipped)}{star}", flush=True)

    print(f"[bc] best val={best_val:.4f} → {args.out}", flush=True)


if __name__ == "__main__":
    main()
