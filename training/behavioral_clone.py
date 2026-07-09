"""
training/behavioral_clone.py — Phase-1 imitation learning.

Trains LoBNet to mimic actions observed in human gameplay videos.
Parsed (state, action) pairs are loaded from disk as numpy arrays
produced by data_collection/parse_game_state.py.

Loss:
  L = λ_order    * CE(order_logits,    order_labels)
    + λ_waypoint  * CE(waypoint_logits, waypoint_labels)   [position orders only]
    + λ_target    * CE(target_logits,   target_labels)      [seek/shoot only]
    + λ_value     * MSE(value,          outcome_labels)
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from config import (
    DEVICE, DTYPE, GRID_H, GRID_W, WAYPOINT_GRID_H, WAYPOINT_GRID_W,
    MAX_UNITS, MAX_WAYPOINTS, NUM_ORDERS, TRAIN_CFG, TrainConfig,
)
from models.lob_net import LoBNet, LoBNetOutput


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class ReplayDataset(Dataset):
    """
    Each sample is one (game_state, action, outcome) triple stored as a
    .npz file produced by parse_game_state.py.

    Expected keys per .npz:
        terrain_grid : (NUM_TERRAIN_CHANNELS, GRID_H, GRID_W)  float32
        own_units    : (MAX_UNITS, UNIT_FEAT_DIM)               float32
        enemy_units  : (MAX_UNITS, UNIT_FEAT_DIM)               float32
        own_mask     : (MAX_UNITS,)                              bool
        enemy_mask   : (MAX_UNITS,)                             bool
        global_feat  : (8,)                                     float32
        order_types  : (MAX_UNITS,)                             int64  (-1=no unit)
        waypoint_xy  : (MAX_UNITS, MAX_WAYPOINTS, 2)            float32 normalised [0,1]
        waypoint_mask: (MAX_UNITS, MAX_WAYPOINTS)               bool
        target_idx   : (MAX_UNITS,)                             int64  (-1=N/A)
        outcome      : scalar float32  (-1/0/+1)
    """

    def __init__(self, data_dir: str | Path, split: str = "train", split_ratio: float = 0.9):
        self.samples: list[Path] = sorted(Path(data_dir).glob("*.npz"))
        n = len(self.samples)
        if n == 0:
            raise FileNotFoundError(f"No .npz files found in {data_dir}")
        cut = int(n * split_ratio)
        self.samples = self.samples[:cut] if split == "train" else self.samples[cut:]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        d = np.load(self.samples[idx], allow_pickle=False)
        return {
            "terrain_grid":  torch.from_numpy(d["terrain_grid"]),
            "own_units":     torch.from_numpy(d["own_units"]),
            "enemy_units":   torch.from_numpy(d["enemy_units"]),
            "own_mask":      torch.from_numpy(d["own_mask"]),
            "enemy_mask":    torch.from_numpy(d["enemy_mask"]),
            "global_feat":   torch.from_numpy(d["global_feat"]),
            # Labels
            "order_types":   torch.from_numpy(d["order_types"].astype(np.int64)),
            "waypoint_xy":   torch.from_numpy(d["waypoint_xy"]),
            "waypoint_mask": torch.from_numpy(d["waypoint_mask"]),
            "target_idx":    torch.from_numpy(d["target_idx"].astype(np.int64)),
            "outcome":       torch.tensor(float(d["outcome"]), dtype=torch.float32),
        }


# ---------------------------------------------------------------------------
# Loss computation
# ---------------------------------------------------------------------------

def compute_bc_loss(
    out:    LoBNetOutput,
    batch:  dict[str, torch.Tensor],
    lambda_order:    float = 1.0,
    lambda_waypoint: float = 0.5,
    lambda_target:   float = 0.5,
    lambda_value:    float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """
    Returns (total_loss, metrics_dict).
    Ignores slots where order_types == -1 (padding).
    """
    order_labels    = batch["order_types"]    # (B, MAX_UNITS)
    waypoint_xy     = batch["waypoint_xy"]    # (B, MAX_UNITS, MAX_WP, 2)
    waypoint_mask   = batch["waypoint_mask"]  # (B, MAX_UNITS, MAX_WP)
    target_labels   = batch["target_idx"]     # (B, MAX_UNITS)
    outcomes        = batch["outcome"]        # (B,)

    device = out.order_logits.device
    B, N, _ = out.order_logits.shape
    # Waypoint logits live at the CNN-downsampled resolution (WAYPOINT_GRID_H x WAYPOINT_GRID_W)
    G = WAYPOINT_GRID_H * WAYPOINT_GRID_W

    # ── Order type loss ───────────────────────────────────────────────── #
    valid_units = (order_labels >= 0)                          # (B, N)
    if valid_units.any():
        ol_flat   = out.order_logits[valid_units]              # (?, NUM_ORDERS)
        lbl_flat  = order_labels[valid_units]                  # (?,)
        order_loss = F.cross_entropy(ol_flat, lbl_flat)
    else:
        order_loss = torch.tensor(0.0, device=device)

    # ── Waypoint loss ─────────────────────────────────────────────────── #
    # Convert normalised (x, y) → waypoint-grid cell index (1/8 resolution).
    # Pairs with cell-center encoding `(col + 0.5) / GRID_*` for a clean
    # round-trip: floor(norm * WAYPOINT_GRID_*) recovers the original cell.
    wp_col = (waypoint_xy[..., 0] * WAYPOINT_GRID_W).long().clamp(0, WAYPOINT_GRID_W - 1)
    wp_row = (waypoint_xy[..., 1] * WAYPOINT_GRID_H).long().clamp(0, WAYPOINT_GRID_H - 1)
    wp_cell = wp_row * WAYPOINT_GRID_W + wp_col               # (B, N, MAX_WP)

    # Mask: valid units AND valid waypoints
    wp_valid = valid_units.unsqueeze(-1) & waypoint_mask       # (B, N, MAX_WP)

    # Which units have position-based orders? (order types 0, 3, 4)
    pos_orders_mask = torch.isin(order_labels, torch.tensor([0, 3, 4], device=device))
    wp_valid = wp_valid & pos_orders_mask.unsqueeze(-1)

    if wp_valid.any():
        wl = out.waypoint_logits                               # (B, N, MAX_WP, G)
        wl_flat   = wl[wp_valid]                               # (?, G)
        cell_flat = wp_cell[wp_valid]                          # (?,)
        waypoint_loss = F.cross_entropy(wl_flat.float(), cell_flat)
    else:
        waypoint_loss = torch.tensor(0.0, device=device)

    # ── Target loss ───────────────────────────────────────────────────── #
    seek_shoot_mask = torch.isin(order_labels, torch.tensor([1, 2], device=device))
    tgt_valid = valid_units & seek_shoot_mask & (target_labels >= 0)

    if tgt_valid.any():
        tl_flat  = out.target_logits[tgt_valid]                # (?, MAX_UNITS)
        tlbl_flat= target_labels[tgt_valid]                    # (?,)
        target_loss = F.cross_entropy(tl_flat.float(), tlbl_flat)
    else:
        target_loss = torch.tensor(0.0, device=device)

    # ── Value loss ────────────────────────────────────────────────────── #
    value_loss = F.mse_loss(out.value.squeeze(-1), outcomes.to(device))

    total = (lambda_order    * order_loss
           + lambda_waypoint * waypoint_loss
           + lambda_target   * target_loss
           + lambda_value    * value_loss)

    metrics = {
        "loss/total":    total.item(),
        "loss/order":    order_loss.item(),
        "loss/waypoint": waypoint_loss.item(),
        "loss/target":   target_loss.item(),
        "loss/value":    value_loss.item(),
    }
    return total, metrics


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class BehavioralCloningTrainer:
    def __init__(
        self,
        model:      LoBNet,
        data_dir:   str,
        cfg:        TrainConfig = TRAIN_CFG,
        device:     torch.device = DEVICE,
    ):
        self.model   = model.to(device)
        self.cfg     = cfg
        self.device  = device
        self.data_dir = data_dir

        # Data
        train_ds = ReplayDataset(data_dir, split="train")
        val_ds   = ReplayDataset(data_dir, split="val")
        self.train_loader = DataLoader(
            train_ds, batch_size=cfg.bc_batch_size, shuffle=True,
            num_workers=cfg.num_workers, pin_memory=(device.type != "mps"),
        )
        self.val_loader = DataLoader(
            val_ds, batch_size=cfg.bc_batch_size, shuffle=False,
            num_workers=cfg.num_workers,
        )

        # Optimizer
        self.optimizer = AdamW(
            model.parameters(), lr=cfg.bc_lr, weight_decay=cfg.bc_weight_decay
        )
        self.scheduler = CosineAnnealingLR(
            self.optimizer, T_max=cfg.bc_epochs, eta_min=cfg.bc_lr * 0.01
        )

        # Mixed precision scaler (not supported on MPS — skip)
        self.use_amp = (device.type == "cuda")
        self.scaler  = torch.cuda.amp.GradScaler(enabled=self.use_amp)

        self.ckpt_dir = Path(cfg.checkpoint_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

        # TensorBoard
        try:
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(log_dir=str(self.ckpt_dir / "tb_bc"))
        except ImportError:
            self.writer = None

        self.global_step = 0

    def train(self) -> None:
        print(f"[BC] Training on {self.device} | "
              f"{len(self.train_loader.dataset)} train / "
              f"{len(self.val_loader.dataset)} val samples")

        for epoch in range(1, self.cfg.bc_epochs + 1):
            train_metrics = self._run_epoch(epoch, training=True)
            val_metrics   = self._run_epoch(epoch, training=False)
            self.scheduler.step()

            if epoch % self.cfg.log_interval == 0:
                self._log(epoch, train_metrics, val_metrics)

            if epoch % self.cfg.save_interval == 0:
                self.save(epoch)

        self.save("final")
        if self.writer:
            self.writer.close()

    def _run_epoch(
        self, epoch: int, training: bool
    ) -> dict[str, float]:
        loader = self.train_loader if training else self.val_loader
        self.model.train(training)

        totals: dict[str, float] = {}
        n_batches = 0

        with torch.set_grad_enabled(training):
            for batch in loader:
                batch = self._to_device(batch)
                inputs = {k: batch[k] for k in
                          ["terrain_grid", "own_units", "enemy_units",
                           "own_mask", "enemy_mask", "global_feat"]}

                if self.use_amp:
                    with torch.cuda.amp.autocast():
                        out  = self.model(inputs)
                        loss, metrics = compute_bc_loss(out, batch)
                else:
                    out  = self.model(inputs)
                    loss, metrics = compute_bc_loss(out, batch)

                # Skip non-finite batches so one bad step can't poison every
                # weight into NaN for the rest of training (seen on MPS with the
                # noisier CV-parsed video data).
                if not torch.isfinite(loss):
                    if training:
                        self.optimizer.zero_grad(set_to_none=True)
                    continue

                if training:
                    self.optimizer.zero_grad(set_to_none=True)
                    if self.use_amp:
                        self.scaler.scale(loss).backward()
                        self.scaler.unscale_(self.optimizer)
                        nn.utils.clip_grad_norm_(
                            self.model.parameters(), self.cfg.bc_grad_clip
                        )
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                    else:
                        loss.backward()
                        gnorm = nn.utils.clip_grad_norm_(
                            self.model.parameters(), self.cfg.bc_grad_clip
                        )
                        # A finite loss can still yield non-finite grads; stepping
                        # then turns every weight into NaN. Skip those steps.
                        if torch.isfinite(gnorm):
                            self.optimizer.step()
                        else:
                            self.optimizer.zero_grad(set_to_none=True)
                            continue

                    if self.writer:
                        for k, v in metrics.items():
                            self.writer.add_scalar(f"train/{k}", v, self.global_step)
                    self.global_step += 1

                for k, v in metrics.items():
                    totals[k] = totals.get(k, 0.0) + v
                n_batches += 1

        return {k: v / max(n_batches, 1) for k, v in totals.items()}

    def _to_device(self, batch: dict) -> dict:
        return {
            k: v.to(self.device, non_blocking=True) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
        }

    def _log(self, epoch: int, train: dict, val: dict) -> None:
        print(
            f"[BC] epoch {epoch:3d}  "
            f"train_loss={train.get('loss/total', 0):.4f}  "
            f"val_loss={val.get('loss/total', 0):.4f}  "
            f"val_order={val.get('loss/order', 0):.4f}"
        )
        if self.writer:
            for k, v in val.items():
                self.writer.add_scalar(f"val/{k}", v, epoch)

    def save(self, tag) -> None:
        path = self.ckpt_dir / f"bc_{tag}.pt"
        torch.save({
            "epoch":       tag,
            "model_state": self.model.state_dict(),
            "opt_state":   self.optimizer.state_dict(),
        }, path)
        print(f"[BC] Saved checkpoint → {path}")

    @classmethod
    def load_checkpoint(
        cls, path: str, model: LoBNet, device: torch.device = DEVICE
    ) -> None:
        ckpt = torch.load(path, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        print(f"[BC] Loaded checkpoint from {path}")
