"""
train.py — Main entry point for Lines of Battle AI training.

Stages
──────
  0  collect   Download videos and extract/parse frames into .npz samples
  1  bc        Behavioural cloning on parsed human gameplay data
  2  rl         Self-play PPO fine-tuning
  3  bc+rl      Run both stages sequentially

Usage examples
──────────────
  # Full pipeline (collect → BC → RL)
  python train.py --stage bc+rl

  # Only behavioural cloning (assumes data already collected)
  python train.py --stage bc --data-dir data/datasets

  # Only RL self-play starting from a BC checkpoint
  python train.py --stage rl --resume checkpoints/bc_final.pt

  # Only data collection
  python train.py --stage collect

  # Quick smoke-test with tiny model
  python train.py --stage rl --debug
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch

from config import (
    DEVICE, MODEL_CFG, TRAIN_CFG, DATA_CFG,
    ModelConfig, TrainConfig, DataConfig,
)
from models.lob_net import LoBNet
from training.behavioral_clone import BehavioralCloningTrainer
from training.self_play import SelfPlayTrainer


# ---------------------------------------------------------------------------
# Seed everything
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Data collection
# ---------------------------------------------------------------------------

def run_collect(cfg: DataConfig) -> None:
    print("=" * 60)
    print("STAGE 0 — Data Collection")
    print("=" * 60)

    from data_collection.download_videos import VideoDownloader
    from data_collection.extract_frames  import FrameExtractor
    from data_collection.parse_game_state import GameStateParser

    # 1. Download videos
    dl = VideoDownloader(cfg)
    dl.download_all_configured()
    print(f"  Videos downloaded: {dl.n_downloaded}")

    # 2. Extract frames
    extractor = FrameExtractor(cfg, game_only=True)
    n_frames = extractor.extract_all(cfg.video_dir)
    print(f"  Frames extracted: {n_frames}")

    # 3. Parse game states
    parser = GameStateParser(cfg)
    n_samples = parser.process_all_frames()
    print(f"  Training samples created: {n_samples}")


# ---------------------------------------------------------------------------
# Behavioural cloning
# ---------------------------------------------------------------------------

def run_bc(
    model:    LoBNet,
    cfg:      TrainConfig,
    data_dir: str,
    device:   torch.device,
) -> None:
    print("=" * 60)
    print("STAGE 1 — Behavioural Cloning")
    print("=" * 60)
    print(f"  Device : {device}")
    print(f"  Model  : {model.num_parameters:,} parameters")
    print(f"  Data   : {data_dir}")

    trainer = BehavioralCloningTrainer(
        model    = model,
        data_dir = data_dir,
        cfg      = cfg,
        device   = device,
    )
    trainer.train()


# ---------------------------------------------------------------------------
# Self-play RL
# ---------------------------------------------------------------------------

def run_rl(
    model:       LoBNet,
    cfg:         TrainConfig,
    device:      torch.device,
    n_per_team:  int = 6,
    max_turns:   int = 80,
    start_epoch: int = 0,
) -> None:
    print("=" * 60)
    print("STAGE 2 — Self-play PPO")
    print("=" * 60)
    print(f"  Device     : {device}")
    print(f"  Model      : {model.num_parameters:,} parameters")
    print(f"  Units/team : {n_per_team}")

    trainer = SelfPlayTrainer(
        model        = model,
        cfg          = cfg,
        device       = device,
        n_per_team   = n_per_team,
        max_turns    = max_turns,
    )
    trainer.train(start_epoch=start_epoch)


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Lines of Battle AI Training",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--stage", choices=["collect", "bc", "rl", "bc+rl"],
        default="bc+rl", help="Which training stage to run",
    )
    p.add_argument("--data-dir",  default=DATA_CFG.datasets_dir,
                   help="Directory of .npz training samples (for BC)")
    p.add_argument("--resume",    default=None,
                   help="Path to checkpoint to resume from")
    p.add_argument("--device",    default=None,
                   help="Override device (mps / cuda / cpu)")
    p.add_argument("--n-per-team",type=int, default=6,
                   help="Units per team for self-play")
    p.add_argument("--max-turns", type=int, default=80,
                   help="Maximum turns per self-play episode")
    p.add_argument("--seed",      type=int, default=42)
    p.add_argument("--debug",     action="store_true",
                   help="Use tiny model + few epochs for smoke testing")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    set_seed(args.seed)

    # Device override
    device = torch.device(args.device) if args.device else DEVICE
    print(f"[TRAIN] Using device: {device}")

    # Model config (shrink for debug mode)
    model_cfg = ModelConfig()
    train_cfg = TrainConfig()

    if args.debug:
        print("[TRAIN] Debug mode — using tiny model + 2 epochs")
        model_cfg.n_layers      = 2
        model_cfg.d_model       = 64
        model_cfg.d_ff          = 256
        model_cfg.n_heads       = 4
        model_cfg.cnn_channels  = [16, 32, 64, 64]  # keep 4 layers so spatial size stays 9×16
        train_cfg.bc_epochs     = 2
        train_cfg.ppo_epochs    = 4
        train_cfg.ppo_steps_per_epoch = 64
        train_cfg.bc_batch_size = 4

    # Build model
    model = LoBNet(model_cfg).to(device)

    # Load checkpoint if resuming
    start_epoch = 0
    if args.resume:
        ckpt_path = Path(args.resume)
        if not ckpt_path.exists():
            print(f"[TRAIN] ERROR: checkpoint not found: {ckpt_path}")
            sys.exit(1)
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        start_epoch = ckpt.get("epoch", 0)
        if isinstance(start_epoch, int):
            start_epoch = start_epoch
        print(f"[TRAIN] Resumed from {ckpt_path} (epoch {start_epoch})")

    # Run requested stage(s)
    if args.stage in ("collect", "bc+rl"):
        run_collect(DATA_CFG)

    if args.stage in ("bc", "bc+rl"):
        run_bc(model, train_cfg, args.data_dir, device)
        # After BC, save as starting point for RL
        bc_path = Path(train_cfg.checkpoint_dir) / "bc_final.pt"
        if bc_path.exists():
            ckpt = torch.load(bc_path, map_location=device)
            model.load_state_dict(ckpt["model_state"])

    if args.stage in ("rl", "bc+rl"):
        run_rl(
            model       = model,
            cfg         = train_cfg,
            device      = device,
            n_per_team  = args.n_per_team,
            max_turns   = args.max_turns,
            start_epoch = start_epoch if args.stage == "rl" else 0,
        )

    print("[TRAIN] Done.")


if __name__ == "__main__":
    main()
