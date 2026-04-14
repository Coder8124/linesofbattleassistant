"""
config.py — Central configuration for Lines of Battle AI
Optimized for Apple Silicon M3 MBP (32GB) and M4 Pro.
"""
from __future__ import annotations

import platform
import torch
from dataclasses import dataclass, field
from typing import Literal


# ---------------------------------------------------------------------------
# Hardware detection
# ---------------------------------------------------------------------------

def get_device() -> torch.device:
    """Pick the best available device: MPS (Apple Silicon) > CUDA > CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def get_dtype(device: torch.device) -> torch.dtype:
    """MPS supports float16; CPU falls back to float32."""
    if device.type in ("mps", "cuda"):
        return torch.float16
    return torch.float32


DEVICE = get_device()
DTYPE  = get_dtype(DEVICE)


# ---------------------------------------------------------------------------
# Game constants (derived from wiki research)
# ---------------------------------------------------------------------------

# Pixel dimensions of a standard game map (approximate web canvas size)
MAP_W_PX: int = 1920
MAP_H_PX: int = 1080

# Discretised grid resolution fed into the CNN
GRID_W: int = 128
GRID_H: int = 72   # maintains 16:9 aspect ratio

# Waypoint grid: CNN downsamples by 8×, so waypoint logits live at this resolution
WAYPOINT_GRID_W: int = GRID_W // 8   # 16
WAYPOINT_GRID_H: int = GRID_H // 8   # 9
WAYPOINT_GRID_CELLS: int = WAYPOINT_GRID_W * WAYPOINT_GRID_H  # 144

# Maximum units per team tracked by the model
MAX_UNITS: int = 24

# Unit types (ordered; index is the class id used in tensors)
UNIT_TYPES = [
    "line_infantry",
    "guards_infantry",
    "light_infantry",
    "grenadiers",
    "militia",
    "skirmishers",
    "hussars",
    "lancers",
    "cuirassiers",
    "foot_artillery_12lb",
    "horse_artillery_4lb",
    "howitzer_6in",
]
NUM_UNIT_TYPES: int = len(UNIT_TYPES)
UNIT_TYPE_TO_IDX: dict[str, int] = {u: i for i, u in enumerate(UNIT_TYPES)}

# Orders (action types)
ORDER_TYPES = ["move", "seek", "shoot", "fire_and_advance", "fallback"]
NUM_ORDERS: int = len(ORDER_TYPES)
ORDER_TO_IDX: dict[str, int] = {o: i for i, o in enumerate(ORDER_TYPES)}

# Orders that need a position target (grid cell)
POSITION_ORDERS = {"move", "fire_and_advance", "fallback"}
# Orders that need an enemy unit target (index)
TARGET_ORDERS   = {"seek", "shoot"}

# Number of waypoints supported for path-based orders
MAX_WAYPOINTS: int = 4

# Organization / HP ranges
MAX_HP:  float = 100.0
MAX_ORG: float = 100.0

# Routing threshold
ROUTING_ORG_THRESHOLD: float = 0.0

# Rally thresholds
RALLY_ORG_THRESHOLD: float  = 50.0
RALLY_DIST_PX: float        = 206.0

# Terrain channel indices in the spatial tensor
TERRAIN_CHANNELS = {
    "open":      0,
    "forest":    1,
    "road":      2,
    "water":     3,
    "building":  4,
    "elevation": 5,
    "objective": 6,
}
NUM_TERRAIN_CHANNELS: int = len(TERRAIN_CHANNELS)

# Visibility radius used for local unit attention (in grid cells)
VISIBILITY_RADIUS: int = 20


# ---------------------------------------------------------------------------
# Model hyperparameters
# ---------------------------------------------------------------------------

@dataclass
class ModelConfig:
    # Spatial CNN encoder
    cnn_channels:      list[int] = field(default_factory=lambda: [64, 128, 256, 256])
    cnn_kernel:        int       = 3

    # Unit feature dimension (input to Transformer)
    unit_feat_dim:     int       = 64

    # Transformer (unit–unit and unit–terrain cross-attention)
    n_heads:           int       = 8
    n_layers:          int       = 6
    d_model:           int       = 256
    d_ff:              int       = 1024
    dropout:           float     = 0.1

    # Policy heads
    n_order_classes:      int   = NUM_ORDERS
    grid_w:               int   = GRID_W
    grid_h:               int   = GRID_H
    waypoint_grid_w:      int   = WAYPOINT_GRID_W    # 16  (CNN-downsampled)
    waypoint_grid_h:      int   = WAYPOINT_GRID_H    # 9
    waypoint_grid_cells:  int   = WAYPOINT_GRID_CELLS # 144
    max_waypoints:        int   = MAX_WAYPOINTS
    max_units:         int       = MAX_UNITS

    # Value head
    value_hidden:      int       = 256


# ---------------------------------------------------------------------------
# Training hyperparameters
# ---------------------------------------------------------------------------

@dataclass
class TrainConfig:
    # ── Behavioural cloning ──────────────────────────────────────────────
    bc_epochs:          int   = 50
    bc_batch_size:      int   = 128   # keep small for MPS memory
    bc_lr:              float = 3e-4
    bc_weight_decay:    float = 1e-4
    bc_grad_clip:       float = 1.0

    # ── Self-play RL (PPO) ───────────────────────────────────────────────
    ppo_epochs:         int   = 200
    ppo_steps_per_epoch:int   = 512   # environment steps to collect before update
    ppo_minibatch:      int   = 64
    ppo_lr:             float = 1e-4
    ppo_gamma:          float = 0.99
    ppo_lam:            float = 0.95   # GAE lambda
    ppo_clip_eps:       float = 0.2
    ppo_entropy_coef:   float = 0.01
    ppo_value_coef:     float = 0.5
    ppo_grad_clip:      float = 0.5
    ppo_update_iters:   int   = 4

    # ── MCTS ─────────────────────────────────────────────────────────────
    mcts_simulations:   int   = 200
    mcts_c_puct:        float = 1.4
    mcts_temp_init:     float = 1.0    # exploration temperature (early game)
    mcts_temp_final:    float = 0.1    # exploitation temperature (late game)
    mcts_temp_steps:    int   = 15     # turns before switching to final temp

    # ── General ──────────────────────────────────────────────────────────
    seed:               int   = 42
    num_workers:        int   = 0      # MPS doesn't support multiprocessing DataLoader well
    checkpoint_dir:     str   = "checkpoints"
    log_interval:       int   = 10
    save_interval:      int   = 25
    eval_interval:      int   = 50


# ---------------------------------------------------------------------------
# Data collection config
# ---------------------------------------------------------------------------

@dataclass
class DataConfig:
    video_dir:          str   = "data/videos"
    frames_dir:         str   = "data/frames"
    replays_dir:        str   = "data/replays"
    datasets_dir:       str   = "data/datasets"

    # Frame extraction
    frame_interval_sec: float = 1.0    # extract 1 frame per second
    frame_scale:        float = 1.0    # resize frames (1.0 = native)

    # Unit detection
    min_unit_confidence:float = 0.6
    hp_bar_height_px:   int   = 4
    org_bar_height_px:  int   = 4

    # YouTube channels / playlists to scrape
    youtube_channels: list[str] = field(default_factory=lambda: [
        "https://www.youtube.com/@TheSophieGames",
    ])
    youtube_search_terms: list[str] = field(default_factory=lambda: [
        "Lines of Battle gameplay",
        "Lines of Battle linesofbattle.net",
        "Lines of Battle Napoleonic wargame",
    ])
    max_videos_per_source: int = 50


# ---------------------------------------------------------------------------
# Singleton instances used throughout the project
# ---------------------------------------------------------------------------

MODEL_CFG = ModelConfig()
TRAIN_CFG = TrainConfig()
DATA_CFG  = DataConfig()
