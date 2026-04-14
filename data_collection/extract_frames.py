"""
data_collection/extract_frames.py — Extract and pre-process frames from videos.

Frames are saved as PNG files at DATA_CFG.frames_dir/<video_id>/<frame_idx>.png.
Only frames where the game HUD is detected (UI elements present) are kept.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from config import DATA_CFG, DataConfig, GRID_H, GRID_W


# ---------------------------------------------------------------------------
# HUD / game-screen detection
# ---------------------------------------------------------------------------

# Approximate pixel colour of the LoB game canvas background.
# (Yellow-brown parchment colour typical of the 2D web version)
_BG_HSV_LOWER = np.array([20, 40, 120], dtype=np.uint8)
_BG_HSV_UPPER = np.array([45, 180, 230], dtype=np.uint8)

# Minimum fraction of the frame that must be "battlefield colour"
_MIN_FIELD_FRACTION = 0.25


def is_game_frame(frame_bgr: np.ndarray) -> bool:
    """
    Heuristic check: returns True if the frame looks like active gameplay
    (not a menu, loading screen, or black frame).
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return False

    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, _BG_HSV_LOWER, _BG_HSV_UPPER)
    fraction = mask.sum() / (255 * mask.size)
    return fraction >= _MIN_FIELD_FRACTION


# ---------------------------------------------------------------------------
# Frame extractor
# ---------------------------------------------------------------------------

class FrameExtractor:
    """
    Reads MP4 files and writes extracted frames to disk.

    Args:
        cfg              : DataConfig
        interval_sec     : extract one frame every this many seconds
        game_only        : skip frames where is_game_frame() returns False
        resize_to        : (W, H) to resize frames; None = keep native
    """

    def __init__(
        self,
        cfg:          DataConfig = DATA_CFG,
        interval_sec: Optional[float] = None,
        game_only:    bool = True,
        resize_to:    Optional[tuple[int, int]] = None,
    ):
        self.cfg          = cfg
        self.interval_sec = interval_sec or cfg.frame_interval_sec
        self.game_only    = game_only
        self.resize_to    = resize_to
        self.out_root     = Path(cfg.frames_dir)
        self.out_root.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ #
    # Public
    # ------------------------------------------------------------------ #

    def extract_all(self, video_dir: Optional[str] = None) -> int:
        """Extract frames from all MP4 files in video_dir."""
        vdir = Path(video_dir or self.cfg.video_dir)
        total = 0
        for mp4 in sorted(vdir.glob("*.mp4")):
            total += self.extract_video(mp4)
        print(f"[FRAMES] Extracted {total} frames total.")
        return total

    def extract_video(self, video_path: Path | str) -> int:
        """Extract frames from a single video file."""
        video_path = Path(video_path)
        vid_id     = video_path.stem
        out_dir    = self.out_root / vid_id
        out_dir.mkdir(parents=True, exist_ok=True)

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"[FRAMES] Cannot open {video_path}")
            return 0

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_interval = max(1, int(fps * self.interval_sec))

        frame_idx    = 0
        saved_count  = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % frame_interval == 0:
                if not self.game_only or is_game_frame(frame):
                    if self.resize_to:
                        frame = cv2.resize(frame, self.resize_to, interpolation=cv2.INTER_AREA)
                    out_path = out_dir / f"{saved_count:06d}.png"
                    cv2.imwrite(str(out_path), frame)
                    saved_count += 1

            frame_idx += 1

        cap.release()
        print(f"[FRAMES] {video_path.name}: saved {saved_count} frames → {out_dir}")
        return saved_count

    def iter_frames(self, video_path: Path | str):
        """Generator yielding (frame_index, numpy_bgr_array) from a video."""
        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        interval = max(1, int(fps * self.interval_sec))
        idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if idx % interval == 0:
                if not self.game_only or is_game_frame(frame):
                    yield idx, frame
            idx += 1

        cap.release()
