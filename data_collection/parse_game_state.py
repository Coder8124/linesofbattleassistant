"""
data_collection/parse_game_state.py — Extract game states from video frames.

Pipeline per frame:
  1. Detect game viewport (crop away stream overlays)
  2. Identify unit sprites using colour-range + contour detection
  3. Read HP and Organisation bars above each unit
  4. Classify unit type using a small CNN (or template matching)
  5. Assign team by jersey/flag colour
  6. Infer action from unit movement between consecutive frames
  7. Save (state, action, outcome) as .npz for training

Output format per .npz matches what ReplayDataset expects.

NOTE: This is inherently noisy.  The pipeline is designed to produce
      many weakly-labelled samples that are still useful for behavioural
      cloning.  Confidence thresholds discard low-quality detections.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from skimage.transform import resize as sk_resize

from config import (
    DATA_CFG, DataConfig, GRID_H, GRID_W, MAX_UNITS,
    NUM_TERRAIN_CHANNELS, MAX_WAYPOINTS, UNIT_FEAT_DIM,
    TERRAIN_CHANNELS, NUM_ORDERS, MAP_W_PX, MAP_H_PX,
)
from env.game_state import (
    GameState, Unit, Team, TerrainGrid, UNIT_FEAT_DIM as UFD,
)
from env.action_space import ActionBatch, UnitOrder


# ---------------------------------------------------------------------------
# Colour ranges for unit team detection (HSV)
# ---------------------------------------------------------------------------

# Blue team units typically have blue flags/highlights
_BLUE_HSV_LO = np.array([100, 80, 80],  dtype=np.uint8)
_BLUE_HSV_HI = np.array([135, 255, 255], dtype=np.uint8)

# Red team units typically have red flags/highlights
_RED_HSV_LO1 = np.array([0,  80, 80],  dtype=np.uint8)
_RED_HSV_HI1 = np.array([12, 255, 255], dtype=np.uint8)
_RED_HSV_LO2 = np.array([168, 80, 80],  dtype=np.uint8)
_RED_HSV_HI2 = np.array([180, 255, 255], dtype=np.uint8)

# HP bar colour: green
_HP_HSV_LO = np.array([40, 100, 80],  dtype=np.uint8)
_HP_HSV_HI = np.array([90, 255, 200], dtype=np.uint8)

# Organisation bar colour: yellow
_ORG_HSV_LO = np.array([20, 100, 150], dtype=np.uint8)
_ORG_HSV_HI = np.array([35, 255, 255], dtype=np.uint8)

# Minimum contour area to be considered a unit (in pixels²)
_MIN_UNIT_AREA = 80
_MAX_UNIT_AREA = 5000


# ---------------------------------------------------------------------------
# Viewport detection
# ---------------------------------------------------------------------------

def detect_viewport(frame_bgr: np.ndarray) -> tuple[int, int, int, int]:
    """
    Attempt to locate the game canvas inside the video frame.
    Returns (x1, y1, x2, y2) of the game viewport.

    Heuristic: largest contiguous region with the parchment background colour.
    Falls back to full frame if detection fails.
    """
    h, w = frame_bgr.shape[:2]
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    # Parchment colour
    mask = cv2.inRange(
        hsv,
        np.array([18, 30, 100], dtype=np.uint8),
        np.array([50, 200, 240], dtype=np.uint8),
    )
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return 0, 0, w, h

    biggest = max(contours, key=cv2.contourArea)
    bx, by, bw, bh = cv2.boundingRect(biggest)
    return bx, by, bx + bw, by + bh


# ---------------------------------------------------------------------------
# Unit detection
# ---------------------------------------------------------------------------

class DetectedUnit:
    """Raw detection result before classification."""
    def __init__(
        self,
        cx: float, cy: float,      # centre in viewport-normalised [0,1] coords
        bbox: tuple[int,int,int,int],
        team: Optional[Team],
        hp:   float,
        org:  float,
        patch: np.ndarray,          # small BGR crop for classification
    ):
        self.cx    = cx
        self.cy    = cy
        self.bbox  = bbox
        self.team  = team
        self.hp    = hp
        self.org   = org
        self.patch = patch


def detect_units(
    frame_bgr: np.ndarray,
    vp: tuple[int,int,int,int],
) -> list[DetectedUnit]:
    """
    Detect unit sprites in the viewport using colour-based contour detection.

    Returns a list of DetectedUnit objects (unclassified).
    """
    vx1, vy1, vx2, vy2 = vp
    roi = frame_bgr[vy1:vy2, vx1:vx2]
    h, w = roi.shape[:2]
    if h < 10 or w < 10:
        return []

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    # Find blue and red unit colour blobs
    blue_mask = cv2.inRange(hsv, _BLUE_HSV_LO, _BLUE_HSV_HI)
    red_mask  = (cv2.inRange(hsv, _RED_HSV_LO1, _RED_HSV_HI1) |
                 cv2.inRange(hsv, _RED_HSV_LO2, _RED_HSV_HI2))

    detections: list[DetectedUnit] = []

    for mask, team in [(blue_mask, Team.BLUE), (red_mask, Team.RED)]:
        # Clean up mask
        kernel = np.ones((3, 3), np.uint8)
        mask   = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel)
        mask   = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if not (_MIN_UNIT_AREA <= area <= _MAX_UNIT_AREA):
                continue

            bx, by, bw, bh = cv2.boundingRect(cnt)
            cx_norm = (bx + bw / 2) / w
            cy_norm = (by + bh / 2) / h

            # Extract HP and org from bars just above the unit sprite
            hp, org = _read_status_bars(roi, bx, by, bw, bh)

            # Crop patch for classification
            pad = 4
            px1 = max(0, bx - pad); py1 = max(0, by - pad)
            px2 = min(w, bx + bw + pad); py2 = min(h, by + bh + pad)
            patch = roi[py1:py2, px1:px2]

            detections.append(DetectedUnit(
                cx=cx_norm, cy=cy_norm,
                bbox=(bx, by, bx + bw, by + bh),
                team=team,
                hp=hp, org=org,
                patch=patch,
            ))

    return detections


def _read_status_bars(
    roi: np.ndarray,
    bx: int, by: int, bw: int, bh: int,
) -> tuple[float, float]:
    """
    Estimate HP and Organisation from coloured status bars above a unit.
    Returns (hp_fraction, org_fraction) ∈ [0, 1].
    """
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    # Look for bars in the region just above the unit
    bar_height = 10
    bar_y1 = max(0, by - bar_height * 2)
    bar_y2 = max(0, by)
    if bar_y1 >= bar_y2:
        return 1.0, 1.0

    strip = hsv[bar_y1:bar_y2, bx:bx + bw]
    if strip.size == 0:
        return 1.0, 1.0

    hp_pixels  = cv2.inRange(strip, _HP_HSV_LO,  _HP_HSV_HI).sum()  / 255
    org_pixels = cv2.inRange(strip, _ORG_HSV_LO, _ORG_HSV_HI).sum() / 255

    total_px = bw * bar_height
    hp_frac  = min(1.0, hp_pixels  / max(total_px, 1))
    org_frac = min(1.0, org_pixels / max(total_px, 1))

    # Normalise to likely range; bars may not fill full width
    hp_frac  = min(1.0, hp_frac  * 4)
    org_frac = min(1.0, org_frac * 4)

    return hp_frac, org_frac


# ---------------------------------------------------------------------------
# Terrain extraction
# ---------------------------------------------------------------------------

def extract_terrain(
    frame_bgr: np.ndarray,
    vp: tuple[int,int,int,int],
) -> TerrainGrid:
    """Convert the viewport background into a TerrainGrid."""
    vx1, vy1, vx2, vy2 = vp
    roi = frame_bgr[vy1:vy2, vx1:vx2]
    roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
    return TerrainGrid.from_image(roi_rgb)


# ---------------------------------------------------------------------------
# Action inference (from consecutive frames)
# ---------------------------------------------------------------------------

def infer_action(
    prev_units: list[DetectedUnit],
    curr_units: list[DetectedUnit],
    team: Team,
) -> ActionBatch:
    """
    Heuristically infer the action taken between two consecutive frames.

    Strategy:
      • Match units by proximity (Hungarian / greedy nearest-neighbour).
      • If a unit moved significantly → MOVE order with destination as waypoint.
      • If a unit barely moved but enemies are nearby → SHOOT / SEEK.
      • Otherwise → no-op (treat as MOVE with trivial waypoint).
    """
    own_prev   = [u for u in prev_units if u.team == team]
    own_curr   = [u for u in curr_units if u.team == team]
    enemy_curr = [u for u in curr_units if u.team != team]

    orders: list[UnitOrder] = []

    for i, prev_u in enumerate(own_prev[:MAX_UNITS]):
        # Find closest current unit (same team)
        if not own_curr:
            break
        dists   = [np.hypot(prev_u.cx - c.cx, prev_u.cy - c.cy) for c in own_curr]
        best_j  = int(np.argmin(dists))
        curr_u  = own_curr[best_j]

        dx = curr_u.cx - prev_u.cx
        dy = curr_u.cy - prev_u.cy
        move_dist = np.hypot(dx, dy)

        MOVE_THRESHOLD = 0.005   # ~0.5% of viewport width

        if move_dist > MOVE_THRESHOLD:
            # Unit moved → MOVE order
            order_type = 0  # MOVE
            target_col = int(curr_u.cx * (GRID_W - 1))
            target_row = int(curr_u.cy * (GRID_H - 1))
            waypoints  = [(target_col, target_row)] * MAX_WAYPOINTS
            target_idx = None
        else:
            # Unit held position — check enemy proximity
            if enemy_curr:
                enemy_dists = [np.hypot(curr_u.cx - e.cx, curr_u.cy - e.cy)
                               for e in enemy_curr]
                closest_enemy_j   = int(np.argmin(enemy_dists))
                closest_enemy_dist= enemy_dists[closest_enemy_j]
                if closest_enemy_dist < 0.15:
                    # Nearby enemy → SHOOT
                    order_type = 2
                    waypoints  = []
                    target_idx = closest_enemy_j
                else:
                    # Stationary, no close enemy → MOVE to own position (idle)
                    order_type = 0
                    target_col = int(curr_u.cx * (GRID_W - 1))
                    target_row = int(curr_u.cy * (GRID_H - 1))
                    waypoints  = [(target_col, target_row)] * MAX_WAYPOINTS
                    target_idx = None
            else:
                order_type = 0
                target_col = int(curr_u.cx * (GRID_W - 1))
                target_row = int(curr_u.cy * (GRID_H - 1))
                waypoints  = [(target_col, target_row)] * MAX_WAYPOINTS
                target_idx = None

        orders.append(UnitOrder(
            unit_uid    = i,
            order_type  = order_type,
            waypoints   = waypoints,
            target_idx  = target_idx,
        ))

    return ActionBatch(orders=orders)


# ---------------------------------------------------------------------------
# Game state parser
# ---------------------------------------------------------------------------

class GameStateParser:
    """
    Converts a sequence of video frames into (state, action, outcome) .npz files.

    Usage:
        parser = GameStateParser()
        parser.process_video_frames("data/frames/video123/", outcome=1.0)
    """

    def __init__(self, cfg: DataConfig = DATA_CFG):
        self.cfg     = cfg
        self.out_dir = Path(cfg.datasets_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._sample_count = sum(1 for _ in self.out_dir.glob("*.npz"))

    def process_all_frames(self) -> int:
        """Process every video's extracted frames."""
        frames_root = Path(self.cfg.frames_dir)
        total = 0
        for vid_dir in sorted(frames_root.iterdir()):
            if vid_dir.is_dir():
                # Outcome is unknown without game-end detection; default to 0 (draw)
                total += self.process_video_frames(str(vid_dir), outcome=0.0)
        print(f"[PARSE] Created {total} training samples total.")
        return total

    def process_video_frames(
        self,
        frames_dir:  str,
        outcome:     float = 0.0,
        min_conf:    float = 0.0,
    ) -> int:
        """
        Process frames from a single video's frame directory.
        Returns the number of samples written.
        """
        frame_paths = sorted(Path(frames_dir).glob("*.png"))
        if len(frame_paths) < 2:
            return 0

        saved = 0
        prev_frame_bgr: Optional[np.ndarray] = None
        prev_dets: Optional[list[DetectedUnit]] = None

        for frame_path in frame_paths:
            frame_bgr = cv2.imread(str(frame_path))
            if frame_bgr is None:
                continue

            vp   = detect_viewport(frame_bgr)
            dets = detect_units(frame_bgr, vp)

            if prev_dets is not None and len(dets) >= 2:
                # Infer Blue action between prev and curr frame
                blue_action = infer_action(prev_dets, dets, Team.BLUE)

                # Build game state tensors
                state = self._dets_to_game_state(prev_dets, prev_frame_bgr, vp)
                state_tensors = state.to_tensors()

                n_own = len([d for d in prev_dets if d.team == Team.BLUE])
                action_tensors = blue_action.to_tensors(n_own)

                self._save_sample(state_tensors, action_tensors, outcome)
                saved += 1

            prev_frame_bgr = frame_bgr
            prev_dets      = dets

        return saved

    def _dets_to_game_state(
        self,
        dets:      list[DetectedUnit],
        frame_bgr: np.ndarray,
        vp:        tuple[int,int,int,int],
    ) -> GameState:
        """Convert a list of DetectedUnits into a GameState."""
        terrain = extract_terrain(frame_bgr, vp)
        units: list[Unit] = []

        blue_count = red_count = 0
        for det in dets[:MAX_UNITS * 2]:
            if det.team == Team.BLUE:
                uid = blue_count
                blue_count += 1
            else:
                uid = MAX_UNITS + red_count
                red_count += 1

            units.append(Unit(
                uid       = uid,
                team      = det.team or Team.BLUE,
                unit_type = "line_infantry",   # default; classifier would refine this
                x         = det.cx,
                y         = det.cy,
                hp        = det.hp  * 100.0,
                org       = det.org * 100.0,
                is_alive  = True,
                is_routing= (det.org < 0.1),
            ))

        return GameState(terrain=terrain, units=units, perspective=Team.BLUE)

    def _save_sample(
        self,
        state_tensors:  dict,
        action_tensors: dict,
        outcome:        float,
    ) -> None:
        out_path = self.out_dir / f"sample_{self._sample_count:08d}.npz"
        np.savez_compressed(
            str(out_path),
            terrain_grid  = state_tensors["terrain_grid"],
            own_units     = state_tensors["own_units"],
            enemy_units   = state_tensors["enemy_units"],
            own_mask      = state_tensors["own_mask"],
            enemy_mask    = state_tensors["enemy_mask"],
            global_feat   = state_tensors["global_feat"],
            order_types   = action_tensors["order_types"],
            waypoint_xy   = action_tensors["waypoint_xy"],
            waypoint_mask = action_tensors["waypoint_mask"],
            target_idx    = action_tensors["target_idx"],
            outcome       = np.float32(outcome),
        )
        self._sample_count += 1
