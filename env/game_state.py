"""
env/game_state.py — Data model for the Lines of Battle game state.

A GameState snapshot is everything the model needs to pick actions:
  • TerrainGrid  – static spatial features (terrain type, elevation, objectives)
  • List[Unit]   – all units on the field (both teams)
  • scalar info  – turn number, VP scores, whose turn is being computed

All positions are stored in *normalised* coordinates [0, 1] relative to the
map dimensions so the model is resolution-independent.
"""
from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Optional

import numpy as np

from config import (
    GRID_W, GRID_H, MAX_UNITS, NUM_UNIT_TYPES, NUM_TERRAIN_CHANNELS,
    NUM_ORDERS, MAX_WAYPOINTS, UNIT_TYPE_TO_IDX, ORDER_TO_IDX,
    MAX_HP, MAX_ORG, ROUTING_ORG_THRESHOLD, RALLY_ORG_THRESHOLD,
    RALLY_DIST_PX, MAP_W_PX, MAP_H_PX, TERRAIN_CHANNELS,
)


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------

class Team(IntEnum):
    BLUE = 0
    RED  = 1

    def opponent(self) -> "Team":
        return Team(1 - self.value)


class OrderType(IntEnum):
    MOVE             = 0
    SEEK             = 1
    SHOOT            = 2
    FIRE_AND_ADVANCE = 3
    FALLBACK         = 4


class UnitClass(IntEnum):
    INFANTRY  = 0
    CAVALRY   = 1
    ARTILLERY = 2


# Maps unit type name → broad class
UNIT_CLASS_MAP: dict[str, UnitClass] = {
    "line_infantry":       UnitClass.INFANTRY,
    "guards_infantry":     UnitClass.INFANTRY,
    "light_infantry":      UnitClass.INFANTRY,
    "grenadiers":          UnitClass.INFANTRY,
    "militia":             UnitClass.INFANTRY,
    "skirmishers":         UnitClass.INFANTRY,
    "hussars":             UnitClass.CAVALRY,
    "lancers":             UnitClass.CAVALRY,
    "cuirassiers":         UnitClass.CAVALRY,
    "foot_artillery_12lb": UnitClass.ARTILLERY,
    "horse_artillery_4lb": UnitClass.ARTILLERY,
    "howitzer_6in":        UnitClass.ARTILLERY,
}


# ---------------------------------------------------------------------------
# Unit
# ---------------------------------------------------------------------------

@dataclass
class Unit:
    """A single military unit on the battlefield."""

    uid:        int           # unique ID within the game
    team:       Team
    unit_type:  str           # key into UNIT_TYPE_TO_IDX

    # Position in normalised coords [0,1]
    x: float = 0.5
    y: float = 0.5

    # Facing angle in degrees [0, 360)
    angle: float = 0.0

    # Condition
    hp:  float = MAX_HP
    org: float = MAX_ORG

    # Derived state
    is_routing:  bool = False
    is_alive:    bool = True

    # Current order (optional; filled in during replay parsing)
    current_order: Optional[OrderType] = None

    # ── v2 state (unused by the legacy simulator) ────────────────────── #
    # Stamina is the guide's third core stat: it gates run speed and combat
    # power. `status` refines `is_routing` into the guide's four-state morale
    # machine (active → routing → shattered, or routing → recovering → active);
    # `is_routing` is kept in sync so legacy code and the bots still work.
    stamina:     float = 100.0
    max_stamina: float = 100.0
    ammo:        float = 0.0
    status:      int   = 0        # env.rules.Status
    is_running:  bool  = False
    run_windup:  int   = 0        # turns remaining before a run takes effect
    rout_timer:  int   = 0        # turns left projecting the 4x rout aura
    is_stacked:  bool  = False    # overlapping a friendly this turn

    # ------------------------------------------------------------------ #
    # Convenience properties
    # ------------------------------------------------------------------ #

    @property
    def unit_type_idx(self) -> int:
        return UNIT_TYPE_TO_IDX.get(self.unit_type, 0)

    @property
    def unit_class(self) -> UnitClass:
        return UNIT_CLASS_MAP.get(self.unit_type, UnitClass.INFANTRY)

    @property
    def hp_norm(self) -> float:
        return self.hp / MAX_HP

    @property
    def org_norm(self) -> float:
        return self.org / MAX_ORG

    @property
    def charge_resistance(self) -> float:
        """Returns [0, 1]. Decays 2% per org point below 115."""
        if self.org >= 115:
            return 1.0
        return max(0.0, (self.org - 65) / 50.0)

    def distance_to(self, other: "Unit") -> float:
        """Euclidean distance in normalised space."""
        return math.hypot(self.x - other.x, self.y - other.y)

    def distance_px(self, other: "Unit") -> float:
        """Approximate pixel-space distance."""
        return math.hypot(
            (self.x - other.x) * MAP_W_PX,
            (self.y - other.y) * MAP_H_PX,
        )

    def to_feature_vector(self) -> np.ndarray:
        """
        Encode unit as a fixed-length float32 feature vector of length UNIT_FEAT_DIM.

        Layout (64 values):
          [0]      x (normalised)
          [1]      y (normalised)
          [2]      sin(angle)
          [3]      cos(angle)
          [4]      hp_norm
          [5]      org_norm
          [6]      is_routing
          [7]      is_alive
          [8..19]  unit_type one-hot  (NUM_UNIT_TYPES = 12)
          [20..22] unit_class one-hot (3)
          [23..27] current_order one-hot (NUM_ORDERS = 5 + "none")
          [28..31] charge_resistance, hp_norm², org_norm², uid_norm
          [32..39] v2 state: stamina, ammo, status one-hot, running, stacked
          [40..63] padding zeros
        """
        vec = np.zeros(64, dtype=np.float32)
        vec[0] = self.x
        vec[1] = self.y
        vec[2] = math.sin(math.radians(self.angle))
        vec[3] = math.cos(math.radians(self.angle))
        vec[4] = self.hp_norm
        vec[5] = self.org_norm
        vec[6] = float(self.is_routing)
        vec[7] = float(self.is_alive)

        # unit type one-hot
        type_idx = self.unit_type_idx
        if 0 <= type_idx < NUM_UNIT_TYPES:
            vec[8 + type_idx] = 1.0

        # unit class one-hot
        cls_idx = int(self.unit_class)
        vec[20 + cls_idx] = 1.0

        # current order one-hot (0 = "none / unknown")
        if self.current_order is not None:
            vec[24 + int(self.current_order)] = 1.0
        else:
            vec[23] = 1.0

        # extra derived scalars
        vec[28] = self.charge_resistance
        vec[29] = self.hp_norm ** 2
        vec[30] = self.org_norm ** 2
        vec[31] = self.uid / MAX_UNITS  # soft positional hint

        # v2 state. Zero for states produced by the legacy simulator, which
        # keeps the encoding backward compatible.
        vec[32] = self.stamina / max(self.max_stamina, 1e-6)
        vec[33] = min(self.ammo / 9.0, 1.0)
        if 0 <= self.status < 4:
            vec[34 + self.status] = 1.0
        vec[38] = float(self.is_running)
        vec[39] = float(self.is_stacked)

        return vec

    def clone(self) -> "Unit":
        return deepcopy(self)


UNIT_FEAT_DIM: int = 64  # length of Unit.to_feature_vector()


# ---------------------------------------------------------------------------
# TerrainGrid
# ---------------------------------------------------------------------------

@dataclass
class TerrainGrid:
    """
    Spatial terrain features as a multi-channel grid.
    Shape: (NUM_TERRAIN_CHANNELS, GRID_H, GRID_W)
    """
    data: np.ndarray = field(
        default_factory=lambda: np.zeros(
            (NUM_TERRAIN_CHANNELS, GRID_H, GRID_W), dtype=np.float32
        )
    )

    @classmethod
    def empty(cls) -> "TerrainGrid":
        g = cls()
        # Default: all open terrain
        g.data[TERRAIN_CHANNELS["open"]] = 1.0
        return g

    @classmethod
    def from_image(cls, img_rgb: np.ndarray) -> "TerrainGrid":
        """
        Parse a terrain image (H×W×3 uint8) into a TerrainGrid.
        Colour palette is approximate; will be refined once real sprites are
        obtained from video frames.
        """
        from skimage.transform import resize

        img = img_rgb.astype(np.float32) / 255.0
        # Resize to grid dimensions
        img_small = resize(img, (GRID_H, GRID_W), anti_aliasing=True)
        r, g, b = img_small[..., 0], img_small[..., 1], img_small[..., 2]

        grid = cls()
        d = grid.data

        # Heuristic colour rules (tuned from observed screenshots)
        d[TERRAIN_CHANNELS["forest"]]   = np.clip((g - r - b * 0.5), 0, 1)
        d[TERRAIN_CHANNELS["water"]]    = np.clip((b - r - g * 0.5), 0, 1)
        d[TERRAIN_CHANNELS["road"]]     = np.clip(1 - np.abs(r - 0.6) - np.abs(g - 0.5) - np.abs(b - 0.4), 0, 1)
        d[TERRAIN_CHANNELS["building"]] = np.clip((r * 0.5 + g * 0.3 + b * 0.2) - 0.7, 0, 1)
        d[TERRAIN_CHANNELS["open"]]     = np.clip(1 - d[TERRAIN_CHANNELS["forest"]] - d[TERRAIN_CHANNELS["water"]], 0, 1)
        # Elevation: use luminance as a proxy; proper extraction needs depth cues
        d[TERRAIN_CHANNELS["elevation"]] = (r * 0.299 + g * 0.587 + b * 0.114)

        return grid

    def clone(self) -> "TerrainGrid":
        return TerrainGrid(data=self.data.copy())


# ---------------------------------------------------------------------------
# GameState
# ---------------------------------------------------------------------------

@dataclass
class GameState:
    """
    Complete snapshot of the game at a single turn.
    """
    turn:        int        = 0
    terrain:     TerrainGrid = field(default_factory=TerrainGrid.empty)
    units:       list[Unit]  = field(default_factory=list)

    # Victory points (capped at ±10 per the wiki)
    vp_blue:     float = 0.0
    vp_red:      float = 0.0

    # Which team we are computing actions for
    perspective: Team  = Team.BLUE

    # Terminal flags
    is_terminal: bool  = False
    winner:      Optional[Team] = None

    # ------------------------------------------------------------------ #
    # Unit helpers
    # ------------------------------------------------------------------ #

    def units_for(self, team: Team) -> list[Unit]:
        return [u for u in self.units if u.team == team and u.is_alive]

    def enemies_of(self, team: Team) -> list[Unit]:
        return self.units_for(team.opponent())

    def alive_count(self, team: Team) -> int:
        return sum(1 for u in self.units if u.team == team and u.is_alive)

    def routing_count(self, team: Team) -> int:
        return sum(1 for u in self.units if u.team == team and u.is_alive and u.is_routing)

    def check_terminal(self) -> None:
        """Update is_terminal / winner based on current unit states."""
        for team in (Team.BLUE, Team.RED):
            alive = self.units_for(team)
            if all(u.is_routing for u in alive) or len(alive) == 0:
                self.is_terminal = True
                self.winner = team.opponent()
                return
        # VP victory
        if abs(self.vp_blue - self.vp_red) >= 10:
            self.is_terminal = True
            self.winner = Team.BLUE if self.vp_blue > self.vp_red else Team.RED

    # ------------------------------------------------------------------ #
    # Tensor encoding
    # ------------------------------------------------------------------ #

    def to_tensors(self) -> dict[str, np.ndarray]:
        """
        Encode the full game state into numpy arrays ready for the model.

        Returns:
            terrain_grid : (NUM_TERRAIN_CHANNELS, GRID_H, GRID_W) float32
            own_units    : (MAX_UNITS, UNIT_FEAT_DIM)              float32
            enemy_units  : (MAX_UNITS, UNIT_FEAT_DIM)              float32
            own_mask     : (MAX_UNITS,)                             bool
            enemy_mask   : (MAX_UNITS,)                             bool
            global_feat  : (8,)                                     float32
        """
        own   = self.units_for(self.perspective)
        enemy = self.enemies_of(self.perspective)

        own_arr   = np.zeros((MAX_UNITS, UNIT_FEAT_DIM), dtype=np.float32)
        enemy_arr = np.zeros((MAX_UNITS, UNIT_FEAT_DIM), dtype=np.float32)
        own_mask  = np.zeros(MAX_UNITS, dtype=bool)
        enemy_mask= np.zeros(MAX_UNITS, dtype=bool)

        for i, u in enumerate(own[:MAX_UNITS]):
            own_arr[i]  = u.to_feature_vector()
            own_mask[i] = True

        for i, u in enumerate(enemy[:MAX_UNITS]):
            enemy_arr[i]  = u.to_feature_vector()
            enemy_mask[i] = True

        global_feat = np.array([
            self.turn / 100.0,
            self.vp_blue / 10.0,
            self.vp_red  / 10.0,
            len(own)   / MAX_UNITS,
            len(enemy) / MAX_UNITS,
            self.routing_count(self.perspective) / max(len(own), 1),
            self.routing_count(self.perspective.opponent()) / max(len(enemy), 1),
            float(self.perspective),
        ], dtype=np.float32)

        return {
            "terrain_grid": self.terrain.data,
            "own_units":    own_arr,
            "enemy_units":  enemy_arr,
            "own_mask":     own_mask,
            "enemy_mask":   enemy_mask,
            "global_feat":  global_feat,
        }

    def clone(self) -> "GameState":
        return deepcopy(self)

    def outcome_for(self, team: Team) -> float:
        """Return +1 if team won, -1 if lost, 0 if draw / ongoing."""
        if not self.is_terminal:
            return 0.0
        if self.winner == team:
            return 1.0
        if self.winner is not None:
            return -1.0
        return 0.0
