"""eval/baselines/heuristic_bot.py — Non-learned baseline opponent.

Goal is *not* to be a great bot. The goal is to be competent enough that
beating it means something. If a trained network can't beat this, the
network is broken; if it crushes this, we know "stronger than this baseline"
and not much else in absolute terms.

Algorithm (deterministic given a seed; pure-Python, no torch):

    For each own unit, in priority order:
      1. If routing                      → FALLBACK toward the team's safe edge
      2. If org < routing_morale_threshold → FALLBACK toward friendly centroid
      3. If ranged-capable AND enemy in range → SHOOT or FIRE_AND_ADVANCE
         (toggled by `prefer_fire_and_advance`)
      4. If cavalry AND a chargeable enemy nearby → SEEK that enemy
      5. Otherwise                       → MOVE toward the enemy centroid

Composes legal `ActionBatch`es only — i.e. the legality auditor returns
100% for any board state. Position orders carry exactly one waypoint;
target orders carry no waypoints.
"""
from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import yaml

from config import GRID_H, GRID_W, MAP_W_PX
from env.action_space import ActionBatch, UnitOrder
from env.game_state import GameState, OrderType, Team, Unit, UnitClass
from env.simulator import BASE_STATS

from eval.tournament import BotSpec


_CONFIG_PATH = Path(__file__).parent / "heuristic_config.yaml"


# ---------------------------------------------------------------------------
# Per-unit-type allowed orders. Used by the bot itself AND by the legality
# auditor — keep them in lockstep.
# ---------------------------------------------------------------------------

ALLOWED_ORDERS_BY_CLASS: dict[UnitClass, set[OrderType]] = {
    # Infantry: every order. Some types are tactically odd (skirmishers
    # rarely SEEK) but not strictly illegal.
    UnitClass.INFANTRY: {
        OrderType.MOVE, OrderType.SEEK, OrderType.SHOOT,
        OrderType.FIRE_AND_ADVANCE, OrderType.FALLBACK,
    },
    # Cavalry: no ranged weapon (rng = 0), so SHOOT and FIRE_AND_ADVANCE
    # are illegal. They're the charge-only arm of service.
    UnitClass.CAVALRY: {
        OrderType.MOVE, OrderType.SEEK, OrderType.FALLBACK,
    },
    # Artillery: SEEK is illegal — guns don't melee charge. Otherwise
    # they fire from prepared positions.
    UnitClass.ARTILLERY: {
        OrderType.MOVE, OrderType.SHOOT,
        OrderType.FIRE_AND_ADVANCE, OrderType.FALLBACK,
    },
}


def is_order_legal_for_unit(unit: Unit, order_type: OrderType) -> bool:
    """Is `order_type` legal for `unit` given its class and live state?"""
    if not unit.is_alive:
        return False
    if unit.is_routing:
        return order_type == OrderType.FALLBACK
    return order_type in ALLOWED_ORDERS_BY_CLASS.get(unit.unit_class, set())


# ---------------------------------------------------------------------------
# Variant configs — loaded once.
# ---------------------------------------------------------------------------

@functools.lru_cache(maxsize=1)
def _load_configs() -> dict[str, dict]:
    with open(_CONFIG_PATH) as f:
        return yaml.safe_load(f)


def get_variant_config(variant: str) -> dict:
    cfgs = _load_configs()
    if variant not in cfgs:
        raise ValueError(f"unknown heuristic variant {variant!r}; "
                         f"available: {sorted(cfgs)}")
    return dict(cfgs[variant])


# ---------------------------------------------------------------------------
# The bot
# ---------------------------------------------------------------------------

class HeuristicBot:
    """Non-learned baseline. See module docstring for the algorithm."""

    def __init__(self, variant: str = "default"):
        self.variant     = variant
        self.cfg         = get_variant_config(variant)
        self.perspective = Team.BLUE
        # No genuine randomness in act() — `seed` is captured for any
        # tie-breaks we might add later.
        self._seed = 0

    def reset(self, perspective: Team, seed: int) -> None:
        self.perspective = perspective
        self._seed = int(seed)

    # ------------------------------------------------------------------ #
    # Main entry point
    # ------------------------------------------------------------------ #

    def act(self, observation: GameState) -> ActionBatch:
        own     = observation.units_for(self.perspective)
        enemies = observation.enemies_of(self.perspective)

        if not own:
            return ActionBatch(orders=[])

        # Friendly cluster centroid for cohesion / fallback targeting.
        cx, cy = self._centroid(own)
        # Enemy cluster centroid for default advance direction.
        ex, ey = self._centroid(enemies) if enemies else (1.0 - cx, cy)

        orders: list[UnitOrder] = []
        for unit in own:
            orders.append(self._decide(unit, enemies, cx, cy, ex, ey))
        return ActionBatch(orders=orders)

    # ------------------------------------------------------------------ #
    # Per-unit decision
    # ------------------------------------------------------------------ #

    def _decide(self, unit: Unit, enemies: list[Unit],
                friendly_cx: float, friendly_cy: float,
                enemy_cx: float, enemy_cy: float) -> UnitOrder:

        # 1. Routing → fallback to safe edge
        if unit.is_routing:
            safe_x, safe_y = self._safe_edge(unit)
            return self._waypoint_order(unit, OrderType.FALLBACK, safe_x, safe_y)

        # 2. Low morale → fallback toward friendly centroid
        if unit.org < self.cfg["routing_morale_threshold"]:
            return self._waypoint_order(unit, OrderType.FALLBACK,
                                        friendly_cx, friendly_cy)

        # 3. Ranged-capable + enemy in range → SHOOT or FIRE_AND_ADVANCE
        rng_norm = self._unit_range_norm(unit)
        if rng_norm > 0:
            padding = self._cells_to_norm(self.cfg["engage_range_padding_cells"], axis="x")
            engaged = [e for e in enemies
                       if unit.distance_to(e) < (rng_norm + padding)
                       and e.hp >= self.cfg["min_target_hp_to_shoot"]]
            if engaged:
                target = self._best_shoot_target(unit, engaged)
                if self.cfg["prefer_fire_and_advance"] and unit.unit_class == UnitClass.INFANTRY:
                    return self._waypoint_order(unit, OrderType.FIRE_AND_ADVANCE,
                                                target.x, target.y)
                return self._target_order(unit, OrderType.SHOOT,
                                          enemies.index(target))

        # 4. Cavalry + chargeable enemy → MOVE toward them (SEEK doesn't move the
        #    unit in the simulator; melee contact triggers at ≤15px regardless).
        if unit.unit_class == UnitClass.CAVALRY and enemies:
            target = self._best_charge_target(unit, enemies)
            if target is not None:
                return self._waypoint_order(unit, OrderType.MOVE,
                                            target.x, target.y)

        # 5. Default — advance. Each unit closes on its nearest enemy
        # (centroid clustering lets fast units race ahead of slow ones).
        if not enemies:
            return self._waypoint_order(unit, OrderType.MOVE, unit.x, unit.y)

        # Artillery: push to the midpoint so every artillery type can fire
        # at the nearest Red units from their starting positions.
        # 40% keeps horse_artillery (rng=0.182) just outside Red's x≥0.65
        # starting zone; 50% clears that margin for all types.
        if unit.unit_class == UnitClass.ARTILLERY:
            tgt_x = friendly_cx + 0.50 * (enemy_cx - friendly_cx)
            tgt_y = friendly_cy + 0.50 * (enemy_cy - friendly_cy)
            return self._waypoint_order(unit, OrderType.MOVE, tgt_x, tgt_y)

        # Infantry and Cavalry (no chargeable target): close on nearest enemy.
        # Cavalry can't use ranged weapons so always MOVE, never FIRE_AND_ADVANCE.
        nearest = min(enemies, key=lambda e: unit.distance_to(e))
        if unit.unit_class == UnitClass.INFANTRY:
            order_type = (OrderType.FIRE_AND_ADVANCE
                          if self.cfg["prefer_fire_and_advance"]
                          else OrderType.MOVE)
        else:
            order_type = OrderType.MOVE
        return self._waypoint_order(unit, order_type, nearest.x, nearest.y)

    # ------------------------------------------------------------------ #
    # Target picking
    # ------------------------------------------------------------------ #

    def _best_shoot_target(self, unit: Unit, candidates: list[Unit]) -> Unit:
        """Highest-value enemy in range. Value = hp_norm − distance penalty."""
        def score(e: Unit) -> float:
            return e.hp_norm - 0.5 * unit.distance_to(e)
        return max(candidates, key=score)

    def _best_charge_target(self, unit: Unit, enemies: list[Unit]) -> Optional[Unit]:
        """Pick a chargeable enemy: in range, ideally exposed on its flank."""
        max_dist = self._cells_to_norm(self.cfg["cavalry_charge_distance_cells"], axis="x")
        threshold = float(self.cfg["flank_angle_threshold_deg"])

        in_range = [e for e in enemies if unit.distance_to(e) < max_dist]
        if not in_range:
            return None

        def score(e: Unit) -> float:
            # Approach vector enemy → cavalry, in degrees.
            approach_deg = math.degrees(math.atan2(unit.y - e.y, unit.x - e.x)) % 360
            facing_diff  = abs(((approach_deg - e.angle + 180) % 360) - 180)
            flank_bonus  = 1.0 if facing_diff > threshold else 0.0
            return flank_bonus + (0.3 * e.hp_norm) - unit.distance_to(e)

        return max(in_range, key=score)

    # ------------------------------------------------------------------ #
    # Order construction helpers (always produce legal orders)
    # ------------------------------------------------------------------ #

    def _waypoint_order(self, unit: Unit, order_type: OrderType,
                        target_x_norm: float, target_y_norm: float) -> UnitOrder:
        col = max(0, min(int(target_x_norm * (GRID_W - 1)), GRID_W - 1))
        row = max(0, min(int(target_y_norm * (GRID_H - 1)), GRID_H - 1))
        return UnitOrder(
            unit_uid   = unit.uid,
            order_type = int(order_type),
            waypoints  = [(col, row)],
        )

    def _target_order(self, unit: Unit, order_type: OrderType,
                      target_idx: int) -> UnitOrder:
        return UnitOrder(
            unit_uid   = unit.uid,
            order_type = int(order_type),
            target_idx = int(target_idx),
        )

    # ------------------------------------------------------------------ #
    # Geometry helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _centroid(units: list[Unit]) -> tuple[float, float]:
        if not units:
            return (0.5, 0.5)
        return (sum(u.x for u in units) / len(units),
                sum(u.y for u in units) / len(units))

    def _safe_edge(self, unit: Unit) -> tuple[float, float]:
        # Blue retreats left (x=0), Red retreats right (x=1).
        x = 0.02 if self.perspective == Team.BLUE else 0.98
        return (x, unit.y)

    @staticmethod
    def _unit_range_norm(unit: Unit) -> float:
        """Weapon range in normalised x-coords. 0 for melee-only units."""
        return float(BASE_STATS.get(unit.unit_type, {}).get("rng", 0)) / MAP_W_PX

    @staticmethod
    def _cells_to_norm(cells: float, *, axis: str) -> float:
        return float(cells) / (GRID_W if axis == "x" else GRID_H)


# ---------------------------------------------------------------------------
# Bot-registry integration
# ---------------------------------------------------------------------------

def _make_heuristic_bot(config: dict) -> HeuristicBot:
    return HeuristicBot(variant=str(config.get("variant", "default")))


def heuristic_bot_spec(variant: str = "default", *,
                       name: str | None = None) -> BotSpec:
    config = {"variant": variant}
    return BotSpec(
        name    = name or f"heuristic:{variant}",
        factory = functools.partial(_make_heuristic_bot, config),
        config  = config,
    )
