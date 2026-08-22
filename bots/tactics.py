"""
bots/tactics.py — Shared tactical primitives for the V(-1) baseline bots.

Everything here is derived from the simulator's own constants rather than
re-guessed, so a rules change in `env/simulator.py` propagates to the bots
instead of silently desynchronising them.

Nothing in this module makes decisions; it only answers questions about the
board ("can this unit shoot that one?", "how exposed is it?").
"""
from __future__ import annotations

import math

from config import GRID_W, GRID_H, MAX_HP, MAX_ORG
from env.game_state import GameState, Team, Unit, UnitClass
from env.simulator import (
    BASE_STATS, BASE_MELEE_DMG, BASE_RANGED_DMG, CHARGE_BONUS_DMG,
    FLANK_BONUS, MELEE_CONTACT_DIST, PX_PER_UNIT_X, SAFE_DIST_NORM,
)


# ---------------------------------------------------------------------------
# Unit capabilities
# ---------------------------------------------------------------------------

def stats_for(unit: Unit) -> dict:
    return BASE_STATS.get(unit.unit_type, {})


def range_norm(unit: Unit) -> float:
    """Weapon range in normalised map units. 0.0 for melee-only units."""
    return stats_for(unit).get("rng", 0) * PX_PER_UNIT_X


def has_ranged(unit: Unit) -> bool:
    s = stats_for(unit)
    return s.get("rng", 0) > 0 and s.get("fire", 0.0) > 0.0


def can_charge(unit: Unit) -> bool:
    """Artillery has cp == 0.0 and melee 0.3 — it has no business charging."""
    return unit.unit_class != UnitClass.ARTILLERY


def speed_norm(unit: Unit) -> float:
    """Distance the unit covers in one turn on open ground, org-adjusted."""
    base = stats_for(unit).get("spd", 60)
    org_mult = max(0.5, unit.org / MAX_ORG)
    return base * org_mult * PX_PER_UNIT_X


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

def norm_to_cell(x: float, y: float) -> tuple[int, int]:
    """Normalised [0,1] position → (col, row) waypoint the simulator accepts.

    Mirrors `_apply_movement`, which reads `col / (GRID_W - 1)`.
    """
    col = int(round(x * (GRID_W - 1)))
    row = int(round(y * (GRID_H - 1)))
    return (max(0, min(col, GRID_W - 1)), max(0, min(row, GRID_H - 1)))


def cell_to_norm(col: int, row: int) -> tuple[float, float]:
    return (col / (GRID_W - 1), row / (GRID_H - 1))


def step_toward(unit: Unit, tx: float, ty: float, frac: float = 1.0) -> tuple[int, int]:
    """A waypoint `frac` of one turn's movement from `unit` toward (tx, ty)."""
    dx, dy = tx - unit.x, ty - unit.y
    dist = math.hypot(dx, dy)
    if dist < 1e-9:
        return norm_to_cell(unit.x, unit.y)
    reach = min(speed_norm(unit) * frac, dist)
    return norm_to_cell(unit.x + dx / dist * reach, unit.y + dy / dist * reach)


def step_away(unit: Unit, tx: float, ty: float) -> tuple[int, int]:
    """A waypoint one turn's movement directly away from (tx, ty)."""
    dx, dy = unit.x - tx, unit.y - ty
    dist = math.hypot(dx, dy)
    if dist < 1e-9:
        dx, dy, dist = 1.0, 0.0, 1.0
    reach = speed_norm(unit)
    return norm_to_cell(
        max(0.0, min(1.0, unit.x + dx / dist * reach)),
        max(0.0, min(1.0, unit.y + dy / dist * reach)),
    )


def centroid(units: list[Unit]) -> tuple[float, float]:
    if not units:
        return (0.5, 0.5)
    return (
        sum(u.x for u in units) / len(units),
        sum(u.y for u in units) / len(units),
    )


def flank_multiplier(attacker: Unit, target: Unit) -> float:
    """Same rule as `LoBSimulator._flank_multiplier`, duplicated read-only.

    Bonus applies when the target is *not* looking at the attacker, i.e. the
    attacker is on its flank or rear.
    """
    attack_angle = math.degrees(
        math.atan2(attacker.y - target.y, attacker.x - target.x)
    ) % 360
    facing_diff = abs((target.angle - attack_angle + 180) % 360 - 180)
    return FLANK_BONUS if facing_diff > 60 else 1.0


# ---------------------------------------------------------------------------
# Damage estimation
# ---------------------------------------------------------------------------

def expected_ranged_damage(attacker: Unit, target: Unit) -> float:
    """HP/turn `attacker` would inflict on `target` at the current distance."""
    rng = range_norm(attacker)
    if rng <= 0.0:
        return 0.0
    dist = attacker.distance_to(target)
    if dist >= rng or dist <= MELEE_CONTACT_DIST:
        return 0.0
    range_factor = 1.0 + (1.0 - dist / rng)   # 2x point-blank, 1x at max range
    fire = stats_for(attacker).get("fire", 1.0)
    routing_mult = 0.5 if target.is_routing else 1.0
    return (BASE_RANGED_DMG * fire * range_factor
            * flank_multiplier(attacker, target) * routing_mult)


def expected_melee_damage(attacker: Unit, target: Unit, *, charging: bool = True) -> float:
    """HP/turn from melee, assuming the two are in contact."""
    s = stats_for(attacker)
    melee = s.get("melee", 1.0)
    charge_mult = 1.0
    if charging:
        net = max(0.0, target.charge_resistance - s.get("cp", 0.5))
        charge_mult = 1.0 + CHARGE_BONUS_DMG / BASE_MELEE_DMG * (1.0 - net)
    routing_mult = 0.5 if target.is_routing else 1.0
    return (BASE_MELEE_DMG * melee * charge_mult
            * flank_multiplier(attacker, target) * routing_mult)


def incoming_damage(unit: Unit, enemies: list[Unit]) -> float:
    """Total HP/turn currently bearing on `unit` from all live enemies."""
    total = 0.0
    for e in enemies:
        total += expected_ranged_damage(e, unit)
        if e.distance_to(unit) <= MELEE_CONTACT_DIST:
            total += expected_melee_damage(e, unit)
    return total


def turns_to_live(unit: Unit, enemies: list[Unit]) -> float:
    """How many turns until `unit` dies at the current rate. inf if untouched."""
    dps = incoming_damage(unit, enemies)
    return unit.hp / dps if dps > 1e-6 else float("inf")


# ---------------------------------------------------------------------------
# Situational queries
# ---------------------------------------------------------------------------

def is_safe(unit: Unit, enemies: list[Unit]) -> bool:
    """Outside every enemy's reach — the simulator's org-regen safe distance."""
    return all(unit.distance_to(e) > SAFE_DIST_NORM for e in enemies)


def nearest(unit: Unit, others: list[Unit]) -> Unit | None:
    return min(others, key=unit.distance_to) if others else None


def allies_within(unit: Unit, allies: list[Unit], radius_norm: float) -> int:
    return sum(
        1 for a in allies
        if a.uid != unit.uid and unit.distance_to(a) <= radius_norm
    )


def unit_value(unit: Unit) -> float:
    """Rough worth of a unit, used for target priority and army strength.

    Artillery is scored above its HP because it out-damages everything at
    range; cavalry sits between artillery and infantry.
    """
    s = stats_for(unit)
    base = s.get("hp", MAX_HP) / MAX_HP
    if unit.unit_class == UnitClass.ARTILLERY:
        base *= 1.8
    elif unit.unit_class == UnitClass.CAVALRY:
        base *= 1.2
    return base * (0.5 + 0.5 * unit.hp_norm)
