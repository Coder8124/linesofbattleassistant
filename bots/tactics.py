"""
bots/tactics.py — Shared tactical primitives for the baseline bots.

Everything here is derived from `env/rules.py` and the v2 resolution helpers
rather than re-guessed, so a rules change propagates to the bots instead of
silently desynchronising them.

Nothing in this module makes decisions; it only answers questions about the
board ("can this unit shoot that one?", "how exposed is it?").
"""
from __future__ import annotations

import math

from config import GRID_H, GRID_W
from env.game_state import GameState, Team, Unit, UnitClass
from env import rules as R
from env.rules import Status, stats_for
from env.simulator_v2 import (
    PX_TO_NORM, MOVE, SEEK, SHOOT, FAA, FALLBACK,
    charge_pen, charge_resist, combat_power, org_power, stamina_power,
)

# How much each order fires, mirroring `LoBSimulatorV2._fire_multiplier`.
# MOVE and SEEK are 0.0: walking units do not fire at all. This is the single
# most important fact for a v2 bot — closing the distance costs you the volley.
ORDER_FIRE_MULT: dict[int, float] = {
    MOVE:     0.0,
    SEEK:     0.0,
    SHOOT:    R.SHOOT_FIRE_MULT,
    FAA:      R.FAA_FIRE_MULT,
    FALLBACK: R.FALLBACK_FIRE_MULT,
}


# ---------------------------------------------------------------------------
# Unit capabilities
# ---------------------------------------------------------------------------

def range_norm(unit: Unit) -> float:
    """Weapon range in normalised map units. 0.0 for melee-only units."""
    return stats_for(unit.unit_type).range_px * PX_TO_NORM


def has_ranged(unit: Unit) -> bool:
    st = stats_for(unit.unit_type)
    return st.range_px > 0 and st.fire > 0.0


def can_charge(unit: Unit) -> bool:
    """Artillery has no charge and 0.3x melee — it has no business charging."""
    return not stats_for(unit.unit_type).arty


def is_arty(unit: Unit) -> bool:
    return stats_for(unit.unit_type).arty


def speed_norm(unit: Unit, *, running: bool = False) -> float:
    """Ground covered in one turn, stamina-adjusted."""
    st = stats_for(unit.unit_type)
    base = st.speed_px * PX_TO_NORM * max(0.5, stamina_power(unit))
    return base * (R.RUN_SPEED_MULT if running else 1.0)


def can_run(unit: Unit) -> bool:
    """Enough stamina left for running to be worth the cost."""
    if stats_for(unit.unit_type).arty:
        return True                      # "arty has no stamina"
    return unit.stamina > 0.25 * unit.max_stamina


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

def norm_to_cell(x: float, y: float) -> tuple[int, int]:
    col = int(round(x * (GRID_W - 1)))
    row = int(round(y * (GRID_H - 1)))
    return (max(0, min(col, GRID_W - 1)), max(0, min(row, GRID_H - 1)))


def cell_to_norm(col: int, row: int) -> tuple[float, float]:
    return (col / (GRID_W - 1), row / (GRID_H - 1))


def step_toward(unit: Unit, tx: float, ty: float, frac: float = 1.0,
                *, running: bool = False) -> tuple[int, int]:
    dx, dy = tx - unit.x, ty - unit.y
    dist = math.hypot(dx, dy)
    if dist < 1e-9:
        return norm_to_cell(unit.x, unit.y)
    reach = min(speed_norm(unit, running=running) * frac, dist)
    return norm_to_cell(unit.x + dx / dist * reach, unit.y + dy / dist * reach)


def step_away(unit: Unit, tx: float, ty: float, *, running: bool = False) -> tuple[int, int]:
    dx, dy = unit.x - tx, unit.y - ty
    dist = math.hypot(dx, dy)
    if dist < 1e-9:
        dx, dy, dist = 1.0, 0.0, 1.0
    reach = speed_norm(unit, running=running)
    return norm_to_cell(
        max(0.0, min(1.0, unit.x + dx / dist * reach)),
        max(0.0, min(1.0, unit.y + dy / dist * reach)),
    )


def centroid(units: list[Unit]) -> tuple[float, float]:
    if not units:
        return (0.5, 0.5)
    return (sum(u.x for u in units) / len(units),
            sum(u.y for u in units) / len(units))


def in_arc(viewer: Unit, target: Unit, arc_deg: float) -> bool:
    bearing = math.degrees(math.atan2(target.y - viewer.y,
                                      target.x - viewer.x)) % 360
    return abs((bearing - viewer.angle + 180) % 360 - 180) <= arc_deg


def is_flanking(attacker: Unit, target: Unit) -> bool:
    """True when the target is not looking at the attacker."""
    return not in_arc(target, attacker, R.FLANK_ARC_DEG)


# ---------------------------------------------------------------------------
# Damage estimation
# ---------------------------------------------------------------------------

def expected_ranged_damage(attacker: Unit, target: Unit,
                           order_type: int = SHOOT) -> float:
    """HP/turn `attacker` would inflict on `target` with this order.

    Terrain and line of sight are omitted — the bot samples those separately
    where it matters. Arc and range are enforced, since those decide whether
    the shot happens at all.
    """
    st = stats_for(attacker.unit_type)
    if st.range_px <= 0 or st.fire <= 0.0:
        return 0.0
    fire_mult = ORDER_FIRE_MULT.get(order_type, 0.0)
    if fire_mult <= 0.0:
        return 0.0
    if st.arty and attacker.ammo <= 0.0:
        return 0.0

    dist = attacker.distance_to(target)
    rng = st.range_px * PX_TO_NORM
    if dist > rng or dist <= 0.0:
        return 0.0
    if not in_arc(attacker, target, R.FIRE_ARC_DEG):
        return 0.0

    ratio = dist / rng
    dmg = R.BASE_RANGED_DMG * st.fire * (1.0 + (R.CLOSE_MULT - 1.0) * (1.0 - ratio))
    if st.arty and ratio <= R.CANISTER_FRACTION:
        dmg *= R.CANISTER_MULT
    dmg *= fire_mult * combat_power(attacker)
    if attacker.is_stacked:
        dmg *= R.STACK_FIRE_MULT
    if is_flanking(attacker, target):
        dmg *= R.FLANK_FIRE_MULT
    return dmg


def expected_melee_damage(attacker: Unit, target: Unit, *,
                          charging: bool = False) -> float:
    """HP/turn from melee, assuming contact. Includes charge or return damage."""
    st = stats_for(attacker.unit_type)
    flanking = is_flanking(attacker, target)

    melee = R.BASE_MELEE_DMG * st.melee * combat_power(attacker)
    if flanking:
        melee *= R.FLANK_MELEE_MULT
    if attacker.is_stacked:
        melee *= R.STACK_MELEE_MULT

    if not charging:
        return melee

    # Infantry cannot charge cavalry.
    if attacker.unit_class == UnitClass.INFANTRY and target.unit_class == UnitClass.CAVALRY:
        return melee

    effective = charge_resist(target, None) - charge_pen(attacker, flanking=flanking)
    if effective < R.CHARGE_GOOD_THRESHOLD:
        scale = 1.0 - max(0.0, effective) / max(R.CHARGE_GOOD_THRESHOLD, 1e-6)
        return melee + R.BASE_CHARGE_DMG * scale * combat_power(attacker)
    # Bad charge: we take the damage instead. Reported as a negative bonus so
    # candidate scoring naturally avoids it.
    return melee - R.BASE_CHARGE_DMG * R.CHARGE_RETURN_MULT * min(effective, 1.5)


def charge_quality(attacker: Unit, target: Unit) -> float:
    """`pen - resist`; positive means the charge lands well.

    Guide's magic numbers: effective resist below 0.50 is an effective charge,
    above 0.67 an infantry frontal charge is merely survivable.
    """
    flanking = is_flanking(attacker, target)
    return charge_pen(attacker, flanking=flanking) - charge_resist(target, None)


def incoming_damage(unit: Unit, enemies: list[Unit]) -> float:
    """Total HP/turn bearing on `unit`, assuming enemies shoot and melee."""
    total = 0.0
    for e in enemies:
        if e.status == Status.SHATTERED or not e.is_alive:
            continue
        total += expected_ranged_damage(e, unit, SHOOT)
        if e.distance_to(unit) <= R.MELEE_CONTACT_DIST:
            total += expected_melee_damage(e, unit)
    return total


def turns_to_live(unit: Unit, enemies: list[Unit]) -> float:
    dps = incoming_damage(unit, enemies)
    return unit.hp / dps if dps > 1e-6 else float("inf")


# ---------------------------------------------------------------------------
# Situational queries
# ---------------------------------------------------------------------------

def is_safe(unit: Unit, enemies: list[Unit]) -> bool:
    return all(unit.distance_to(e) > R.SAFE_DIST for e in enemies)


def nearest(unit: Unit, others: list[Unit]) -> Unit | None:
    return min(others, key=unit.distance_to) if others else None


def allies_within(unit: Unit, allies: list[Unit], radius_norm: float) -> int:
    return sum(1 for a in allies
               if a.uid != unit.uid and unit.distance_to(a) <= radius_norm)


def would_stack(unit: Unit, x: float, y: float, allies: list[Unit]) -> bool:
    """Guide marks stacking ⭐⭐⭐ — overlapping friendlies ruins combat power."""
    for a in allies:
        if a.uid == unit.uid:
            continue
        if math.hypot(a.x - x, a.y - y) < R.STACK_DIST:
            return True
    return False


def unit_value(unit: Unit) -> float:
    """Rough worth of a unit, for target priority and army strength."""
    st = stats_for(unit.unit_type)
    base = st.hp / R.MAX_HP
    if st.arty:
        base *= 1.8            # guns are the prize
    elif unit.unit_class == UnitClass.CAVALRY:
        base *= 1.2
    return base * (0.5 + 0.5 * (unit.hp / R.MAX_HP)) * (0.5 + 0.5 * org_power(unit))
