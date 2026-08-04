"""
env/simulator.py — Rule-based physics simulator for Lines of Battle.

This simulator approximates the game mechanics from the wiki so the model
can train via self-play without needing access to the live game engine.

Key simplifications vs the real game:
  • Continuous movement is discretised to per-turn position deltas.
  • Paths are approximated by straight-line movement toward the first waypoint.
  • Terrain effects use per-cell speed multipliers derived from the grid.
  • Artillery range and canister fire are modelled with linear falloff.
  • Flanking damage bonus is applied when angle difference > 60°.

The simulator is intentionally lightweight (pure numpy, no torch) so it can
run thousands of self-play games quickly on CPU while the GPU/MPS trains.
"""
from __future__ import annotations

import math
from copy import deepcopy
from typing import Optional

import numpy as np

from config import (
    GRID_W, GRID_H, MAP_W_PX, MAP_H_PX, MAX_HP, MAX_ORG,
    ROUTING_ORG_THRESHOLD, RALLY_ORG_THRESHOLD, RALLY_DIST_PX,
    TERRAIN_CHANNELS, ORDER_TO_IDX,
)
from env.game_state import GameState, Unit, Team, TerrainGrid, OrderType, UnitClass
from env.action_space import ActionBatch, UnitOrder


# ---------------------------------------------------------------------------
# Per-unit-type base stats
# ---------------------------------------------------------------------------

BASE_STATS: dict[str, dict] = {
    #                      speed  hp   org  fire  melee  charge_pen  range_px
    "line_infantry":      dict(spd=60,  hp=100, org=100, fire=1.0, melee=1.0, cp=0.5, rng=250),
    "guards_infantry":    dict(spd=55,  hp=120, org=120, fire=1.1, melee=1.2, cp=0.6, rng=250),
    "light_infantry":     dict(spd=75,  hp=90,  org=100, fire=1.3, melee=0.8, cp=0.4, rng=300),
    "grenadiers":         dict(spd=55,  hp=115, org=110, fire=1.0, melee=1.3, cp=0.7, rng=250),
    "militia":            dict(spd=50,  hp=80,  org=80,  fire=0.7, melee=0.7, cp=0.3, rng=220),
    "skirmishers":        dict(spd=80,  hp=70,  org=90,  fire=1.2, melee=0.6, cp=0.3, rng=280),
    "hussars":            dict(spd=140, hp=90,  org=100, fire=0.0, melee=1.4, cp=0.8, rng=0),
    "lancers":            dict(spd=130, hp=95,  org=100, fire=0.0, melee=1.2, cp=1.2, rng=0),
    "cuirassiers":        dict(spd=110, hp=120, org=110, fire=0.0, melee=1.6, cp=0.9, rng=0),
    "foot_artillery_12lb":dict(spd=25,  hp=80,  org=100, fire=2.0, melee=0.3, cp=0.0, rng=500),
    "horse_artillery_4lb":dict(spd=70,  hp=70,  org=90,  fire=1.4, melee=0.3, cp=0.0, rng=350),
    "howitzer_6in":       dict(spd=35,  hp=75,  org=95,  fire=1.8, melee=0.3, cp=0.0, rng=420),
}

# Speed in pixels per turn (turn ≈ 1 game-time unit).
# We convert to normalised units internally.
PX_PER_UNIT_X = 1.0 / MAP_W_PX
PX_PER_UNIT_Y = 1.0 / MAP_H_PX

# Damage constants (per turn at point-blank range)
BASE_RANGED_DMG  = 4.0   # HP damage per turn
BASE_MELEE_DMG   = 8.0
BASE_ORG_DMG_RATIO = 1.5  # org damage = hp_dmg * ratio
CHARGE_BONUS_DMG = 12.0

FLANK_BONUS      = 1.8    # multiplier when flanked (angle diff > 60°)
ROUTING_DEF_MULT = 0.5    # routing units take extra damage

# Organisation regeneration per turn
ORG_REGEN_STANDING = 8.0
ORG_REGEN_ROUTING  = 5.0
ORG_REGEN_SAFE     = 12.0  # no enemies within SAFE_DIST_NORM

SAFE_DIST_NORM = 108.0 / MAP_W_PX   # 108 px in normalised space

# Melee contact distance (normalised)
MELEE_CONTACT_DIST = 15.0 / MAP_W_PX

# Terrain speed multipliers (index = TERRAIN_CHANNELS value)
TERRAIN_SPEED_MULT = {
    "open":      1.0,
    "road":      1.3,
    "forest":    0.6,
    "water":     0.3,
    "building":  0.5,
    "elevation": 1.0,
    "objective": 1.0,
}


# ---------------------------------------------------------------------------
# Simulator
# ---------------------------------------------------------------------------

class LoBSimulator:
    """
    Lightweight turn-by-turn simulator.

    Usage:
        sim = LoBSimulator()
        state = sim.initial_state(blue_units, red_units, terrain)
        while not state.is_terminal:
            blue_action = agent.act(state)
            red_action  = opponent.act(state.clone_for(Team.RED))
            state = sim.step(state, blue_action, red_action)
    """

    def __init__(self, max_turns: int = 100):
        self.max_turns = max_turns

    # ------------------------------------------------------------------ #
    # State construction
    # ------------------------------------------------------------------ #

    def initial_state(
        self,
        blue_units: list[Unit],
        red_units:  list[Unit],
        terrain:    Optional[TerrainGrid] = None,
    ) -> GameState:
        for i, u in enumerate(blue_units):
            u.uid  = i
            u.team = Team.BLUE
        for i, u in enumerate(red_units):
            u.uid  = len(blue_units) + i
            u.team = Team.RED
        return GameState(
            turn        = 0,
            terrain     = terrain or TerrainGrid.empty(),
            units       = blue_units + red_units,
            perspective = Team.BLUE,
        )

    def random_initial_state(
        self,
        n_per_team: int = 6,
        map_seed:   Optional[int] = None,
    ) -> GameState:
        """Generate a random starting position for self-play training."""
        rng = np.random.default_rng(map_seed)

        unit_type_keys = list(BASE_STATS.keys())

        def rand_unit(team: Team, uid: int) -> Unit:
            # Use the seeded `rng`, not the global `random` module, so
            # `map_seed` actually controls the full initial state. This is
            # required for any parallel-tournament reproducibility check.
            utype = unit_type_keys[int(rng.integers(0, len(unit_type_keys)))]
            stats = BASE_STATS[utype]
            # Blue starts on left, red on right
            x = rng.uniform(0.05, 0.35) if team == Team.BLUE else rng.uniform(0.65, 0.95)
            y = rng.uniform(0.1, 0.9)
            return Unit(
                uid=uid, team=team, unit_type=utype,
                x=x, y=y, angle=0.0 if team == Team.BLUE else 180.0,
                hp=float(stats["hp"]), org=float(stats["org"]),
            )

        blue = [rand_unit(Team.BLUE, i)              for i in range(n_per_team)]
        red  = [rand_unit(Team.RED,  n_per_team + i) for i in range(n_per_team)]
        return self.initial_state(blue, red, TerrainGrid.empty())

    # ------------------------------------------------------------------ #
    # Main step
    # ------------------------------------------------------------------ #

    def step(
        self,
        state:       GameState,
        blue_action: ActionBatch,
        red_action:  ActionBatch,
    ) -> GameState:
        """Advance the game one turn and return a new GameState."""
        ns = state.clone()
        ns.turn += 1

        # Build uid → UnitOrder map for quick lookup
        blue_orders = {o.unit_uid: o for o in blue_action.orders}
        red_orders  = {o.unit_uid: o for o in red_action.orders}

        uid_to_order: dict[int, UnitOrder] = {**blue_orders, **red_orders}
        uid_to_unit:  dict[int, Unit]      = {u.uid: u for u in ns.units}

        # ── 1. Movement ────────────────────────────────────────────────── #
        for unit in ns.units:
            if not unit.is_alive or unit.is_routing:
                continue
            order = uid_to_order.get(unit.uid)
            if order is None:
                continue
            self._apply_movement(unit, order, ns.terrain)

        # ── 2. Combat (ranged first, then melee) ──────────────────────── #
        hp_deltas:  dict[int, float] = {u.uid: 0.0 for u in ns.units}
        org_deltas: dict[int, float] = {u.uid: 0.0 for u in ns.units}

        alive = [u for u in ns.units if u.is_alive]

        for attacker in alive:
            order = uid_to_order.get(attacker.uid)
            enemies = [u for u in alive if u.team != attacker.team]

            # Ranged
            if attacker.unit_class != UnitClass.CAVALRY:
                stats = BASE_STATS.get(attacker.unit_type, {})
                rng_norm = stats.get("rng", 0) * PX_PER_UNIT_X
                fire_mult = stats.get("fire", 1.0)

                for enemy in enemies:
                    dist = attacker.distance_to(enemy)
                    if dist < rng_norm and dist > MELEE_CONTACT_DIST:
                        dmg = self._ranged_damage(attacker, enemy, dist, rng_norm, fire_mult, order)
                        hp_deltas[enemy.uid]  -= dmg
                        org_deltas[enemy.uid] -= dmg * BASE_ORG_DMG_RATIO

            # Melee
            stats = BASE_STATS.get(attacker.unit_type, {})
            melee_mult = stats.get("melee", 1.0)
            cp = stats.get("cp", 0.5)

            for enemy in enemies:
                dist = attacker.distance_to(enemy)
                if dist <= MELEE_CONTACT_DIST:
                    dmg = self._melee_damage(attacker, enemy, melee_mult, cp, uid_to_order)
                    hp_deltas[enemy.uid]  -= dmg
                    org_deltas[enemy.uid] -= dmg * BASE_ORG_DMG_RATIO

        # Apply deltas. Victory points accrue from damage inflicted, scaled so
        # that 1.0 VP == one full-HP unit's worth of damage. Without any VP
        # credit the fields stay 0.0 forever and every game that doesn't end in
        # total annihilation is a draw (random-vs-random is ~98% draws). But
        # crediting *raw HP* made `check_terminal`'s ±10 VP cap fire after ~2
        # turns of shooting, so every match was a 5-turn coin flip. At unit
        # scale the cap means "ten units ahead", which 6v6 never reaches — games
        # run to `max_turns` and are decided on cumulative damage, and skill has
        # room to show up.
        for unit in ns.units:
            if not unit.is_alive:
                continue
            hp_before = unit.hp
            unit.hp  = max(0.0, unit.hp  + hp_deltas[unit.uid])
            unit.org = max(0.0, unit.org + org_deltas[unit.uid])
            damage = hp_before - unit.hp
            if damage > 0.0:
                if unit.team == Team.RED:
                    ns.vp_blue += damage / MAX_HP
                else:
                    ns.vp_red += damage / MAX_HP
            if unit.hp <= 0.0:
                unit.is_alive = False
                continue
            if unit.org <= ROUTING_ORG_THRESHOLD and not unit.is_routing:
                unit.is_routing = True

        # ── 3. Organisation regeneration ───────────────────────────────── #
        self._apply_org_regen(ns)

        # ── 4. Rally check ────────────────────────────────────────────── #
        self._apply_rally(ns)

        # ── 5. Terminal check ─────────────────────────────────────────── #
        if ns.turn >= self.max_turns:
            ns.is_terminal = True
            # Award win only when VPs actually differ; tied VP → no winner
            if ns.vp_blue != ns.vp_red:
                ns.winner = Team.BLUE if ns.vp_blue > ns.vp_red else Team.RED
        else:
            ns.check_terminal()

        return ns

    # ------------------------------------------------------------------ #
    # Movement
    # ------------------------------------------------------------------ #

    def _apply_movement(self, unit: Unit, order: UnitOrder, terrain: TerrainGrid) -> None:
        from config import ORDER_TYPES
        order_name = ORDER_TYPES[order.order_type]

        stats = BASE_STATS.get(unit.unit_type, {})
        base_speed_px = stats.get("spd", 60)

        # Terrain speed multiplier at current cell
        col = int(unit.x * (GRID_W - 1))
        row = int(unit.y * (GRID_H - 1))
        col = max(0, min(col, GRID_W - 1))
        row = max(0, min(row, GRID_H - 1))
        terrain_mult = self._terrain_speed(terrain, row, col)

        # Order-specific speed modifier
        if order_name == "fallback":
            order_speed_mult = 0.70
        elif order_name == "fire_and_advance":
            order_speed_mult = 0.85
        else:
            order_speed_mult = 1.0

        # Org-based speed penalty (linear below 50 org)
        org_mult = max(0.5, unit.org / MAX_ORG)

        speed_px = base_speed_px * terrain_mult * order_speed_mult * org_mult

        # Target position
        if order_name in ("move", "fire_and_advance", "fallback"):
            if not order.waypoints:
                return
            target_col, target_row = order.waypoints[0]
            target_x = target_col / (GRID_W - 1)
            target_y = target_row / (GRID_H - 1)
        else:
            return  # SEEK / SHOOT: position handled by target locking (simplified: no move)

        dx = target_x - unit.x
        dy = target_y - unit.y
        dist_norm = math.hypot(dx, dy)
        if dist_norm < 1e-6:
            return

        step_norm = speed_px * PX_PER_UNIT_X
        step_norm = min(step_norm, dist_norm)

        nx = unit.x + dx / dist_norm * step_norm
        ny = unit.y + dy / dist_norm * step_norm
        unit.x = max(0.0, min(1.0, nx))
        unit.y = max(0.0, min(1.0, ny))

        # Update facing
        unit.angle = math.degrees(math.atan2(dy, dx)) % 360

    def _terrain_speed(self, terrain: TerrainGrid, row: int, col: int) -> float:
        best = 0.0
        for name, ch_idx in TERRAIN_CHANNELS.items():
            if name in ("elevation", "objective"):
                continue
            val = terrain.data[ch_idx, row, col]
            mult = TERRAIN_SPEED_MULT.get(name, 1.0)
            best = max(best, val * mult)
        return max(best, 0.3)  # at least 30% speed everywhere

    # ------------------------------------------------------------------ #
    # Combat helpers
    # ------------------------------------------------------------------ #

    def _ranged_damage(
        self, attacker: Unit, target: Unit,
        dist_norm: float, rng_norm: float,
        fire_mult: float, order: Optional[UnitOrder],
    ) -> float:
        if rng_norm < 1e-8:
            return 0.0

        # Range falloff: closer → more damage (canister effect)
        range_ratio = dist_norm / rng_norm
        range_factor = 1.0 + (1.0 - range_ratio)  # 2x at point blank, 1x at max range

        # Shoot order: target line; otherwise suppressive
        order_mult = 1.2 if (order and order.order_type == ORDER_TO_IDX.get("shoot", 2)) else 1.0

        # Fire-and-advance penalty
        if order and order.order_type == ORDER_TO_IDX.get("fire_and_advance", 3):
            order_mult *= 0.75
        if order and order.order_type == ORDER_TO_IDX.get("fallback", 4):
            order_mult *= 0.60

        flank_mult = self._flank_multiplier(attacker, target)
        routing_mult = ROUTING_DEF_MULT if target.is_routing else 1.0

        return (BASE_RANGED_DMG * fire_mult * range_factor
                * order_mult * flank_mult * routing_mult)

    def _melee_damage(
        self, attacker: Unit, target: Unit,
        melee_mult: float, charge_pen: float,
        uid_to_order: dict,
    ) -> float:
        order = uid_to_order.get(attacker.uid)
        # Charge bonus: applied if unit was moving fast toward target
        is_charging = (order is not None and
                       order.order_type in (ORDER_TO_IDX.get("move", 0),
                                            ORDER_TO_IDX.get("seek", 1)))
        charge_mult = 1.0
        if is_charging:
            # Charge damage = charge_bonus × (charge_resistance - charge_pen)
            cr = target.charge_resistance
            net_charge = max(0.0, cr - charge_pen)
            charge_mult = 1.0 + CHARGE_BONUS_DMG / BASE_MELEE_DMG * (1.0 - net_charge)

        flank_mult   = self._flank_multiplier(attacker, target)
        routing_mult = ROUTING_DEF_MULT if target.is_routing else 1.0

        return BASE_MELEE_DMG * melee_mult * charge_mult * flank_mult * routing_mult

    @staticmethod
    def _flank_multiplier(attacker: Unit, target: Unit) -> float:
        """Apply flanking bonus if attacker is to the side/rear of target.

        `attack_angle` is the bearing from the target to the attacker, so
        `facing_diff == 0` means the target is looking straight at the
        attacker — the *worst* case for a flank bonus. The comparison is
        therefore `> 60`, matching the module docstring ("flanking damage
        bonus is applied when angle difference > 60°").
        """
        attack_angle = math.degrees(
            math.atan2(attacker.y - target.y, attacker.x - target.x)
        ) % 360
        facing_diff = abs((target.angle - attack_angle + 180) % 360 - 180)
        return FLANK_BONUS if facing_diff > 60 else 1.0

    # ------------------------------------------------------------------ #
    # Organisation regeneration
    # ------------------------------------------------------------------ #

    def _apply_org_regen(self, state: GameState) -> None:
        alive = [u for u in state.units if u.is_alive]
        for unit in alive:
            enemies = [u for u in alive if u.team != unit.team]
            min_enemy_dist = min(
                (unit.distance_to(e) for e in enemies), default=999.0
            )
            safe = min_enemy_dist > SAFE_DIST_NORM

            if unit.is_routing:
                regen = ORG_REGEN_ROUTING
            elif safe:
                regen = ORG_REGEN_SAFE
            else:
                regen = ORG_REGEN_STANDING

            # Guards infantry provide org aura to nearby friendlies
            for ally in alive:
                if (ally.team == unit.team and ally.unit_type == "guards_infantry"
                        and ally.uid != unit.uid
                        and unit.distance_to(ally) < 50 * PX_PER_UNIT_X):
                    regen *= 1.3
                    break

            unit.org = min(MAX_ORG, unit.org + regen)

    # ------------------------------------------------------------------ #
    # Rally
    # ------------------------------------------------------------------ #

    def _apply_rally(self, state: GameState) -> None:
        alive = [u for u in state.units if u.is_alive]
        for unit in alive:
            if not unit.is_routing:
                continue
            if unit.org >= RALLY_ORG_THRESHOLD:
                unit.is_routing = False
                continue
            # Rally at safe distance from all enemies
            enemies = [u for u in alive if u.team != unit.team]
            if all(unit.distance_px(e) >= RALLY_DIST_PX for e in enemies):
                if unit.org >= RALLY_ORG_THRESHOLD * 0.5:
                    unit.is_routing = False
