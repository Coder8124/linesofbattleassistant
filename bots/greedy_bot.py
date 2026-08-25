"""
bots/greedy_bot.py — Bot 2, the Greedy Tactical Bot (heurstics.md §6).

Each unit builds a small candidate set, scores every candidate with a crude
local evaluation, and takes the best. No coordination between units yet —
that is Bot 3's job.

    score = damage_dealt
          - damage_received
          + objective_gain
          + terrain_score
          - exposure
          - stacking
          + approach          (only while nothing is in range)

Under v2 rules the central tension is that **walking units do not fire**, so
every candidate is really a choice between ground and firepower. The candidate
set is the "top K" search of heurstics.md §11 in its simplest form.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

from config import GRID_H, GRID_W, TERRAIN_CHANNELS
from env.action_space import UnitOrder
from env.game_state import GameState, Team, Unit, UnitClass
from env import rules as R
from env.rules import Status, stats_for

from bots.base import BaseBot
from bots.legality import FALLBACK, FIRE_AND_ADVANCE, MOVE, SEEK, SHOOT, legal_order_types
from bots.tactics import (
    ORDER_FIRE_MULT, can_run, cell_to_norm, centroid, charge_quality,
    expected_melee_damage, expected_ranged_damage, in_arc, is_arty, is_safe,
    nearest, norm_to_cell, range_norm, speed_norm, step_away, step_toward,
    unit_value, would_stack,
)

FIRE_AND_ADVANCE_ORDER = FIRE_AND_ADVANCE   # readable alias
MAX_CANDIDATES = 14


@dataclass
class Candidate:
    order: UnitOrder
    x: float           # where the unit ends up
    y: float
    angle: float       # and which way it ends up facing


class GreedyBot(BaseBot):
    """One-ply local scoring, one unit at a time."""

    name = "greedy"

    # Coefficients — deliberately crude per heurstics.md §6.
    W_DAMAGE_DEALT    = 1.0
    W_DAMAGE_RECEIVED = 1.1
    W_OBJECTIVE       = 8.0
    W_TERRAIN         = 3.0
    W_EXPOSURE        = 2.0
    W_STACK           = 6.0     # guide marks stacking ⭐⭐⭐
    W_STAMINA         = 1.5
    # Armies start out of range of each other, so without this every damage
    # term is zero at turn 0 and all candidates tie.
    W_APPROACH        = 3.0

    def decide(self, unit: Unit, state: GameState,
               allies: list[Unit], enemies: list[Unit]) -> UnitOrder:
        legal = legal_order_types(unit, len(enemies))
        if not legal or not enemies:
            return self.hold_order(unit)

        cands = self.candidates(unit, state, allies, enemies, legal)
        if not cands:
            return self.hold_order(unit)
        best = max(cands, key=lambda c: self.score(c, unit, state, allies, enemies))
        return best.order

    # ------------------------------------------------------------------ #
    # Candidate generation
    # ------------------------------------------------------------------ #

    def candidates(self, unit: Unit, state: GameState, allies: list[Unit],
                   enemies: list[Unit], legal: list[int]) -> list[Candidate]:
        out: list[Candidate] = []
        foe = nearest(unit, enemies)
        if foe is None:
            return out

        prize = max(enemies, key=lambda e: unit_value(e) / max(unit.distance_to(e), 1e-3))
        running_ok = can_run(unit)

        def add_move(order_type: int, cell: tuple[int, int], run: bool = False) -> None:
            if order_type not in legal or len(out) >= MAX_CANDIDATES:
                return
            nx, ny = cell_to_norm(*cell)
            ang = self._facing(unit, nx, ny, fallback=foe)
            out.append(Candidate(
                UnitOrder(unit_uid=unit.uid, order_type=order_type,
                          waypoints=[cell], run=run),
                nx, ny, ang,
            ))

        def add_target(order_type: int, target: Unit, run: bool = False) -> None:
            if order_type not in legal or len(out) >= MAX_CANDIDATES:
                return
            try:
                slot = enemies.index(target)
            except ValueError:
                return
            if order_type in (SHOOT,):
                # Shooting means standing still and facing the target.
                x, y = unit.x, unit.y
            else:
                # SEEK and FAA track the target; SEEK closes all the way.
                x, y = cell_to_norm(*step_toward(unit, target.x, target.y,
                                                 running=run))
            ang = math.degrees(math.atan2(target.y - y, target.x - x)) % 360
            out.append(Candidate(
                UnitOrder(unit_uid=unit.uid, order_type=order_type,
                          target_idx=slot, run=run),
                x, y, ang,
            ))

        # Stand and fire at the two most interesting targets.
        for tgt in {foe.uid: foe, prize.uid: prize}.values():
            add_target(SHOOT, tgt)

        # Fire while closing.
        add_target(FIRE_AND_ADVANCE, prize)
        add_target(FIRE_AND_ADVANCE, foe)

        # Close for the charge — running matters here, it is what enables it.
        for tgt in {foe.uid: foe, prize.uid: prize}.values():
            add_target(SEEK, tgt, run=running_ok)
            add_move(MOVE, step_toward(unit, tgt.x, tgt.y, running=running_ok),
                     run=running_ok)

        # Manoeuvre: stand off at the edge of our range, or take the flank.
        if range_norm(unit) > 0.0:
            add_move(MOVE, self._standoff_cell(unit, foe))
        add_move(MOVE, self._flank_cell(unit, prize, running=running_ok),
                 run=running_ok)

        # Break contact.
        ex, ey = centroid(enemies)
        add_move(FALLBACK, step_away(unit, ex, ey))
        return out

    @staticmethod
    def _facing(unit: Unit, nx: float, ny: float, fallback: Unit) -> float:
        dx, dy = nx - unit.x, ny - unit.y
        if math.hypot(dx, dy) > 1e-9:
            return math.degrees(math.atan2(dy, dx)) % 360
        return math.degrees(math.atan2(fallback.y - unit.y,
                                       fallback.x - unit.x)) % 360

    @staticmethod
    def _standoff_cell(unit: Unit, foe: Unit) -> tuple[int, int]:
        """Sit just inside maximum range of `foe` — good for guns."""
        rng = range_norm(unit) * 0.9
        dx, dy = unit.x - foe.x, unit.y - foe.y
        dist = math.hypot(dx, dy)
        if dist < 1e-9:
            return norm_to_cell(unit.x, unit.y)
        tx, ty = foe.x + dx / dist * rng, foe.y + dy / dist * rng
        return step_toward(unit, max(0.0, min(1.0, tx)), max(0.0, min(1.0, ty)))

    @staticmethod
    def _flank_cell(unit: Unit, target: Unit, *, running: bool) -> tuple[int, int]:
        """Swing to the target's flank — worth ×2 charge pen and ×1.5 fire."""
        rad = math.radians(target.angle + 90.0)
        offset = 0.10
        tx = max(0.0, min(1.0, target.x + math.cos(rad) * offset))
        ty = max(0.0, min(1.0, target.y + math.sin(rad) * offset))
        return step_toward(unit, tx, ty, running=running)

    # ------------------------------------------------------------------ #
    # Scoring
    # ------------------------------------------------------------------ #

    def score(self, cand: Candidate, unit: Unit, state: GameState,
              allies: list[Unit], enemies: list[Unit]) -> float:
        ghost = self._ghost(unit, cand)
        ot = cand.order.order_type

        dealt    = self.damage_dealt(ghost, cand, enemies)
        received = self.damage_received(ghost, enemies)
        terrain  = self.terrain_score(ghost, state, enemies)
        objective = self.objective_gain(ghost, state)
        exposure = self.exposure(ghost, enemies, allies)
        stacking = 1.0 if would_stack(unit, cand.x, cand.y, allies) else 0.0
        stamina  = self.stamina_cost(unit, cand)
        approach = self.approach(unit, ghost, enemies) if dealt <= 0.0 else 0.0

        return (
            self.W_DAMAGE_DEALT      * dealt
            - self.W_DAMAGE_RECEIVED * received
            + self.W_OBJECTIVE       * objective
            + self.W_TERRAIN         * terrain
            - self.W_EXPOSURE        * exposure
            - self.W_STACK           * stacking
            - self.W_STAMINA         * stamina
            + self.W_APPROACH        * approach
        )

    @staticmethod
    def _ghost(unit: Unit, cand: Candidate) -> Unit:
        """A copy of `unit` at the candidate's destination and facing."""
        g = replace(unit)
        g.x, g.y, g.angle = cand.x, cand.y, cand.angle
        g.is_running = cand.order.run
        return g

    def damage_dealt(self, ghost: Unit, cand: Candidate, enemies: list[Unit]) -> float:
        """What this order actually inflicts.

        Under v2 a MOVE or SEEK deals no ranged damage at all — the whole point
        of closing is the melee or charge at the end of it.
        """
        ot = cand.order.order_type
        total = 0.0

        # Ranged: only against the chosen target for aimed orders.
        if ORDER_FIRE_MULT.get(ot, 0.0) > 0.0:
            if cand.order.target_idx is not None and enemies:
                idx = max(0, min(cand.order.target_idx, len(enemies) - 1))
                total += expected_ranged_damage(ghost, enemies[idx], ot)
            else:
                foe = nearest(ghost, enemies)
                if foe is not None:
                    total += expected_ranged_damage(ghost, foe, ot)

        # Melee and charge on contact.
        charging = cand.order.run and ot in (MOVE, SEEK)
        for e in enemies:
            if e.distance_to(ghost) <= R.MELEE_CONTACT_DIST:
                total += expected_melee_damage(ghost, e, charging=charging)
        return total

    @staticmethod
    def damage_received(ghost: Unit, enemies: list[Unit]) -> float:
        total = 0.0
        for e in enemies:
            total += expected_ranged_damage(e, ghost, SHOOT)
            if e.distance_to(ghost) <= R.MELEE_CONTACT_DIST:
                total += expected_melee_damage(e, ghost)
        return total

    @staticmethod
    def approach(unit: Unit, ghost: Unit, enemies: list[Unit]) -> float:
        """Progress toward the enemy we would most like to engage, in turns."""
        target = max(enemies,
                     key=lambda e: unit_value(e) / max(unit.distance_to(e), 1e-3))
        gained = unit.distance_to(target) - ghost.distance_to(target)
        return gained / max(speed_norm(unit), 1e-6)

    @staticmethod
    def stamina_cost(unit: Unit, cand: Candidate) -> float:
        """Running is expensive and low stamina guts combat power."""
        if is_arty(unit) or not cand.order.run:
            return 0.0
        reserve = unit.stamina / max(unit.max_stamina, 1e-6)
        return max(0.0, 1.0 - reserve)

    def terrain_score(self, ghost: Unit, state: GameState, enemies: list[Unit]) -> float:
        data = state.terrain.data
        col = max(0, min(int(ghost.x * (GRID_W - 1)), GRID_W - 1))
        row = max(0, min(int(ghost.y * (GRID_H - 1)), GRID_H - 1))

        def ch(name: str) -> float:
            idx = TERRAIN_CHANNELS.get(name)
            return 0.0 if idx is None else float(data[idx, row, col])

        score = 0.0
        threatened = not is_safe(ghost, enemies)
        # Cover only helps while something is shooting at us; guns and cavalry
        # are actively worse inside it.
        if threatened:
            score += ch("forest") + ch("building") * 1.5
        if is_arty(ghost):
            score -= (ch("forest") + ch("building")) * 2.0
        if ghost.unit_class == UnitClass.CAVALRY:
            score -= (ch("forest") + ch("building")) * 1.5
        score += ch("elevation") * 0.6
        score += ch("road") * 0.2
        score -= ch("water") * 2.5
        return score

    @staticmethod
    def objective_gain(ghost: Unit, state: GameState) -> float:
        idx = TERRAIN_CHANNELS.get("objective")
        if idx is None or not stats_for(ghost.unit_type).can_capture:
            return 0.0                       # only infantry capture
        grid = state.terrain.data[idx]
        if grid.max() <= 0.0:
            return 0.0
        col = max(0, min(int(ghost.x * (GRID_W - 1)), GRID_W - 1))
        row = max(0, min(int(ghost.y * (GRID_H - 1)), GRID_H - 1))
        return float(grid[row, col])

    @staticmethod
    def exposure(ghost: Unit, enemies: list[Unit], allies: list[Unit]) -> float:
        shooters = sum(1 for e in enemies
                       if expected_ranged_damage(e, ghost, SHOOT) > 0.0)
        friends = sum(1 for a in allies
                      if a.uid != ghost.uid and ghost.distance_to(a) <= 0.12)
        return max(0.0, shooters - friends) / max(len(enemies), 1)
