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

The candidate set is the "top K" search of heurstics.md §11 in its simplest
form: a handful of hand-generated intents rather than an enumeration of every
legal (order × cell) pair, which would be 5 × 9216 per unit.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

from config import GRID_H, GRID_W, TERRAIN_CHANNELS
from env.action_space import UnitOrder
from env.game_state import GameState, Team, Unit, UnitClass

from bots.base import BaseBot
from bots.legality import FALLBACK, FIRE_AND_ADVANCE, MOVE, SEEK, SHOOT, legal_order_types
from bots.tactics import (
    cell_to_norm, centroid, expected_melee_damage, expected_ranged_damage,
    flank_multiplier, is_safe, nearest, norm_to_cell, range_norm, speed_norm,
    step_away, step_toward, unit_value,
)

# Damage multipliers the simulator applies per order type, mirrored so the bot
# can score a candidate without stepping the simulator.
ORDER_FIRE_MULT = {
    MOVE: 1.0, SEEK: 1.0, SHOOT: 1.2, FIRE_AND_ADVANCE: 0.75, FALLBACK: 0.60,
}

# Number of candidates kept per unit (heurstics.md §11 suggests K = 5–20).
MAX_CANDIDATES = 12


@dataclass
class Candidate:
    order: UnitOrder
    # Where the unit ends up if this order is issued.
    x: float
    y: float


class GreedyBot(BaseBot):
    """One-ply local scoring, one unit at a time."""

    name = "greedy"

    # Coefficients — deliberately crude per heurstics.md §6.
    W_DAMAGE_DEALT    = 1.0
    W_DAMAGE_RECEIVED = 1.1
    W_OBJECTIVE       = 6.0
    W_TERRAIN         = 3.0
    W_EXPOSURE        = 2.0
    # Armies start ~0.30 apart while the longest range is ~0.26, so at turn 0
    # every damage term is zero and all candidates tie. This term supplies the
    # gradient that gets the army into contact; it is deliberately small enough
    # that any real damage prospect overrides it.
    W_APPROACH        = 3.0

    def decide(self, unit: Unit, state: GameState,
               allies: list[Unit], enemies: list[Unit]) -> UnitOrder:
        legal = legal_order_types(unit, len(enemies))
        if not legal:
            return self.hold_order(unit)
        if not enemies:
            return self.hold_order(unit)

        candidates = self.candidates(unit, state, allies, enemies, legal)
        if not candidates:
            return self.hold_order(unit)

        best = max(
            candidates,
            key=lambda c: self.score(c, unit, state, allies, enemies),
        )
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

        # Highest-value enemy inside our reach this turn, if any.
        reach = speed_norm(unit)
        reachable = [e for e in enemies if unit.distance_to(e) <= reach + range_norm(unit)]
        prize = max(reachable, key=unit_value) if reachable else foe

        here = norm_to_cell(unit.x, unit.y)

        def add(order_type: int, cell: tuple[int, int]) -> None:
            if order_type not in legal or len(out) >= MAX_CANDIDATES:
                return
            nx, ny = cell_to_norm(*cell)
            out.append(Candidate(self.cell_order(unit, order_type, cell), nx, ny))

        def add_target(order_type: int, target: Unit) -> None:
            if order_type not in legal or len(out) >= MAX_CANDIDATES:
                return
            try:
                slot = enemies.index(target)
            except ValueError:
                return
            # SEEK / SHOOT do not move the unit (simulator.py:305).
            out.append(Candidate(self.target_order(unit, order_type, slot), unit.x, unit.y))

        # Stand and fight where we are.
        add(MOVE, here)
        add_target(SHOOT, prize)
        add_target(SEEK, prize)

        # Close with the two most interesting enemies.
        for target in {foe.uid: foe, prize.uid: prize}.values():
            add(MOVE, step_toward(unit, target.x, target.y))
            add(FIRE_AND_ADVANCE, step_toward(unit, target.x, target.y, frac=0.85))

        # Stand off at the edge of our own range.
        if range_norm(unit) > 0.0:
            add(MOVE, self._standoff_cell(unit, foe))

        # Break contact.
        ex, ey = centroid(enemies)
        add(FALLBACK, step_away(unit, ex, ey))
        add(MOVE, step_away(unit, ex, ey))

        return out

    @staticmethod
    def _standoff_cell(unit: Unit, foe: Unit) -> tuple[int, int]:
        """Sit just inside maximum range of `foe` — good for guns."""
        rng = range_norm(unit) * 0.9
        dx, dy = unit.x - foe.x, unit.y - foe.y
        dist = math.hypot(dx, dy)
        if dist < 1e-9:
            return norm_to_cell(unit.x, unit.y)
        tx = foe.x + dx / dist * rng
        ty = foe.y + dy / dist * rng
        return step_toward(unit, max(0.0, min(1.0, tx)), max(0.0, min(1.0, ty)))

    # ------------------------------------------------------------------ #
    # Scoring
    # ------------------------------------------------------------------ #

    def score(self, cand: Candidate, unit: Unit, state: GameState,
              allies: list[Unit], enemies: list[Unit]) -> float:
        ghost = self._ghost(unit, cand)

        dealt    = self.damage_dealt(ghost, cand.order.order_type, enemies)
        received = self.damage_received(ghost, enemies)
        terrain  = self.terrain_score(ghost, state, enemies)
        objective = self.objective_gain(ghost, state)
        exposure = self.exposure(ghost, enemies, allies)
        approach = self.approach(unit, ghost, enemies) if dealt <= 0.0 else 0.0

        return (
            self.W_DAMAGE_DEALT    * dealt
            - self.W_DAMAGE_RECEIVED * received
            + self.W_OBJECTIVE     * objective
            + self.W_TERRAIN       * terrain
            - self.W_EXPOSURE      * exposure
            + self.W_APPROACH      * approach
        )

    @staticmethod
    def approach(unit: Unit, ghost: Unit, enemies: list[Unit]) -> float:
        """Progress toward the enemy we would most like to engage, in turns.

        Only consulted when the candidate deals no damage, so it breaks ties
        during the approach march and is silent once the shooting starts.
        """
        target = max(enemies, key=lambda e: unit_value(e) / max(unit.distance_to(e), 1e-3))
        gained = unit.distance_to(target) - ghost.distance_to(target)
        return gained / max(speed_norm(unit), 1e-6)

    @staticmethod
    def _ghost(unit: Unit, cand: Candidate) -> Unit:
        """A copy of `unit` at the candidate's destination, facing the move."""
        g = replace(unit)
        dx, dy = cand.x - unit.x, cand.y - unit.y
        if math.hypot(dx, dy) > 1e-9:
            g.angle = math.degrees(math.atan2(dy, dx)) % 360
        g.x, g.y = cand.x, cand.y
        return g

    @staticmethod
    def damage_dealt(ghost: Unit, order_type: int, enemies: list[Unit]) -> float:
        mult = ORDER_FIRE_MULT.get(order_type, 1.0)
        total = 0.0
        for e in enemies:
            total += expected_ranged_damage(ghost, e) * mult
            if e.distance_to(ghost) <= 0.0078:      # MELEE_CONTACT_DIST
                charging = order_type in (MOVE, SEEK)
                total += expected_melee_damage(ghost, e, charging=charging)
        return total

    @staticmethod
    def damage_received(ghost: Unit, enemies: list[Unit]) -> float:
        total = 0.0
        for e in enemies:
            total += expected_ranged_damage(e, ghost)
            if e.distance_to(ghost) <= 0.0078:
                total += expected_melee_damage(e, ghost)
        return total

    def terrain_score(self, ghost: Unit, state: GameState, enemies: list[Unit]) -> float:
        data = state.terrain.data
        col = max(0, min(int(ghost.x * (GRID_W - 1)), GRID_W - 1))
        row = max(0, min(int(ghost.y * (GRID_H - 1)), GRID_H - 1))

        score = 0.0
        forest = TERRAIN_CHANNELS.get("forest")
        build  = TERRAIN_CHANNELS.get("building")
        elev   = TERRAIN_CHANNELS.get("elevation")
        water  = TERRAIN_CHANNELS.get("water")

        # Cover only helps while something is shooting at us.
        if not is_safe(ghost, enemies):
            if forest is not None:
                score += float(data[forest, row, col])
            if build is not None:
                score += float(data[build, row, col]) * 1.5
        if elev is not None:
            score += float(data[elev, row, col]) * 0.5
        if water is not None:
            score -= float(data[water, row, col]) * 2.0   # 0.3× speed, no cover
        return score

    @staticmethod
    def objective_gain(ghost: Unit, state: GameState) -> float:
        ch = TERRAIN_CHANNELS.get("objective")
        if ch is None:
            return 0.0
        grid = state.terrain.data[ch]
        if grid.max() <= 0.0:
            return 0.0
        col = max(0, min(int(ghost.x * (GRID_W - 1)), GRID_W - 1))
        row = max(0, min(int(ghost.y * (GRID_H - 1)), GRID_H - 1))
        return float(grid[row, col])

    @staticmethod
    def exposure(ghost: Unit, enemies: list[Unit], allies: list[Unit]) -> float:
        """Being shot at by many enemies with no friends nearby."""
        shooters = sum(1 for e in enemies if expected_ranged_damage(e, ghost) > 0.0)
        friends  = sum(
            1 for a in allies
            if a.uid != ghost.uid and ghost.distance_to(a) <= 0.12
        )
        return max(0.0, shooters - friends) / max(len(enemies), 1)
