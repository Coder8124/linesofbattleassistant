"""
bots/survival_bot.py — Bot 1, the Survival Bot (heurstics.md §5).

Random behaviour plus the minimum instinct not to die, in strict priority:

    1. avoid immediately fatal actions
    2. retreat severely threatened units
    3. avoid obviously impossible engagements
    4. otherwise act randomly

This is the first bot that inspects state, so it is also the first that can
expose threat-detection bugs in the simulator.
"""
from __future__ import annotations

from env.action_space import UnitOrder
from env.game_state import GameState, Unit, UnitClass

from bots.base import BaseBot
from bots.legality import FALLBACK, FIRE_AND_ADVANCE, MOVE, SEEK, SHOOT, legal_order_types
from bots.random_bot import RandomBot
from bots.tactics import (
    centroid, expected_ranged_damage, incoming_damage, nearest,
    range_norm, step_away, turns_to_live, unit_value,
)

# A unit that dies within this many turns at the current rate is "severely
# threatened" and breaks off rather than trading.
#
# Kept tight on purpose. This simulator has no disengagement mechanic —
# FALLBACK fires at 0.60x and moves at 0.70x while the enemy keeps shooting at
# full rate — so every turn spent retreating is forfeited damage. Sweeping the
# horizon against `random` over 200 games: 1.0 → 56%, 1.5 → 53%, 2.5 → 48%.
# Retreat only when the unit genuinely does not survive the turn.
RETREAT_HORIZON = 1.0

# Refuse a melee where the defender out-values the attacker by this factor.
HOPELESS_RATIO = 1.6


class SurvivalBot(RandomBot):
    """Random, but it flinches."""

    name = "survival"

    def decide(self, unit: Unit, state: GameState,
               allies: list[Unit], enemies: list[Unit]) -> UnitOrder:
        legal = legal_order_types(unit, len(enemies))
        if not legal:
            return self.hold_order(unit)

        # A routing unit has only FALLBACK; run from the enemy mass.
        if unit.is_routing:
            ex, ey = centroid(enemies) if enemies else (0.5, 0.5)
            return self.cell_order(unit, FALLBACK, step_away(unit, ex, ey))

        if not enemies:
            return super().decide(unit, state, allies, enemies)

        threat = incoming_damage(unit, enemies)
        ttl    = turns_to_live(unit, enemies)

        # ── 1 & 2. Fatal or severe threat → break contact ──────────────── #
        if threat > 0.0 and ttl <= RETREAT_HORIZON:
            order = FALLBACK if FALLBACK in legal else MOVE
            ex, ey = centroid([e for e in enemies if e.distance_to(unit) < 0.3] or enemies)
            return self.cell_order(unit, order, step_away(unit, ex, ey))

        # ── 3. Avoid obviously impossible engagements ──────────────────── #
        # Don't walk melee-only units into something that plainly beats them.
        foe = nearest(unit, enemies)
        if foe is not None and unit.unit_class == UnitClass.CAVALRY:
            if unit_value(foe) > unit_value(unit) * HOPELESS_RATIO:
                ex, ey = foe.x, foe.y
                order = FALLBACK if FALLBACK in legal else MOVE
                return self.cell_order(unit, order, step_away(unit, ex, ey))

        # Don't stand in range doing nothing when we cannot shoot back.
        if range_norm(unit) <= 0.0 and threat > 0.0 and SEEK in legal:
            return self.target_order(unit, SEEK, enemies.index(foe))

        # ── 4. Otherwise random ────────────────────────────────────────── #
        return super().decide(unit, state, allies, enemies)
