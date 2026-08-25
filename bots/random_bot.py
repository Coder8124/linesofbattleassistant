"""
bots/random_bot.py — Bot 0, the Random Legal Bot (heurstics.md §4).

The absolute lower benchmark. For each unit it takes the legal order set and
picks uniformly from it, with no tactical reasoning whatsoever. Its job is to
exercise action generation, legality masks and simulator robustness, and to
produce noisy training data.
"""
from __future__ import annotations

from config import GRID_H, GRID_W, MAX_WAYPOINTS
from env.action_space import UnitOrder
from env.game_state import GameState, Unit

from bots.base import BaseBot
from bots.legality import FALLBACK, FIRE_AND_ADVANCE, MOVE, SEEK, SHOOT, legal_order_types


class RandomBot(BaseBot):
    """Uniformly random legal orders."""

    name = "random"

    def decide(self, unit: Unit, state: GameState,
               allies: list[Unit], enemies: list[Unit]) -> UnitOrder:
        legal = legal_order_types(unit, len(enemies))
        if not legal:
            return self.hold_order(unit)

        order_type = int(self.rng.choice(legal))
        # Walk or run is a coin flip too — running is a real decision under v2
        # (double speed and stamina, and it is what enables charge mechanics).
        run = bool(self.rng.integers(0, 2)) and order_type in (MOVE, SEEK)

        if order_type in (MOVE, FIRE_AND_ADVANCE, FALLBACK):
            order = self.cell_order(unit, order_type, self._random_cell())
            order.run = run
            return order

        # SEEK / SHOOT — target_idx indexes the enemy list.
        order = self.target_order(unit, order_type,
                                  int(self.rng.integers(0, len(enemies))))
        order.run = run
        return order

    def _random_cell(self) -> tuple[int, int]:
        return (
            int(self.rng.integers(0, GRID_W)),
            int(self.rng.integers(0, GRID_H)),
        )
