"""
bots/base.py — The common bot interface from heurstics.md §3.

Every V(-1) bot implements:

    reset(perspective, seed)   – fix the RNG and pick a side
    act(state)  -> ActionBatch – one complete set of simultaneous orders

`act` receives the shared pre-step `GameState` and must not be shown the
opponent's chosen orders (heurstics.md §12). The runner in `arena.py`
guarantees this by calling both bots before either result reaches `step`.
"""
from __future__ import annotations

from typing import Optional, Protocol, runtime_checkable

import numpy as np

from env.action_space import ActionBatch, UnitOrder
from env.game_state import GameState, Team, Unit

from bots.legality import (
    FALLBACK, FIRE_AND_ADVANCE, MOVE, SEEK, SHOOT,
    legal_order_types,
)
from bots.tactics import norm_to_cell


@runtime_checkable
class Bot(Protocol):
    """Structural interface every baseline and every later model must satisfy."""

    name: str

    def reset(self, perspective: Team, seed: int) -> None: ...

    def act(self, state: GameState) -> ActionBatch: ...


class BaseBot:
    """Shared plumbing: seeding, order construction, legality enforcement."""

    name: str = "base"

    def __init__(self, seed: int = 0):
        self._init_seed = seed
        self.perspective: Team = Team.BLUE
        self.rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #

    def reset(self, perspective: Team, seed: int) -> None:
        self.perspective = perspective
        self.rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------ #
    # Order construction helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def move_order(unit: Unit, order_type: int, x: float, y: float) -> UnitOrder:
        """A position order aimed at normalised (x, y).

        The simulator only reads `waypoints[0]`, but the encoder expects the
        full path, so the destination is repeated to fill it.
        """
        cell = norm_to_cell(x, y)
        return UnitOrder(unit_uid=unit.uid, order_type=order_type, waypoints=[cell])

    @staticmethod
    def cell_order(unit: Unit, order_type: int, cell: tuple[int, int]) -> UnitOrder:
        return UnitOrder(unit_uid=unit.uid, order_type=order_type, waypoints=[cell])

    @staticmethod
    def target_order(unit: Unit, order_type: int, target_slot: int) -> UnitOrder:
        return UnitOrder(unit_uid=unit.uid, order_type=order_type, target_idx=target_slot)

    @staticmethod
    def hold_order(unit: Unit) -> UnitOrder:
        """Stand still: a MOVE onto the unit's own cell."""
        return UnitOrder(
            unit_uid=unit.uid, order_type=MOVE,
            waypoints=[norm_to_cell(unit.x, unit.y)],
        )

    # ------------------------------------------------------------------ #
    # Per-unit decision (subclasses override)
    # ------------------------------------------------------------------ #

    def decide(self, unit: Unit, state: GameState,
               allies: list[Unit], enemies: list[Unit]) -> UnitOrder:
        raise NotImplementedError

    def act(self, state: GameState) -> ActionBatch:
        me      = self.perspective
        allies  = state.units_for(me)
        enemies = state.enemies_of(me)

        orders: list[UnitOrder] = []
        for unit in allies:
            order = self.decide(unit, state, allies, enemies)
            orders.append(self._enforce_legal(unit, order, len(enemies)))
        return ActionBatch(orders=orders)

    # ------------------------------------------------------------------ #
    # Legality guard
    # ------------------------------------------------------------------ #

    def _enforce_legal(self, unit: Unit, order: UnitOrder, n_enemies: int) -> UnitOrder:
        """Last line of defence — no bot may emit an illegal order.

        Falls back to the safest legal choice rather than raising, so a buggy
        heuristic degrades into a dull bot instead of crashing a tournament.
        """
        legal = legal_order_types(unit, n_enemies)
        if not legal:
            return self.hold_order(unit)
        if order.order_type in legal:
            # A position order with no waypoint is a no-op in the simulator.
            if order.order_type in (MOVE, FIRE_AND_ADVANCE, FALLBACK) and not order.waypoints:
                order.waypoints = [norm_to_cell(unit.x, unit.y)]
            return order
        substitute = MOVE if MOVE in legal else legal[0]
        return self.cell_order(unit, substitute, norm_to_cell(unit.x, unit.y))
