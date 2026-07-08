"""eval/_test_bots.py — Bots used only by the test suite.

Lives in the package (not under tests/) so that ProcessPoolExecutor workers
can import the module when these bots run in parallel matches, and so the
legality auditor can audit it directly.
"""
from __future__ import annotations

import functools
import time

from env.action_space import ActionBatch, UnitOrder
from env.game_state import GameState, Team

from eval.tournament import BotSpec


class HangingBot:
    """A bot whose `act()` sleeps long enough to trigger the harness timeout."""

    def __init__(self, sleep_seconds: float = 2.0):
        self.sleep_seconds = sleep_seconds
        self.perspective = Team.BLUE

    def reset(self, perspective: Team, seed: int) -> None:
        self.perspective = perspective

    def act(self, observation: GameState) -> ActionBatch:
        time.sleep(self.sleep_seconds)
        return ActionBatch(orders=[])


def _make_hanging_bot(config: dict) -> HangingBot:
    return HangingBot(sleep_seconds=float(config.get("sleep_seconds", 2.0)))


def hanging_bot_spec(name: str = "hang", sleep_seconds: float = 2.0) -> BotSpec:
    config = {"sleep_seconds": sleep_seconds}
    return BotSpec(
        name    = name,
        factory = functools.partial(_make_hanging_bot, config),
        config  = config,
    )


class BrokenBot:
    """A bot that intentionally produces illegal orders. Used by the
    legality auditor's "low-rate" test to confirm the auditor flags
    broken decoding rather than silently passing."""

    def __init__(self):
        self.perspective = Team.BLUE

    def reset(self, perspective: Team, seed: int) -> None:
        self.perspective = perspective

    def act(self, observation: GameState) -> ActionBatch:
        own = observation.units_for(self.perspective)
        orders: list[UnitOrder] = []
        for i, u in enumerate(own):
            if i % 2 == 0:
                # MOVE with out-of-bounds waypoint — exercises waypoint rate.
                orders.append(UnitOrder(
                    unit_uid   = u.uid,
                    order_type = 0,                # MOVE
                    waypoints  = [(9999, 9999)],
                ))
            else:
                # SEEK with bogus target — exercises target rate, and the
                # stray waypoints exercise the `waypoints_on_target_order`
                # failure.
                orders.append(UnitOrder(
                    unit_uid   = u.uid,
                    order_type = 1,                # SEEK
                    target_idx = 999,
                    waypoints  = [(9999, 9999)],
                ))
        return ActionBatch(orders=orders)


def _make_broken_bot(_config: dict) -> BrokenBot:
    return BrokenBot()


def broken_bot_spec(name: str = "broken") -> BotSpec:
    return BotSpec(
        name    = name,
        factory = functools.partial(_make_broken_bot, {}),
        config  = {},
    )
