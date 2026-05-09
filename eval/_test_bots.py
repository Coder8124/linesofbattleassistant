"""eval/_test_bots.py — Bots used only by the test suite.

Lives in the package (not under tests/) so that ProcessPoolExecutor workers
can import the module when these bots run in parallel matches.
"""
from __future__ import annotations

import functools
import time

from env.action_space import ActionBatch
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
