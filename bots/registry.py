"""
bots/registry.py — Spec-string → bot factory.

A spec is `<kind>` or `<kind>:<arg>`:

    random                  survival               greedy
    coordinated             coordinated:defensive  coordinated:aggressive

`coordinated:<variant>` selects a personality from `variants.yaml`; every
name in that file is valid. Later model-backed bots register here too, so the
tournament code never learns what kind of bot it is driving.
"""
from __future__ import annotations

from typing import Callable

from bots.base import BaseBot
from bots.coordinated_bot import CoordinatedBot, variant_names
from bots.greedy_bot import GreedyBot
from bots.random_bot import RandomBot
from bots.survival_bot import SurvivalBot

BotFactory = Callable[[int], BaseBot]

_REGISTRY: dict[str, Callable[[str, int], BaseBot]] = {}


def register(kind: str, factory: Callable[[str, int], BaseBot]) -> None:
    _REGISTRY[kind] = factory


register("random",      lambda arg, seed: RandomBot(seed=seed))
register("survival",    lambda arg, seed: SurvivalBot(seed=seed))
register("greedy",      lambda arg, seed: GreedyBot(seed=seed))
register("coordinated", lambda arg, seed: CoordinatedBot(variant=arg or "default", seed=seed))


def make_bot(spec: str, seed: int = 0) -> BaseBot:
    """Build a bot from its spec string."""
    kind, _, arg = spec.partition(":")
    kind = kind.strip()
    if kind not in _REGISTRY:
        raise KeyError(
            f"unknown bot kind {kind!r}; available: {', '.join(sorted(_REGISTRY))}"
        )
    return _REGISTRY[kind](arg.strip(), seed)


def available_specs() -> list[str]:
    """Every spec string the ladder can be pointed at."""
    specs = ["random", "survival", "greedy"]
    specs += [f"coordinated:{v}" for v in variant_names()]
    return specs
