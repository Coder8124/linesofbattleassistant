"""eval/bot_registry.py — Pluggable bot factories selected by spec string.

A spec string is `<prefix>:<rest>`, e.g. `random:default` or
`checkpoint:checkpoints/ppo_final.pt`. The prefix selects the factory; the
rest is parsed by the factory.

Adding a new bot type is a single registration call; see `register_bot`.

Built-ins for this slice:
    random:<tag>                       – uniformly random orders
    random:seed=<int>                  – random with explicit seed
    checkpoint:<path>                  – LoBNet from a checkpoint
    checkpoint:<path>:temp=<float>     – with sampling temperature

Reserved (registered in later slices):
    heuristic:<flavor>                 – non-learned baseline (Stage 2)
"""
from __future__ import annotations

import functools
from typing import Callable

import numpy as np

from env.action_space import ActionBatch, random_action
from env.game_state import GameState, Team

from eval.tournament import BotProtocol, BotSpec


# ---------------------------------------------------------------------------
# Built-in bots
# ---------------------------------------------------------------------------

class RandomBot:
    """Uniformly random orders. The dumb baseline every harness check uses."""

    def __init__(self, seed: int = 0):
        self._init_seed = seed
        self.perspective = Team.BLUE

    def reset(self, perspective: Team, seed: int) -> None:
        self.perspective = perspective
        # Seed the global numpy RNG that `random_action` uses.
        np.random.seed(seed)

    def act(self, observation: GameState) -> ActionBatch:
        own = observation.units_for(self.perspective)
        n_enemy = len(observation.enemies_of(self.perspective))
        return random_action([u.uid for u in own], n_enemy)


class CheckpointBot:
    """LoBNet loaded from a `.pt` checkpoint, sampled with given temperature."""

    def __init__(self, checkpoint_path: str, temperature: float = 0.1,
                 device: str | None = None):
        # Heavy imports kept inside __init__ so the registry stays lightweight
        # for callers that only use random/heuristic bots.
        import torch
        from config import DEVICE, MODEL_CFG
        from models.lob_net import LoBNet

        self._torch = torch
        self.device = torch.device(device) if device else DEVICE
        self.model  = LoBNet(MODEL_CFG).to(self.device)
        ckpt = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()
        self.temperature = temperature
        self.perspective = Team.BLUE

    def reset(self, perspective: Team, seed: int) -> None:
        self.perspective = perspective
        np.random.seed(seed)
        self._torch.manual_seed(seed)

    def act(self, observation: GameState) -> ActionBatch:
        view = observation.clone()
        view.perspective = self.perspective
        tensors = view.to_tensors()
        uids = [u.uid for u in view.units_for(self.perspective)]
        return self.model.act(tensors, uids,
                              temperature=self.temperature, device=self.device)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

_REGISTRY: dict[str, Callable[[dict], BotProtocol]] = {}


def register_bot(prefix: str, factory: Callable[[dict], BotProtocol]) -> None:
    """Register a factory under a spec-string prefix. Raises if duplicated."""
    if prefix in _REGISTRY:
        raise ValueError(f"Bot prefix {prefix!r} is already registered")
    _REGISTRY[prefix] = factory


def registered_prefixes() -> list[str]:
    return sorted(_REGISTRY)


def _make_random_bot(config: dict) -> BotProtocol:
    return RandomBot(seed=int(config.get("seed", 0)))


def _make_checkpoint_bot(config: dict) -> BotProtocol:
    return CheckpointBot(
        checkpoint_path = str(config["checkpoint_path"]),
        temperature     = float(config.get("temperature", 0.1)),
        device          = config.get("device"),
    )


def _make_heuristic_bot_from_registry(config: dict) -> BotProtocol:
    # Lazy import: keep the registry usable when yaml/baselines aren't needed.
    from eval.baselines.heuristic_bot import HeuristicBot
    return HeuristicBot(variant=str(config.get("variant", "default")))


register_bot("random",     _make_random_bot)
register_bot("checkpoint", _make_checkpoint_bot)
register_bot("heuristic",  _make_heuristic_bot_from_registry)


# ---------------------------------------------------------------------------
# Spec-string parsing
# ---------------------------------------------------------------------------

def resolve_spec(spec_string: str, *, name: str | None = None) -> BotSpec:
    """Parse `prefix:rest` and produce a BotSpec.

    Forms understood by built-ins:
        random:<tag>
        random:seed=<int>
        checkpoint:<path>
        checkpoint:<path>:temp=<float>
    """
    prefix, sep, rest = spec_string.partition(":")
    if not sep or prefix not in _REGISTRY:
        raise ValueError(
            f"unknown bot spec {spec_string!r}; "
            f"available prefixes: {registered_prefixes()}"
        )

    config: dict = {}
    if prefix == "random":
        if rest.startswith("seed="):
            config["seed"] = int(rest.split("=", 1)[1])
        else:
            config["tag"] = rest or "default"

    elif prefix == "checkpoint":
        # `<path>:temp=<float>` → split on the last `:temp=`. Plain paths
        # (with no `:temp=` token) are taken verbatim.
        if ":temp=" in rest:
            path, _, tail = rest.rpartition(":temp=")
            config["checkpoint_path"] = path
            config["temperature"]     = float(tail)
        else:
            config["checkpoint_path"] = rest

    elif prefix == "heuristic":
        config["variant"] = rest or "default"

    else:
        # External factories may stash anything they like in `rest`.
        config["raw"] = rest

    factory = functools.partial(_REGISTRY[prefix], config)
    return BotSpec(
        name    = name or spec_string,
        factory = factory,
        config  = {"prefix": prefix, **config},
    )
