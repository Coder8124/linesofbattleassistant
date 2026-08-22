"""
bots — V(-1) baseline opponents for Lines of Battle (see heurstics.md).

These bots exist to be beaten. They give later model versions a fixed,
deterministic, interpretable set of opponents and a performance floor.

    from bots.registry import make_bot
    bot = make_bot("coordinated:defensive", seed=0)
"""
from bots.base import BaseBot, Bot
from bots.coordinated_bot import CoordinatedBot, get_variant, variant_names
from bots.evaluator import Evaluation, HeuristicEvaluator
from bots.greedy_bot import GreedyBot
from bots.legality import legal_order_types, legal_orders
from bots.random_bot import RandomBot
from bots.registry import available_specs, make_bot
from bots.survival_bot import SurvivalBot

__all__ = [
    "Bot", "BaseBot",
    "RandomBot", "SurvivalBot", "GreedyBot", "CoordinatedBot",
    "HeuristicEvaluator", "Evaluation",
    "legal_orders", "legal_order_types",
    "make_bot", "available_specs", "variant_names", "get_variant",
]
