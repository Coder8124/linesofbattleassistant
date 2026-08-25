"""
potency.py — Does the action space actually do anything?

The policy head predicts `order_type` and `target_idx`. If those variables
barely change the outcome, behaviour cloning learns to imitate labels that did
not cause the observed damage, and RL gets no gradient through the order head.
The model can only ever learn positioning.

This measures it directly. `ScrambledOrders` wraps a bot and keeps every
decision it makes *except* the order type, which is replaced by a uniform
draw from the legal set. Positions, waypoints and targets are identical. So:

    potency = 2 * (winrate(bot vs scrambled(bot)) - 0.5)

lands on 0.0 when order type is decorative and 1.0 when it decides the game.

    python potency.py
    python potency.py --bots greedy coordinated:default --games 200
"""
from __future__ import annotations

import argparse

from env.action_space import ActionBatch
from env.game_state import GameState, Team

from arena import DEFAULT_SIM, play_match, wilson_interval
from bots.base import BaseBot
from bots.legality import FALLBACK, FIRE_AND_ADVANCE, MOVE, legal_order_types
from bots.registry import make_bot
from bots.tactics import norm_to_cell


class ScrambledOrders(BaseBot):
    """An inner bot with its order *types* randomised, everything else kept.

    The point is to hold positioning constant. A unit that the inner bot sent
    to cell X still goes to cell X; only the verb changes. Any winrate gap is
    therefore attributable to order choice alone.
    """

    def __init__(self, inner_spec: str, seed: int = 0):
        super().__init__(seed=seed)
        self.inner_spec = inner_spec
        self.inner = make_bot(inner_spec, seed=seed)
        self.name = f"scrambled({inner_spec})"

    def reset(self, perspective: Team, seed: int) -> None:
        super().reset(perspective, seed)
        self.inner.reset(perspective, seed)

    def act(self, state: GameState) -> ActionBatch:
        action = self.inner.act(state)
        enemies = state.enemies_of(self.perspective)
        by_uid = {u.uid: u for u in state.units_for(self.perspective)}

        for order in action.orders:
            unit = by_uid.get(order.unit_uid)
            if unit is None:
                continue
            legal = legal_order_types(unit, len(enemies))
            if not legal:
                continue
            order.order_type = int(self.rng.choice(legal))

            # Keep the order well-formed after the swap: a position order needs
            # a waypoint and a target order needs a target, or the simulator
            # silently treats it as a no-op and we would measure that instead.
            if order.order_type in (MOVE, FIRE_AND_ADVANCE, FALLBACK):
                if not order.waypoints:
                    order.waypoints = [norm_to_cell(unit.x, unit.y)]
                order.target_idx = None
            else:
                if order.target_idx is None and enemies:
                    order.target_idx = int(self.rng.integers(0, len(enemies)))
                order.waypoints = []
        return action


def measure(spec: str, *, games: int = 200, n_per_team: int = 5,
            max_turns: int = 60, sim: str = DEFAULT_SIM) -> dict:
    """Play `spec` against a copy of itself with scrambled order types."""
    wins = draws = 0
    for g in range(games):
        seed = g
        real = make_bot(spec, seed=seed)
        fake = ScrambledOrders(spec, seed=seed + 500)
        as_blue = (g % 2 == 0)
        blue, red = (real, fake) if as_blue else (fake, real)
        m = play_match(blue, red, seed=seed, n_per_team=n_per_team,
                       max_turns=max_turns, sim=sim)

        if m.winner is None:
            draws += 1
        elif (m.winner == "blue") == as_blue:
            wins += 1

    score = (wins + 0.5 * draws) / max(games, 1)
    lo, hi = wilson_interval(wins + 0.5 * draws, games)
    return {
        "spec": spec,
        "winrate": score,
        "ci": (lo, hi),
        "potency": max(0.0, 2 * (score - 0.5)),
        "potency_ci": (max(0.0, 2 * (lo - 0.5)), max(0.0, 2 * (hi - 0.5))),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="measure action-space potency")
    p.add_argument("--bots", nargs="*",
                   default=["greedy", "coordinated:default", "coordinated:aggressive"])
    p.add_argument("--games", type=int, default=200)
    p.add_argument("--units", type=int, default=5)
    p.add_argument("--max-turns", type=int, default=60)
    p.add_argument("--sim", default=DEFAULT_SIM, help="v1 or v2")
    args = p.parse_args()

    print(f"order-type potency [{args.sim}] — bot vs itself, order types scrambled")
    print("0.0 = order type is decorative, 1.0 = order type decides the game\n")
    print(f"{'bot':<28}{'winrate':>10}{'potency':>10}   95% CI")
    for spec in args.bots:
        r = measure(spec, games=args.games, n_per_team=args.units,
                    max_turns=args.max_turns, sim=args.sim)
        lo, hi = r["potency_ci"]
        print(f"{spec:<28}{r['winrate']:>9.1%}{r['potency']:>10.2f}   "
              f"[{lo:.2f}, {hi:.2f}]")


if __name__ == "__main__":
    main()
