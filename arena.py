"""
arena.py — Bot-vs-bot match runner, metrics and skill ladder (heurstics.md §13–15).

Every later model version is evaluated here against the same frozen V(-1)
opponents, so numbers stay comparable across versions.

    python arena.py --ladder --games 20
    python arena.py --match greedy coordinated:defensive --games 50
    python arena.py --scenarios coordinated:default
    python arena.py --explain greedy            # evaluator breakdown, one turn

Simultaneous orders (heurstics.md §12) are enforced by construction: both
bots are called on the *same* pre-step state, before either action reaches
`sim.step`, so neither can observe the other's decision.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from config import MAX_HP
from env.game_state import GameState, Team, Unit
from env.simulator import LoBSimulator
from env.simulator_v2 import LoBSimulatorV2

from bots.base import BaseBot
from bots.evaluator import HeuristicEvaluator
from bots.registry import available_specs, make_bot


# Which rules the arena runs under. v2 is the guide-accurate simulator where
# orders gate behaviour; v1 is kept so `potency.py` can compare the two.
SIMULATORS = {"v1": LoBSimulator, "v2": LoBSimulatorV2}
DEFAULT_SIM = "v2"


def make_sim(sim: str, max_turns: int):
    if sim not in SIMULATORS:
        raise KeyError(f"unknown simulator {sim!r}; have: {', '.join(SIMULATORS)}")
    return SIMULATORS[sim](max_turns=max_turns)


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

@dataclass
class MatchResult:
    """Outcome and §14 baseline metrics for a single game."""
    winner:      str | None          # "blue" | "red" | None (draw)
    turns:       int
    vp_blue:     float
    vp_red:      float
    blue_alive:  int
    red_alive:   int
    blue_start:  int
    red_start:   int
    blue_hp_frac: float              # army preservation
    red_hp_frac:  float
    seed:        int

    @property
    def blue_casualties(self) -> int:
        return self.blue_start - self.blue_alive

    @property
    def red_casualties(self) -> int:
        return self.red_start - self.red_alive


@dataclass
class SeriesResult:
    """Aggregate of many matches between two specs, sides swapped."""
    bot_a: str
    bot_b: str
    games: int = 0
    a_wins: int = 0
    b_wins: int = 0
    draws: int = 0
    avg_turns: float = 0.0
    a_casualties: float = 0.0
    b_casualties: float = 0.0
    a_preservation: float = 0.0
    b_preservation: float = 0.0
    a_vp: float = 0.0
    b_vp: float = 0.0

    @property
    def a_winrate(self) -> float:
        """Draws count as half a win, so the figure is symmetric."""
        return (self.a_wins + 0.5 * self.draws) / max(self.games, 1)

    @property
    def ci95(self) -> tuple[float, float]:
        return wilson_interval(self.a_wins + 0.5 * self.draws, self.games)

    def summary(self) -> str:
        lo, hi = self.ci95
        return (
            f"{self.bot_a:>26}  vs  {self.bot_b:<26} "
            f"{self.a_wins:3d}W {self.b_wins:3d}L {self.draws:3d}D  "
            f"winrate {self.a_winrate:5.1%}  [{lo:.1%}, {hi:.1%}]  "
            f"turns {self.avg_turns:5.1f}"
        )


def wilson_interval(wins: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval — honest at the small n a ladder actually runs."""
    if n == 0:
        return (0.0, 1.0)
    p = wins / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - margin), min(1.0, centre + margin))


# ---------------------------------------------------------------------------
# Single match
# ---------------------------------------------------------------------------

def play_match(
    blue: BaseBot,
    red: BaseBot,
    *,
    seed: int = 0,
    n_per_team: int = 6,
    max_turns: int = 100,
    state: GameState | None = None,
    record_path: Path | None = None,
    sim: str = DEFAULT_SIM,
) -> MatchResult:
    """Play one game to termination and return its metrics.

    `state` overrides the random start, which is how the scenario suite
    reuses this runner.
    """
    engine = make_sim(sim, max_turns)
    st = state.clone() if state is not None else engine.random_initial_state(
        n_per_team=n_per_team, map_seed=seed
    )

    blue.reset(Team.BLUE, seed)
    red.reset(Team.RED, seed + 1)

    blue_start = st.alive_count(Team.BLUE)
    red_start  = st.alive_count(Team.RED)
    frames: list[dict] = []

    while not st.is_terminal and st.turn < max_turns:
        if record_path is not None:
            frames.append(_snapshot(st))

        # ── Simultaneous orders ────────────────────────────────────────── #
        # Both bots read the same pre-step state. `perspective` is toggled
        # only so that tensor-based bots encode the right side; no bot ever
        # sees the other's ActionBatch. Bots treat `st` as read-only.
        st.perspective = Team.BLUE
        blue_action = blue.act(st)
        st.perspective = Team.RED
        red_action = red.act(st)
        st.perspective = Team.BLUE

        st = (engine.step(st, blue_action, red_action, seed=seed)
              if sim == "v2" else engine.step(st, blue_action, red_action))

    if record_path is not None:
        frames.append(_snapshot(st))
        record_path.parent.mkdir(parents=True, exist_ok=True)
        record_path.write_text(json.dumps({
            "blue": blue.name, "red": red.name, "seed": seed, "frames": frames,
        }))

    winner = None if st.winner is None else ("blue" if st.winner == Team.BLUE else "red")
    return MatchResult(
        winner=winner,
        turns=st.turn,
        vp_blue=st.vp_blue,
        vp_red=st.vp_red,
        blue_alive=st.alive_count(Team.BLUE),
        red_alive=st.alive_count(Team.RED),
        blue_start=blue_start,
        red_start=red_start,
        blue_hp_frac=_hp_fraction(st, Team.BLUE, blue_start),
        red_hp_frac=_hp_fraction(st, Team.RED, red_start),
        seed=seed,
    )


def _hp_fraction(st: GameState, team: Team, start_count: int) -> float:
    if start_count == 0:
        return 0.0
    return sum(u.hp for u in st.units_for(team)) / (start_count * MAX_HP)


def _snapshot(st: GameState) -> dict:
    """Compact per-turn replay frame (heurstics.md §15 'replay/export works')."""
    # Positions may be numpy scalars once the simulator has touched them, and
    # np.float32 is not JSON-serialisable — cast every field to a builtin.
    return {
        "turn": int(st.turn),
        "vp": [float(st.vp_blue), float(st.vp_red)],
        "units": [
            {
                "uid": int(u.uid), "team": int(u.team), "type": u.unit_type,
                "x": round(float(u.x), 4), "y": round(float(u.y), 4),
                "angle": round(float(u.angle), 1),
                "hp": round(float(u.hp), 1), "org": round(float(u.org), 1),
                "routing": bool(u.is_routing),
            }
            for u in st.units if u.is_alive
        ],
    }


# ---------------------------------------------------------------------------
# Series
# ---------------------------------------------------------------------------

def run_series(
    spec_a: str,
    spec_b: str,
    *,
    games: int = 20,
    n_per_team: int = 6,
    max_turns: int = 100,
    base_seed: int = 0,
    sim: str = DEFAULT_SIM,
) -> SeriesResult:
    """Play `games` matches, swapping sides every other game.

    Side-swapping matters: blue starts on the left and red on the right, so a
    one-sided sample would measure the map as much as the bot.
    """
    res = SeriesResult(bot_a=spec_a, bot_b=spec_b)
    turns = casualties_a = casualties_b = 0.0
    pres_a = pres_b = vp_a = vp_b = 0.0

    for g in range(games):
        seed = base_seed + g
        a_is_blue = (g % 2 == 0)
        bot_a = make_bot(spec_a, seed=seed)
        bot_b = make_bot(spec_b, seed=seed + 500)

        blue, red = (bot_a, bot_b) if a_is_blue else (bot_b, bot_a)
        m = play_match(blue, red, seed=seed, n_per_team=n_per_team,
                       max_turns=max_turns, sim=sim)

        if m.winner is None:
            res.draws += 1
        elif (m.winner == "blue") == a_is_blue:
            res.a_wins += 1
        else:
            res.b_wins += 1

        turns += m.turns
        if a_is_blue:
            casualties_a += m.blue_casualties; casualties_b += m.red_casualties
            pres_a += m.blue_hp_frac;          pres_b += m.red_hp_frac
            vp_a += m.vp_blue;                 vp_b += m.vp_red
        else:
            casualties_a += m.red_casualties;  casualties_b += m.blue_casualties
            pres_a += m.red_hp_frac;           pres_b += m.blue_hp_frac
            vp_a += m.vp_red;                  vp_b += m.vp_blue

    res.games = games
    n = max(games, 1)
    res.avg_turns      = turns / n
    res.a_casualties   = casualties_a / n
    res.b_casualties   = casualties_b / n
    res.a_preservation = pres_a / n
    res.b_preservation = pres_b / n
    res.a_vp           = vp_a / n
    res.b_vp           = vp_b / n
    return res


# ---------------------------------------------------------------------------
# Ladder
# ---------------------------------------------------------------------------

def run_ladder(
    specs: list[str],
    *,
    games: int = 10,
    n_per_team: int = 6,
    max_turns: int = 100,
    out_path: Path | None = None,
    sim: str = DEFAULT_SIM,
) -> dict:
    """Round-robin every spec against every other; report a win-rate table."""
    results: list[SeriesResult] = []
    scores: dict[str, list[float]] = {s: [] for s in specs}

    for i, a in enumerate(specs):
        for b in specs[i + 1:]:
            t0 = time.time()
            r = run_series(a, b, games=games, n_per_team=n_per_team,
                           max_turns=max_turns, sim=sim)
            results.append(r)
            scores[a].append(r.a_winrate)
            scores[b].append(1.0 - r.a_winrate)
            print(f"  {r.summary()}   ({time.time() - t0:.1f}s)")

    table = sorted(
        ((s, sum(v) / len(v) if v else 0.0) for s, v in scores.items()),
        key=lambda kv: kv[1], reverse=True,
    )

    print("\n" + "═" * 62)
    print(f"{'LADDER':<34}{'mean winrate':>14}")
    print("═" * 62)
    for rank, (spec, wr) in enumerate(table, 1):
        print(f"{rank:>2}. {spec:<30}{wr:>13.1%}")
    print("═" * 62)

    payload = {
        "simulator": sim,
        "games_per_pair": games,
        "n_per_team": n_per_team,
        "max_turns": max_turns,
        "table": [{"spec": s, "mean_winrate": wr} for s, wr in table],
        "pairs": [asdict(r) | {"a_winrate": r.a_winrate} for r in results],
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2))
        print(f"\nwrote {out_path}")
    return payload


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _explain(spec: str, seed: int, n_per_team: int, sim: str = DEFAULT_SIM) -> None:
    """Print the evaluator breakdown for one bot on a fresh board."""
    engine = make_sim(sim, 100)
    st = engine.random_initial_state(n_per_team=n_per_team, map_seed=seed)
    bot = make_bot(spec, seed=seed)
    bot.reset(Team.BLUE, seed)

    ev = HeuristicEvaluator()
    print(f"{spec} — turn 0, BLUE perspective, seed {seed}\n")
    print(ev.evaluate(st, Team.BLUE))

    action = bot.act(st)
    from config import ORDER_TYPES
    print("\norders:")
    for o in action.orders:
        unit = next(u for u in st.units if u.uid == o.unit_uid)
        detail = f"→ {o.waypoints[0]}" if o.waypoints else f"target #{o.target_idx}"
        print(f"  uid {o.unit_uid:>2} {unit.unit_type:<20} "
              f"{ORDER_TYPES[o.order_type]:<17} {detail}")


def main() -> None:
    p = argparse.ArgumentParser(description="LoB V(-1) baseline arena")
    p.add_argument("--ladder", action="store_true", help="round-robin all baselines")
    p.add_argument("--match", nargs=2, metavar=("A", "B"), help="head-to-head series")
    p.add_argument("--scenarios", metavar="SPEC", help="run the §13 scenario suite")
    p.add_argument("--explain", metavar="SPEC", help="evaluator breakdown for one turn")
    p.add_argument("--games", type=int, default=20)
    p.add_argument("--units", type=int, default=6, help="units per team")
    p.add_argument("--max-turns", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--specs", nargs="*", default=None, help="override ladder entrants")
    p.add_argument("--out", type=Path, default=None, help="write JSON results here")
    p.add_argument("--sim", choices=sorted(SIMULATORS), default=DEFAULT_SIM,
                   help="v2 = guide-accurate rules (default), v1 = legacy")
    args = p.parse_args()

    if args.explain:
        _explain(args.explain, args.seed, args.units, sim=args.sim)
    elif args.match:
        r = run_series(args.match[0], args.match[1], games=args.games,
                       n_per_team=args.units, max_turns=args.max_turns,
                       base_seed=args.seed, sim=args.sim)
        print(r.summary())
        print(f"  casualties  {r.bot_a}: {r.a_casualties:.2f}   "
              f"{r.bot_b}: {r.b_casualties:.2f}")
        print(f"  preservation {r.a_preservation:.1%} vs {r.b_preservation:.1%}")
        print(f"  mean VP      {r.a_vp:.1f} vs {r.b_vp:.1f}")
    elif args.scenarios:
        from scenarios import run_suite
        run_suite(args.scenarios, games=args.games, out_path=args.out)
    else:
        specs = args.specs or available_specs()
        run_ladder(specs, games=args.games, n_per_team=args.units,
                   max_turns=args.max_turns, out_path=args.out, sim=args.sim)


if __name__ == "__main__":
    main()
