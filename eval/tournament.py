"""eval/tournament.py — Paired-comparison harness for bot evaluation.

The only tool that answers "is checkpoint N+1 stronger than checkpoint N?".
Loss curves don't measure playing strength, and self-play stats are
circular. Everything else in evaluation (Elo, calibration, golden
positions) builds on this.

Stage-1 scope:
    * `BotProtocol`/`BotSpec` (duck-typed; factories are picklable).
    * `MatchResult`/`TournamentResult` value objects.
    * `run_tournament(...)` — side-balanced, Wilson 95% CIs, parallel via
      `ProcessPoolExecutor`, per-match timeout, JSONL logging.
    * Multi-map balancing is plumbed but only the default empty-terrain
      map is currently wired (no map registry exists yet).
"""
from __future__ import annotations

import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, TimeoutError as FuturesTimeoutError
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional, Protocol, runtime_checkable

import numpy as np

from env.action_space import ActionBatch
from env.game_state import GameState, Team
from env.simulator import LoBSimulator


# ---------------------------------------------------------------------------
# Public types
# ---------------------------------------------------------------------------

@runtime_checkable
class BotProtocol(Protocol):
    """Contract every bot must satisfy. Duck-typed; no ABC."""

    def reset(self, perspective: Team, seed: int) -> None: ...
    def act(self, observation: GameState) -> ActionBatch: ...


@dataclass(frozen=True)
class BotSpec:
    """Description of a bot. `factory` must produce a fresh instance per call.

    For parallel tournaments, `factory` is pickled and shipped to worker
    processes — use `functools.partial(_module_level_fn, config)` rather
    than a closure so the spec is picklable.
    """
    name: str
    factory: Callable[[], BotProtocol]
    config: dict = field(default_factory=dict)


@dataclass
class MatchResult:
    blue_bot:         str
    red_bot:          str
    winner:           Optional[Team]
    final_vp_blue:    float
    final_vp_red:     float
    turns_played:     int
    seed:             int
    map_name:         str
    duration_seconds: float
    timed_out:        bool = False

    def to_jsonable(self) -> dict:
        d = asdict(self)
        d["winner"] = self.winner.name if self.winner is not None else None
        return d


@dataclass
class TournamentResult:
    matches:     list[MatchResult]
    win_rate:    dict[str, float]
    win_rate_ci: dict[str, tuple[float, float]]
    elo_change:  Optional[dict[str, float]] = None
    output_dir:  Optional[Path] = None


# ---------------------------------------------------------------------------
# Wilson 95% CI
# ---------------------------------------------------------------------------

# z for two-sided 95% — written out to avoid pulling in scipy for one constant.
_Z_95 = 1.959963984540054


def wilson_interval(wins: int, n: int, z: float = _Z_95) -> tuple[float, float]:
    """Wilson score interval at the given z. Two-sided.

    Stable at small n and at p ∈ {0, 1}, where the normal approximation
    is miscalibrated. See:
    https://en.wikipedia.org/wiki/Binomial_proportion_confidence_interval#Wilson_score_interval
    """
    if n <= 0:
        return (0.0, 1.0)
    p_hat = wins / n
    denom = 1.0 + (z * z) / n
    center = (p_hat + (z * z) / (2 * n)) / denom
    half = (z / denom) * math.sqrt(p_hat * (1 - p_hat) / n + (z * z) / (4 * n * n))
    return (max(0.0, center - half), min(1.0, center + half))


# ---------------------------------------------------------------------------
# Match task and runner — both must be picklable for ProcessPoolExecutor.
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _MatchTask:
    bot_a_spec:  BotSpec
    bot_b_spec:  BotSpec
    a_plays:     str           # "BLUE" or "RED"
    seed:        int
    map_name:    str
    n_per_team:  int
    max_turns:   int


def _run_match(task: _MatchTask) -> MatchResult:
    """Play one match. Same task → same trajectory regardless of process."""
    import random as _random
    import torch as _torch

    np.random.seed(task.seed)
    _random.seed(task.seed)
    _torch.manual_seed(task.seed)

    bot_a = task.bot_a_spec.factory()
    bot_b = task.bot_b_spec.factory()

    if task.a_plays == "BLUE":
        blue_bot, red_bot = bot_a, bot_b
        blue_name, red_name = task.bot_a_spec.name, task.bot_b_spec.name
    else:
        blue_bot, red_bot = bot_b, bot_a
        blue_name, red_name = task.bot_b_spec.name, task.bot_a_spec.name

    # Per-side seeds derived from the match seed so the two bots' RNG
    # states are independent yet deterministic.
    blue_bot.reset(Team.BLUE, seed=task.seed * 2 + 1)
    red_bot.reset(Team.RED,   seed=task.seed * 2 + 2)

    sim   = LoBSimulator(max_turns=task.max_turns)
    state = sim.random_initial_state(n_per_team=task.n_per_team, map_seed=task.seed)

    t0 = time.time()
    while not state.is_terminal:
        blue_view = state.clone(); blue_view.perspective = Team.BLUE
        red_view  = state.clone(); red_view.perspective  = Team.RED
        ba = blue_bot.act(blue_view)
        ra = red_bot.act(red_view)
        state = sim.step(state, ba, ra)
    dt = time.time() - t0

    return MatchResult(
        blue_bot         = blue_name,
        red_bot          = red_name,
        winner           = state.winner,
        final_vp_blue    = state.vp_blue,
        final_vp_red     = state.vp_red,
        turns_played     = state.turn,
        seed             = task.seed,
        map_name         = task.map_name,
        duration_seconds = dt,
    )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run_tournament(
    bot_a:            BotSpec,
    bot_b:            BotSpec,
    n_games:          int,
    *,
    maps:             list[str] | None = None,
    seeds:            list[int] | None = None,
    swap_sides:       bool = True,
    parallel:         int  = 1,
    timeout_per_game: float = 60.0,
    n_per_team:       int = 6,
    max_turns:        int = 80,
    output_dir:       str | Path | None = None,
    mp_context = None,
) -> TournamentResult:
    """Run `n_games` between two bots, side-balanced, with Wilson CIs.

    The same `(bot_a, bot_b, seed, side, map)` tuple produces the same
    `MatchResult`. `parallel=1` and `parallel=N` with the same seeds
    produce identical aggregate results.

    `mp_context` overrides the multiprocessing start method (e.g. pass
    `multiprocessing.get_context('fork')` from a `__main__`-style script
    where 'spawn' would re-import the script in each worker). Default is
    Python's platform default ('spawn' on macOS, 'fork' on Linux).
    """
    if n_games <= 0:
        raise ValueError("n_games must be positive")

    maps  = maps  or ["default"]
    seeds = list(seeds) if seeds is not None else list(range(n_games))
    if len(seeds) < n_games:
        raise ValueError(f"need at least {n_games} seeds, got {len(seeds)}")
    seeds = seeds[:n_games]

    # Side-balance: alternate which side `bot_a` plays so any side bias in
    # the simulator (asymmetric init, asymmetric tiebreak, etc.) cancels.
    tasks: list[_MatchTask] = []
    for i, seed in enumerate(seeds):
        a_plays = "BLUE" if (not swap_sides or i % 2 == 0) else "RED"
        tasks.append(_MatchTask(
            bot_a_spec = bot_a,
            bot_b_spec = bot_b,
            a_plays    = a_plays,
            seed       = int(seed),
            map_name   = maps[i % len(maps)],
            n_per_team = n_per_team,
            max_turns  = max_turns,
        ))

    matches: list[MatchResult] = []
    if parallel <= 1:
        for task in tasks:
            matches.append(_run_match(task))
    else:
        with ProcessPoolExecutor(max_workers=parallel, mp_context=mp_context) as pool:
            future_to_task = {pool.submit(_run_match, t): t for t in tasks}
            # Preserve task order so JSONL is reproducible.
            for task in tasks:
                future = next(f for f, t in future_to_task.items() if t is task)
                try:
                    matches.append(future.result(timeout=timeout_per_game))
                except FuturesTimeoutError:
                    blue_name = (task.bot_a_spec.name if task.a_plays == "BLUE"
                                 else task.bot_b_spec.name)
                    red_name  = (task.bot_b_spec.name if task.a_plays == "BLUE"
                                 else task.bot_a_spec.name)
                    matches.append(MatchResult(
                        blue_bot         = blue_name,
                        red_bot          = red_name,
                        winner           = None,
                        final_vp_blue    = 0.0,
                        final_vp_red     = 0.0,
                        turns_played     = 0,
                        seed             = task.seed,
                        map_name         = task.map_name,
                        duration_seconds = timeout_per_game,
                        timed_out        = True,
                    ))

    # Aggregate. Draws and timeouts count as half a win for each side.
    counts:   dict[str, float] = {bot_a.name: 0.0, bot_b.name: 0.0}
    n_per:    dict[str, int]   = {bot_a.name: 0,   bot_b.name: 0}
    for m in matches:
        n_per[m.blue_bot] += 1
        n_per[m.red_bot]  += 1
        if m.winner is None:
            counts[m.blue_bot] += 0.5
            counts[m.red_bot]  += 0.5
        elif m.winner == Team.BLUE:
            counts[m.blue_bot] += 1.0
        else:
            counts[m.red_bot]  += 1.0

    win_rate    = {k: counts[k] / max(n_per[k], 1) for k in counts}
    win_rate_ci = {k: wilson_interval(int(round(counts[k])), n_per[k]) for k in counts}

    out_path: Optional[Path] = None
    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        with open(out_path / "matches.jsonl", "w") as f:
            for m in matches:
                f.write(json.dumps(m.to_jsonable()) + "\n")
        with open(out_path / "summary.json", "w") as f:
            json.dump({
                "bot_a":          bot_a.name,
                "bot_b":          bot_b.name,
                "n_games":        n_games,
                "n_per_bot":      n_per,
                "win_rate":       win_rate,
                "win_rate_ci_95": {k: list(v) for k, v in win_rate_ci.items()},
                "draws":     sum(1 for m in matches if m.winner is None and not m.timed_out),
                "timed_out": sum(1 for m in matches if m.timed_out),
            }, f, indent=2)

    return TournamentResult(
        matches=matches, win_rate=win_rate, win_rate_ci=win_rate_ci,
        elo_change=None, output_dir=out_path,
    )
