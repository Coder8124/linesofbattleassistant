"""
scenarios.py — Fixed tactical benchmark scenarios (heurstics.md §13).

Twelve hand-built starting positions, each isolating one tactical idea. They
are deterministic, so every model version can be scored on exactly the same
boards and the results stay comparable for the life of the project.

    from scenarios import SCENARIOS, build
    state = build("flank_attack")

    python arena.py --scenarios coordinated:default --games 4
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from config import GRID_H, GRID_W, TERRAIN_CHANNELS
from env.game_state import GameState, TerrainGrid, Team, Unit
from env.rules import UNIT_STATS, stats_for
from env.simulator_v2 import LoBSimulatorV2


# ---------------------------------------------------------------------------
# Construction helpers
# ---------------------------------------------------------------------------

def unit(utype: str, x: float, y: float, angle: float = 0.0,
         hp: float | None = None, org: float | None = None) -> Unit:
    """A full-strength unit of `utype` at normalised (x, y)."""
    st = stats_for(utype)
    return Unit(
        uid=-1, team=Team.BLUE, unit_type=utype, x=x, y=y, angle=angle,
        hp=float(st.hp if hp is None else hp),
        org=float(st.org if org is None else org),
    )


def line(utype: str, x: float, y0: float, y1: float, n: int,
         angle: float = 0.0) -> list[Unit]:
    """`n` units evenly spaced in a vertical line at column `x`."""
    if n == 1:
        return [unit(utype, x, (y0 + y1) / 2, angle)]
    step = (y1 - y0) / (n - 1)
    return [unit(utype, x, y0 + i * step, angle) for i in range(n)]


def terrain_with(**patches: tuple[float, float, float, float]) -> TerrainGrid:
    """Terrain with rectangular patches, e.g. `forest=(x0, y0, x1, y1)`.

    Coordinates are normalised. The `open` channel is cleared under each patch
    so `_terrain_speed` picks up the new surface.
    """
    grid = TerrainGrid.empty()
    for name, (x0, y0, x1, y1) in patches.items():
        ch = TERRAIN_CHANNELS.get(name)
        if ch is None:
            continue
        c0, c1 = int(x0 * (GRID_W - 1)), int(x1 * (GRID_W - 1))
        r0, r1 = int(y0 * (GRID_H - 1)), int(y1 * (GRID_H - 1))
        grid.data[ch, r0:r1 + 1, c0:c1 + 1] = 1.0
        if name not in ("elevation", "objective"):
            grid.data[TERRAIN_CHANNELS["open"], r0:r1 + 1, c0:c1 + 1] = 0.0
    return grid


def assemble(blue: list[Unit], red: list[Unit],
             terrain: TerrainGrid | None = None) -> GameState:
    for u in blue:
        u.angle = u.angle or 0.0
    for u in red:
        u.angle = u.angle if u.angle else 180.0
    return LoBSimulatorV2().initial_state(blue, red, terrain or TerrainGrid.empty())


# ---------------------------------------------------------------------------
# The twelve scenarios
# ---------------------------------------------------------------------------

def infantry_engagement() -> GameState:
    """Symmetric line-vs-line. Tests basic firefight positioning."""
    return assemble(
        line("line_infantry", 0.35, 0.35, 0.65, 4),
        line("line_infantry", 0.65, 0.35, 0.65, 4, angle=180.0),
    )


def cavalry_charge() -> GameState:
    """Horse against unsupported guns. Cavalry should close hard."""
    return assemble(
        line("hussars", 0.25, 0.40, 0.60, 3),
        line("foot_artillery_12lb", 0.75, 0.40, 0.60, 3, angle=180.0),
    )


def cavalry_countercharge() -> GameState:
    """Horse against horse. Tests flank-seeking over head-on collision."""
    return assemble(
        line("cuirassiers", 0.30, 0.40, 0.60, 2),
        line("lancers", 0.70, 0.40, 0.60, 2, angle=180.0),
    )


def artillery_engagement() -> GameState:
    """Gun line vs gun line at long range. Tests standoff discipline."""
    return assemble(
        line("foot_artillery_12lb", 0.20, 0.35, 0.65, 3),
        line("foot_artillery_12lb", 0.80, 0.35, 0.65, 3, angle=180.0),
    )


def artillery_defense() -> GameState:
    """Our guns, with infantry cover, against advancing horse."""
    return assemble(
        line("foot_artillery_12lb", 0.20, 0.42, 0.58, 2)
        + line("line_infantry", 0.30, 0.35, 0.65, 2),
        line("hussars", 0.70, 0.35, 0.65, 3, angle=180.0),
    )


def flank_attack() -> GameState:
    """We are positioned to take an enemy line in the flank."""
    blue = line("line_infantry", 0.45, 0.20, 0.30, 2) + [unit("hussars", 0.50, 0.15)]
    red = line("line_infantry", 0.60, 0.45, 0.70, 3, angle=180.0)
    return assemble(blue, red)


def exposed_flank() -> GameState:
    """Our line is the one hanging in the air. Tests the flank penalty."""
    blue = line("line_infantry", 0.40, 0.45, 0.70, 3)
    red = line("line_infantry", 0.55, 0.20, 0.32, 2, angle=180.0) \
        + [unit("lancers", 0.50, 0.15, 180.0)]
    return assemble(blue, red)


def objective_assault() -> GameState:
    """A held objective in the enemy half; we have to take it."""
    return assemble(
        line("line_infantry", 0.25, 0.35, 0.65, 4),
        line("militia", 0.70, 0.40, 0.60, 3, angle=180.0),
        terrain_with(objective=(0.62, 0.40, 0.78, 0.60)),
    )


def defensive_terrain() -> GameState:
    """Woods on our side. Tests whether cover is used when threatened."""
    return assemble(
        line("light_infantry", 0.32, 0.35, 0.65, 3),
        line("line_infantry", 0.70, 0.35, 0.65, 4, angle=180.0),
        terrain_with(forest=(0.20, 0.30, 0.40, 0.70)),
    )


def mixed_arms() -> GameState:
    """Full combined-arms clash — the closest thing to a real battle."""
    blue = [
        unit("line_infantry", 0.28, 0.40), unit("line_infantry", 0.28, 0.55),
        unit("foot_artillery_12lb", 0.18, 0.48), unit("hussars", 0.32, 0.25),
        unit("light_infantry", 0.30, 0.70),
    ]
    red = [
        unit("line_infantry", 0.72, 0.40, 180.0), unit("guards_infantry", 0.72, 0.55, 180.0),
        unit("horse_artillery_4lb", 0.82, 0.48, 180.0), unit("lancers", 0.68, 0.25, 180.0),
        unit("skirmishers", 0.70, 0.70, 180.0),
    ]
    return assemble(blue, red, terrain_with(forest=(0.45, 0.60, 0.58, 0.80)))


def retreat() -> GameState:
    """Outnumbered and battered. Preserving the army is the win condition."""
    blue = [
        unit("militia", 0.45, 0.45, hp=35, org=40),
        unit("line_infantry", 0.45, 0.58, hp=40, org=45),
    ]
    red = line("guards_infantry", 0.62, 0.30, 0.70, 4, angle=180.0)
    return assemble(blue, red)


def concentrated_attack() -> GameState:
    """Four of ours against two of theirs. Tests focus fire."""
    return assemble(
        line("line_infantry", 0.40, 0.35, 0.65, 4),
        line("grenadiers", 0.62, 0.45, 0.55, 2, angle=180.0),
    )


SCENARIOS: dict[str, Callable[[], GameState]] = {
    "infantry_engagement":   infantry_engagement,
    "cavalry_charge":        cavalry_charge,
    "cavalry_countercharge": cavalry_countercharge,
    "artillery_engagement":  artillery_engagement,
    "artillery_defense":     artillery_defense,
    "flank_attack":          flank_attack,
    "exposed_flank":         exposed_flank,
    "objective_assault":     objective_assault,
    "defensive_terrain":     defensive_terrain,
    "mixed_arms":            mixed_arms,
    "retreat":               retreat,
    "concentrated_attack":   concentrated_attack,
}


def build(name: str) -> GameState:
    if name not in SCENARIOS:
        raise KeyError(f"unknown scenario {name!r}; have: {', '.join(SCENARIOS)}")
    return SCENARIOS[name]()


# ---------------------------------------------------------------------------
# Suite runner
# ---------------------------------------------------------------------------

def run_suite(spec: str, *, opponent: str = "random", games: int = 4,
              max_turns: int = 100, out_path: Path | None = None) -> dict:
    """Score `spec` on all twelve scenarios, playing each from both sides."""
    from arena import play_match
    from bots.registry import make_bot

    rows = []
    print(f"scenario suite — {spec} vs {opponent}, {games} games each\n")
    for name in SCENARIOS:
        base = build(name)
        wins = draws = 0.0
        preservation = 0.0
        for g in range(games):
            as_blue = (g % 2 == 0)
            me  = make_bot(spec, seed=g)
            opp = make_bot(opponent, seed=g + 100)
            blue, red = (me, opp) if as_blue else (opp, me)
            m = play_match(blue, red, seed=g, state=base, max_turns=max_turns)

            if m.winner is None:
                draws += 1
            elif (m.winner == "blue") == as_blue:
                wins += 1
            preservation += m.blue_hp_frac if as_blue else m.red_hp_frac

        score = (wins + 0.5 * draws) / max(games, 1)
        rows.append({
            "scenario": name,
            "score": score,
            "preservation": preservation / max(games, 1),
        })
        print(f"  {name:<24}{score:>6.1%}   preservation {preservation / max(games, 1):>6.1%}")

    mean = sum(r["score"] for r in rows) / max(len(rows), 1)
    print(f"\n  {'MEAN':<24}{mean:>6.1%}")

    payload = {"spec": spec, "opponent": opponent, "games": games,
               "mean_score": mean, "scenarios": rows}
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2))
        print(f"\nwrote {out_path}")
    return payload
