"""
bots/evaluator.py — Modular heuristic state evaluation (heurstics.md §9).

The evaluator scores a whole `GameState` from one team's point of view and
keeps every component separate, so a surprising number can be traced to the
rule that produced it. That makes it a simulator debugging tool as much as a
bot component:

    Army strength:       +42.0
    Objective control:   +11.0
    Terrain:              +5.0
    Support:              -8.0
    Exposure:            -14.0
    ────────────────────────────
    Total:                +36.0
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields

from config import GRID_H, GRID_W, MAX_ORG, TERRAIN_CHANNELS
from env.game_state import GameState, Team, Unit, UnitClass

from bots.tactics import (
    allies_within, incoming_damage, is_safe, nearest, unit_value,
)

# Radius (normalised) within which a friendly unit counts as "supporting".
SUPPORT_RADIUS = 0.12
# Radius used for the local numerical-advantage count.
LOCAL_RADIUS = 0.18


@dataclass
class Evaluation:
    """Per-component breakdown. All components are already sign-corrected."""
    army_strength:      float = 0.0
    unit_survival:      float = 0.0
    organization:       float = 0.0
    objective_control:  float = 0.0
    terrain:            float = 0.0
    support:            float = 0.0
    exposure:           float = 0.0
    artillery_safety:   float = 0.0
    cavalry_safety:     float = 0.0
    local_advantage:    float = 0.0

    @property
    def total(self) -> float:
        return sum(getattr(self, f.name) for f in fields(self))

    def as_dict(self) -> dict[str, float]:
        d = asdict(self)
        d["total"] = self.total
        return d

    def __str__(self) -> str:
        labels = {
            "army_strength":     "Army strength",
            "unit_survival":     "Unit survival",
            "organization":      "Organization",
            "objective_control": "Objective control",
            "terrain":           "Terrain",
            "support":           "Support",
            "exposure":          "Exposure",
            "artillery_safety":  "Artillery safety",
            "cavalry_safety":    "Cavalry safety",
            "local_advantage":   "Local advantage",
        }
        lines = [
            f"{labels[f.name] + ':':<22}{getattr(self, f.name):+8.1f}"
            for f in fields(self)
            if abs(getattr(self, f.name)) > 1e-9
        ]
        lines.append("─" * 30)
        lines.append(f"{'Total:':<22}{self.total:+8.1f}")
        return "\n".join(lines)


class HeuristicEvaluator:
    """Weighted sum of interpretable board features.

    Weights are intentionally round numbers — heurstics.md §6 is explicit that
    the exact coefficients don't matter at V(-1).
    """

    DEFAULT_WEIGHTS: dict[str, float] = {
        "army_strength":     30.0,
        "unit_survival":     10.0,
        "organization":       8.0,
        "objective_control":  6.0,
        "terrain":            4.0,
        "support":            5.0,
        "exposure":           6.0,
        "artillery_safety":   8.0,
        "cavalry_safety":     4.0,
        "local_advantage":    5.0,
    }

    def __init__(self, weights: dict[str, float] | None = None):
        self.weights = {**self.DEFAULT_WEIGHTS, **(weights or {})}

    # ------------------------------------------------------------------ #

    def evaluate(self, state: GameState, player: Team) -> Evaluation:
        own     = state.units_for(player)
        enemy   = state.enemies_of(player)
        w       = self.weights
        ev      = Evaluation()

        if not own and not enemy:
            return ev

        # ── Army strength: value-weighted material differential ────────── #
        own_val   = sum(unit_value(u) for u in own)
        enemy_val = sum(unit_value(u) for u in enemy)
        denom     = max(own_val + enemy_val, 1e-6)
        ev.army_strength = w["army_strength"] * (own_val - enemy_val) / denom

        # ── Unit survival: headcount, punishing losses ─────────────────── #
        n_own, n_enemy = len(own), len(enemy)
        ev.unit_survival = w["unit_survival"] * (
            (n_own - n_enemy) / max(n_own + n_enemy, 1)
        )

        # ── Organization: routing units are nearly dead weight ─────────── #
        def org_score(units: list[Unit]) -> float:
            if not units:
                return 0.0
            return sum(
                (u.org / MAX_ORG) * (0.25 if u.is_routing else 1.0) for u in units
            ) / len(units)

        ev.organization = w["organization"] * (org_score(own) - org_score(enemy))

        # ── Objective control: VP differential plus objective-cell presence #
        vp_own   = state.vp_blue if player == Team.BLUE else state.vp_red
        vp_enemy = state.vp_red  if player == Team.BLUE else state.vp_blue
        vp_term  = (vp_own - vp_enemy) / 10.0          # VP victory is at ±10
        ev.objective_control = w["objective_control"] * (
            vp_term + self._objective_presence(state, own, enemy)
        )

        # ── Terrain: cover when not in contact, elevation always ───────── #
        ev.terrain = w["terrain"] * (
            self._terrain_score(state, own, enemy)
            - self._terrain_score(state, enemy, own)
        )

        # ── Support: units with friends nearby fight and rally better ──── #
        def support_score(units: list[Unit]) -> float:
            if not units:
                return 0.0
            return sum(
                min(allies_within(u, units, SUPPORT_RADIUS), 3) / 3.0 for u in units
            ) / len(units)

        ev.support = w["support"] * (support_score(own) - support_score(enemy))

        # Every remaining component is a *differential*: our risk minus theirs.
        # A one-sided penalty would score both players negatively and make the
        # total meaningless as a measure of advantage (and break antisymmetry).

        # ── Exposure: incoming damage we cannot answer ─────────────────── #
        ev.exposure = -w["exposure"] * (
            self._exposure(own, enemy) - self._exposure(enemy, own)
        )

        # ── Artillery safety: guns caught in melee are lost guns ───────── #
        ev.artillery_safety = -w["artillery_safety"] * (
            self._arm_risk(own, enemy, UnitClass.ARTILLERY)
            - self._arm_risk(enemy, own, UnitClass.ARTILLERY)
        )

        # ── Cavalry safety: don't leave horse parked in front of muskets ─ #
        ev.cavalry_safety = -w["cavalry_safety"] * (
            self._arm_risk(own, enemy, UnitClass.CAVALRY)
            - self._arm_risk(enemy, own, UnitClass.CAVALRY)
        )

        # ── Local advantage: concentration where it matters ────────────── #
        ev.local_advantage = w["local_advantage"] * (
            self._local_advantage(own, enemy) - self._local_advantage(enemy, own)
        )

        return ev

    def score(self, state: GameState, player: Team) -> float:
        """Scalar convenience wrapper around `evaluate`."""
        return self.evaluate(state, player).total

    # ------------------------------------------------------------------ #
    # Components
    # ------------------------------------------------------------------ #

    @staticmethod
    def _cell(unit: Unit) -> tuple[int, int]:
        col = max(0, min(int(unit.x * (GRID_W - 1)), GRID_W - 1))
        row = max(0, min(int(unit.y * (GRID_H - 1)), GRID_H - 1))
        return row, col

    def _objective_presence(self, state: GameState,
                            own: list[Unit], enemy: list[Unit]) -> float:
        """Share of objective-channel mass we are standing on.

        Inert on `TerrainGrid.empty()` (which sets only the `open` channel), so
        in plain self-play the VP term carries objective_control on its own.
        """
        ch = TERRAIN_CHANNELS.get("objective")
        if ch is None:
            return 0.0
        grid = state.terrain.data[ch]
        if grid.max() <= 0.0:
            return 0.0
        own_mass   = sum(float(grid[self._cell(u)]) for u in own)
        enemy_mass = sum(float(grid[self._cell(u)]) for u in enemy)
        denom = own_mass + enemy_mass
        return (own_mass - enemy_mass) / denom if denom > 1e-9 else 0.0

    def _terrain_score(self, state: GameState,
                       units: list[Unit], foes: list[Unit]) -> float:
        """Cover is worth holding only while the unit is actually threatened."""
        if not units:
            return 0.0
        data = state.terrain.data
        forest = TERRAIN_CHANNELS.get("forest")
        build  = TERRAIN_CHANNELS.get("building")
        elev   = TERRAIN_CHANNELS.get("elevation")

        total = 0.0
        for u in units:
            row, col = self._cell(u)
            cover = 0.0
            if forest is not None:
                cover += float(data[forest, row, col])
            if build is not None:
                cover += float(data[build, row, col]) * 1.5
            if not is_safe(u, foes):
                total += cover
            if elev is not None:
                total += float(data[elev, row, col]) * 0.5
        return total / len(units)

    @staticmethod
    def _exposure(own: list[Unit], enemy: list[Unit]) -> float:
        """Mean fraction of each unit's HP arriving as damage this turn."""
        if not own:
            return 0.0
        return sum(
            min(incoming_damage(u, enemy) / max(u.hp, 1.0), 1.0) for u in own
        ) / len(own)

    @staticmethod
    def _arm_risk(own: list[Unit], enemy: list[Unit], arm: UnitClass) -> float:
        """Threat concentrated on a fragile arm, as a fraction of its HP."""
        members = [u for u in own if u.unit_class == arm]
        if not members:
            return 0.0
        return sum(
            min(incoming_damage(u, enemy) / max(u.hp, 1.0), 1.0) for u in members
        ) / len(members)

    @staticmethod
    def _local_advantage(own: list[Unit], enemy: list[Unit]) -> float:
        """Do we outnumber them where the fighting actually is?"""
        if not own or not enemy:
            return 0.0
        total = 0.0
        for u in own:
            foe = nearest(u, enemy)
            if foe is None:
                continue
            friends = 1 + allies_within(u, own, LOCAL_RADIUS)
            foes    = sum(1 for e in enemy if e.distance_to(foe) <= LOCAL_RADIUS)
            total += (friends - foes) / max(friends + foes, 1)
        return total / len(own)
