"""
bots/coordinated_bot.py — Bot 3 (heurstics.md §7) and Bot 4 (§8).

Bot 2 scores each unit in isolation, which produces an army that never
concentrates. Bot 3 computes one shared plan per turn — a focus target, a
line of battle, a list of guns needing protection — and adds a small set of
global rules on top of the greedy score:

    concentration · support · terrain · artillery · cavalry · objectives · flanks

Seven rules, well inside the 10–30 budget of heurstics.md §10.

Bot 4 is the same rule set with different weights. Personalities live in
`variants.yaml`; nothing about the logic changes between them.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import yaml

from env.action_space import ActionBatch, UnitOrder
from env.game_state import GameState, Team, Unit, UnitClass

from bots.greedy_bot import Candidate, GreedyBot
from bots.legality import FALLBACK, FIRE_AND_ADVANCE, MOVE, SEEK, SHOOT
from bots.tactics import (
    allies_within, centroid, expected_ranged_damage, is_flanking,
    incoming_damage, is_safe, nearest, range_norm, speed_norm, turns_to_live,
    unit_value,
)

VARIANTS_PATH = Path(__file__).with_name("variants.yaml")

# A gun with an enemy this close is in immediate danger.
ARTY_PANIC_DIST = 0.10
# Cavalry wants this much of a flanking angle before committing.
CAV_FLANK_BONUS = 1.5


@lru_cache(maxsize=1)
def _load_variants() -> dict[str, dict]:
    with VARIANTS_PATH.open() as fh:
        return yaml.safe_load(fh) or {}


def variant_names() -> list[str]:
    return sorted(_load_variants())


def get_variant(name: str) -> dict:
    variants = _load_variants()
    if name not in variants:
        raise KeyError(
            f"unknown variant {name!r}; available: {', '.join(sorted(variants))}"
        )
    return dict(variants[name])


@dataclass
class Plan:
    """Army-level intent, recomputed once per turn."""
    focus: Unit | None = None                    # concentrate fire here
    anchor: tuple[float, float] = (0.5, 0.5)     # our centre of mass
    threatened_guns: set[int] = field(default_factory=set)
    escorts: dict[int, int] = field(default_factory=dict)  # escort uid → gun uid


class CoordinatedBot(GreedyBot):
    """Greedy scoring plus seven army-level rules."""

    name = "coordinated"

    def __init__(self, variant: str = "default", seed: int = 0):
        super().__init__(seed=seed)
        self.variant = variant
        cfg = get_variant(variant)

        # Greedy coefficients may be overridden per personality.
        self.W_DAMAGE_DEALT    = cfg.get("damage_dealt",    self.W_DAMAGE_DEALT)
        self.W_DAMAGE_RECEIVED = cfg.get("damage_received", self.W_DAMAGE_RECEIVED)
        self.W_OBJECTIVE       = cfg.get("objective",       self.W_OBJECTIVE)
        self.W_TERRAIN         = cfg.get("terrain",         self.W_TERRAIN)
        self.W_EXPOSURE        = cfg.get("exposure",        self.W_EXPOSURE)

        # Coordination weights.
        self.w_concentration = cfg.get("concentration", 8.0)
        self.w_support       = cfg.get("support",       4.0)
        self.w_cover         = cfg.get("cover",         3.0)
        self.w_artillery     = cfg.get("artillery",     10.0)
        self.w_cavalry       = cfg.get("cavalry",       5.0)
        self.w_objective_hold = cfg.get("objective_hold", 4.0)
        self.w_flank          = cfg.get("flank",         4.0)

        # Behavioural knobs.
        # `coord_scale` sets how loudly the seven rules speak relative to the
        # greedy damage score. At 0.0 this bot *is* GreedyBot, which makes it
        # the control case when tuning.
        self.coord_scale      = cfg.get("coord_scale", 1.0)
        self.aggression       = cfg.get("aggression", 1.0)
        self.retreat_horizon  = cfg.get("retreat_horizon", 2.0)
        self.support_radius   = cfg.get("support_radius", 0.12)

        self.name = f"coordinated:{variant}"
        self._plan = Plan()

    # ------------------------------------------------------------------ #
    # Turn-level planning
    # ------------------------------------------------------------------ #

    def act(self, state: GameState) -> ActionBatch:
        allies  = state.units_for(self.perspective)
        enemies = state.enemies_of(self.perspective)
        self._plan = self.make_plan(allies, enemies)
        return super().act(state)

    def make_plan(self, allies: list[Unit], enemies: list[Unit]) -> Plan:
        plan = Plan(anchor=centroid(allies))
        if not enemies or not allies:
            return plan

        # ── Concentration: one target the whole army prefers ───────────── #
        # Value it by worth, softness and how many of us can already reach it.
        def focus_score(e: Unit) -> float:
            reachers = sum(
                1 for a in allies
                if a.distance_to(e) <= range_norm(a) or a.distance_to(e) <= 0.15
            )
            softness = 2.0 - e.hp_norm
            return unit_value(e) * softness * (1.0 + 0.4 * reachers)

        plan.focus = max(enemies, key=focus_score)

        # ── Artillery: which guns are in immediate danger ──────────────── #
        guns = [a for a in allies if a.unit_class == UnitClass.ARTILLERY]
        for gun in guns:
            foe = nearest(gun, enemies)
            if foe is not None and (
                gun.distance_to(foe) < ARTY_PANIC_DIST
                or turns_to_live(gun, enemies) <= self.retreat_horizon
            ):
                plan.threatened_guns.add(gun.uid)

        # Assign the closest free non-gun to each threatened gun.
        available = [
            a for a in allies
            if a.unit_class != UnitClass.ARTILLERY and not a.is_routing
        ]
        for gun_uid in plan.threatened_guns:
            gun = next((g for g in guns if g.uid == gun_uid), None)
            if gun is None or not available:
                continue
            escort = min(available, key=gun.distance_to)
            plan.escorts[escort.uid] = gun_uid
            available.remove(escort)

        return plan

    # ------------------------------------------------------------------ #
    # Scoring: greedy local score + coordination bonuses
    # ------------------------------------------------------------------ #

    def score(self, cand: Candidate, unit: Unit, state: GameState,
              allies: list[Unit], enemies: list[Unit]) -> float:
        base = super().score(cand, unit, state, allies, enemies)
        ghost = self._ghost(unit, cand)
        plan = self._plan
        bonus = 0.0

        # ── Rule 1 · Concentration ─────────────────────────────────────── #
        if plan.focus is not None:
            f = plan.focus
            d = ghost.distance_to(f)
            # Score the order we are actually considering. Using the default
            # SHOOT here rewarded *walking* into range of the focus target,
            # which under v2 rules fires nothing at all.
            if expected_ranged_damage(ghost, f, cand.order.order_type) > 0.0:
                bonus += self.w_concentration
            else:
                # Closing on the focus target is worth something even out of
                # range. Measured in turns of progress — normalising by `d`
                # instead would divide by ~0 in contact and swamp every other
                # term with a hundreds-strong suicide-rush bonus.
                gain = (unit.distance_to(f) - d) / max(speed_norm(unit), 1e-6)
                bonus += self.w_concentration * 0.4 * gain
            if cand.order.is_target_order() and cand.order.target_idx is not None:
                if 0 <= cand.order.target_idx < len(enemies):
                    if enemies[cand.order.target_idx].uid == f.uid:
                        bonus += self.w_concentration * 0.5

        # ── Rule 2 · Support ───────────────────────────────────────────── #
        friends = allies_within(ghost, allies, self.support_radius)
        bonus += self.w_support * min(friends, 3) / 3.0
        if friends == 0 and not is_safe(ghost, enemies):
            bonus -= self.w_support          # alone and under fire

        # ── Rule 3 · Terrain when not attacking ────────────────────────── #
        if cand.order.order_type in (FALLBACK, SHOOT) or self.aggression < 1.0:
            bonus += self.w_cover * self.terrain_score(ghost, state, enemies)

        # ── Rule 4 · Artillery ─────────────────────────────────────────── #
        if unit.unit_class == UnitClass.ARTILLERY:
            if unit.uid in plan.threatened_guns:
                # Threatened guns limber up and get out; reward ground gained,
                # in turns of movement so it scales like every other term.
                bonus += self.w_artillery * self._retreat_gain(unit, ghost, enemies)
            else:
                # Standing still to fire is only worth anything with something
                # actually in range — rewarding SHOOT unconditionally froze guns
                # outside their own reach for the whole game.
                if cand.order.order_type == SHOOT and any(
                    expected_ranged_damage(ghost, e) > 0.0 for e in enemies
                ):
                    bonus += self.w_artillery * 0.5
                nearest_foe = nearest(ghost, enemies)
                if nearest_foe is not None and ghost.distance_to(nearest_foe) < ARTY_PANIC_DIST:
                    bonus -= self.w_artillery

        # Escorts stay with their gun.
        gun_uid = plan.escorts.get(unit.uid)
        if gun_uid is not None:
            gun = next((a for a in allies if a.uid == gun_uid), None)
            if gun is not None:
                bonus += self.w_artillery * 0.6 * self._closing_gain(unit, ghost, gun)

        # ── Rule 5 · Cavalry ───────────────────────────────────────────── #
        # Cavalry cannot shoot (legality rule 1), so every rule here is about
        # how it closes: reward the flank, punish the head-on collision.
        if unit.unit_class == UnitClass.CAVALRY:
            target = plan.focus or nearest(ghost, enemies)
            if target is not None:
                if is_flanking(ghost, target):
                    bonus += self.w_cavalry * CAV_FLANK_BONUS
                elif target.org_norm > 0.7 and ghost.distance_to(target) < 0.06:
                    # Frontal charge into a formed unit is the classic blunder.
                    bonus -= self.w_cavalry

        # ── Rule 6 · Objectives ────────────────────────────────────────── #
        held = self.objective_gain(unit, state)
        if held > 0.0 and self.objective_gain(ghost, state) < held:
            bonus -= self.w_objective_hold * held      # don't abandon what we hold

        # ── Rule 7 · Flanks ────────────────────────────────────────────── #
        bonus -= self.w_flank * self._flank_exposure(ghost, allies, enemies)

        return base + self.coord_scale * bonus + self._aggression_term(cand, ghost, enemies)

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #

    def _aggression_term(self, cand: Candidate, ghost: Unit, enemies: list[Unit]) -> float:
        """Personality dial: >1 rewards closing, <1 rewards standing off."""
        foe = nearest(ghost, enemies)
        if foe is None:
            return 0.0
        closeness = 1.0 - min(ghost.distance_to(foe), 1.0)
        return (self.aggression - 1.0) * 10.0 * closeness

    @staticmethod
    def _retreat_gain(unit: Unit, ghost: Unit, enemies: list[Unit]) -> float:
        """Ground gained away from the enemy mass, in turns of movement."""
        ex, ey = centroid(enemies)
        before = math.hypot(unit.x - ex, unit.y - ey)
        after  = math.hypot(ghost.x - ex, ghost.y - ey)
        return (after - before) / max(speed_norm(unit), 1e-6)

    @staticmethod
    def _closing_gain(unit: Unit, ghost: Unit, target: Unit) -> float:
        """Ground gained toward `target`, in turns of movement."""
        gained = unit.distance_to(target) - ghost.distance_to(target)
        return gained / max(speed_norm(unit), 1e-6)

    @staticmethod
    def _flank_exposure(ghost: Unit, allies: list[Unit], enemies: list[Unit]) -> float:
        """Penalise sitting where enemies can reach our side or rear unopposed.

        Returns the share of threatening enemies that would get a flank bonus
        against us, damped by how many friends are covering.
        """
        threats = [e for e in enemies if expected_ranged_damage(e, ghost) > 0.0
                   or e.distance_to(ghost) < 0.08]
        if not threats:
            return 0.0
        flanking = sum(1 for e in threats if is_flanking(e, ghost))
        cover = allies_within(ghost, allies, 0.12)
        return (flanking / len(threats)) / (1.0 + cover)
