"""eval/baselines/search_bot.py — One-ply best-response search over the simulator.

`HeuristicBot` encodes a human's guess at what wins. This bot doesn't guess:
it proposes a handful of concrete orders per unit, plays each one out in the
real simulator, and keeps whatever actually scores best. Anything the damage
model rewards — outranging, cavalry charge multipliers, denying the flank
bonus by keeping units faced at the enemy — falls out without being written
down.

The joint action space is `|menu| ** n_units`, which is not searchable, so
the search is **coordinate descent**: start from a scripted base action, then
sweep the units one at a time, replacing each unit's order with the best
single-unit change while the rest stay fixed. A couple of sweeps captures
most of the coordination (a unit's best move depends on where its neighbours
went) at `passes * n_units * |menu|` simulator steps per turn instead of
exponentially many.

Opponent modelling: turns are simultaneous, so evaluating our action needs an
assumption about theirs. We assume a scripted "close and shoot" opponent,
re-derived at every simulated turn. That is optimistic against a strong
opponent and pessimistic against a passive one, but it is stable, cheap, and
— unlike assuming the enemy holds still — never rewards walking into a line
of fire that is about to arrive.

Variants (spec string `search:<variant>`):
    fast     – depth 1, 1 sweep. ~7x the cost of the heuristic.
    default  – depth 2, 2 sweeps.
    deep     – depth 3, 3 sweeps.
"""
from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import Optional

from config import GRID_H, GRID_W, MAP_W_PX, MAX_HP, MAX_ORG
from env.action_space import ActionBatch, UnitOrder
from env.game_state import GameState, OrderType, Team, Unit, UnitClass
from env.simulator import BASE_STATS, LoBSimulator

from eval.tournament import BotSpec


# ---------------------------------------------------------------------------
# Search configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SearchConfig:
    depth:  int = 2      # simulated turns per evaluation (our orders held fixed)
    passes: int = 2      # coordinate-descent sweeps over our units

    # Value-function weights. Everything is measured as own-minus-enemy so the
    # value is zero-sum and side-independent.
    w_hp:      float = 1.0    # per unit of HP, normalised by MAX_HP
    w_org:     float = 0.25   # org is HP's leading indicator: it gates routing
    w_alive:   float = 0.5    # a dead unit stops contributing damage forever
    w_routing: float = 0.3    # a routing unit is frozen and can't be ordered
    w_terminal: float = 50.0  # dominates everything when the game is decided


VARIANTS: dict[str, SearchConfig] = {
    "fast":    SearchConfig(depth=1, passes=1),
    "default": SearchConfig(depth=2, passes=2),
    "deep":    SearchConfig(depth=3, passes=3),
}


# ---------------------------------------------------------------------------
# Geometry / order helpers
# ---------------------------------------------------------------------------

def _to_waypoint(x_norm: float, y_norm: float) -> tuple[int, int]:
    """Normalised position → the full-grid integer cell the simulator expects."""
    col = max(0, min(int(x_norm * (GRID_W - 1)), GRID_W - 1))
    row = max(0, min(int(y_norm * (GRID_H - 1)), GRID_H - 1))
    return (col, row)


def _move(unit: Unit, order_type: OrderType, x: float, y: float) -> UnitOrder:
    return UnitOrder(unit_uid=unit.uid, order_type=int(order_type),
                     waypoints=[_to_waypoint(x, y)])


def _shoot(unit: Unit, target_idx: int) -> UnitOrder:
    return UnitOrder(unit_uid=unit.uid, order_type=int(OrderType.SHOOT),
                     target_idx=int(target_idx))


def _range_norm(unit: Unit) -> float:
    """Weapon range in normalised x-coords. 0 for melee-only units."""
    return float(BASE_STATS.get(unit.unit_type, {}).get("rng", 0)) / MAP_W_PX


def _centroid(units: list[Unit]) -> tuple[float, float]:
    if not units:
        return (0.5, 0.5)
    return (sum(u.x for u in units) / len(units),
            sum(u.y for u in units) / len(units))


# ---------------------------------------------------------------------------
# Scripted policy — the search's starting point and its opponent model
# ---------------------------------------------------------------------------

def _scripted_orders(state: GameState, team: Team) -> list[UnitOrder]:
    """Close and shoot. Cheap, legal, and a reasonable action to be wrong about.

    Deliberately not `HeuristicBot`: this runs once per simulated turn per
    candidate, so it has to stay allocation-light, and its job is to be a
    plausible opponent rather than the strongest one available.
    """
    own     = state.units_for(team)
    enemies = state.enemies_of(team)
    orders: list[UnitOrder] = []

    for unit in own:
        if unit.is_routing:
            # Routing units are frozen by the simulator; FALLBACK is the only
            # legal order and its 0.6x fire penalty is unavoidable.
            orders.append(_move(unit, OrderType.FALLBACK, unit.x, unit.y))
            continue
        if not enemies:
            orders.append(_move(unit, OrderType.MOVE, unit.x, unit.y))
            continue

        nearest = min(enemies, key=unit.distance_to)
        rng = _range_norm(unit)
        if rng > 0.0 and unit.distance_to(nearest) < rng:
            orders.append(_shoot(unit, enemies.index(nearest)))
        else:
            orders.append(_move(unit, OrderType.MOVE, nearest.x, nearest.y))
    return orders


# ---------------------------------------------------------------------------
# Candidate menu
# ---------------------------------------------------------------------------

def _candidates(unit: Unit, enemies: list[Unit],
                own: list[Unit]) -> list[UnitOrder]:
    """Legal orders worth simulating for `unit`, most-likely-best first.

    Ties in the search are broken by menu order, so the ordering also decides
    behaviour on boards where several options are exactly equal.
    """
    # A routing unit can only be given FALLBACK, and the simulator won't move
    # it anyway — there is nothing to search.
    if unit.is_routing:
        return [_move(unit, OrderType.FALLBACK, unit.x, unit.y)]

    if not enemies:
        return [_move(unit, OrderType.MOVE, unit.x, unit.y)]

    cls     = unit.unit_class
    rng     = _range_norm(unit)
    nearest = min(enemies, key=unit.distance_to)
    weakest = min(enemies, key=lambda e: e.hp)
    ecx, ecy = _centroid(enemies)
    ocx, ocy = _centroid(own)

    out: list[UnitOrder] = []

    # Stand and fire. SHOOT carries the 1.2x order multiplier and, because the
    # simulator doesn't move a shooting unit, it also preserves the facing the
    # unit earned on its last advance — which is what denies the enemy the
    # 1.8x flank bonus.
    if cls != UnitClass.CAVALRY and rng > 0.0:
        in_range = [e for e in enemies if unit.distance_to(e) < rng]
        if in_range:
            out.append(_shoot(unit, enemies.index(min(in_range, key=lambda e: e.hp))))
            out.append(_shoot(unit, enemies.index(min(in_range, key=unit.distance_to))))

        # Standoff: sit on the ring at 90% of our own weapon range around the
        # nearest enemy. Approaches when out of range, backs off when inside
        # it — the search decides which is worth it.
        dx, dy = unit.x - nearest.x, unit.y - nearest.y
        d = math.hypot(dx, dy)
        if d > 1e-6:
            ring = 0.90 * rng
            out.append(_move(unit, OrderType.MOVE,
                             nearest.x + dx / d * ring, nearest.y + dy / d * ring))

    # Close on things.
    out.append(_move(unit, OrderType.MOVE, nearest.x, nearest.y))
    out.append(_move(unit, OrderType.MOVE, weakest.x, weakest.y))
    out.append(_move(unit, OrderType.MOVE, ecx, ecy))

    if cls != UnitClass.CAVALRY:
        out.append(_move(unit, OrderType.FIRE_AND_ADVANCE, nearest.x, nearest.y))

    # Swing around the nearest enemy's facing to attack from its blind side.
    # Worth a slot of its own because the flank bonus is 1.8x — bigger than
    # any order multiplier in the game.
    behind = math.radians(nearest.angle + 180.0)
    reach  = max(rng, 0.05) * 0.8
    out.append(_move(unit, OrderType.MOVE,
                     nearest.x + math.cos(behind) * reach,
                     nearest.y + math.sin(behind) * reach))

    # Regroup on the friendly centre, and disengage. Both turn the unit away
    # from the enemy, which invites the flank bonus — they only pay off when
    # the alternative is worse, so let the simulator arbitrate.
    out.append(_move(unit, OrderType.MOVE, ocx, ocy))
    out.append(_move(unit, OrderType.FALLBACK, ocx, ocy))

    return out


# ---------------------------------------------------------------------------
# The bot
# ---------------------------------------------------------------------------

class SearchBot:
    """One-ply best-response search. Deterministic: no RNG anywhere."""

    def __init__(self, variant: str = "default", max_turns: int = 1000):
        if variant not in VARIANTS:
            raise ValueError(f"unknown search variant {variant!r}; "
                             f"available: {sorted(VARIANTS)}")
        self.variant = variant
        self.cfg     = VARIANTS[variant]
        # `max_turns` well above any real match so lookahead never trips the
        # turn-limit terminal condition and scores a fake win.
        self.sim     = LoBSimulator(max_turns=max_turns)
        self.perspective = Team.BLUE

    def reset(self, perspective: Team, seed: int) -> None:
        self.perspective = perspective

    # ------------------------------------------------------------------ #
    # Main entry point
    # ------------------------------------------------------------------ #

    def act(self, observation: GameState) -> ActionBatch:
        me      = self.perspective
        own     = observation.units_for(me)
        enemies = observation.enemies_of(me)
        if not own:
            return ActionBatch(orders=[])

        orders = _scripted_orders(observation, me)
        if not enemies:
            return ActionBatch(orders=orders)

        by_uid = {o.unit_uid: o for o in orders}
        best_value = self._evaluate(observation, list(by_uid.values()))

        for _ in range(self.cfg.passes):
            improved = False
            for unit in own:
                keep = by_uid[unit.uid]
                for cand in _candidates(unit, enemies, own):
                    by_uid[unit.uid] = cand
                    value = self._evaluate(observation, list(by_uid.values()))
                    if value > best_value:
                        best_value, keep, improved = value, cand, True
                by_uid[unit.uid] = keep
            if not improved:
                break   # a full sweep changed nothing; more sweeps can't either

        return ActionBatch(orders=list(by_uid.values()))

    # ------------------------------------------------------------------ #
    # Rollout + value
    # ------------------------------------------------------------------ #

    def _evaluate(self, state: GameState, orders: list[UnitOrder]) -> float:
        """Play `orders` forward `depth` turns against the scripted opponent."""
        me   = self.perspective
        them = me.opponent()
        ours = ActionBatch(orders=orders)

        cur = state
        for _ in range(self.cfg.depth):
            theirs = ActionBatch(orders=_scripted_orders(cur, them))
            if me == Team.BLUE:
                cur = self.sim.step(cur, ours, theirs)
            else:
                cur = self.sim.step(cur, theirs, ours)
            if cur.is_terminal:
                break
        return self._value(cur)

    def _value(self, state: GameState) -> float:
        """Zero-sum board score from `self.perspective`. Higher is better."""
        cfg  = self.cfg
        me   = self.perspective
        mine = state.units_for(me)
        thrs = state.enemies_of(me)

        hp  = (sum(u.hp  for u in mine) - sum(u.hp  for u in thrs)) / MAX_HP
        org = (sum(u.org for u in mine) - sum(u.org for u in thrs)) / MAX_ORG
        alive   = len(mine) - len(thrs)
        routing = (sum(u.is_routing for u in mine)
                   - sum(u.is_routing for u in thrs))

        value = (cfg.w_hp * hp + cfg.w_org * org
                 + cfg.w_alive * alive - cfg.w_routing * routing)

        if state.is_terminal and state.winner is not None:
            value += cfg.w_terminal * (1.0 if state.winner == me else -1.0)
        return value


# ---------------------------------------------------------------------------
# Bot-registry integration
# ---------------------------------------------------------------------------

def _make_search_bot(config: dict) -> SearchBot:
    return SearchBot(variant=str(config.get("variant", "default")))


def search_bot_spec(variant: str = "default", *,
                    name: str | None = None) -> BotSpec:
    config = {"variant": variant}
    return BotSpec(
        name    = name or f"search:{variant}",
        factory = functools.partial(_make_search_bot, config),
        config  = config,
    )
