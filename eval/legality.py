"""eval/legality.py — Move-legality auditor.

Decoded actions can be silently invalid: an order type the unit type can't
execute, a waypoint outside the grid, a target index pointing at a dead
slot. These failures don't necessarily crash the simulator (it's permissive)
but they waste training signal and they hide structural bugs in decode
logic. The WaypointHead resolution bug (off-by-one decoding to garbage
rows) was exactly this class of failure.

This module gives us a CI-style check that flags such failures within
seconds of a checkpoint being saved.

Usage:

    from eval.legality import audit_bot, RandomInitPositions
    bot = HeuristicBot()
    src = RandomInitPositions(n=200, seed=0)
    report = audit_bot(bot, src)
    print(report)
    sys.exit(0 if report.passed else 1)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Optional, Protocol

from config import GRID_H, GRID_W, MAP_W_PX, MAX_WAYPOINTS, NUM_ORDERS
from env.action_space import ActionBatch, UnitOrder
from env.game_state import GameState, OrderType, Team, Unit
from env.simulator import BASE_STATS, LoBSimulator

from eval.tournament import BotProtocol


# Re-exported so callers don't have to know which file owns the matrix.
from eval.baselines.heuristic_bot import (
    ALLOWED_ORDERS_BY_CLASS,
    is_order_legal_for_unit,
)


_POSITION_ORDER_INTS = {int(OrderType.MOVE), int(OrderType.FIRE_AND_ADVANCE),
                        int(OrderType.FALLBACK)}
_TARGET_ORDER_INTS   = {int(OrderType.SEEK), int(OrderType.SHOOT)}


# ---------------------------------------------------------------------------
# Public types
# ---------------------------------------------------------------------------

@dataclass
class LegalityFailure:
    position_seed:       int
    unit_slot:           int
    unit_type:           str
    decoded_order_type:  int
    failure_kind:        str
    detail:              str


@dataclass
class LegalityReport:
    n_positions:            int
    n_orders_total:         int
    n_position_orders:      int
    n_target_orders:        int
    order_legality_rate:    float
    waypoint_legality_rate: float
    target_legality_rate:   float
    failures:               list[LegalityFailure]   = field(default_factory=list)
    pass_threshold:         float                   = 0.99
    failure_cap:            int                     = 50

    @property
    def passed(self) -> bool:
        return (self.order_legality_rate    >= self.pass_threshold
                and self.waypoint_legality_rate >= self.pass_threshold
                and self.target_legality_rate   >= self.pass_threshold)

    @property
    def loud_fail(self) -> bool:
        return any(r < 0.80 for r in (self.order_legality_rate,
                                      self.waypoint_legality_rate,
                                      self.target_legality_rate))


# ---------------------------------------------------------------------------
# PositionSource — yields (seed, state) pairs
# ---------------------------------------------------------------------------

class PositionSource(Protocol):
    def __iter__(self) -> Iterator[tuple[int, GameState]]: ...


class RandomInitPositions:
    """Default source: simulator.random_initial_state with sequential seeds.

    Cheap, free, and broad — covers a wide distribution of opening states.
    Doesn't reflect mid/late-game positions; for those use a self-play
    source once self-play data exists.
    """
    def __init__(self, n: int = 200, seed: int = 0,
                 n_per_team: int = 6):
        self.n          = n
        self.seed       = seed
        self.n_per_team = n_per_team

    def __iter__(self) -> Iterator[tuple[int, GameState]]:
        sim = LoBSimulator()
        for i in range(self.n):
            s = self.seed + i
            yield s, sim.random_initial_state(
                n_per_team=self.n_per_team, map_seed=s,
            )


class GoldenPositions:
    """Diagnostic: load hand-curated GameStates from JSON in a directory."""
    def __init__(self, directory: str | Path):
        self.dir = Path(directory)

    def __iter__(self) -> Iterator[tuple[int, GameState]]:
        # Intentionally minimal — no .json fixtures exist yet.
        # Wire this when we author the first golden position.
        if not self.dir.exists():
            return
        for i, path in enumerate(sorted(self.dir.glob("*.json"))):
            yield i, _load_state_from_json(path)


def _load_state_from_json(path: Path) -> GameState:  # pragma: no cover
    raise NotImplementedError(
        "GoldenPositions JSON loader not implemented in this slice. "
        "Add a deserializer when the first golden state is authored."
    )


# ---------------------------------------------------------------------------
# Per-order audit
# ---------------------------------------------------------------------------

def _unit_range_norm(unit: Unit) -> float:
    return float(BASE_STATS.get(unit.unit_type, {}).get("rng", 0)) / MAP_W_PX


def _audit_order(
    order:           UnitOrder,
    unit:            Optional[Unit],
    enemies:         list[Unit],
    seed:            int,
    slot:            int,
) -> tuple[bool, bool, bool, list[LegalityFailure]]:
    """Returns (order_ok, waypoint_ok, target_ok, [failures]).

    `order_ok` and `waypoint_ok`/`target_ok` are independent — an order
    can have a valid type but invalid waypoint, etc.
    """
    fails: list[LegalityFailure] = []
    order_ok = waypoint_ok = target_ok = True
    unit_type = unit.unit_type if unit is not None else "<missing>"
    ot = order.order_type

    def fail(kind: str, msg: str) -> None:
        fails.append(LegalityFailure(
            position_seed      = seed,
            unit_slot          = slot,
            unit_type          = unit_type,
            decoded_order_type = ot,
            failure_kind       = kind,
            detail             = msg,
        ))

    # ── Order-type legality ─────────────────────────────────────────── #
    if ot < 0 or ot >= NUM_ORDERS:
        order_ok = False
        fail("order_invalid_type", f"order_type={ot} not in [0, {NUM_ORDERS})")
        # Out-of-range type: nothing else makes sense to check.
        return order_ok, waypoint_ok, target_ok, fails

    if unit is None:
        order_ok = False
        fail("order_for_missing_slot",
             f"order targets unit_uid={order.unit_uid} but no such unit exists")
        return order_ok, waypoint_ok, target_ok, fails

    if not unit.is_alive:
        order_ok = False
        fail("order_for_dead_unit",
             f"order issued to dead unit (uid={unit.uid}, type={unit.unit_type})")

    elif unit.is_routing and ot != int(OrderType.FALLBACK):
        order_ok = False
        fail("routing_unit_non_fallback",
             f"routing unit (uid={unit.uid}) issued {OrderType(ot).name} "
             "but only FALLBACK is legal")

    elif not is_order_legal_for_unit(unit, OrderType(ot)):
        allowed = sorted(o.name for o in ALLOWED_ORDERS_BY_CLASS[unit.unit_class])
        order_ok = False
        fail("order_disallowed_for_class",
             f"{unit.unit_type} ({unit.unit_class.name}) cannot do "
             f"{OrderType(ot).name}; allowed: {allowed}")

    is_position = ot in _POSITION_ORDER_INTS
    is_target   = ot in _TARGET_ORDER_INTS

    # ── Waypoint legality ───────────────────────────────────────────── #
    if is_position:
        if not order.waypoints:
            waypoint_ok = False
            fail("waypoint_count_zero",
                 f"{OrderType(ot).name} requires at least one waypoint")
        elif len(order.waypoints) > MAX_WAYPOINTS:
            waypoint_ok = False
            fail("waypoint_count_too_many",
                 f"{len(order.waypoints)} waypoints; max is {MAX_WAYPOINTS}")
        else:
            for wp_i, (col, row) in enumerate(order.waypoints):
                if not (0 <= col < GRID_W) or not (0 <= row < GRID_H):
                    waypoint_ok = False
                    fail("waypoint_out_of_bounds",
                         f"wp[{wp_i}]=({col},{row}) outside "
                         f"[0,{GRID_W})×[0,{GRID_H})")
                    break
        # Terrain passability check skipped: only the empty TerrainGrid is
        # currently in use (everything is "open"). Re-enable once a real
        # map registry exists.

    elif is_target and order.waypoints:
        # Target orders shouldn't carry waypoints. Decoded model output
        # never produces them, but a buggy bot might.
        waypoint_ok = False
        fail("waypoints_on_target_order",
             f"{OrderType(ot).name} carries {len(order.waypoints)} waypoint(s); expected 0")

    # ── Target legality ─────────────────────────────────────────────── #
    if is_target:
        if order.target_idx is None:
            target_ok = False
            fail("target_idx_missing", f"{OrderType(ot).name} requires target_idx")
        elif order.target_idx < 0 or order.target_idx >= len(enemies):
            target_ok = False
            fail("target_idx_out_of_range",
                 f"target_idx={order.target_idx} but only {len(enemies)} enemies exist")
        else:
            target = enemies[order.target_idx]
            if not target.is_alive:
                target_ok = False
                fail("target_dead",
                     f"target_idx={order.target_idx} points at dead enemy")
            elif unit is not None and ot == int(OrderType.SHOOT):
                rng_norm = _unit_range_norm(unit)
                if rng_norm > 0 and unit.distance_to(target) > rng_norm:
                    target_ok = False
                    fail("target_out_of_range_for_shoot",
                         f"target distance={unit.distance_to(target):.3f} "
                         f"> weapon range={rng_norm:.3f}")
                # SHOOT for cavalry (rng=0) is already caught above by
                # `order_disallowed_for_class`, so no separate target-side
                # failure is needed here.

    return order_ok, waypoint_ok, target_ok, fails


# ---------------------------------------------------------------------------
# audit_bot — the public entry point
# ---------------------------------------------------------------------------

def audit_bot(
    bot:               BotProtocol,
    position_source:   PositionSource,
    *,
    perspective:       Team   = Team.BLUE,
    pass_threshold:    float  = 0.99,
    failure_cap:       int    = 50,
    bot_seed:          int    = 0,
) -> LegalityReport:
    """Audit `bot`'s decoded actions on every state from `position_source`.

    `bot.reset(perspective, seed=bot_seed + i)` is called before each state
    so the bot's RNG is deterministic across runs.
    """
    n_positions       = 0
    n_orders          = 0
    n_position_orders = 0
    n_target_orders   = 0

    n_order_ok       = 0
    n_waypoint_ok    = 0  # fraction of position orders that pass
    n_target_ok      = 0  # fraction of target orders that pass

    failures: list[LegalityFailure] = []
    capped = False

    for i, (seed, state) in enumerate(position_source):
        n_positions += 1
        view = state.clone()
        view.perspective = perspective
        bot.reset(perspective, seed=bot_seed + i)
        action = bot.act(view)

        own_units = view.units_for(perspective)
        own_by_uid: dict[int, Unit] = {u.uid: u for u in own_units}
        enemies = view.enemies_of(perspective)

        for slot, order in enumerate(action.orders):
            n_orders += 1
            unit = own_by_uid.get(order.unit_uid)
            o_ok, w_ok, t_ok, fails = _audit_order(
                order, unit, enemies, seed=seed, slot=slot,
            )
            if o_ok: n_order_ok += 1

            if order.order_type in _POSITION_ORDER_INTS:
                n_position_orders += 1
                if w_ok: n_waypoint_ok += 1
            if order.order_type in _TARGET_ORDER_INTS:
                n_target_orders += 1
                if t_ok: n_target_ok += 1

            for f in fails:
                if len(failures) < failure_cap:
                    failures.append(f)
                else:
                    capped = True

    if capped:
        # Sentinel so callers see we truncated, without inflating the cap.
        failures.append(LegalityFailure(
            position_seed=-1, unit_slot=-1, unit_type="",
            decoded_order_type=-1, failure_kind="failure_cap_reached",
            detail=f"truncated at {failure_cap} failures",
        ))

    def _rate(ok: int, total: int) -> float:
        return 1.0 if total == 0 else ok / total

    return LegalityReport(
        n_positions            = n_positions,
        n_orders_total         = n_orders,
        n_position_orders      = n_position_orders,
        n_target_orders        = n_target_orders,
        order_legality_rate    = _rate(n_order_ok,    n_orders),
        waypoint_legality_rate = _rate(n_waypoint_ok, n_position_orders),
        target_legality_rate   = _rate(n_target_ok,   n_target_orders),
        failures               = failures,
        pass_threshold         = pass_threshold,
        failure_cap            = failure_cap,
    )


def audit_checkpoint(
    checkpoint_path: str,
    *,
    n_positions:     int = 200,
    position_source: PositionSource | None = None,
    pass_threshold:  float = 0.99,
    perspective:     Team  = Team.BLUE,
    temperature:     float = 0.1,
    bot_seed:        int   = 0,
) -> LegalityReport:
    """Convenience wrapper: load a checkpoint, audit it.

    If `position_source` is None, defaults to `RandomInitPositions(n=n_positions)`.
    """
    from eval.bot_registry import CheckpointBot
    bot = CheckpointBot(checkpoint_path=checkpoint_path, temperature=temperature)
    src = position_source or RandomInitPositions(n=n_positions)
    return audit_bot(bot, src, perspective=perspective,
                     pass_threshold=pass_threshold, bot_seed=bot_seed)


def format_report(report: LegalityReport) -> str:
    """Pretty-print for stdout / logs. First 5 failures shown by default."""
    lines = [
        "",
        "=" * 60,
        f"  Legality audit  ({report.n_positions} positions, "
        f"{report.n_orders_total} orders)",
        "=" * 60,
        f"  order rate    : {report.order_legality_rate:.4f}   "
        f"({report.n_orders_total} total)",
        f"  waypoint rate : {report.waypoint_legality_rate:.4f}   "
        f"({report.n_position_orders} position orders)",
        f"  target rate   : {report.target_legality_rate:.4f}   "
        f"({report.n_target_orders} target orders)",
        f"  threshold     : {report.pass_threshold:.4f}",
        f"  status        : {'PASS' if report.passed else 'FAIL'}"
        f"{'  (LOUD — < 80%)' if report.loud_fail else ''}",
    ]
    if report.failures:
        lines.append("")
        lines.append("  First failures:")
        for f in report.failures[:5]:
            lines.append(
                f"    seed={f.position_seed} slot={f.unit_slot} "
                f"unit={f.unit_type} order={f.decoded_order_type}  "
                f"{f.failure_kind}: {f.detail}"
            )
        if len(report.failures) > 5:
            lines.append(f"    … {len(report.failures) - 5} more")
    lines.append("=" * 60)
    return "\n".join(lines)
