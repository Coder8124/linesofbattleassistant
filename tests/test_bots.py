"""
tests/test_bots.py — V(-1) exit criteria as executable checks (heurstics.md §15).

Each test maps to a line on the exit-criteria list: bots work, personalities
work, simultaneous orders are respected, everything passes real legality
checks, simulation is deterministic under seeds, scenarios exist, replays
export, and games generate automatically.
"""
from __future__ import annotations

import json

import pytest

from config import MAX_WAYPOINTS, ORDER_TYPES
from env.game_state import GameState, Team
from env.simulator import LoBSimulator

from arena import play_match, run_series, wilson_interval
from bots.evaluator import HeuristicEvaluator
from bots.legality import legal_order_types, legal_orders
from bots.registry import available_specs, make_bot
from bots.tactics import has_ranged, norm_to_cell
from scenarios import SCENARIOS, build

ALL_SPECS = available_specs()


@pytest.fixture
def state() -> GameState:
    return LoBSimulator().random_initial_state(n_per_team=6, map_seed=7)


# ---------------------------------------------------------------------------
# ✓ all actions pass through real legality checks
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("spec", ALL_SPECS)
def test_bots_emit_only_legal_orders(spec, state):
    bot = make_bot(spec, seed=0)
    bot.reset(Team.BLUE, 0)
    legal = legal_orders(state, Team.BLUE)

    action = bot.act(state)
    for order in action.orders:
        assert order.order_type in legal[order.unit_uid], (
            f"{spec} issued {ORDER_TYPES[order.order_type]} to uid {order.unit_uid}"
        )


@pytest.mark.parametrize("spec", ALL_SPECS)
def test_every_living_unit_gets_exactly_one_order(spec, state):
    bot = make_bot(spec, seed=0)
    bot.reset(Team.BLUE, 0)
    action = bot.act(state)

    uids = [o.unit_uid for o in action.orders]
    expected = {u.uid for u in state.units_for(Team.BLUE)}
    assert set(uids) == expected
    assert len(uids) == len(set(uids)), "duplicate orders for one unit"


@pytest.mark.parametrize("spec", ALL_SPECS)
def test_orders_are_well_formed(spec, state):
    bot = make_bot(spec, seed=0)
    bot.reset(Team.BLUE, 0)
    n_enemies = len(state.enemies_of(Team.BLUE))

    for order in bot.act(state).orders:
        if order.is_position_order():
            assert order.waypoints, "position order with no waypoint is a no-op"
            assert len(order.waypoints) <= MAX_WAYPOINTS
            for col, row in order.waypoints:
                assert isinstance(col, int) and isinstance(row, int)
        elif order.is_target_order():
            assert order.target_idx is not None
            assert 0 <= order.target_idx < n_enemies


def test_cavalry_cannot_shoot(state):
    """Legality rule 1 — no ranged weapon means no ranged orders."""
    for u in state.units:
        legal = legal_order_types(u, n_enemies=3)
        if not has_ranged(u) and u.is_alive and not u.is_routing:
            assert ORDER_TYPES.index("shoot") not in legal
            assert ORDER_TYPES.index("fire_and_advance") not in legal


def test_routing_units_can_only_fall_back(state):
    unit = state.units_for(Team.BLUE)[0]
    unit.is_routing = True
    assert legal_order_types(unit, n_enemies=3) == [ORDER_TYPES.index("fallback")]


def test_no_target_orders_without_enemies(state):
    unit = state.units_for(Team.BLUE)[0]
    legal = legal_order_types(unit, n_enemies=0)
    assert ORDER_TYPES.index("seek") not in legal
    assert ORDER_TYPES.index("shoot") not in legal


# ---------------------------------------------------------------------------
# ✓ simulation is deterministic under seeds
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("spec", ["random", "survival", "greedy", "coordinated:default"])
def test_same_seed_same_game(spec):
    def run():
        return play_match(
            make_bot(spec, seed=3), make_bot("coordinated:aggressive", seed=4),
            seed=11, n_per_team=5, max_turns=40,
        )

    a, b = run(), run()
    assert a == b, f"{spec} is not reproducible under a fixed seed"


def test_different_seeds_diverge():
    """Guards against a bot that ignores its RNG and makes seeding a lie."""
    results = {
        play_match(make_bot("random", seed=s), make_bot("random", seed=s + 1),
                   seed=s, n_per_team=5, max_turns=40).vp_blue
        for s in range(6)
    }
    assert len(results) > 1


# ---------------------------------------------------------------------------
# ✓ simultaneous orders are respected
# ---------------------------------------------------------------------------

def test_bots_cannot_see_opponent_orders(state):
    """Both bots must be handed the identical pre-step state.

    A bot that could observe the opponent's ActionBatch would have to receive
    it as an argument; `act` takes only the state, and the runner calls both
    before either result reaches `step`.
    """
    seen: list[int] = []

    class Spy:
        """Records the turn it was asked about, then plays randomly."""
        name = "spy"

        def __init__(self):
            self.inner = make_bot("random", seed=0)

        def reset(self, perspective, seed):
            self.inner.reset(perspective, seed)

        def act(self, st):
            seen.append(st.turn)
            return self.inner.act(st)

    blue, red = Spy(), Spy()
    play_match(blue, red, seed=0, n_per_team=4, max_turns=6)

    # Both bots observed exactly the same sequence of turn numbers, in pairs.
    assert seen == sorted(seen)
    for i in range(0, len(seen) - 1, 2):
        assert seen[i] == seen[i + 1], "bots saw different turns — not simultaneous"


# ---------------------------------------------------------------------------
# ✓ heuristic bot works / ✓ multiple personalities work
# ---------------------------------------------------------------------------

def test_all_personalities_load_and_differ():
    from bots.coordinated_bot import get_variant, variant_names

    names = variant_names()
    assert len(names) >= 6, "heurstics.md §8 asks for several personalities"
    weights = [tuple(sorted(get_variant(n).items())) for n in names]
    assert len(set(weights)) == len(weights), "two personalities are identical"


def test_unknown_variant_is_rejected():
    with pytest.raises(KeyError):
        make_bot("coordinated:napoleon")


def test_unknown_spec_is_rejected():
    with pytest.raises(KeyError):
        make_bot("transformer")


# Enough games that the Wilson interval is narrow enough to assert on. At 24
# games the interval is ±20 points and a true 80% bot fails on noise perhaps
# one run in five, which is worse than no test at all.
LADDER_GAMES = 150


@pytest.mark.parametrize("spec", ["greedy", "coordinated:default", "coordinated:aggressive"])
def test_thinking_bots_beat_random(spec):
    """The whole point of a baseline ladder: the smarter bot must rank higher.

    Asserted on the interval's lower bound, not the point estimate, so the
    test fails only when the bot is genuinely no better than random.
    """
    r = run_series(spec, "random", games=LADDER_GAMES, n_per_team=5, max_turns=60)
    lo, _ = r.ci95
    assert lo > 0.55, (
        f"{spec} scored {r.a_winrate:.1%} vs random, 95% CI lower bound {lo:.1%}"
    )


def test_greedy_beats_survival():
    r = run_series("greedy", "survival", games=LADDER_GAMES, n_per_team=5, max_turns=60)
    lo, _ = r.ci95
    assert lo > 0.55, f"greedy scored {r.a_winrate:.1%} vs survival (CI low {lo:.1%})"


# ---------------------------------------------------------------------------
# ✓ evaluator is interpretable
# ---------------------------------------------------------------------------

def test_evaluation_components_sum_to_total(state):
    ev = HeuristicEvaluator().evaluate(state, Team.BLUE)
    parts = [v for k, v in ev.as_dict().items() if k != "total"]
    assert abs(sum(parts) - ev.total) < 1e-9
    assert str(ev).strip(), "breakdown should render for debugging"


def test_evaluation_is_antisymmetric(state):
    """A symmetric evaluator is what makes the score meaningful as an advantage."""
    ev = HeuristicEvaluator()
    blue = ev.evaluate(state, Team.BLUE).total
    red = ev.evaluate(state, Team.RED).total
    assert abs(blue + red) < 1e-6


def test_losing_material_lowers_the_score(state):
    ev = HeuristicEvaluator()
    before = ev.evaluate(state, Team.BLUE).total
    for u in state.units_for(Team.BLUE)[:2]:
        u.is_alive = False
    assert ev.evaluate(state, Team.BLUE).total < before


# ---------------------------------------------------------------------------
# ✓ benchmark scenarios exist
# ---------------------------------------------------------------------------

def test_twelve_scenarios_exist():
    assert len(SCENARIOS) == 12


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_scenario_builds_and_is_playable(name):
    st = build(name)
    assert st.units_for(Team.BLUE), f"{name} has no blue units"
    assert st.units_for(Team.RED), f"{name} has no red units"
    assert not st.is_terminal

    m = play_match(make_bot("greedy", seed=0), make_bot("random", seed=1),
                   seed=0, state=st, max_turns=25)
    assert m.turns > 0


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_scenarios_are_deterministic(name):
    a, b = build(name), build(name)
    assert [(u.uid, u.unit_type, u.x, u.y) for u in a.units] == \
           [(u.uid, u.unit_type, u.x, u.y) for u in b.units]


# ---------------------------------------------------------------------------
# ✓ replay/export works / ✓ games generate automatically
# ---------------------------------------------------------------------------

def test_replay_export(tmp_path):
    path = tmp_path / "replay.json"
    play_match(make_bot("greedy", seed=0), make_bot("random", seed=1),
               seed=0, n_per_team=4, max_turns=15, record_path=path)

    data = json.loads(path.read_text())
    assert data["blue"] and data["red"]
    assert len(data["frames"]) >= 2
    first = data["frames"][0]
    assert {"turn", "vp", "units"} <= first.keys()
    assert all({"uid", "x", "y", "hp"} <= u.keys() for u in first["units"])


def test_series_runs_and_reports():
    r = run_series("random", "survival", games=6, n_per_team=4, max_turns=30)
    assert r.games == 6
    assert r.a_wins + r.b_wins + r.draws == 6
    assert 0.0 <= r.a_winrate <= 1.0
    lo, hi = r.ci95
    assert lo <= r.a_winrate <= hi
    assert r.summary()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def test_wilson_interval_bounds():
    assert wilson_interval(0, 0) == (0.0, 1.0)
    lo, hi = wilson_interval(5, 10)
    assert lo < 0.5 < hi
    lo, hi = wilson_interval(100, 100)
    assert hi == pytest.approx(1.0) and lo > 0.9


def test_norm_to_cell_round_trip():
    from bots.tactics import cell_to_norm
    for cell in [(0, 0), (64, 36), (127, 71)]:
        assert norm_to_cell(*cell_to_norm(*cell)) == cell
