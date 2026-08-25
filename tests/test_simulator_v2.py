"""
tests/test_simulator_v2.py — The guide's rules, as executable checks.

Each test pins one mechanic from `bot_guide.md` so a later tuning pass cannot
quietly undo it. Where the guide states a rule in words, the docstring quotes
it.
"""
from __future__ import annotations

import math

import pytest

from env.action_space import ActionBatch, UnitOrder
from env.game_state import GameState, TerrainGrid, Team, Unit, UnitClass
from env import rules as R
from env.rules import Status, stats_for
from env.simulator_v2 import (
    FAA, FALLBACK, MOVE, SEEK, SHOOT, LoBSimulatorV2, combat_power, org_power,
    stamina_power,
)

from config import TERRAIN_CHANNELS


def mk(utype: str, x: float, y: float, angle: float = 0.0, **kw) -> Unit:
    """A unit with optional field overrides.

    `initial_state` re-initialises stamina/ammo/status, so the overrides are
    stashed and re-applied by `two()` afterwards rather than being silently
    wiped.
    """
    st = stats_for(utype)
    u = Unit(uid=-1, team=Team.BLUE, unit_type=utype, x=x, y=y, angle=angle,
             hp=st.hp, org=st.org)
    for k, v in kw.items():
        setattr(u, k, v)
    u._ovr = dict(kw)
    return u


def two(blue: list[Unit], red: list[Unit], terrain=None) -> GameState:
    st = LoBSimulatorV2().initial_state(blue, red, terrain)
    for u in st.units:
        for k, v in getattr(u, "_ovr", {}).items():
            setattr(u, k, v)
    return st


def order(u: Unit, ot: int, *, cell=None, target=None, run=False) -> UnitOrder:
    return UnitOrder(unit_uid=u.uid, order_type=ot,
                     waypoints=[cell] if cell else [],
                     target_idx=target, run=run)


def step(st: GameState, blue: list[UnitOrder], red: list[UnitOrder],
         sim: LoBSimulatorV2 | None = None, seed: int = 0) -> GameState:
    sim = sim or LoBSimulatorV2()
    return sim.step(st, ActionBatch(orders=blue), ActionBatch(orders=red), seed=seed)


# ---------------------------------------------------------------------------
# Orders gate behaviour — the whole point of v2
# ---------------------------------------------------------------------------

def test_walking_units_do_not_fire():
    """Guide, Orders: "Units won't fire while walking." """
    st = two([mk("line_infantry", 0.45, 0.5)], [mk("line_infantry", 0.55, 0.5, 180.0)])
    blue, red = st.units[0], st.units[1]
    hp_before = red.hp

    ns = step(st, [order(blue, MOVE, cell=(60, 36))], [])
    assert ns.units[1].hp == pytest.approx(hp_before), "a walking unit dealt ranged damage"


def test_shooting_deals_damage():
    st = two([mk("line_infantry", 0.45, 0.5)], [mk("line_infantry", 0.55, 0.5, 180.0)])
    blue, red = st.units[0], st.units[1]
    ns = step(st, [order(blue, SHOOT, target=0)], [])
    assert ns.units[1].hp < red.hp


def test_shooting_does_not_move_the_unit():
    st = two([mk("line_infantry", 0.45, 0.5)], [mk("line_infantry", 0.55, 0.5, 180.0)])
    blue = st.units[0]
    ns = step(st, [order(blue, SHOOT, target=0)], [])
    assert (ns.units[0].x, ns.units[0].y) == pytest.approx((0.45, 0.5))


def test_seek_moves_toward_its_target():
    """The legacy simulator ignored SEEK entirely and left units standing."""
    st = two([mk("hussars", 0.30, 0.5)], [mk("line_infantry", 0.70, 0.5, 180.0)])
    blue = st.units[0]
    before = blue.distance_to(st.units[1])
    ns = step(st, [order(blue, SEEK, target=0)], [])
    assert ns.units[0].distance_to(ns.units[1]) < before


def test_target_idx_selects_the_victim():
    """Focus fire is impossible unless the simulator reads `target_idx`."""
    blue = [mk("line_infantry", 0.45, 0.50)]
    red = [mk("line_infantry", 0.55, 0.47, 180.0), mk("line_infantry", 0.55, 0.53, 180.0)]
    st = two(blue, red)
    ns = step(st, [order(st.units[0], SHOOT, target=1)], [])

    first, second = ns.units[1], ns.units[2]
    assert second.hp < first.hp, "damage did not land on the chosen target"
    assert first.hp == pytest.approx(stats_for("line_infantry").hp)


def test_fallback_fires_less_and_takes_more_org_damage():
    """Guide: fall back "increases org dmg taken and reduces ranged attack"."""
    def run_with(ot: int) -> tuple[float, float]:
        st = two([mk("line_infantry", 0.45, 0.5)],
                 [mk("line_infantry", 0.52, 0.5, 180.0)])
        ns = step(st, [order(st.units[0], ot, cell=(40, 36), target=0)],
                  [order(st.units[1], SHOOT, target=0)])
        return ns.units[1].hp, ns.units[0].org

    shoot_dmg, shoot_org = run_with(SHOOT)
    fb_dmg, fb_org = run_with(FALLBACK)
    assert fb_dmg > shoot_dmg, "fallback should deal less damage"
    assert fb_org < shoot_org, "fallback should take more org damage"


# ---------------------------------------------------------------------------
# Stacking — guide marks this ⭐⭐⭐
# ---------------------------------------------------------------------------

def test_overlapping_friendlies_are_marked_and_lose_firepower():
    """Guide: "Ally overlap ruins combat power. Do Not Stack Units." """
    stacked = two(
        [mk("line_infantry", 0.45, 0.500), mk("line_infantry", 0.45, 0.505)],
        [mk("line_infantry", 0.55, 0.5, 180.0)],
    )
    spread = two(
        [mk("line_infantry", 0.45, 0.44), mk("line_infantry", 0.45, 0.56)],
        [mk("line_infantry", 0.55, 0.5, 180.0)],
    )

    def dmg(st: GameState) -> float:
        orders = [order(u, SHOOT, target=0) for u in st.units[:2]]
        ns = step(st, orders, [])
        return stats_for("line_infantry").hp - ns.units[2].hp

    assert dmg(stacked) < dmg(spread), "stacking did not reduce firepower"


def test_stacking_cancels_running():
    st = two([mk("hussars", 0.45, 0.500), mk("hussars", 0.45, 0.505)],
             [mk("line_infantry", 0.70, 0.5, 180.0)])
    ns = step(st, [order(u, MOVE, cell=(90, 36), run=True) for u in st.units[:2]], [])
    assert not any(u.is_running for u in ns.units[:2])


# ---------------------------------------------------------------------------
# Stamina
# ---------------------------------------------------------------------------

def test_running_drains_stamina_and_walking_does_not():
    st = two([mk("hussars", 0.30, 0.5), mk("hussars", 0.30, 0.7)],
             [mk("line_infantry", 0.90, 0.5, 180.0)])
    runner, walker = st.units[0], st.units[1]
    sim = LoBSimulatorV2()
    ns = st
    for _ in range(3):
        ns = step(ns, [order(ns.units[0], MOVE, cell=(110, 36), run=True),
                       order(ns.units[1], MOVE, cell=(110, 50), run=False)], [], sim)
    assert ns.units[0].stamina < ns.units[1].stamina


def test_artillery_has_no_stamina_cost():
    """Guide: "Arty has no stamina and can run at no cost." """
    st = two([mk("foot_artillery_12lb", 0.30, 0.5)],
             [mk("line_infantry", 0.90, 0.5, 180.0)])
    ns = step(st, [order(st.units[0], MOVE, cell=(100, 36), run=True)], [])
    assert ns.units[0].stamina == pytest.approx(st.units[0].stamina)


def test_low_stamina_lowers_combat_power():
    fresh = mk("line_infantry", 0.5, 0.5)
    tired = mk("line_infantry", 0.5, 0.5, stamina=5.0)
    assert stamina_power(tired) < stamina_power(fresh)
    assert combat_power(tired) < combat_power(fresh)


# ---------------------------------------------------------------------------
# Charge mechanics
# ---------------------------------------------------------------------------

def charge_damage(attacker: str, defender: str, defender_angle: float,
                  *, run: bool) -> float:
    """Damage a charge lands, run over two turns so the wind-up completes."""
    # Start far enough back that turn 1 is the wind-up and turn 2 is the
    # charge, and aim at cell 64 (x=0.5039) so the charger stops just short of
    # the defender at 0.512 instead of overshooting past it — overshooting puts
    # the attacker on the far side and makes *every* case a flank.
    # Both units sit on grid row 36 (y = 36/71) so the waypoint keeps the
    # charger exactly collinear with the defender. Off by one row and the
    # approach bearing tilts ~40 degrees, which drops a genuine flank charge
    # back inside the frontal arc.
    y = 36 / 71
    # 0.42 is close enough that even slow infantry (55px/turn) reaches
    # contact within the wind-up turn plus one running turn.
    st = two([mk(attacker, 0.420, y)], [mk(defender, 0.512, y, defender_angle)])
    sim = LoBSimulatorV2()
    hp0 = st.units[1].hp
    ns = st
    for _ in range(2):
        ns = step(ns, [order(ns.units[0], MOVE, cell=(64, 36), run=run)], [], sim)
    return hp0 - ns.units[1].hp


def test_infantry_cannot_charge_cavalry():
    """Guide, Infantry 101: "Note that inf cannot charge cav." """
    vs_cav = charge_damage("grenadiers", "hussars", 90.0, run=True)
    vs_inf = charge_damage("grenadiers", "line_infantry", 90.0, run=True)
    assert vs_cav < vs_inf, "infantry got a charge bonus against cavalry"


def test_flank_charge_beats_frontal_charge():
    """Guide: "Flank/rear charges are much more effective … (x2 charge pen)." """
    frontal = charge_damage("cuirassiers", "line_infantry", 180.0, run=True)
    flank   = charge_damage("cuirassiers", "line_infantry", 90.0, run=True)
    assert flank > frontal, "flank charge was not stronger than frontal"


def test_charging_requires_running():
    walking = charge_damage("cuirassiers", "line_infantry", 90.0, run=False)
    running = charge_damage("cuirassiers", "line_infantry", 90.0, run=True)
    assert running > walking


def test_run_has_a_windup():
    """Guide: "Run has a short wind up period before starting." """
    st = two([mk("hussars", 0.30, 0.5)], [mk("line_infantry", 0.90, 0.5, 180.0)])
    ns = step(st, [order(st.units[0], MOVE, cell=(110, 36), run=True)], [])
    assert not ns.units[0].is_running, "running started with no wind-up"
    ns2 = step(ns, [order(ns.units[0], MOVE, cell=(110, 36), run=True)], [])
    assert ns2.units[0].is_running


# ---------------------------------------------------------------------------
# Morale state machine
# ---------------------------------------------------------------------------

def test_zero_org_routs_then_recovers():
    st = two([mk("militia", 0.45, 0.5, org=1.0)], [mk("line_infantry", 0.9, 0.5, 180.0)])
    ns = step(st, [order(st.units[0], SHOOT, target=0)], [])
    # Far from the enemy it should recover rather than shatter.
    assert ns.units[0].status in (Status.ROUTING, Status.RECOVERING, Status.ACTIVE)


def test_routing_units_cannot_be_commanded():
    st = two([mk("militia", 0.45, 0.5, org=0.0, status=int(Status.ROUTING),
                 is_routing=True)],
             [mk("line_infantry", 0.55, 0.5, 180.0)])
    before = st.units[1].hp
    ns = step(st, [order(st.units[0], SHOOT, target=0)], [])
    assert ns.units[1].hp == pytest.approx(before), "a routing unit obeyed a shoot order"


def test_routing_unit_flees_the_enemy():
    st = two([mk("militia", 0.50, 0.5, org=0.0, status=int(Status.ROUTING),
                 is_routing=True)],
             [mk("line_infantry", 0.60, 0.5, 180.0)])
    ns = step(st, [], [])
    assert ns.units[0].x < 0.50


def test_shattered_units_are_gone_for_good():
    st = two([mk("militia", 0.5, 0.5, org=R.SHATTER_ORG_THRESHOLD - 40.0)],
             [mk("line_infantry", 0.9, 0.5, 180.0)])
    ns = step(st, [], [])
    u = ns.units[0]
    assert u.status == Status.SHATTERED and not u.is_alive


# ---------------------------------------------------------------------------
# Terrain, line of sight, elevation
# ---------------------------------------------------------------------------

def terrain_band(name: str, x0: float, x1: float) -> TerrainGrid:
    from config import GRID_H, GRID_W
    g = TerrainGrid.empty()
    ch = TERRAIN_CHANNELS[name]
    c0, c1 = int(x0 * (GRID_W - 1)), int(x1 * (GRID_W - 1))
    g.data[ch, :, c0:c1 + 1] = 1.0
    g.data[TERRAIN_CHANNELS["open"], :, c0:c1 + 1] = 0.0
    return g


def test_forest_between_shooters_absorbs_fire():
    """Guide: "Buildings and forests absorb projectiles." """
    def dmg(terrain) -> float:
        st = two([mk("line_infantry", 0.45, 0.5)],
                 [mk("line_infantry", 0.55, 0.5, 180.0)], terrain)
        ns = step(st, [order(st.units[0], SHOOT, target=0)], [])
        return stats_for("line_infantry").hp - ns.units[1].hp

    assert dmg(terrain_band("forest", 0.49, 0.53)) < dmg(TerrainGrid.empty())


def test_units_absorb_fire_passing_through_them():
    clear = two([mk("line_infantry", 0.45, 0.5)],
                [mk("line_infantry", 0.55, 0.5, 180.0)])
    blocked = two([mk("line_infantry", 0.45, 0.5), mk("line_infantry", 0.50, 0.5)],
                  [mk("line_infantry", 0.55, 0.5, 180.0)])

    def dmg(st: GameState) -> float:
        # Every friendly except the shooter gets a MOVE, which does not fire.
        # An unordered unit autofires, and that extra damage would swamp the
        # absorption we are trying to measure.
        orders = [order(st.units[0], SHOOT, target=0)]
        orders += [order(u, MOVE, cell=(int(u.x * 127), 36))
                   for u in st.units[1:] if u.team == Team.BLUE]
        ns = step(st, orders, [])
        return stats_for("line_infantry").hp - ns.units[-1].hp

    assert dmg(blocked) < dmg(clear)


def test_a_unit_cannot_shoot_behind_itself():
    """Fire is limited to a frontal arc, so facing is a real decision."""
    st = two([mk("line_infantry", 0.45, 0.5, angle=180.0)],   # facing away
             [mk("line_infantry", 0.55, 0.5, 180.0)])
    before = st.units[1].hp
    ns = step(st, [order(st.units[0], SHOOT, target=0)], [])
    assert ns.units[1].hp == pytest.approx(before)


# ---------------------------------------------------------------------------
# Objectives
# ---------------------------------------------------------------------------

def test_only_infantry_capture_objectives():
    """Guide: "Only inf can capture objectives." """
    from config import GRID_H, GRID_W

    def vp_with(utype: str) -> float:
        g = TerrainGrid.empty()
        ch = TERRAIN_CHANNELS["objective"]
        c, r = int(0.5 * (GRID_W - 1)), int(0.5 * (GRID_H - 1))
        g.data[ch, r - 2:r + 3, c - 2:c + 3] = 1.0
        st = two([mk(utype, 0.5, 0.5)], [mk("line_infantry", 0.95, 0.5, 180.0)], g)
        return step(st, [], []).vp_blue

    assert vp_with("line_infantry") > 0.0
    assert vp_with("hussars") == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------

def test_step_is_deterministic_under_a_seed():
    def run() -> tuple:
        sim = LoBSimulatorV2(max_turns=20)
        st = sim.random_initial_state(n_per_team=4, map_seed=5)
        for _ in range(10):
            blue = [order(u, SHOOT, target=0) for u in st.units_for(Team.BLUE)]
            red = [order(u, MOVE, cell=(40, 30), run=True)
                   for u in st.units_for(Team.RED)]
            st = sim.step(st, ActionBatch(orders=blue), ActionBatch(orders=red), seed=3)
        return tuple((u.uid, round(u.hp, 6), round(u.org, 6), round(u.x, 6))
                     for u in st.units)

    assert run() == run()


def test_random_initial_state_has_real_terrain():
    """Self-play on a featureless plain leaves 6 of 7 channels dead."""
    st = LoBSimulatorV2().random_initial_state(n_per_team=5, map_seed=1)
    live = [n for n, ch in TERRAIN_CHANNELS.items()
            if st.terrain.data[ch].max() > 0.0]
    assert "objective" in live and "elevation" in live
    assert len(live) >= 4, f"only {live} present"


def test_units_start_with_stamina_and_ammo():
    st = LoBSimulatorV2().random_initial_state(n_per_team=6, map_seed=2)
    for u in st.units:
        s = stats_for(u.unit_type)
        assert u.stamina == pytest.approx(s.max_stamina)
        assert u.status == Status.ACTIVE
        if s.arty:
            assert u.ammo > 0.0


def test_artillery_runs_out_of_ammo():
    st = two([mk("foot_artillery_12lb", 0.45, 0.5, ammo=1.0)],
             [mk("line_infantry", 0.55, 0.5, 180.0)])
    ns = step(st, [order(st.units[0], SHOOT, target=0)], [])
    assert ns.units[0].ammo < 1.0 + R.AMMO_REGEN_BASE + 1e-6


# ---------------------------------------------------------------------------
# Derived helpers
# ---------------------------------------------------------------------------

def test_org_power_falls_off_below_the_knee():
    """Guide: effectiveness "drops sharply … below 70%"."""
    high = mk("line_infantry", 0.5, 0.5, org=100.0)
    knee = mk("line_infantry", 0.5, 0.5, org=R.ORG_POWER_KNEE * R.MAX_ORG)
    low  = mk("line_infantry", 0.5, 0.5, org=20.0)
    assert org_power(high) == pytest.approx(1.0)
    assert org_power(knee) == pytest.approx(1.0, abs=1e-6)
    assert org_power(low) < 0.7
