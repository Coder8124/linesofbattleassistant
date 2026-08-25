"""
env/simulator_v2.py — Rules-accurate simulator for Lines of Battle.

Written against Daluven's Beginner's Guide (`bot_guide.md`). The defining
difference from `env/simulator.py` is that **orders gate behaviour instead of
scaling it**: a walking unit does not fire at all, a shooting unit does not
move, and `target_idx` actually selects who gets shot. That is what gives a
policy head something to learn — see `potency.py`.

Turn resolution, in order:

    1. intents        — decode orders into what each unit is trying to do
    2. movement       — walk/run/seek/FAA/fallback, stamina, terrain, routing
    3. stacking       — detect friendly overlap (guide marks this ⭐⭐⭐)
    4. ranged fire    — arc, line of sight, absorption, ammo, elevation
    5. melee & charge — charge pen vs resist, flank multipliers, return damage
    6. org & stamina  — aura from friendlies and enemies, regen
    7. morale         — active / routing / shattered / recovering transitions
    8. objectives     — capture, VP, pressure, ammo regen
    9. terminal       — VP margin or turn cap

Deterministic given a seed. `step` takes one so morale checks can be made
stochastic later without changing the signature (heurstics.md §2).
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

from config import GRID_H, GRID_W, MAP_H_PX, MAP_W_PX, ORDER_TYPES, TERRAIN_CHANNELS
from env.action_space import ActionBatch, UnitOrder
from env.game_state import GameState, TerrainGrid, Team, Unit, UnitClass
from env import rules as R
from env.rules import Status, stats_for

PX_TO_NORM = 1.0 / MAP_W_PX

MOVE, SEEK, SHOOT, FAA, FALLBACK = 0, 1, 2, 3, 4


# ---------------------------------------------------------------------------
# Per-unit derived quantities
# ---------------------------------------------------------------------------

def org_power(unit: Unit) -> float:
    """Combat power from organisation.

    Guide: "combat effectiveness drops sharply … as org decreases below 70%".
    Flat above the knee, falling steeply below it.
    """
    f = unit.org / R.MAX_ORG
    if f >= R.ORG_POWER_KNEE:
        return 1.0
    span = max(R.ORG_POWER_KNEE, 1e-6)
    return R.ORG_POWER_MIN + (1.0 - R.ORG_POWER_MIN) * (f / span)


def stamina_power(unit: Unit) -> float:
    """Combat power from stamina. Artillery has no stamina cost or penalty."""
    st = stats_for(unit.unit_type)
    if st.arty:
        return 1.0
    f = unit.stamina / max(unit.max_stamina, 1e-6)
    return R.STA_POWER_MIN + (1.0 - R.STA_POWER_MIN) * max(0.0, min(1.0, f))


def combat_power(unit: Unit) -> float:
    """Overall effectiveness multiplier, before order and terrain effects."""
    hp_f = 0.5 + 0.5 * (unit.hp / R.MAX_HP)
    return org_power(unit) * stamina_power(unit) * hp_f


def charge_pen(unit: Unit, *, flanking: bool = False) -> float:
    """Attacker-side charge penetration.

    Guide: high pen wants high hp/stamina/org, a good base, a flank (×2), and
    an org-radius buff.
    """
    st = stats_for(unit.unit_type)
    pen = st.charge_pen * combat_power(unit)
    if flanking:
        pen *= R.FLANK_CHARGE_PEN
    return pen


def charge_resist(unit: Unit, order_type: int | None, terrain_res: float = 1.0) -> float:
    """Defender-side charge resistance.

    Guide: "inf lose charge resist during running and for a while afterwards.
    Cavalry gain charge resist during running." Falling back also lowers it,
    and terrain (forest/building) raises it substantially.
    """
    st = stats_for(unit.unit_type)
    res = st.charge_res * combat_power(unit)

    if unit.is_running:
        res *= (R.RUN_CHARGE_RES_CAV if unit.unit_class == UnitClass.CAVALRY
                else R.RUN_CHARGE_RES_INF)
    if order_type == FALLBACK:
        res *= R.FALLBACK_CHARGE_RES
    if unit.is_stacked:
        res *= R.STACK_MELEE_MULT
    return res * terrain_res


# ---------------------------------------------------------------------------
# Simulator
# ---------------------------------------------------------------------------

class LoBSimulatorV2:
    """Guide-accurate turn resolution.

    Usage mirrors `LoBSimulator`:

        sim = LoBSimulatorV2()
        state = sim.random_initial_state(n_per_team=5, map_seed=0)
        state = sim.step(state, blue_action, red_action, seed=0)
    """

    def __init__(self, max_turns: int = R.MAX_TURNS_DEFAULT):
        self.max_turns = max_turns

    # ------------------------------------------------------------------ #
    # Construction
    # ------------------------------------------------------------------ #

    def initial_state(self, blue: list[Unit], red: list[Unit],
                      terrain: Optional[TerrainGrid] = None) -> GameState:
        for i, u in enumerate(blue):
            u.uid, u.team = i, Team.BLUE
        for i, u in enumerate(red):
            u.uid, u.team = len(blue) + i, Team.RED
        for u in blue + red:
            self._init_unit(u)
        return GameState(turn=0, terrain=terrain or TerrainGrid.empty(),
                         units=blue + red, perspective=Team.BLUE)

    @staticmethod
    def _init_unit(u: Unit) -> None:
        st = stats_for(u.unit_type)
        u.max_stamina = st.max_stamina
        u.stamina     = st.max_stamina
        u.ammo        = st.ammo
        u.status      = int(Status.ACTIVE)
        u.is_routing  = False
        u.is_running  = False

    def random_initial_state(self, n_per_team: int = 6,
                             map_seed: Optional[int] = None,
                             with_terrain: bool = True) -> GameState:
        rng = np.random.default_rng(map_seed)
        types = list(R.UNIT_STATS)

        def make(team: Team, uid: int) -> Unit:
            utype = types[int(rng.integers(0, len(types)))]
            st = stats_for(utype)
            x = rng.uniform(0.08, 0.30) if team == Team.BLUE else rng.uniform(0.70, 0.92)
            return Unit(uid=uid, team=team, unit_type=utype,
                        x=float(x), y=float(rng.uniform(0.15, 0.85)),
                        angle=0.0 if team == Team.BLUE else 180.0,
                        hp=st.hp, org=st.org)

        blue = [make(Team.BLUE, i) for i in range(n_per_team)]
        red  = [make(Team.RED, n_per_team + i) for i in range(n_per_team)]
        terrain = self._random_terrain(rng) if with_terrain else TerrainGrid.empty()
        return self.initial_state(blue, red, terrain)

    @staticmethod
    def _random_terrain(rng: np.random.Generator) -> TerrainGrid:
        """A featureless plain teaches nothing — give every map real features.

        The legacy `random_initial_state` used `TerrainGrid.empty()`, which
        left 6 of the 7 terrain channels identically zero for the whole of
        self-play.
        """
        grid = TerrainGrid.empty()
        d = grid.data

        def blob(channel: str, n: int, w: int, h: int) -> None:
            ch = TERRAIN_CHANNELS.get(channel)
            if ch is None:
                return
            for _ in range(n):
                c = int(rng.integers(0, GRID_W - w))
                r = int(rng.integers(0, GRID_H - h))
                d[ch, r:r + h, c:c + w] = 1.0
                d[TERRAIN_CHANNELS["open"], r:r + h, c:c + w] = 0.0

        blob("forest", int(rng.integers(2, 5)), 14, 10)
        blob("building", int(rng.integers(0, 3)), 6, 5)
        blob("water", int(rng.integers(0, 2)), 8, 16)

        # Elevation as a couple of smooth rises.
        ch = TERRAIN_CHANNELS.get("elevation")
        if ch is not None:
            yy, xx = np.mgrid[0:GRID_H, 0:GRID_W]
            for _ in range(int(rng.integers(1, 3))):
                cy, cx = rng.integers(0, GRID_H), rng.integers(0, GRID_W)
                sigma = rng.uniform(10, 22)
                d[ch] += np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sigma ** 2))
            d[ch] = np.clip(d[ch], 0.0, 1.0)

        # Objectives: a centre star plus one either side.
        ch = TERRAIN_CHANNELS.get("objective")
        if ch is not None:
            for fx in (0.5, 0.28, 0.72):
                c = int(fx * (GRID_W - 1))
                r = int(rng.uniform(0.3, 0.7) * (GRID_H - 1))
                d[ch, max(0, r - 3):r + 4, max(0, c - 3):c + 4] = 1.0
        return grid

    # ------------------------------------------------------------------ #
    # Terrain sampling
    # ------------------------------------------------------------------ #

    @staticmethod
    def _cell(x: float, y: float) -> tuple[int, int]:
        col = max(0, min(int(x * (GRID_W - 1)), GRID_W - 1))
        row = max(0, min(int(y * (GRID_H - 1)), GRID_H - 1))
        return row, col

    def _terrain_at(self, terrain: TerrainGrid, x: float, y: float) -> dict[str, float]:
        row, col = self._cell(x, y)
        return {
            name: float(terrain.data[ch, row, col])
            for name, ch in TERRAIN_CHANNELS.items()
        }

    def _elevation_level(self, terrain: TerrainGrid, x: float, y: float) -> int:
        ch = TERRAIN_CHANNELS.get("elevation")
        if ch is None:
            return 0
        row, col = self._cell(x, y)
        return int(float(terrain.data[ch, row, col]) * (R.ELEV_LEVELS - 1))

    def _speed_mult(self, t: dict[str, float]) -> float:
        best = R.TERRAIN_SPEED["open"]
        for name, mult in R.TERRAIN_SPEED.items():
            if name != "open" and t.get(name, 0.0) > 0.5:
                best = min(best, mult) if mult < 1.0 else max(best, mult)
        return best

    def _stamina_mult(self, t: dict[str, float]) -> float:
        worst = 1.0
        for name, mult in R.TERRAIN_STAMINA.items():
            if t.get(name, 0.0) > 0.5:
                worst = max(worst, mult) if mult > 1.0 else min(worst, mult)
        return worst

    # ------------------------------------------------------------------ #
    # Main step
    # ------------------------------------------------------------------ #

    def step(self, state: GameState, blue_action: ActionBatch,
             red_action: ActionBatch, seed: int = 0) -> GameState:
        ns = state.clone()
        ns.turn += 1
        rng = np.random.default_rng(seed + ns.turn)

        orders: dict[int, UnitOrder] = {
            **{o.unit_uid: o for o in blue_action.orders},
            **{o.unit_uid: o for o in red_action.orders},
        }
        live = [u for u in ns.units if u.is_alive and u.status != Status.SHATTERED]
        by_uid = {u.uid: u for u in ns.units}

        # Units that cannot be commanded ignore whatever they were sent.
        for u in live:
            if u.status in (Status.ROUTING, Status.RECOVERING):
                orders.pop(u.uid, None)

        self._resolve_run_state(live, orders)
        self._apply_movement(ns, live, orders)
        self._mark_stacking(live)

        hp_dmg: dict[int, float] = {u.uid: 0.0 for u in ns.units}
        org_dmg: dict[int, float] = {u.uid: 0.0 for u in ns.units}

        self._resolve_fire(ns, live, orders, hp_dmg, org_dmg)
        self._resolve_melee(ns, live, orders, hp_dmg, org_dmg)
        self._apply_damage(ns, hp_dmg, org_dmg, orders)
        self._apply_auras(ns)
        self._apply_regen(ns, orders)
        self._update_morale(ns)
        self._update_objectives(ns)
        self._check_terminal(ns)
        return ns

    # ------------------------------------------------------------------ #
    # 1. Run state
    # ------------------------------------------------------------------ #

    def _resolve_run_state(self, live: list[Unit], orders: dict[int, UnitOrder]) -> None:
        """Running has a wind-up and is cancelled by overlapping (guide)."""
        for u in live:
            order = orders.get(u.uid)
            wants_run = bool(order and order.run and order.order_type in (MOVE, SEEK))
            if not wants_run:
                u.is_running, u.run_windup = False, 0
                continue
            if u.is_stacked and R.STACK_CANCELS_RUN:
                u.is_running, u.run_windup = False, 0
                continue
            if u.stamina <= 1.0:
                u.is_running = False
                continue
            if not u.is_running:
                u.run_windup += 1
                u.is_running = u.run_windup > R.RUN_WINDUP_TURNS

    # ------------------------------------------------------------------ #
    # 2. Movement
    # ------------------------------------------------------------------ #

    def _apply_movement(self, ns: GameState, live: list[Unit],
                        orders: dict[int, UnitOrder]) -> None:
        enemies_of: dict[int, list[Unit]] = {
            u.uid: [e for e in live if e.team != u.team] for u in live
        }

        for u in live:
            st = stats_for(u.unit_type)
            t = self._terrain_at(ns.terrain, u.x, u.y)
            speed = st.speed_px * PX_TO_NORM * self._speed_mult(t)
            speed *= max(0.5, stamina_power(u))

            target_xy: tuple[float, float] | None = None
            order = orders.get(u.uid)

            # Routing units flee; they cannot be ordered.
            if u.status == Status.ROUTING:
                foes = enemies_of[u.uid]
                if foes:
                    cx = sum(e.x for e in foes) / len(foes)
                    cy = sum(e.y for e in foes) / len(foes)
                    target_xy = (u.x + (u.x - cx), u.y + (u.y - cy))
                    speed *= R.ROUT_FLEE_SPEED_MULT
            elif u.status == Status.RECOVERING or order is None:
                target_xy = None                      # stand and autofire
            else:
                target_xy = self._movement_target(u, order, enemies_of[u.uid])
                if order.order_type == SHOOT:
                    target_xy = None                  # shooting means standing
                elif order.order_type == MOVE and u.is_running:
                    speed *= R.RUN_SPEED_MULT
                elif order.order_type == SEEK and u.is_running:
                    speed *= R.RUN_SPEED_MULT
                elif order.order_type == FAA:
                    speed *= R.FAA_SPEED_MULT
                elif order.order_type == FALLBACK:
                    speed *= R.FALLBACK_SPEED_MULT

            moved = 0.0
            if target_xy is not None:
                moved = self._move_toward(u, *target_xy, speed)

            self._apply_stamina_cost(u, ns, moved, order)

    def _movement_target(self, u: Unit, order: UnitOrder,
                         foes: list[Unit]) -> tuple[float, float] | None:
        """Where this order wants the unit to go, in normalised coordinates."""
        ot = order.order_type

        if ot in (SEEK, FAA) and order.target_idx is not None and foes:
            # SEEK tracks a unit — the legacy simulator ignored this entirely
            # and left seeking units standing still.
            idx = max(0, min(order.target_idx, len(foes) - 1))
            tgt = foes[idx]
            if ot == FAA:
                st = stats_for(u.unit_type)
                min_d = (R.FAA_MIN_DIST_OTHER
                         if st.arty or u.unit_type == "skirmishers"
                         else R.FAA_MIN_DIST_INF)
                if u.distance_to(tgt) <= min_d:
                    return None       # "will not move forward if too close"
            return (tgt.x, tgt.y)

        if order.waypoints:
            col, row = order.waypoints[0]
            return (col / (GRID_W - 1), row / (GRID_H - 1))

        if ot == FALLBACK and foes:
            cx = sum(e.x for e in foes) / len(foes)
            cy = sum(e.y for e in foes) / len(foes)
            return (u.x + (u.x - cx), u.y + (u.y - cy))
        return None

    @staticmethod
    def _move_toward(u: Unit, tx: float, ty: float, speed: float) -> float:
        dx, dy = tx - u.x, ty - u.y
        dist = math.hypot(dx, dy)
        if dist < 1e-9 or speed <= 0.0:
            return 0.0
        step = min(speed, dist)
        u.x = max(0.0, min(1.0, u.x + dx / dist * step))
        u.y = max(0.0, min(1.0, u.y + dy / dist * step))
        u.angle = math.degrees(math.atan2(dy, dx)) % 360
        return step

    def _apply_stamina_cost(self, u: Unit, ns: GameState, moved: float,
                            order: UnitOrder | None) -> None:
        st = stats_for(u.unit_type)
        if st.arty:
            return                       # "arty has no stamina"

        t = self._terrain_at(ns.terrain, u.x, u.y)
        terrain_mult = self._stamina_mult(t)

        if moved <= 1e-9:
            u.stamina = min(u.max_stamina, u.stamina + R.STA_REGEN_STILL)
            return

        drain = (R.STA_DRAIN_RUN if u.is_running else R.STA_DRAIN_WALK)
        drain *= st.sta_drain * terrain_mult
        if u.is_running:
            drain *= R.RUN_STAMINA_MULT
        u.stamina = max(0.0, u.stamina - drain)
        if not u.is_running:
            u.stamina = min(u.max_stamina, u.stamina + R.STA_REGEN_WALK * 0.5)

    # ------------------------------------------------------------------ #
    # 3. Stacking
    # ------------------------------------------------------------------ #

    @staticmethod
    def _mark_stacking(live: list[Unit]) -> None:
        """Guide ⭐⭐⭐: "Do Not Stack Units." Overlap ruins combat power."""
        for u in live:
            u.is_stacked = False
        for i, a in enumerate(live):
            for b in live[i + 1:]:
                if a.team == b.team and a.distance_to(b) < R.STACK_DIST:
                    a.is_stacked = b.is_stacked = True

    # ------------------------------------------------------------------ #
    # 4. Ranged fire
    # ------------------------------------------------------------------ #

    def _fire_multiplier(self, order: UnitOrder | None) -> float | None:
        """How much this order fires, or None if it does not fire at all."""
        if order is None:
            return R.SHOOT_FIRE_MULT          # autofire when unordered
        ot = order.order_type
        if ot == SHOOT:
            return R.SHOOT_FIRE_MULT
        if ot == FAA:
            return R.FAA_FIRE_MULT
        if ot == FALLBACK:
            return R.FALLBACK_FIRE_MULT
        # MOVE and SEEK: "units won't fire while walking". This is the gate
        # that makes the order head worth predicting.
        return None if not R.WALK_CAN_FIRE else 1.0

    def _resolve_fire(self, ns: GameState, live: list[Unit],
                      orders: dict[int, UnitOrder],
                      hp_dmg: dict[int, float], org_dmg: dict[int, float]) -> None:
        for attacker in live:
            st = stats_for(attacker.unit_type)
            if st.range_px <= 0.0 or st.fire <= 0.0:
                continue
            if attacker.status in (Status.ROUTING,):
                continue

            order = orders.get(attacker.uid)
            fire_mult = self._fire_multiplier(order)
            if fire_mult is None:
                continue
            if st.arty and attacker.ammo <= 0.0:
                continue

            foes = [e for e in live if e.team != attacker.team]
            targets = self._select_targets(attacker, order, foes, st)
            if not targets:
                continue

            fired = False
            for target in targets:
                dmg = self._ranged_damage(ns, attacker, target, st, fire_mult, live)
                if dmg <= 0.0:
                    continue
                fired = True
                hp_dmg[target.uid] -= dmg
                # Org damage saturates as the target's org falls, so fire alone
                # cannot rout a unit — that is what the charge is for.
                org_scale = R.ORG_DMG_FLOOR + (1 - R.ORG_DMG_FLOOR) * (target.org / R.MAX_ORG)
                org_dmg[target.uid] -= dmg * R.ORG_DMG_RATIO * org_scale
            if fired and st.arty:
                attacker.ammo = max(0.0, attacker.ammo - 1.0)

    def _select_targets(self, attacker: Unit, order: UnitOrder | None,
                        foes: list[Unit], st) -> list[Unit]:
        """`target_idx` picks the victim; without one, autofire takes the closest.

        The legacy simulator never read `target_idx` at all and simply damaged
        every enemy in range, which is why focus fire was impossible.
        """
        if not foes:
            return []
        if order is not None and order.order_type in (SHOOT, FAA) \
                and order.target_idx is not None:
            idx = max(0, min(order.target_idx, len(foes) - 1))
            return [foes[idx]]
        # Autofire: "prioritising the closest unobstructed target". Artillery
        # does not autofire at skirmishers or routed units.
        cands = foes
        if st.arty:
            cands = [f for f in foes
                     if f.unit_type != "skirmishers" and f.status != Status.ROUTING] or foes
        return [min(cands, key=attacker.distance_to)]

    def _ranged_damage(self, ns: GameState, a: Unit, t: Unit, st,
                       fire_mult: float, live: list[Unit]) -> float:
        dist = a.distance_to(t)
        rng_norm = st.range_px * PX_TO_NORM
        if dist > rng_norm or dist <= 0.0:
            return 0.0
        if not self._in_arc(a, t, R.FIRE_ARC_DEG):
            return 0.0

        # Closer is harder — muskets and especially canister.
        ratio = dist / rng_norm
        dmg = R.BASE_RANGED_DMG * st.fire * (1.0 + (R.CLOSE_MULT - 1.0) * (1.0 - ratio))
        if st.arty and ratio <= R.CANISTER_FRACTION:
            dmg *= R.CANISTER_MULT

        dmg *= fire_mult * combat_power(a)
        if a.is_stacked:
            dmg *= R.STACK_FIRE_MULT

        # Terrain under attacker and target.
        ta = self._terrain_at(ns.terrain, a.x, a.y)
        tt = self._terrain_at(ns.terrain, t.x, t.y)
        if st.arty:
            for name, pen in R.TERRAIN_ARTY_PENALTY.items():
                if ta.get(name, 0.0) > 0.5:
                    dmg *= pen
        if a.unit_type == "skirmishers":
            for name, bonus in R.TERRAIN_SKIRM_BONUS.items():
                if ta.get(name, 0.0) > 0.5:
                    dmg *= bonus

        # Elevation.
        ea = self._elevation_level(ns.terrain, a.x, a.y)
        et = self._elevation_level(ns.terrain, t.x, t.y)
        if st.arty:
            dmg *= max(0.2, 1.0 - R.ELEV_ARTY_PENALTY * abs(ea - et))
        elif ea > et:
            dmg *= 1.0 + R.ELEV_FIRE_BONUS * (ea - et)

        # Line of sight: terrain and bodies in the way absorb the shot.
        dmg *= self._los_transmission(ns, a, t, live, explosive=st.explosive)

        # Flank fire.
        if not self._in_arc(t, a, R.FLANK_ARC_DEG):
            dmg *= R.FLANK_FIRE_MULT

        # Cover for the target.
        for name, absorb in R.TERRAIN_ABSORB.items():
            if tt.get(name, 0.0) > 0.5 and absorb > 0.0:
                dmg *= (1.0 - absorb * 0.5)
        return max(0.0, dmg)

    @staticmethod
    def _in_arc(viewer: Unit, target: Unit, arc_deg: float) -> bool:
        """Is `target` within `arc_deg` of the direction `viewer` is facing?"""
        bearing = math.degrees(math.atan2(target.y - viewer.y,
                                          target.x - viewer.x)) % 360
        diff = abs((bearing - viewer.angle + 180) % 360 - 180)
        return diff <= arc_deg

    def _los_transmission(self, ns: GameState, a: Unit, t: Unit,
                          live: list[Unit], *, explosive: bool = False) -> float:
        """Fraction of the shot that survives the journey.

        Guide: forests, buildings and farms absorb projectiles, and firing
        through other units absorbs part of the shot. Explosive shells ignore
        terrain absorption.
        """
        transmission = 1.0

        if not explosive:
            steps = 6
            for i in range(1, steps):
                f = i / steps
                px, py = a.x + (t.x - a.x) * f, a.y + (t.y - a.y) * f
                cell = self._terrain_at(ns.terrain, px, py)
                for name, absorb in R.TERRAIN_ABSORB.items():
                    if absorb > 0.0 and cell.get(name, 0.0) > 0.5:
                        transmission *= (1.0 - absorb / steps)

        # Bodies in the line of fire.
        seg = math.hypot(t.x - a.x, t.y - a.y)
        if seg > 1e-9:
            for other in live:
                if other.uid in (a.uid, t.uid):
                    continue
                if self._point_near_segment(other, a, t) < R.STACK_DIST * 1.5:
                    transmission *= (1.0 - R.UNIT_ABSORB)
        return max(0.0, transmission)

    @staticmethod
    def _point_near_segment(p: Unit, a: Unit, b: Unit) -> float:
        ax, ay, bx, by = a.x, a.y, b.x, b.y
        dx, dy = bx - ax, by - ay
        denom = dx * dx + dy * dy
        if denom < 1e-12:
            return math.hypot(p.x - ax, p.y - ay)
        tt = max(0.0, min(1.0, ((p.x - ax) * dx + (p.y - ay) * dy) / denom))
        return math.hypot(p.x - (ax + tt * dx), p.y - (ay + tt * dy))

    # ------------------------------------------------------------------ #
    # 5. Melee and charge
    # ------------------------------------------------------------------ #

    def _resolve_melee(self, ns: GameState, live: list[Unit],
                       orders: dict[int, UnitOrder],
                       hp_dmg: dict[int, float], org_dmg: dict[int, float]) -> None:
        for a in live:
            foes = [e for e in live if e.team != a.team
                    and a.distance_to(e) <= R.MELEE_CONTACT_DIST]
            if not foes:
                continue
            st = stats_for(a.unit_type)
            order = orders.get(a.uid)
            t_at = self._terrain_at(ns.terrain, a.x, a.y)

            for d in foes:
                # Infantry cannot charge cavalry (guide, Infantry 101).
                is_charge = bool(
                    a.is_running and order is not None
                    and order.order_type in (MOVE, SEEK)
                    and not (a.unit_class == UnitClass.INFANTRY
                             and d.unit_class == UnitClass.CAVALRY)
                )
                flanking = not self._in_arc(d, a, R.FLANK_ARC_DEG)

                melee = R.BASE_MELEE_DMG * st.melee * combat_power(a)
                for name, bonus in R.TERRAIN_MELEE_BONUS.items():
                    if t_at.get(name, 0.0) > 0.5:
                        melee *= bonus
                if flanking:
                    melee *= R.FLANK_MELEE_MULT
                if a.is_stacked:
                    melee *= R.STACK_MELEE_MULT

                hp_dmg[d.uid] -= melee
                org_dmg[d.uid] -= melee * R.ORG_DMG_RATIO

                if not is_charge:
                    continue

                # Effective charge resist = defender resist − attacker pen.
                d_terrain = self._terrain_at(ns.terrain, d.x, d.y)
                terr_res = 1.0
                for name, bonus in R.TERRAIN_CHARGE_RES_BONUS.items():
                    if d_terrain.get(name, 0.0) > 0.5:
                        terr_res *= bonus

                pen  = charge_pen(a, flanking=flanking)
                res  = charge_resist(d, orders.get(d.uid, None) and
                                     orders[d.uid].order_type, terr_res)
                effective = res - pen

                if effective < R.CHARGE_GOOD_THRESHOLD:
                    scale = 1.0 - max(0.0, effective) / max(R.CHARGE_GOOD_THRESHOLD, 1e-6)
                    charge = R.BASE_CHARGE_DMG * scale * combat_power(a)
                    hp_dmg[d.uid] -= charge
                    org_dmg[d.uid] -= charge * R.ORG_DMG_RATIO * 1.5
                else:
                    # "Ineffective charges return damage to the charger."
                    ret = R.BASE_CHARGE_DMG * R.CHARGE_RETURN_MULT * min(effective, 1.5)
                    hp_dmg[a.uid] -= ret
                    org_dmg[a.uid] -= ret * R.ORG_DMG_RATIO

    # ------------------------------------------------------------------ #
    # 6. Damage, auras, regeneration
    # ------------------------------------------------------------------ #

    def _apply_damage(self, ns: GameState, hp_dmg: dict[int, float],
                      org_dmg: dict[int, float], orders: dict[int, UnitOrder]) -> None:
        for u in ns.units:
            if not u.is_alive or u.status == Status.SHATTERED:
                continue
            order = orders.get(u.uid)

            org_mult = 1.0
            if order is not None and order.order_type == FALLBACK:
                org_mult *= R.FALLBACK_ORG_DMG_MULT     # guide: significant
            if u.is_stacked:
                org_mult *= R.STACK_ORG_DMG_MULT

            u.hp  = max(0.0, u.hp + hp_dmg[u.uid])
            u.org = u.org + org_dmg[u.uid] * org_mult

            # "Max org is lowered by HP and STA loss."
            cap = R.MAX_ORG * (0.4 + 0.6 * (u.hp / R.MAX_HP))
            u.org = min(u.org, cap)

            if u.hp <= 0.0:
                u.is_alive = False
                u.status = int(Status.SHATTERED)

    def _apply_auras(self, ns: GameState) -> None:
        """Org radius: friendlies steady you, enemies and routers unnerve you."""
        live = [u for u in ns.units if u.is_alive and u.status != Status.SHATTERED]
        deltas: dict[int, float] = {u.uid: 0.0 for u in live}

        for u in live:
            for other in live:
                if other.uid == u.uid:
                    continue
                st = stats_for(other.unit_type)
                if u.distance_to(other) > st.org_radius:
                    continue
                if other.team == u.team:
                    if other.status == Status.ROUTING or other.rout_timer > 0:
                        # "Routed units give 4x negative org bonus for 2 turns."
                        deltas[u.uid] += R.ORG_AURA_ENEMY * R.ROUT_AURA_MULT * st.org_aura
                    else:
                        deltas[u.uid] += R.ORG_AURA_FRIENDLY * st.org_aura
                else:
                    deltas[u.uid] += R.ORG_AURA_ENEMY * st.org_aura

        for u in live:
            u.org += deltas[u.uid]
            if u.rout_timer > 0:
                u.rout_timer -= 1

    def _apply_regen(self, ns: GameState, orders: dict[int, UnitOrder]) -> None:
        live = [u for u in ns.units if u.is_alive and u.status != Status.SHATTERED]
        for u in live:
            foes = [e for e in live if e.team != u.team]
            nearest = min((u.distance_to(e) for e in foes), default=99.0)
            regen = R.ORG_REGEN_SAFE if nearest > R.SAFE_DIST else R.ORG_REGEN_BASE
            u.org = min(R.MAX_ORG, u.org + regen)

            st = stats_for(u.unit_type)
            if st.arty:
                u.ammo = min(9.0, u.ammo + R.AMMO_REGEN_BASE)

    # ------------------------------------------------------------------ #
    # 7. Morale state machine
    # ------------------------------------------------------------------ #

    def _update_morale(self, ns: GameState) -> None:
        for u in ns.units:
            if not u.is_alive or u.status == Status.SHATTERED:
                continue

            if u.org <= R.SHATTER_ORG_THRESHOLD:
                # Attacked while already routing — gone for good.
                u.is_alive = False
                u.status = int(Status.SHATTERED)
                u.is_routing = False
                continue

            if u.status == Status.ACTIVE:
                if u.org <= R.ROUT_ORG_THRESHOLD:
                    u.status = int(Status.ROUTING)
                    u.is_routing = True
                    u.rout_timer = R.ROUT_AURA_TURNS
                    u.is_running = False
            elif u.status == Status.ROUTING:
                if u.org >= R.RECOVER_ORG_THRESHOLD:
                    u.status = int(Status.RECOVERING)
                    u.is_routing = False
            elif u.status == Status.RECOVERING:
                if u.org >= R.ACTIVE_ORG_THRESHOLD:
                    u.status = int(Status.ACTIVE)
                elif u.org <= R.ROUT_ORG_THRESHOLD:
                    u.status = int(Status.ROUTING)
                    u.is_routing = True

    # ------------------------------------------------------------------ #
    # 8. Objectives and victory points
    # ------------------------------------------------------------------ #

    def _objective_cells(self, ns: GameState) -> list[tuple[float, float]]:
        ch = TERRAIN_CHANNELS.get("objective")
        if ch is None:
            return []
        grid = ns.terrain.data[ch]
        if grid.max() <= 0.0:
            return []
        # Cheap clustering: take the centroid of each connected blob row-wise.
        pts = np.argwhere(grid > 0.5)
        if len(pts) == 0:
            return []
        centres: list[tuple[float, float]] = []
        for r, c in pts:
            x, y = c / (GRID_W - 1), r / (GRID_H - 1)
            if all(math.hypot(x - px, y - py) > R.OBJECTIVE_RADIUS * 2
                   for px, py in centres):
                centres.append((float(x), float(y)))
        return centres

    def _update_objectives(self, ns: GameState) -> None:
        """VP from objectives held plus the ratio of army power lost."""
        centres = self._objective_cells(ns)
        live = [u for u in ns.units if u.is_alive and u.status != Status.SHATTERED]

        held = {Team.BLUE: 0, Team.RED: 0}
        for (ox, oy) in centres:
            near = {Team.BLUE: 0, Team.RED: 0}
            for u in live:
                st = stats_for(u.unit_type)
                if not st.can_capture or u.status != Status.ACTIVE:
                    continue   # "only inf can capture objectives"
                if math.hypot(u.x - ox, u.y - oy) <= R.OBJECTIVE_RADIUS:
                    near[u.team] += 1
            if near[Team.BLUE] > near[Team.RED]:
                held[Team.BLUE] += 1
            elif near[Team.RED] > near[Team.BLUE]:
                held[Team.RED] += 1

        ns.vp_blue += R.VP_PER_OBJECTIVE * held[Team.BLUE]
        ns.vp_red  += R.VP_PER_OBJECTIVE * held[Team.RED]

        # Pressure: holding a supermajority bleeds the other side.
        total = max(len(centres), 1)
        if held[Team.BLUE] / total >= R.PRESSURE_FRACTION:
            ns.vp_blue += R.PRESSURE_VP
        elif held[Team.RED] / total >= R.PRESSURE_FRACTION:
            ns.vp_red += R.PRESSURE_VP

        # Ammo regen scales with neutral objectives held.
        for u in live:
            if stats_for(u.unit_type).arty:
                u.ammo = min(9.0, u.ammo + R.AMMO_REGEN_PER_OBJ * held[u.team])

    @staticmethod
    def _army_power(ns: GameState, team: Team) -> float:
        """Remaining fraction of starting army power (hp × org, shattered = 0)."""
        units = [u for u in ns.units if u.team == team]
        if not units:
            return 0.0
        total = 0.0
        for u in units:
            st = stats_for(u.unit_type)
            if not u.is_alive or u.status == Status.SHATTERED:
                continue
            total += (u.hp / st.hp) * (0.5 + 0.5 * (u.org / R.MAX_ORG))
        return total / len(units)

    def _check_terminal(self, ns: GameState) -> None:
        blue_power = self._army_power(ns, Team.BLUE)
        red_power  = self._army_power(ns, Team.RED)

        if blue_power <= 0.0 or red_power <= 0.0:
            ns.is_terminal = True
            ns.winner = Team.BLUE if blue_power > red_power else (
                Team.RED if red_power > blue_power else None)
            return

        if ns.turn >= self.max_turns:
            ns.is_terminal = True
            blue_total = ns.vp_blue + R.VP_FROM_ARMY_POWER * blue_power
            red_total  = ns.vp_red  + R.VP_FROM_ARMY_POWER * red_power
            # Guide: a 5% VP margin is needed to win on points.
            margin = 0.05 * max(blue_total + red_total, 1e-6)
            if abs(blue_total - red_total) < margin:
                ns.winner = None
            else:
                ns.winner = Team.BLUE if blue_total > red_total else Team.RED
