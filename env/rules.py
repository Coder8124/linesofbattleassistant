"""
env/rules.py — Game constants for the v2 simulator, in one fittable place.

Every number the rules consult lives here rather than being scattered through
resolution code, so the whole set can later be optimised against real
recordings instead of guessed. Sources are Daluven's Beginner's Guide to LOB
v1.0 (`bot_guide.md`) and the wiki; where the guide gives a magic number it is
cited in a comment.

Nothing here imports the simulator — this module is pure data.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum


class Weight(IntEnum):
    """Guide's colour coding: light / medium / heavy."""
    LIGHT  = 0
    MEDIUM = 1
    HEAVY  = 2


class Status(IntEnum):
    """Guide: 'Routing Mechanics' — routing → shattered, or → recovering.

    A ROUTING unit cannot be commanded and runs from the enemy. Attacking it
    pushes org into the red until it SHATTERS and is gone permanently. Left
    alone it RECOVERS: it will face and fight the nearest enemy but still
    cannot be ordered, until org is high enough to return to ACTIVE.
    """
    ACTIVE     = 0
    ROUTING    = 1
    RECOVERING = 2
    SHATTERED  = 3


@dataclass(frozen=True)
class UnitStats:
    """Per-unit-type constants.

    fire        – ranged damage multiplier
    range_px    – maximum effective range
    melee       – melee damage multiplier
    charge_pen  – base charge penetration (attacker side)
    charge_res  – base charge resistance (defender side)
    speed_px    – walk speed, pixels/turn (run doubles it)
    max_stamina – stamina pool; high-stamina units sustain running
    sta_drain   – stamina cost multiplier while running
    can_capture – only infantry take objectives (guide: 'Objectives')
    arty        – uses ammo, direct fire, elevation penalty, no stamina cost
    """
    hp:          float
    org:         float
    fire:        float
    range_px:    float
    melee:       float
    charge_pen:  float
    charge_res:  float
    speed_px:    float
    max_stamina: float = 100.0
    sta_drain:   float = 1.0
    org_radius:  float = 0.10   # normalised; elites project a wider aura
    org_aura:    float = 1.0    # strength of that aura
    weight:      Weight = Weight.MEDIUM
    can_capture: bool = False
    arty:        bool = False
    ammo:        float = 0.0
    explosive:   bool = False   # howitzer/rocket: ignores terrain absorption


# ---------------------------------------------------------------------------
# Unit table
# ---------------------------------------------------------------------------
# Infantry: "the main body … mostly spend their time shooting".
# Cavalry:  "cav are weaker than inf in melee, so you need a good charge off".
# Artillery:"deals high dmg at close-mid range especially with canister".

UNIT_STATS: dict[str, UnitStats] = {
    # ── Infantry ──────────────────────────────────────────────────────── #
    "line_infantry": UnitStats(
        hp=100, org=100, fire=1.0, range_px=250, melee=1.0,
        charge_pen=0.55, charge_res=0.60, speed_px=60,
        max_stamina=100, org_radius=0.10, org_aura=1.0,
        can_capture=True,
    ),
    "guards_infantry": UnitStats(   # "best overall, weak to arty, expensive"
        hp=125, org=125, fire=1.1, range_px=250, melee=1.2,
        charge_pen=0.65, charge_res=0.80, speed_px=55,
        max_stamina=100, org_radius=0.16, org_aura=1.6,
        weight=Weight.HEAVY, can_capture=True,
    ),
    "light_infantry": UnitStats(    # "best shooting, fast, high STA"
        hp=90, org=100, fire=1.35, range_px=300, melee=0.8,
        charge_pen=0.45, charge_res=0.50, speed_px=75,
        max_stamina=130, sta_drain=0.8, org_radius=0.09,
        weight=Weight.LIGHT, can_capture=True,
    ),
    "grenadiers": UnitStats(        # "best charge, good melee"
        hp=115, org=110, fire=1.0, range_px=250, melee=1.3,
        charge_pen=0.80, charge_res=0.70, speed_px=55,
        max_stamina=100, org_radius=0.12, org_aura=1.2,
        weight=Weight.HEAVY, can_capture=True,
    ),
    "militia": UnitStats(           # "cheap, weak" — cannon fodder
        hp=80, org=80, fire=0.7, range_px=220, melee=0.7,
        charge_pen=0.35, charge_res=0.40, speed_px=50,
        max_stamina=85, org_radius=0.07, org_aura=0.6,
        can_capture=True,
    ),
    "skirmishers": UnitStats(       # "resistant to arty, outshoot inf at range"
        hp=70, org=90, fire=1.2, range_px=290, melee=0.6,
        charge_pen=0.30, charge_res=0.35, speed_px=80,
        max_stamina=140, sta_drain=0.7, org_radius=0.07,
        weight=Weight.LIGHT, can_capture=True,
    ),

    # ── Cavalry ───────────────────────────────────────────────────────── #
    "hussars": UnitStats(           # "weak charge, weak melee, cheap, fast"
        hp=90, org=100, fire=0.0, range_px=0, melee=0.9,
        charge_pen=0.55, charge_res=0.65, speed_px=140,
        max_stamina=140, sta_drain=0.8, org_radius=0.08,
        weight=Weight.LIGHT,
    ),
    "lancers": UnitStats(           # "best charge vs inf, weak melee"
        hp=95, org=100, fire=0.0, range_px=0, melee=0.85,
        charge_pen=1.15, charge_res=0.70, speed_px=130,
        max_stamina=125, sta_drain=0.85, org_radius=0.09,
    ),
    "cuirassiers": UnitStats(       # "best charge, best melee, slow, low STA"
        hp=120, org=110, fire=0.0, range_px=0, melee=1.6,
        charge_pen=1.00, charge_res=0.90, speed_px=110,
        max_stamina=90, sta_drain=1.3, org_radius=0.11, org_aura=1.2,
        weight=Weight.HEAVY,
    ),

    # ── Artillery ─────────────────────────────────────────────────────── #
    "foot_artillery_12lb": UnitStats(   # heavy: "suppression / zoning / CB"
        hp=80, org=100, fire=2.0, range_px=500, melee=0.3,
        charge_pen=0.0, charge_res=0.20, speed_px=25,
        org_radius=0.06, org_aura=0.5, weight=Weight.HEAVY,
        arty=True, ammo=9.0,
    ),
    "horse_artillery_4lb": UnitStats(   # "fast walk, very fast run"
        hp=70, org=90, fire=1.3, range_px=350, melee=0.3,
        charge_pen=0.0, charge_res=0.20, speed_px=70,
        org_radius=0.06, org_aura=0.5, weight=Weight.LIGHT,
        arty=True, ammo=9.0,
    ),
    "howitzer_6in": UnitStats(          # explosive shell, ignores terrain
        hp=75, org=95, fire=1.7, range_px=420, melee=0.3,
        charge_pen=0.0, charge_res=0.20, speed_px=35,
        org_radius=0.06, org_aura=0.5,
        arty=True, ammo=9.0, explosive=True,
    ),
}


# ---------------------------------------------------------------------------
# Combat
# ---------------------------------------------------------------------------

BASE_RANGED_DMG = 4.0     # HP/turn at the reference range
BASE_MELEE_DMG  = 6.0
BASE_CHARGE_DMG = 14.0    # guide: charge is how you finish a unit off

# "Muskets do more damage up close, close in to maximise damage."
# Damage scales from CLOSE_MULT at point blank to 1.0 at maximum range.
CLOSE_MULT = 2.2

# Canister: artillery inside this fraction of its range switches ammo and hurts.
CANISTER_FRACTION = 0.35
CANISTER_MULT     = 2.5

# "All forms of ranged fire decrease greatly in effectiveness as the target's
# org decreases" — you cannot shoot a unit all the way to rout, which is what
# makes the finishing charge necessary.
ORG_DMG_FLOOR = 0.25      # multiplier on org damage as target org → 0

# Org damage from fire, as a ratio of HP damage dealt.
ORG_DMG_RATIO = 1.4

# Flank/rear. Guide: "flank/rear charges are much more effective … (x2 charge
# pen)" and "units in melee in the flank and rear take more damage".
FLANK_ARC_DEG      = 60.0   # within this of the facing counts as frontal
FLANK_FIRE_MULT    = 1.5
FLANK_MELEE_MULT   = 1.8
FLANK_CHARGE_PEN   = 2.0

# Frontal fire arc — a unit can only shoot what is in front of it.
FIRE_ARC_DEG = 90.0

# Melee happens inside this normalised distance.
MELEE_CONTACT_DIST = 0.012

# Charge. "Effective charge resist = defender charge resist - attacker charge
# pen." Damage scales with how far that lands below 1.
CHARGE_SAFE_THRESHOLD = 0.67   # above this an infantry frontal charge is safe
CHARGE_GOOD_THRESHOLD = 0.50   # below this it is actually effective
# Return damage the charger eats when the defender holds.
CHARGE_RETURN_MULT = 0.8

# Guide: "inf lose charge resist during running and for a while afterwards.
# Cavalry gain charge resist during running."
RUN_CHARGE_RES_INF = 0.65   # multiplier while running
RUN_CHARGE_RES_CAV = 1.30

# ---------------------------------------------------------------------------
# Orders
# ---------------------------------------------------------------------------
# Guide, 'Orders'. The defining property is that walking units DO NOT FIRE.

WALK_CAN_FIRE      = False
RUN_SPEED_MULT     = 2.0
RUN_STAMINA_MULT   = 2.0    # "doubles all other stamina costs"
RUN_WINDUP_TURNS   = 1      # "short wind up period before starting"

FAA_SPEED_MULT     = 0.70
FAA_FIRE_MULT      = 0.70
FAA_MIN_DIST_INF   = 0.03   # "will not move forward if the enemy is too close"
FAA_MIN_DIST_OTHER = 0.07   # larger for arty and skirms

FALLBACK_SPEED_MULT   = 0.70
FALLBACK_FIRE_MULT    = 0.60
FALLBACK_ORG_DMG_MULT = 1.6   # "increases org dmg taken … pretty significant"
FALLBACK_CHARGE_RES   = 0.75

SHOOT_FIRE_MULT = 1.0   # standing and firing is the reference case

# ---------------------------------------------------------------------------
# Organisation, stamina, morale
# ---------------------------------------------------------------------------

MAX_HP  = 100.0
MAX_ORG = 100.0

# "Org: rate of loss very fast, rate of recovery fast, debuff intensity very
# strong." Org is the main stat that determines combat power.
ORG_REGEN_BASE  = 7.0
ORG_REGEN_SAFE  = 13.0     # no enemy within SAFE_DIST
SAFE_DIST       = 0.06

# Org radius: "buffs nearby friendly units … debuffs nearby enemy units".
ORG_AURA_FRIENDLY = 2.5
ORG_AURA_ENEMY    = -2.0
# "Routed units give 4x negative org bonus for 2 turns. Beware chain routs."
ROUT_AURA_MULT    = 4.0
ROUT_AURA_TURNS   = 2

# Combat power falls off sharply as org drops — "combat effectiveness drops
# sharply after the first salvos as their org decreases below 70%".
ORG_POWER_KNEE = 0.70
ORG_POWER_MIN  = 0.30

# Stamina: "affects combat power and run speed … beginners heavily
# underestimate the effect of stamina on combat power."
STA_DRAIN_RUN     = 14.0
STA_DRAIN_WALK    = 3.0
STA_DRAIN_MELEE   = 8.0
STA_DRAIN_ELEV    = 6.0    # per elevation level changed, doubled running
STA_REGEN_STILL   = 10.0
STA_REGEN_WALK    = 4.0
STA_POWER_MIN     = 0.55   # combat power multiplier at zero stamina

# Routing / shatter / recovery.
ROUT_ORG_THRESHOLD     = 0.0
SHATTER_ORG_THRESHOLD  = -35.0   # org goes "into the red" then the unit is gone
RECOVER_ORG_THRESHOLD  = 35.0    # routing → recovering
ACTIVE_ORG_THRESHOLD   = 55.0    # recovering → orderable again
ROUT_FLEE_SPEED_MULT   = 1.4

# ---------------------------------------------------------------------------
# Stacking — guide marks this ⭐⭐⭐
# ---------------------------------------------------------------------------
# "Ally overlap ruins combat power. Increases org damage taken; reduces ranged
# attack, melee, and org bonus. Also cancels run/charge status."

STACK_DIST          = 0.020   # closer than this to a friendly = overlapping
STACK_FIRE_MULT     = 0.55
STACK_MELEE_MULT    = 0.65
STACK_ORG_DMG_MULT  = 1.5
STACK_CANCELS_RUN   = True

# ---------------------------------------------------------------------------
# Terrain
# ---------------------------------------------------------------------------

TERRAIN_SPEED = {
    "open": 1.0, "road": 1.35, "forest": 0.55,
    "water": 0.30, "building": 0.45,
}
TERRAIN_STAMINA = {
    "open": 1.0, "road": 0.5, "forest": 1.8,
    "water": 2.0, "building": 1.8,
}
# "Forests block vision, absorb projectiles, increase melee stats and charge
# resist … artillery are less effective in forest/building while skirms are
# more effective."
TERRAIN_ABSORB = {"forest": 0.55, "building": 0.75, "water": 0.0, "open": 0.0, "road": 0.0}
TERRAIN_MELEE_BONUS      = {"forest": 1.25, "building": 1.40}
TERRAIN_CHARGE_RES_BONUS = {"forest": 1.35, "building": 1.55}
TERRAIN_ARTY_PENALTY     = {"forest": 0.55, "building": 0.45}
TERRAIN_SKIRM_BONUS      = {"forest": 1.25, "building": 1.25}

# Firing through a friendly or an enemy absorbs part of the shot.
UNIT_ABSORB = 0.35

# Elevation: "artillery loses damage when firing to a different elevation."
ELEV_LEVELS       = 4
ELEV_ARTY_PENALTY = 0.18    # per level of difference
ELEV_FIRE_BONUS   = 0.10    # per level of advantage, non-arty

# ---------------------------------------------------------------------------
# Objectives and victory
# ---------------------------------------------------------------------------
# "VP is based on objectives controlled and ratio of % army power lost."

VP_FROM_ARMY_POWER = 10.0   # full army destroyed ≈ this many VP
VP_PER_OBJECTIVE   = 0.6    # per objective per turn
OBJECTIVE_RADIUS   = 0.05
CAPTURE_TURNS      = 2.0    # inf-turns to flip an objective
PRESSURE_FRACTION  = 0.60   # holding this share drains the opponent
PRESSURE_VP        = 0.8
AMMO_REGEN_BASE    = 0.35
AMMO_REGEN_PER_OBJ = 0.20

MAX_TURNS_DEFAULT = 100


def stats_for(unit_type: str) -> UnitStats:
    return UNIT_STATS.get(unit_type, UNIT_STATS["line_infantry"])
