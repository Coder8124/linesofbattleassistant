"""
bots/legality.py — The `legal_orders` layer required by heurstics.md §2.

The simulator resolves whatever it is handed, so legality lives here: every
bot routes its choices through `legal_order_types` and nothing may issue an
order the game would treat as meaningless.

Rules enforced (kept deliberately short):
  1. A unit with no ranged weapon (cavalry) cannot SHOOT or FIRE_AND_ADVANCE.
  2. Artillery cannot SEEK — it has no charge and 0.3× melee.
  3. Target orders (SEEK / SHOOT) need at least one living enemy.
  4. A routing unit cannot be ordered to fight; only FALLBACK is meaningful
     (the simulator skips movement for routing units entirely).
"""
from __future__ import annotations

from config import ORDER_TO_IDX
from env.game_state import GameState, OrderType, Team, Unit

from bots.tactics import can_charge, has_ranged

# Convenience aliases matching config's ORDER_TYPES ordering.
MOVE             = ORDER_TO_IDX["move"]
SEEK             = ORDER_TO_IDX["seek"]
SHOOT            = ORDER_TO_IDX["shoot"]
FIRE_AND_ADVANCE = ORDER_TO_IDX["fire_and_advance"]
FALLBACK         = ORDER_TO_IDX["fallback"]

ALL_ORDERS: tuple[int, ...] = (MOVE, SEEK, SHOOT, FIRE_AND_ADVANCE, FALLBACK)


def legal_order_types(unit: Unit, n_enemies: int) -> list[int]:
    """Order types `unit` may legally be issued this turn."""
    if not unit.is_alive:
        return []
    if unit.is_routing:
        return [FALLBACK]

    legal = [MOVE, FALLBACK]
    if has_ranged(unit):
        legal += [SHOOT, FIRE_AND_ADVANCE]
    if can_charge(unit):
        legal.append(SEEK)

    if n_enemies == 0:
        legal = [o for o in legal if o not in (SEEK, SHOOT)]
    return sorted(legal)


def legal_orders(state: GameState, player: Team) -> dict[int, list[int]]:
    """`{unit_uid: [legal order ints]}` for every living unit of `player`."""
    n_enemies = len(state.enemies_of(player))
    return {
        u.uid: legal_order_types(u, n_enemies)
        for u in state.units_for(player)
    }


def is_order_legal(unit: Unit, order_type: int, n_enemies: int) -> bool:
    return order_type in legal_order_types(unit, n_enemies)
