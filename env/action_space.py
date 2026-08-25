"""
env/action_space.py — Action representation and encoding for Lines of Battle.

An *Action* is the full set of orders issued to all of one team's units in a
single turn.  For each unit we encode:

  • order_type  : int ∈ [0, NUM_ORDERS)
  • waypoints   : list of (grid_col, grid_row) for MOVE / FALLBACK / FIRE_AND_ADVANCE
  • target_idx  : int ∈ [0, MAX_UNITS) for SEEK / SHOOT  (index into enemy list)

Tensors produced here are directly consumed by the model's policy heads.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from config import (
    NUM_ORDERS, GRID_W, GRID_H, MAX_UNITS, MAX_WAYPOINTS,
    WAYPOINT_GRID_W, WAYPOINT_GRID_H,
    POSITION_ORDERS, TARGET_ORDERS, ORDER_TO_IDX,
)


# ---------------------------------------------------------------------------
# Single-unit order
# ---------------------------------------------------------------------------

@dataclass
class UnitOrder:
    """Order issued to one unit for one turn."""
    unit_uid:    int
    order_type:  int                         # index into ORDER_TYPES

    # For position-based orders (move, fallback, fire_and_advance)
    waypoints:   list[tuple[int, int]] = field(default_factory=list)

    # For target-based orders (seek, shoot)
    target_idx:  Optional[int] = None        # index into enemy unit list

    # Walk or run. In the game this is a modifier on any movement order rather
    # than an order of its own: running doubles speed and stamina cost, enables
    # charge mechanics, and flips charge resistance (infantry lose it, cavalry
    # gain it). Ignored by the legacy simulator.
    run: bool = False

    def is_position_order(self) -> bool:
        from config import ORDER_TYPES
        return ORDER_TYPES[self.order_type] in POSITION_ORDERS

    def is_target_order(self) -> bool:
        from config import ORDER_TYPES
        return ORDER_TYPES[self.order_type] in TARGET_ORDERS


# ---------------------------------------------------------------------------
# Full-turn action (one order per unit)
# ---------------------------------------------------------------------------

@dataclass
class ActionBatch:
    """All orders issued by one team for one turn."""
    orders: list[UnitOrder] = field(default_factory=list)

    def to_tensors(self, n_own: int) -> dict[str, np.ndarray]:
        """
        Encode into arrays the training loop can compare against model outputs.

        Returns:
            order_types : (MAX_UNITS,)                    int64   (-1 = no unit)
            waypoint_xy : (MAX_UNITS, MAX_WAYPOINTS, 2)  float32  (normalised)
            waypoint_mask:(MAX_UNITS, MAX_WAYPOINTS)      bool
            target_idx  : (MAX_UNITS,)                    int64   (-1 = N/A)
        """
        order_types  = np.full(MAX_UNITS, -1, dtype=np.int64)
        waypoint_xy  = np.zeros((MAX_UNITS, MAX_WAYPOINTS, 2), dtype=np.float32)
        waypoint_mask= np.zeros((MAX_UNITS, MAX_WAYPOINTS),    dtype=bool)
        target_idx   = np.full(MAX_UNITS, -1, dtype=np.int64)

        uid_to_slot: dict[int, int] = {}

        for slot, order in enumerate(self.orders[:MAX_UNITS]):
            uid_to_slot[order.unit_uid] = slot
            order_types[slot] = order.order_type

            if order.is_position_order():
                for wp_i, (col, row) in enumerate(order.waypoints[:MAX_WAYPOINTS]):
                    # Cell-center normalisation: round-trips cleanly with the
                    # loss-side decoder `floor(norm * WAYPOINT_GRID_*)`.
                    waypoint_xy[slot, wp_i, 0] = (col + 0.5) / GRID_W
                    waypoint_xy[slot, wp_i, 1] = (row + 0.5) / GRID_H
                    waypoint_mask[slot, wp_i]  = True

            elif order.is_target_order() and order.target_idx is not None:
                target_idx[slot] = order.target_idx

        return {
            "order_types":   order_types,
            "waypoint_xy":   waypoint_xy,
            "waypoint_mask": waypoint_mask,
            "target_idx":    target_idx,
        }


# ---------------------------------------------------------------------------
# Action (alias kept for backward compat / clarity)
# ---------------------------------------------------------------------------

Action = ActionBatch


# ---------------------------------------------------------------------------
# Encoding helpers
# ---------------------------------------------------------------------------

def encode_action(action: ActionBatch, n_own: int) -> dict[str, np.ndarray]:
    """Wrapper around ActionBatch.to_tensors."""
    return action.to_tensors(n_own)


def decode_action(
    order_type_logits: np.ndarray,        # (MAX_UNITS, NUM_ORDERS)
    waypoint_logits:   np.ndarray,        # (MAX_UNITS, MAX_WAYPOINTS, WAYPOINT_GRID_H * WAYPOINT_GRID_W)
    target_logits:     np.ndarray,        # (MAX_UNITS, MAX_UNITS)
    unit_uids:         list[int],         # uid for each own slot
    temperature:       float = 1.0,
) -> ActionBatch:
    """
    Convert raw model logits into a concrete ActionBatch via sampling.

    Args:
        order_type_logits  : raw logits per unit per order
        waypoint_logits    : raw logits per unit per waypoint per grid cell
        target_logits      : raw logits per unit per enemy slot
        unit_uids          : list of own unit UIDs (len ≤ MAX_UNITS)
        temperature        : softmax temperature (lower → greedier)
    """
    from config import ORDER_TYPES

    orders: list[UnitOrder] = []

    for slot, uid in enumerate(unit_uids):
        # ── Order type ────────────────────────────────────────────────── #
        ot_logits = order_type_logits[slot].astype(np.float64)
        if temperature != 1.0:
            ot_logits = ot_logits / max(temperature, 1e-8)
        ot_probs = _softmax(ot_logits)
        chosen_order = int(np.random.choice(NUM_ORDERS, p=ot_probs))

        order = UnitOrder(unit_uid=uid, order_type=chosen_order)

        order_name = ORDER_TYPES[chosen_order]

        # ── Position waypoints ────────────────────────────────────────── #
        if order_name in POSITION_ORDERS:
            # Logits live at the CNN-downsampled WAYPOINT_GRID resolution
            # (GRID / 8). We sample a cell there, then rescale to the
            # center of the corresponding full-grid block so downstream
            # consumers (simulator, replay parser, encoder round-trip)
            # see waypoints in the canonical full-grid coord space.
            wp_logits = waypoint_logits[slot]   # (MAX_WAYPOINTS, WAYPOINT_GRID_H*WAYPOINT_GRID_W)
            factor_w  = GRID_W // WAYPOINT_GRID_W
            factor_h  = GRID_H // WAYPOINT_GRID_H
            waypoints: list[tuple[int, int]] = []
            for wp_i in range(MAX_WAYPOINTS):
                cell_logits = wp_logits[wp_i].astype(np.float64)
                if temperature != 1.0:
                    cell_logits = cell_logits / max(temperature, 1e-8)
                cell_probs = _softmax(cell_logits)
                cell = int(np.random.choice(len(cell_probs), p=cell_probs))
                wp_row, wp_col = divmod(cell, WAYPOINT_GRID_W)
                col = min(wp_col * factor_w + factor_w // 2, GRID_W - 1)
                row = min(wp_row * factor_h + factor_h // 2, GRID_H - 1)
                waypoints.append((col, row))
            order.waypoints = waypoints

        # ── Enemy target ──────────────────────────────────────────────── #
        elif order_name in TARGET_ORDERS:
            tgt_logits = target_logits[slot].astype(np.float64)
            if temperature != 1.0:
                tgt_logits = tgt_logits / max(temperature, 1e-8)
            tgt_probs = _softmax(tgt_logits)
            order.target_idx = int(np.random.choice(len(tgt_probs), p=tgt_probs))

        orders.append(order)

    return ActionBatch(orders=orders)


def greedy_decode_action(
    order_type_logits: np.ndarray,
    waypoint_logits:   np.ndarray,
    target_logits:     np.ndarray,
    unit_uids:         list[int],
) -> ActionBatch:
    """Deterministic argmax decoding (used during evaluation)."""
    return decode_action(
        order_type_logits, waypoint_logits, target_logits,
        unit_uids, temperature=1e-9,
    )


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


def random_action(unit_uids: list[int], n_enemies: int) -> ActionBatch:
    """Produce a uniformly random action (for baseline / testing)."""
    from config import ORDER_TYPES

    orders = []
    for uid in unit_uids:
        chosen_order = np.random.randint(0, NUM_ORDERS)
        order_name   = ORDER_TYPES[chosen_order]
        order = UnitOrder(unit_uid=uid, order_type=chosen_order)

        if order_name in POSITION_ORDERS:
            order.waypoints = [
                (np.random.randint(0, GRID_W), np.random.randint(0, GRID_H))
                for _ in range(MAX_WAYPOINTS)
            ]
        elif order_name in TARGET_ORDERS and n_enemies > 0:
            order.target_idx = np.random.randint(0, n_enemies)

        orders.append(order)

    return ActionBatch(orders=orders)
