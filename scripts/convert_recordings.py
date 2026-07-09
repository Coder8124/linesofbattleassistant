"""scripts/convert_recordings.py — turn extension recordings into training data.

The Chrome extension's "Record Games" button captures one exact game-state
snapshot per planning phase (via the React-fiber reader) and downloads them as
a .jsonl file. This script converts consecutive snapshots into (state, action)
.npz samples in the ReplayDataset format — the same output as the video parser,
but with *exact* unit positions/ids and no CV noise.

Actions are inferred from the exact position change of each own unit between
turn T and T+1 (units are matched by id, not proximity):
  • moved  → MOVE with the next position as the waypoint
  • static + enemy in range → SHOOT the nearest enemy

    python -m scripts.convert_recordings recordings/*.jsonl --out data/datasets
"""
from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path

import numpy as np

from config import (
    GRID_W, GRID_H, MAX_UNITS, MAX_WAYPOINTS, MAP_W_PX, UNIT_TYPE_TO_IDX,
)
from env.game_state import GameState, Unit, Team, TerrainGrid
from env.action_space import ActionBatch, UnitOrder
from env.simulator import BASE_STATS

MOVE_THRESHOLD = 0.005          # normalised; below this a unit is "holding"
SHOOT_RANGE_PAD = 0.02


def _shoot_range_norm(unit_type: str) -> float:
    return float(BASE_STATS.get(unit_type, {}).get("rng", 0)) / MAP_W_PX


def _norm_hp(units: list[dict]) -> float:
    """Scale factor so hp/org land in the 0–100 range the model expects."""
    vals = [u.get("hp") for u in units if isinstance(u.get("hp"), (int, float))]
    return 100.0 if (vals and max(vals) <= 1.5) else 1.0


def _build_state(snap: dict, own_id) -> tuple[GameState, list[dict], list[dict]]:
    scale = _norm_hp(snap["units"])
    own_raw, enemy_raw, units = [], [], []
    for u in snap["units"]:
        if u.get("x") is None or u.get("y") is None:
            continue
        (own_raw if u.get("player") == own_id else enemy_raw).append(u)

    for i, u in enumerate(own_raw[:MAX_UNITS]):
        units.append(_mk_unit(u, i, Team.BLUE, scale))
    for i, u in enumerate(enemy_raw[:MAX_UNITS]):
        units.append(_mk_unit(u, MAX_UNITS + i, Team.RED, scale))

    state = GameState(terrain=TerrainGrid.empty(), units=units, perspective=Team.BLUE)
    return state, own_raw[:MAX_UNITS], enemy_raw[:MAX_UNITS]


def _mk_unit(u: dict, uid: int, team: Team, scale: float) -> Unit:
    utype = u.get("unit_type") or "line_infantry"
    if utype not in UNIT_TYPE_TO_IDX:
        utype = "line_infantry"
    hp  = (u.get("hp")  or 1.0) * scale
    org = (u.get("org") or 1.0) * scale
    return Unit(
        uid=uid, team=team, unit_type=utype,
        x=float(u["x"]), y=float(u["y"]),
        hp=float(hp), org=float(org),
        angle=float(u.get("angle") or 0.0),
        is_alive=True, is_routing=bool(u.get("is_routing")),
    )


def _infer_action(own_prev: list[dict], enemy_prev: list[dict],
                  next_by_id: dict) -> ActionBatch:
    orders: list[UnitOrder] = []
    for i, u in enumerate(own_prev):
        nxt = next_by_id.get(u.get("uid"))
        moved = 0.0
        if nxt is not None and nxt.get("x") is not None:
            moved = math.hypot(nxt["x"] - u["x"], nxt["y"] - u["y"])
        if nxt is not None and moved > MOVE_THRESHOLD:
            col = max(0, min(int(nxt["x"] * (GRID_W - 1)), GRID_W - 1))
            row = max(0, min(int(nxt["y"] * (GRID_H - 1)), GRID_H - 1))
            orders.append(UnitOrder(unit_uid=i, order_type=0,
                                    waypoints=[(col, row)] * MAX_WAYPOINTS))
            continue
        # held position — shoot the nearest in-range enemy (bounded index)
        rng = _shoot_range_norm(u.get("unit_type") or "")
        if rng > 0 and enemy_prev:
            dists = [math.hypot(u["x"] - e["x"], u["y"] - e["y"]) for e in enemy_prev]
            j = int(np.argmin(dists))
            if dists[j] < rng + SHOOT_RANGE_PAD:
                orders.append(UnitOrder(unit_uid=i, order_type=2, target_idx=j))
                continue
        # idle → MOVE to own cell
        col = max(0, min(int(u["x"] * (GRID_W - 1)), GRID_W - 1))
        row = max(0, min(int(u["y"] * (GRID_H - 1)), GRID_H - 1))
        orders.append(UnitOrder(unit_uid=i, order_type=0,
                                waypoints=[(col, row)] * MAX_WAYPOINTS))
    return ActionBatch(orders=orders)


def convert_file(path: Path, out_dir: Path, start_idx: int) -> int:
    snaps = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    saved = 0
    for a, b in zip(snaps, snaps[1:]):
        if b.get("turn") != a.get("turn", -99) + 1:
            continue  # non-consecutive (missed a turn) — skip
        own_id = a.get("myUserId")
        state, own_prev, enemy_prev = _build_state(a, own_id)
        if len(own_prev) < 1:
            continue
        next_by_id = {u.get("uid"): u for u in b["units"]}
        action = _infer_action(own_prev, enemy_prev, next_by_id)

        st = state.to_tensors()
        at = action.to_tensors(len(own_prev))
        np.savez_compressed(
            out_dir / f"rec_{start_idx + saved:08d}.npz",
            terrain_grid=st["terrain_grid"], own_units=st["own_units"],
            enemy_units=st["enemy_units"], own_mask=st["own_mask"],
            enemy_mask=st["enemy_mask"], global_feat=st["global_feat"],
            order_types=at["order_types"], waypoint_xy=at["waypoint_xy"],
            waypoint_mask=at["waypoint_mask"], target_idx=at["target_idx"],
            outcome=np.float32(0.0),
        )
        saved += 1
    return saved


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", help=".jsonl recordings (globs ok)")
    ap.add_argument("--out", default="data/datasets")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    start = sum(1 for _ in out_dir.glob("*.npz"))
    total = 0
    for pattern in args.files:
        for f in sorted(glob.glob(pattern)):
            n = convert_file(Path(f), out_dir, start + total)
            print(f"  {f}: {n} samples")
            total += n
    print(f"[convert] {total} samples → {out_dir}")


if __name__ == "__main__":
    main()
