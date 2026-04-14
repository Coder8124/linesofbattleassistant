"""
server.py — Local inference server for the Lines of Battle Chrome extension.

Listens on localhost:5001. The Chrome extension POSTs game state JSON and
receives back a list of orders to execute.

Run:
    python3 server.py
    python3 server.py --checkpoint checkpoints/ppo_final.pt --mcts --mcts-sims 50
"""
from __future__ import annotations

import argparse
import base64
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from config import (
    DEVICE, MODEL_CFG, GRID_H, GRID_W,
    WAYPOINT_GRID_H, WAYPOINT_GRID_W,
    MAX_UNITS, MAP_W_PX, MAP_H_PX,
)
from env.game_state import GameState, Unit, Team, TerrainGrid
from env.action_space import ActionBatch
from env.simulator import LoBSimulator
from models.lob_net import LoBNet


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------

class UnitData(BaseModel):
    uid:        int
    x:          float           # normalised [0, 1]
    y:          float
    hp:         float = 100.0
    org:        float = 100.0
    unit_type:  str   = "line_infantry"
    is_routing: bool  = False
    angle:      float = 0.0

class GameStateRequest(BaseModel):
    own_units:   list[UnitData]
    enemy_units: list[UnitData]
    turn:        int   = 0
    vp_own:      float = 0.0
    vp_enemy:    float = 0.0
    source:      str   = "js"
    # Canvas fallback: base64 JPEG
    imageDataUrl: Optional[str] = None

class OrderResponse(BaseModel):
    uid:        int
    unit_x:     float           # normalised canvas position (for clicking)
    unit_y:     float
    order_type: int             # 0=move 1=seek 2=shoot 3=fire_adv 4=fallback
    order_name: str
    waypoint_x: Optional[float] = None
    waypoint_y: Optional[float] = None
    target_x:   Optional[float] = None
    target_y:   Optional[float] = None
    target_uid: Optional[int]   = None

class PredictResponse(BaseModel):
    orders: list[OrderResponse]
    value:  float               # estimated win probability


# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

app = FastAPI(title="LoBNet Inference Server")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],        # extension is on the game's origin
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)

# Globals filled on startup
_model:  Optional[LoBNet]      = None
_mcts:   Optional[object]      = None
_device: torch.device          = DEVICE
_temperature: float            = 0.1
_checkpoint: str               = "checkpoints/ppo_final.pt"


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health")
def health():
    return {
        "status": "ok",
        "model":  "LoBNet",
        "params": f"{_model.num_parameters:,}" if _model else "not loaded",
        "device": str(_device),
        "mcts":   _mcts is not None,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: GameStateRequest):
    assert _model is not None, "Model not loaded"

    # ── Canvas fallback: use CV pipeline ──────────────────────────────── #
    if req.source == "canvas" and req.imageDataUrl:
        req = _extract_state_from_canvas(req)

    # ── Build GameState ───────────────────────────────────────────────── #
    units: list[Unit] = []
    for d in req.own_units[:MAX_UNITS]:
        units.append(Unit(uid=d.uid, team=Team.BLUE, unit_type=d.unit_type,
                          x=d.x, y=d.y, hp=d.hp, org=d.org,
                          angle=d.angle, is_routing=d.is_routing))
    for d in req.enemy_units[:MAX_UNITS]:
        units.append(Unit(uid=MAX_UNITS + d.uid, team=Team.RED, unit_type=d.unit_type,
                          x=d.x, y=d.y, hp=d.hp, org=d.org,
                          angle=d.angle, is_routing=d.is_routing))

    state = GameState(
        turn=req.turn, units=units, perspective=Team.BLUE,
        vp_blue=req.vp_own, vp_red=req.vp_enemy,
    )
    tensors = state.to_tensors()
    uids    = [u.uid for u in state.units_for(Team.BLUE)]

    if not uids:
        return PredictResponse(orders=[], value=0.0)

    # ── Model inference ───────────────────────────────────────────────── #
    if _mcts is not None:
        blue_pol, _, val = _mcts.search(state, n_simulations=_mcts.cfg_sims)
        action = _mcts.sample_action(blue_pol, uids, _temperature)
        value  = float(val)
    else:
        action = _model.act(tensors, uids, _temperature, _device)
        # Get value estimate too
        batch  = {k: torch.from_numpy(v).unsqueeze(0).to(_device)
                  if isinstance(v, np.ndarray) else v.unsqueeze(0).to(_device)
                  for k, v in tensors.items()}
        _model.eval()
        with torch.no_grad():
            out = _model(batch)
        value = float(out.value.item())

    # ── Format orders for the extension ───────────────────────────────── #
    from config import ORDER_TYPES, POSITION_ORDERS, TARGET_ORDERS
    orders_out: list[OrderResponse] = []

    own_by_uid = {u.uid: u for u in state.units_for(Team.BLUE)}
    enemy_list = state.units_for(Team.RED)

    for order in action.orders:
        unit = own_by_uid.get(order.unit_uid)
        if unit is None:
            continue

        order_name = ORDER_TYPES[order.order_type]
        resp = OrderResponse(
            uid        = order.unit_uid,
            unit_x     = unit.x,
            unit_y     = unit.y,
            order_type = order.order_type,
            order_name = order_name,
        )

        if order_name in POSITION_ORDERS and order.waypoints:
            col, row  = order.waypoints[0]
            resp.waypoint_x = col / max(WAYPOINT_GRID_W - 1, 1)
            resp.waypoint_y = row / max(WAYPOINT_GRID_H - 1, 1)

        elif order_name in TARGET_ORDERS and order.target_idx is not None:
            if order.target_idx < len(enemy_list):
                enemy = enemy_list[order.target_idx]
                resp.target_x   = enemy.x
                resp.target_y   = enemy.y
                resp.target_uid = enemy.uid - MAX_UNITS

        orders_out.append(resp)

    return PredictResponse(orders=orders_out, value=value)


# ---------------------------------------------------------------------------
# Canvas fallback
# ---------------------------------------------------------------------------

def _extract_state_from_canvas(req: GameStateRequest) -> GameStateRequest:
    """Decode base64 canvas image and run the CV pipeline on it."""
    import cv2
    from data_collection.parse_game_state import detect_viewport, detect_units

    header, b64 = req.imageDataUrl.split(",", 1)
    img_bytes = base64.b64decode(b64)
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)

    vp   = detect_viewport(frame)
    dets = detect_units(frame, vp)

    own_units   = []
    enemy_units = []
    for i, d in enumerate(dets):
        ud = UnitData(uid=i, x=d.cx, y=d.cy,
                      hp=d.hp * 100, org=d.org * 100,
                      unit_type="line_infantry")
        from env.game_state import Team as T
        if d.team == T.BLUE:
            own_units.append(ud)
        else:
            enemy_units.append(ud)

    return GameStateRequest(
        own_units=own_units, enemy_units=enemy_units,
        turn=req.turn, source="canvas_parsed",
    )


# ---------------------------------------------------------------------------
# Startup / CLI
# ---------------------------------------------------------------------------

def load_model(checkpoint: str, device: torch.device, mcts_sims: int = 0):
    global _model, _mcts, _device

    ckpt_path = Path(checkpoint)
    if not ckpt_path.exists():
        print(f"ERROR: checkpoint not found: {ckpt_path}")
        sys.exit(1)

    print(f"[SERVER] Loading {ckpt_path} on {device}…")
    _model = LoBNet(MODEL_CFG).to(device)
    _model.load_state_dict(torch.load(ckpt_path, map_location=device)["model_state"])
    _model.eval()
    _device = device
    print(f"[SERVER] Model ready — {_model.num_parameters:,} params")

    if mcts_sims > 0:
        from training.mcts import MCTS
        sim  = LoBSimulator(max_turns=80)
        mcts = MCTS(model=_model, simulator=sim, device=device)
        mcts.cfg_sims = mcts_sims   # store for use in /predict
        _mcts = mcts
        print(f"[SERVER] MCTS enabled ({mcts_sims} sims/turn)")


def main():
    parser = argparse.ArgumentParser(description="LoBNet Inference Server")
    parser.add_argument("--checkpoint", default="checkpoints/ppo_final.pt")
    parser.add_argument("--mcts",       action="store_true")
    parser.add_argument("--mcts-sims",  type=int, default=50)
    parser.add_argument("--temperature",type=float, default=0.1)
    parser.add_argument("--host",       default="127.0.0.1")
    parser.add_argument("--port",       type=int, default=5001)
    parser.add_argument("--device",     default=None)
    args = parser.parse_args()

    global _temperature
    _temperature = args.temperature

    device = torch.device(args.device) if args.device else DEVICE
    load_model(args.checkpoint, device, mcts_sims=args.mcts_sims if args.mcts else 0)

    print(f"[SERVER] Listening on http://{args.host}:{args.port}")
    print(f"[SERVER] Load the Chrome extension and open linesofbattle.net")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
