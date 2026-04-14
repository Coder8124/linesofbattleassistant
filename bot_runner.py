"""
bot_runner.py — Drive linesofbattle.net using a trained LoBNet checkpoint.

How it works
────────────
1. Opens linesofbattle.net in a visible Chromium window (you log in / start
   a match manually — the bot takes over once you call bot.run()).
2. Each planning phase the bot:
     a. Screenshots the game canvas.
     b. Detects units + terrain via our CV pipeline.
     c. Runs the model (optionally with MCTS) to pick orders.
     d. Executes orders by simulating mouse clicks on the canvas.
3. Waits for the turn to resolve, then repeats.

Usage
─────
    # After training completes:
    python3 bot_runner.py --checkpoint checkpoints/ppo_final.pt

    # With MCTS for stronger play (slower):
    python3 bot_runner.py --checkpoint checkpoints/ppo_final.pt --mcts --mcts-sims 50

    # Advisor mode — prints moves but doesn't click (you execute manually):
    python3 bot_runner.py --checkpoint checkpoints/ppo_final.pt --advisor

Controls while running
──────────────────────
    Press Ctrl+C to stop the bot at any time.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch

from config import DEVICE, MODEL_CFG, TRAIN_CFG, GRID_W, GRID_H
from env.game_state import GameState, Unit, Team
from env.action_space import ActionBatch, UnitOrder
from env.simulator import LoBSimulator
from data_collection.parse_game_state import (
    detect_viewport, detect_units, extract_terrain, DetectedUnit,
)
from models.lob_net import LoBNet


# ---------------------------------------------------------------------------
# Constants — tune these once you have a real game screenshot to inspect
# ---------------------------------------------------------------------------

GAME_URL = "https://linesofbattle.net/"

# How long (seconds) to wait between checking if the planning phase started
POLL_INTERVAL = 1.5

# Pixel colour of the "planning phase active" UI indicator.
# You'll need to calibrate this by inspecting an actual screenshot.
# Currently set to a placeholder — see calibrate_ui() below.
PLANNING_INDICATOR_REGION = (10, 10, 200, 40)   # (x1, y1, x2, y2) in viewport px
PLANNING_INDICATOR_COLOR  = np.array([220, 180, 60], dtype=np.uint8)  # approx gold/yellow
PLANNING_COLOR_TOLERANCE  = 40

# Which team the bot plays as
BOT_TEAM = Team.BLUE

# Pixel offset from unit centre to click when selecting a unit
UNIT_CLICK_OFFSET = (0, 0)

# Order key shortcuts matching the game's keyboard bindings
ORDER_KEYS = {
    0: "1",   # Move
    1: "2",   # Seek
    2: "3",   # Shoot
    3: "4",   # Fire and Advance
    4: "5",   # Fallback
}


# ---------------------------------------------------------------------------
# Screenshot helper
# ---------------------------------------------------------------------------

def screenshot_canvas(page) -> np.ndarray:
    """Take a full-page screenshot and return as BGR numpy array."""
    png_bytes = page.screenshot(full_page=False)
    arr = np.frombuffer(png_bytes, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


# ---------------------------------------------------------------------------
# UI state detection
# ---------------------------------------------------------------------------

def is_planning_phase(frame_bgr: np.ndarray) -> bool:
    """
    Heuristic: detect whether the game is in the order-input (planning) phase.

    The game shows a distinct UI element during planning — a timer bar or
    button. This function checks for it by colour.

    !! CALIBRATE THIS after inspecting an actual game screenshot !!
    Run:  python3 bot_runner.py --calibrate
    """
    x1, y1, x2, y2 = PLANNING_INDICATOR_REGION
    roi = frame_bgr[y1:y2, x1:x2]
    if roi.size == 0:
        return False
    mean_bgr = roi.mean(axis=(0, 1))
    mean_rgb = mean_bgr[::-1]
    diff = np.abs(mean_rgb.astype(float) - PLANNING_INDICATOR_COLOR.astype(float))
    return bool(diff.max() < PLANNING_COLOR_TOLERANCE)


# ---------------------------------------------------------------------------
# Action execution — translates model output into mouse clicks
# ---------------------------------------------------------------------------

class ActionExecutor:
    """Translates an ActionBatch into Playwright mouse/keyboard events."""

    def __init__(self, page, vp: tuple[int, int, int, int]):
        self.page = page
        self.vp   = vp   # (x1, y1, x2, y2) viewport in page coords

    def vp_norm_to_page(self, nx: float, ny: float) -> tuple[int, int]:
        """Convert normalised viewport coords → page pixel coords."""
        vx1, vy1, vx2, vy2 = self.vp
        px = int(vx1 + nx * (vx2 - vx1))
        py = int(vy1 + ny * (vy2 - vy1))
        return px, py

    def execute(
        self,
        action:      ActionBatch,
        own_units:   list[DetectedUnit],
        enemy_units: list[DetectedUnit],
        advisor:     bool = False,
    ) -> None:
        """
        Execute or print each order.

        For position-based orders (Move, Fallback, Fire+Advance):
            1. Click the unit to select it.
            2. Press the order hotkey.
            3. Click the first waypoint on the map.

        For target-based orders (Seek, Shoot):
            1. Click the unit to select it.
            2. Press the order hotkey.
            3. Click the target enemy unit.
        """
        from config import ORDER_TYPES, WAYPOINT_GRID_W, WAYPOINT_GRID_H

        for order in action.orders:
            slot = order.unit_uid
            if slot >= len(own_units):
                continue

            unit       = own_units[slot]
            order_name = ORDER_TYPES[order.order_type]
            hotkey     = ORDER_KEYS[order.order_type]

            # Unit centre in page coords
            ux, uy = self.vp_norm_to_page(unit.cx, unit.cy)

            if advisor:
                self._print_order(slot, order_name, order, own_units, enemy_units)
                continue

            # 1. Select unit
            self.page.mouse.click(ux, uy)
            time.sleep(0.15)

            # 2. Press order hotkey
            self.page.keyboard.press(hotkey)
            time.sleep(0.10)

            # 3. Execute target
            if order_name in ("move", "fire_and_advance", "fallback"):
                if order.waypoints:
                    col, row = order.waypoints[0]
                    # Waypoint grid is at 1/8 resolution; convert back to norm coords
                    nx = col / max(WAYPOINT_GRID_W - 1, 1)
                    ny = row / max(WAYPOINT_GRID_H - 1, 1)
                    wx, wy = self.vp_norm_to_page(nx, ny)
                    self.page.mouse.click(wx, wy)
                    time.sleep(0.10)

            elif order_name in ("seek", "shoot"):
                if order.target_idx is not None and order.target_idx < len(enemy_units):
                    enemy = enemy_units[order.target_idx]
                    ex, ey = self.vp_norm_to_page(enemy.cx, enemy.cy)
                    self.page.mouse.click(ex, ey)
                    time.sleep(0.10)

            time.sleep(0.05)

    @staticmethod
    def _print_order(
        slot: int, order_name: str, order: UnitOrder,
        own_units: list[DetectedUnit], enemy_units: list[DetectedUnit],
    ) -> None:
        from config import WAYPOINT_GRID_W, WAYPOINT_GRID_H
        unit = own_units[slot]
        print(f"  Unit {slot} @ ({unit.cx:.2f},{unit.cy:.2f})  →  {order_name.upper()}", end="")
        if order.waypoints:
            col, row = order.waypoints[0]
            nx = col / max(WAYPOINT_GRID_W - 1, 1)
            ny = row / max(WAYPOINT_GRID_H - 1, 1)
            print(f"  to ({nx:.2f},{ny:.2f})", end="")
        if order.target_idx is not None and order.target_idx < len(enemy_units):
            e = enemy_units[order.target_idx]
            print(f"  →  enemy@({e.cx:.2f},{e.cy:.2f})", end="")
        print()


# ---------------------------------------------------------------------------
# Confirm orders (press Enter / click the confirm button)
# ---------------------------------------------------------------------------

def _save_debug_frame(
    frame_bgr: np.ndarray,
    vp: tuple[int, int, int, int],
    dets: list,
    turn: int,
) -> None:
    """Draw detected viewport and units onto the frame and save to disk."""
    out = frame_bgr.copy()
    vx1, vy1, vx2, vy2 = vp

    # Viewport rectangle
    cv2.rectangle(out, (vx1, vy1), (vx2, vy2), (0, 255, 255), 2)

    for d in dets:
        cx_px = int(vx1 + d.cx * (vx2 - vx1))
        cy_px = int(vy1 + d.cy * (vy2 - vy1))
        color = (255, 80, 0) if d.team and d.team.value == 0 else (0, 80, 255)  # blue / red
        cv2.circle(out, (cx_px, cy_px), 8, color, -1)
        cv2.putText(out, f"hp{d.hp:.0%} org{d.org:.0%}",
                    (cx_px + 10, cy_px), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

    # Planning indicator box
    x1, y1, x2, y2 = PLANNING_INDICATOR_REGION
    cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)

    path = f"debug_turn_{turn:03d}.png"
    cv2.imwrite(path, out)
    print(f"[BOT] Debug frame saved → {path}")


def confirm_orders(page) -> None:
    """Press Enter to submit all orders for the turn."""
    page.keyboard.press("Enter")
    time.sleep(0.2)


# ---------------------------------------------------------------------------
# Main bot loop
# ---------------------------------------------------------------------------

class LoBBot:
    def __init__(
        self,
        checkpoint: str,
        device:     torch.device = DEVICE,
        use_mcts:   bool = False,
        mcts_sims:  int  = 50,
        temperature:float = 0.1,
        advisor:    bool = False,
    ):
        self.device      = device
        self.use_mcts    = use_mcts
        self.mcts_sims   = mcts_sims
        self.temperature = temperature
        self.advisor     = advisor

        # Load model
        print(f"[BOT] Loading model from {checkpoint} …")
        self.model = LoBNet(MODEL_CFG).to(device)
        ckpt = torch.load(checkpoint, map_location=device)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()
        print(f"[BOT] Model loaded ({self.model.num_parameters:,} params)")

        # MCTS (optional)
        self.mcts = None
        if use_mcts:
            from training.mcts import MCTS
            sim = LoBSimulator(max_turns=80)
            self.mcts = MCTS(model=self.model, simulator=sim, device=device)
            print(f"[BOT] MCTS enabled ({mcts_sims} simulations/turn)")

        self.turn = 0

    # ------------------------------------------------------------------ #

    def run(self, page) -> None:
        """
        Main loop. Call after navigating to the game and starting a match.
        Blocks until Ctrl+C.
        """
        print("[BOT] Running — press Ctrl+C to stop.")
        print("[BOT] Polling every {:.1f}s for planning phase…".format(POLL_INTERVAL))
        poll = 0
        try:
            while True:
                frame = screenshot_canvas(page)
                planning = is_planning_phase(frame)

                # Debug: print colour reading every 5 polls
                if poll % 5 == 0:
                    x1, y1, x2, y2 = PLANNING_INDICATOR_REGION
                    roi = frame[y1:y2, x1:x2]
                    mean_rgb = roi.mean(axis=(0, 1))[::-1].astype(int)
                    vp = detect_viewport(frame)
                    dets = detect_units(frame, vp)
                    n_blue = sum(1 for d in dets if d.team == BOT_TEAM)
                    n_red  = sum(1 for d in dets if d.team != BOT_TEAM)
                    print(
                        f"[BOT] poll={poll:4d}  "
                        f"indicator_rgb={mean_rgb.tolist()}  "
                        f"planning={'YES' if planning else 'no '}  "
                        f"units=blue:{n_blue} red:{n_red}"
                    )

                if not planning:
                    time.sleep(POLL_INTERVAL)
                    poll += 1
                    continue

                print(f"\n[BOT] Turn {self.turn + 1} — planning phase detected")
                self._handle_turn(page, frame)
                self.turn += 1

                # Wait for resolution before checking again
                time.sleep(3.0)
                poll += 1

        except KeyboardInterrupt:
            print("\n[BOT] Stopped.")

    def _handle_turn(self, page, frame_bgr: np.ndarray, debug_vision: bool = False) -> None:
        # Detect viewport and units
        vp   = detect_viewport(frame_bgr)
        dets = detect_units(frame_bgr, vp)

        if debug_vision:
            _save_debug_frame(frame_bgr, vp, dets, self.turn)

        own_units   = [d for d in dets if d.team == BOT_TEAM]
        enemy_units = [d for d in dets if d.team != BOT_TEAM]

        if not own_units:
            print("[BOT] No own units detected — skipping turn")
            return

        print(f"[BOT] Detected {len(own_units)} own / {len(enemy_units)} enemy units")

        # Build game state
        terrain = extract_terrain(frame_bgr, vp)
        units = []
        for i, d in enumerate(own_units[:24]):
            units.append(Unit(uid=i, team=BOT_TEAM, unit_type="line_infantry",
                              x=d.cx, y=d.cy, hp=d.hp*100, org=d.org*100))
        for i, d in enumerate(enemy_units[:24]):
            units.append(Unit(uid=24+i, team=BOT_TEAM.opponent(),
                              unit_type="line_infantry",
                              x=d.cx, y=d.cy, hp=d.hp*100, org=d.org*100))

        state = GameState(units=units, terrain=terrain,
                          perspective=BOT_TEAM, turn=self.turn)
        tensors = state.to_tensors()
        uids    = list(range(len(own_units)))

        # Pick action
        if self.mcts and self.mcts is not None:
            blue_pol, _, _ = self.mcts.search(state, n_simulations=self.mcts_sims)
            action = self.mcts.sample_action(blue_pol, uids, self.temperature)
        else:
            action = self.model.act(tensors, uids, self.temperature, self.device)

        # Execute
        executor = ActionExecutor(page, vp)
        executor.execute(action, own_units, enemy_units, advisor=self.advisor)

        if not self.advisor:
            confirm_orders(page)
            print("[BOT] Orders submitted.")
        else:
            print("[BOT] Advisor mode — execute the above orders manually, then press Enter in game.")


# ---------------------------------------------------------------------------
# Calibration helper
# ---------------------------------------------------------------------------

def calibrate(page) -> None:
    """
    Screenshot the game and show the planning indicator region so you can
    tune PLANNING_INDICATOR_REGION and PLANNING_INDICATOR_COLOR.
    """
    print("[CALIBRATE] Taking screenshot …")
    frame = screenshot_canvas(page)
    cv2.imwrite("calibration_screenshot.png", frame)
    print("[CALIBRATE] Saved calibration_screenshot.png")

    x1, y1, x2, y2 = PLANNING_INDICATOR_REGION
    roi = frame[y1:y2, x1:x2]
    mean_bgr = roi.mean(axis=(0, 1))
    mean_rgb = mean_bgr[::-1]
    print(f"[CALIBRATE] Mean colour in indicator region: RGB = {mean_rgb.astype(int)}")
    print("[CALIBRATE] Update PLANNING_INDICATOR_COLOR in bot_runner.py with this value.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Lines of Battle Bot Runner")
    p.add_argument("--checkpoint", default="checkpoints/ppo_final.pt",
                   help="Path to trained model checkpoint")
    p.add_argument("--mcts",       action="store_true",
                   help="Use MCTS search on top of the policy")
    p.add_argument("--mcts-sims",  type=int, default=50)
    p.add_argument("--temperature",type=float, default=0.1,
                   help="Sampling temperature (lower = greedier)")
    p.add_argument("--advisor",    action="store_true",
                   help="Print moves instead of clicking (advisor mode)")
    p.add_argument("--calibrate",  action="store_true",
                   help="Screenshot the game for UI calibration and exit")
    p.add_argument("--debug-vision", action="store_true",
                   help="Save annotated screenshots showing what the bot sees each turn")
    p.add_argument("--headless",   action="store_true",
                   help="Run browser in headless mode (no window)")
    p.add_argument("--device",     default=None)
    return p.parse_args()


def main() -> None:
    args   = parse_args()
    device = torch.device(args.device) if args.device else DEVICE

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        print(f"ERROR: checkpoint not found: {ckpt_path}")
        print("  Training still in progress? Check: tail -f training.log")
        sys.exit(1)

    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=args.headless, slow_mo=80)
        context = browser.new_context(viewport={"width": 1920, "height": 1080})
        page    = context.new_page()

        print(f"[BOT] Opening {GAME_URL} …")
        page.goto(GAME_URL, wait_until="networkidle")
        print("[BOT] Page loaded.")

        if args.calibrate:
            calibrate(page)
            browser.close()
            return

        print("[BOT] Log in and start a match in the browser window,")
        print("      then press Enter here when the game is in progress.")
        input()

        bot = LoBBot(
            checkpoint  = args.checkpoint,
            device      = device,
            use_mcts    = args.mcts,
            mcts_sims   = args.mcts_sims,
            temperature = args.temperature,
            advisor     = args.advisor,
        )
        bot.run(page)
        browser.close()


if __name__ == "__main__":
    main()
