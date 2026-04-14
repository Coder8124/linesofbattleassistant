"""
evaluate.py — Evaluate a trained LoBNet checkpoint.

Runs a tournament of self-play games between:
  • Model vs Random
  • Model vs Model (different seeds → measures consistency)
  • Model (no MCTS) vs Model (with MCTS)

Reports win-rate, average game length, and average reward.

Usage:
    python evaluate.py --checkpoint checkpoints/ppo_final.pt
    python evaluate.py --checkpoint checkpoints/ppo_final.pt --mcts --n-games 50
"""
from __future__ import annotations

import argparse
import random
from collections import defaultdict
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from config import DEVICE, MODEL_CFG, TRAIN_CFG
from env.game_state import GameState, Team
from env.action_space import ActionBatch, random_action
from env.simulator import LoBSimulator
from models.lob_net import LoBNet
from training.mcts import MCTS


# ---------------------------------------------------------------------------
# Agent wrappers
# ---------------------------------------------------------------------------

def model_agent(
    model: LoBNet,
    device: torch.device,
    temperature: float = 0.1,
) -> Callable[[GameState], ActionBatch]:
    """Returns an agent function that uses the model's policy (no MCTS)."""
    def act(state: GameState) -> ActionBatch:
        tensors = state.to_tensors()
        units   = state.units_for(state.perspective)
        uids    = [u.uid for u in units]
        return model.act(tensors, uids, temperature=temperature, device=device)
    return act


def mcts_agent(
    model:          LoBNet,
    device:         torch.device,
    n_simulations:  int = 50,
    temperature:    float = 0.1,
) -> Callable[[GameState], ActionBatch]:
    """Returns an agent function that uses MCTS + neural network."""
    sim  = LoBSimulator(max_turns=80)
    mcts = MCTS(model=model, simulator=sim, device=device)

    def act(state: GameState) -> ActionBatch:
        blue_pol, red_pol, _ = mcts.search(state, n_simulations=n_simulations)
        units = state.units_for(state.perspective)
        uids  = [u.uid for u in units]
        pol   = blue_pol if state.perspective == Team.BLUE else red_pol
        if not pol:
            return random_action(uids, len(state.enemies_of(state.perspective)))
        return mcts.sample_action(pol, uids, temperature=temperature)
    return act


def random_agent() -> Callable[[GameState], ActionBatch]:
    """Returns a uniformly random agent."""
    def act(state: GameState) -> ActionBatch:
        units   = state.units_for(state.perspective)
        uids    = [u.uid for u in units]
        n_enemy = len(state.enemies_of(state.perspective))
        return random_action(uids, n_enemy)
    return act


# ---------------------------------------------------------------------------
# Tournament runner
# ---------------------------------------------------------------------------

def run_tournament(
    blue_agent:  Callable[[GameState], ActionBatch],
    red_agent:   Callable[[GameState], ActionBatch],
    n_games:     int = 20,
    n_per_team:  int = 6,
    max_turns:   int = 80,
    seed:        int = 0,
) -> dict[str, float]:
    """
    Run `n_games` episodes between two agents.
    Returns aggregated statistics.
    """
    sim = LoBSimulator(max_turns=max_turns)
    rng = np.random.default_rng(seed)

    blue_wins = 0
    red_wins  = 0
    draws     = 0
    game_lens: list[int] = []

    for g in range(n_games):
        state = sim.random_initial_state(n_per_team=n_per_team, map_seed=int(rng.integers(0, 2**32)))

        while not state.is_terminal:
            blue_s = state.clone(); blue_s.perspective = Team.BLUE
            red_s  = state.clone(); red_s.perspective  = Team.RED

            blue_action = blue_agent(blue_s)
            red_action  = red_agent(red_s)
            state = sim.step(state, blue_action, red_action)

        outcome = state.outcome_for(Team.BLUE)
        if outcome > 0:
            blue_wins += 1
        elif outcome < 0:
            red_wins  += 1
        else:
            draws += 1

        game_lens.append(state.turn)

        if (g + 1) % max(1, n_games // 5) == 0:
            print(f"  Game {g+1}/{n_games}: "
                  f"Blue {blue_wins} / Draw {draws} / Red {red_wins}")

    total = max(n_games, 1)
    return {
        "blue_win_rate": blue_wins / total,
        "red_win_rate":  red_wins  / total,
        "draw_rate":     draws     / total,
        "avg_game_len":  float(np.mean(game_lens)),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate LoBNet checkpoint")
    p.add_argument("--checkpoint", required=True, help="Path to .pt checkpoint")
    p.add_argument("--n-games",    type=int, default=20)
    p.add_argument("--n-per-team", type=int, default=6)
    p.add_argument("--max-turns",  type=int, default=80)
    p.add_argument("--mcts",       action="store_true",
                   help="Run Model-w/-MCTS vs Model-no-MCTS comparison")
    p.add_argument("--mcts-sims",  type=int, default=50,
                   help="MCTS simulations per move (used when --mcts is set)")
    p.add_argument("--device",     default=None)
    p.add_argument("--seed",       type=int, default=42)
    return p.parse_args()


def main() -> None:
    args   = parse_args()
    device = torch.device(args.device) if args.device else DEVICE
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)

    # Load model
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        print(f"ERROR: checkpoint not found: {ckpt_path}")
        return

    model = LoBNet(MODEL_CFG).to(device)
    ckpt  = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"Loaded checkpoint: {ckpt_path}  ({model.num_parameters:,} params)")

    kwargs = dict(n_games=args.n_games, n_per_team=args.n_per_team,
                  max_turns=args.max_turns, seed=args.seed)

    # ── Model vs Random ──────────────────────────────────────────────── #
    print("\n[EVAL] Model (Blue) vs Random (Red)")
    stats = run_tournament(
        blue_agent = model_agent(model, device),
        red_agent  = random_agent(),
        **kwargs,
    )
    _print_stats(stats)

    # ── Model vs Model ───────────────────────────────────────────────── #
    print("\n[EVAL] Model (Blue) vs Model (Red) — different random seeds")
    stats = run_tournament(
        blue_agent = model_agent(model, device, temperature=0.5),
        red_agent  = model_agent(model, device, temperature=0.5),
        **kwargs,
    )
    _print_stats(stats)

    # ── MCTS vs Model ─────────────────────────────────────────────────── #
    if args.mcts:
        print(f"\n[EVAL] Model+MCTS({args.mcts_sims} sims) (Blue) vs Model (Red)")
        stats = run_tournament(
            blue_agent = mcts_agent(model, device, n_simulations=args.mcts_sims),
            red_agent  = model_agent(model, device),
            **kwargs,
        )
        _print_stats(stats)


def _print_stats(stats: dict[str, float]) -> None:
    print(
        f"  Blue win {stats['blue_win_rate']:.1%}  |  "
        f"Draw {stats['draw_rate']:.1%}  |  "
        f"Red win {stats['red_win_rate']:.1%}  |  "
        f"Avg length {stats['avg_game_len']:.1f} turns"
    )


if __name__ == "__main__":
    main()
