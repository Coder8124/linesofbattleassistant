"""
training/mcts.py — Monte Carlo Tree Search for simultaneous-turn games.

Simultaneous MCTS (also called "double-oracle MCTS" or "decoupled UCT"):
  • At each node, both players independently choose actions from their
    own policy distributions.
  • The tree stores Q-values for *joint* (blue_action, red_action) pairs,
    but the UCB selection is done independently per player to keep the
    branching factor manageable.
  • After `n_simulations` rollouts, the empirical visit-count distribution
    is used as the improved policy target (as in AlphaZero).

Reference: Lanctot et al., "Monte Carlo Tree Search for Simultaneous Move
           Games" (2013), adapted for deep-learning policy priors.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Optional

import numpy as np
import torch

from config import MAX_UNITS, NUM_ORDERS, GRID_H, GRID_W, MAX_WAYPOINTS, TRAIN_CFG
from env.game_state import GameState, Team
from env.action_space import ActionBatch, UnitOrder, random_action, decode_action
from env.simulator import LoBSimulator
from models.lob_net import LoBNet


# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------

# An "action key" is a compact hashable representation of a full ActionBatch.
# We convert it to a tuple of (order_type, waypoint_cell, target_idx) per unit.
ActionKey = tuple


def _action_to_key(action: ActionBatch, grid_w: int = GRID_W) -> ActionKey:
    items = []
    for o in action.orders:
        wp = tuple(c * grid_w + r for c, r in o.waypoints) if o.waypoints else ()
        items.append((o.order_type, wp, o.target_idx))
    return tuple(items)


# ---------------------------------------------------------------------------
# MCTS Node
# ---------------------------------------------------------------------------

class MCTSNode:
    """
    Represents a game state in the search tree.

    Children are indexed by (blue_action_key, red_action_key).
    Each player maintains independent visit counts and Q-values over their
    own action marginals (decoupled UCT).
    """

    def __init__(
        self,
        state:        GameState,
        parent:       Optional["MCTSNode"] = None,
        parent_keys:  Optional[tuple[ActionKey, ActionKey]] = None,
    ):
        self.state       = state
        self.parent      = parent
        self.parent_keys = parent_keys  # (blue_key, red_key) that led here

        # Children: joint action key → MCTSNode
        self.children: dict[tuple[ActionKey, ActionKey], MCTSNode] = {}

        # Per-player marginal statistics (for decoupled UCT)
        # blue_Q[action_key] = mean return for blue
        # blue_N[action_key] = visit count
        self.blue_Q: dict[ActionKey, float] = defaultdict(float)
        self.blue_N: dict[ActionKey, int]   = defaultdict(int)
        self.red_Q:  dict[ActionKey, float] = defaultdict(float)
        self.red_N:  dict[ActionKey, int]   = defaultdict(int)

        # Node-level visit count
        self.N: int   = 0
        self.W: float = 0.0  # total value for blue (from node's perspective)

        # Prior probabilities from neural network (set during expansion)
        self.blue_prior: Optional[dict[ActionKey, float]] = None
        self.red_prior:  Optional[dict[ActionKey, float]] = None

        self.is_expanded  = False
        self.is_terminal  = state.is_terminal

    @property
    def Q(self) -> float:
        return self.W / max(self.N, 1)


# ---------------------------------------------------------------------------
# MCTS
# ---------------------------------------------------------------------------

class MCTS:
    """
    Runs N simulations from the root state and returns improved policy targets.

    Usage:
        mcts = MCTS(model, simulator)
        blue_policy, red_policy, value = mcts.search(state, n_simulations=200)
        blue_action = mcts.sample_action(blue_policy, blue_unit_uids, temperature=1.0)
    """

    def __init__(
        self,
        model:     LoBNet,
        simulator: LoBSimulator,
        c_puct:    float = TRAIN_CFG.mcts_c_puct,
        device:    torch.device = torch.device("cpu"),
    ):
        self.model     = model
        self.sim       = simulator
        self.c_puct    = c_puct
        self.device    = device

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def search(
        self,
        root_state:    GameState,
        n_simulations: int = TRAIN_CFG.mcts_simulations,
        n_action_samples: int = 8,   # candidate actions sampled per player per node
    ) -> tuple[dict[ActionKey, float], dict[ActionKey, float], float]:
        """
        Run MCTS from root_state.

        Returns:
            blue_policy : normalised visit-count distribution over ActionKeys
            red_policy  : same for red
            value       : estimated value of the root for blue
        """
        root = MCTSNode(root_state)
        self._expand(root, n_action_samples)

        for _ in range(n_simulations):
            self._simulate(root, n_action_samples)

        blue_policy = self._get_policy(root, Team.BLUE)
        red_policy  = self._get_policy(root, Team.RED)
        return blue_policy, red_policy, root.Q

    def sample_action(
        self,
        policy:      dict[ActionKey, float],
        unit_uids:   list[int],
        temperature: float = 1.0,
    ) -> ActionBatch:
        """Sample an action from the MCTS policy distribution."""
        keys  = list(policy.keys())
        probs = np.array([policy[k] for k in keys], dtype=np.float64)
        if temperature != 1.0:
            probs = probs ** (1.0 / max(temperature, 1e-8))
        probs /= probs.sum()
        chosen_key = keys[np.random.choice(len(keys), p=probs)]
        return _key_to_action(chosen_key, unit_uids)

    # ------------------------------------------------------------------ #
    # Tree operations
    # ------------------------------------------------------------------ #

    def _simulate(self, node: MCTSNode, n_samples: int) -> float:
        """One MCTS simulation: select → expand → evaluate → backup."""
        if node.is_terminal:
            return node.state.outcome_for(Team.BLUE)

        if not node.is_expanded:
            self._expand(node, n_samples)
            value = self._evaluate(node.state)
            node.W += value
            node.N += 1
            return value

        # ── Select joint action ───────────────────────────────────────── #
        blue_key = self._ucb_select(node, Team.BLUE)
        red_key  = self._ucb_select(node, Team.RED)
        joint    = (blue_key, red_key)

        if joint not in node.children:
            # Create child state by stepping the simulator
            blue_action = _key_to_action(blue_key, [u.uid for u in node.state.units_for(Team.BLUE)])
            red_action  = _key_to_action(red_key,  [u.uid for u in node.state.units_for(Team.RED)])
            next_state  = self.sim.step(node.state, blue_action, red_action)
            child = MCTSNode(next_state, parent=node, parent_keys=joint)
            node.children[joint] = child
        else:
            child = node.children[joint]

        value = self._simulate(child, n_samples)

        # ── Backup ────────────────────────────────────────────────────── #
        node.N += 1
        node.W += value
        node.blue_N[blue_key] += 1
        node.blue_Q[blue_key] += (value - node.blue_Q[blue_key]) / node.blue_N[blue_key]
        node.red_N[red_key]   += 1
        node.red_Q[red_key]   += (-value - node.red_Q[red_key]) / node.red_N[red_key]

        return value

    def _ucb_select(self, node: MCTSNode, team: Team) -> ActionKey:
        """Decoupled UCB1 selection for one player."""
        Q_map = node.blue_Q if team == Team.BLUE else node.red_Q
        N_map = node.blue_N if team == Team.BLUE else node.red_N
        prior = node.blue_prior if team == Team.BLUE else node.red_prior

        sqrt_N = math.sqrt(max(node.N, 1))
        best_key, best_score = None, -1e9

        for key in (prior or Q_map):
            q    = Q_map[key]
            n    = N_map.get(key, 0)
            p    = (prior or {}).get(key, 1.0 / max(len(prior or Q_map), 1))
            ucb  = q + self.c_puct * p * sqrt_N / (1 + n)
            if ucb > best_score:
                best_score = ucb
                best_key   = key

        # Fallback: pick first key
        if best_key is None and prior:
            best_key = next(iter(prior))
        if best_key is None and Q_map:
            best_key = next(iter(Q_map))

        return best_key

    def _expand(self, node: MCTSNode, n_samples: int) -> None:
        """Generate candidate actions using the neural network prior."""
        if node.is_terminal:
            return

        node.blue_prior = self._sample_prior(node.state, Team.BLUE, n_samples)
        node.red_prior  = self._sample_prior(node.state, Team.RED,  n_samples)
        node.is_expanded = True

    def _sample_prior(
        self, state: GameState, team: Team, n_samples: int
    ) -> dict[ActionKey, float]:
        """
        Use the model to sample `n_samples` actions and compute softmax priors
        from their log probabilities.
        """
        s = state.clone()
        s.perspective = team
        tensors = s.to_tensors()

        units    = s.units_for(team)
        uids     = [u.uid for u in units]
        n_enemy  = len(s.enemies_of(team))

        # Move tensors to device
        inputs = {
            k: torch.from_numpy(v).unsqueeze(0).to(self.device)
            if isinstance(v, np.ndarray)
            else v.unsqueeze(0).to(self.device)
            for k, v in tensors.items()
        }

        self.model.eval()
        with torch.no_grad():
            out = self.model(inputs)

        order_np    = out.order_logits[0].cpu().float().numpy()
        waypoint_np = out.waypoint_logits[0].cpu().float().numpy()
        target_np   = out.target_logits[0].cpu().float().numpy()

        prior: dict[ActionKey, float] = {}
        log_probs: list[float] = []

        for _ in range(n_samples):
            action = decode_action(order_np, waypoint_np, target_np, uids, temperature=1.0)
            key    = _action_to_key(action)
            lp     = _approx_log_prob(order_np, action)
            prior[key] = lp
            log_probs.append(lp)

        # Softmax normalisation
        lp_arr = np.array(log_probs, dtype=np.float64)
        lp_arr -= lp_arr.max()
        probs   = np.exp(lp_arr)
        probs  /= probs.sum()

        keys = list(prior.keys())
        return {keys[i]: float(probs[i]) for i in range(len(keys))}

    def _evaluate(self, state: GameState) -> float:
        """Neural network value estimate for Blue."""
        s = state.clone()
        s.perspective = Team.BLUE
        tensors = s.to_tensors()
        inputs  = {
            k: torch.from_numpy(v).unsqueeze(0).to(self.device)
            if isinstance(v, np.ndarray) else v.unsqueeze(0).to(self.device)
            for k, v in tensors.items()
        }
        self.model.eval()
        with torch.no_grad():
            out = self.model(inputs)
        return float(out.value.item())

    def _get_policy(
        self, root: MCTSNode, team: Team
    ) -> dict[ActionKey, float]:
        """Convert visit counts to a normalised policy distribution."""
        N_map = root.blue_N if team == Team.BLUE else root.red_N
        if not N_map:
            return {}
        total = sum(N_map.values())
        return {k: v / total for k, v in N_map.items()}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _key_to_action(key: ActionKey, unit_uids: list[int]) -> ActionBatch:
    """Reconstruct an ActionBatch from a compact key tuple."""
    orders = []
    for i, (order_type, wp_tuple, target_idx) in enumerate(key):
        if i >= len(unit_uids):
            break
        uid = unit_uids[i]
        waypoints = []
        for cell in wp_tuple:
            row, col = divmod(cell, GRID_W)
            waypoints.append((col, row))
        orders.append(UnitOrder(
            unit_uid    = uid,
            order_type  = order_type,
            waypoints   = waypoints,
            target_idx  = target_idx,
        ))
    return ActionBatch(orders=orders)


def _approx_log_prob(order_logits: np.ndarray, action: ActionBatch) -> float:
    """Approximate log prob (order type only) for PUCT prior."""
    from scipy.special import log_softmax as sp_log_softmax
    lp = 0.0
    log_probs = sp_log_softmax(order_logits, axis=-1)
    for slot, order in enumerate(action.orders):
        if slot < log_probs.shape[0]:
            lp += log_probs[slot, order.order_type]
    return float(lp)
