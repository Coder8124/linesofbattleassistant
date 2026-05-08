"""
training/self_play.py — Phase-2 reinforcement learning via PPO + self-play.

Both BLUE and RED use the same LoBNet (parameter sharing). One copy of the
model plays against a periodically-frozen "opponent" copy so the policy
improves relative to itself rather than a fixed baseline.

PPO adapted for simultaneous-turn games:
  • "Advantage" is computed from the *own* team's value estimates.
  • Entropy bonus encourages exploration of the large action space.
  • The reward is sparse (+1 / -1 at game end) with optional shaped shaping.
"""
from __future__ import annotations

import copy
import random
from collections import deque
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LinearLR

from config import (
    DEVICE, MAX_UNITS, WAYPOINT_GRID_H, WAYPOINT_GRID_W,
    MAX_WAYPOINTS, NUM_ORDERS, TRAIN_CFG, TrainConfig,
)
from env.game_state import GameState, Team
from env.action_space import ActionBatch, random_action
from env.simulator import LoBSimulator
from models.lob_net import LoBNet, LoBNetOutput


# ---------------------------------------------------------------------------
# Rollout buffer
# ---------------------------------------------------------------------------

class RolloutBuffer:
    """
    Stores (state, action, log_prob, value, reward, done) tuples from
    self-play episodes, then computes GAE advantages for PPO.
    """

    def __init__(self, gamma: float = 0.99, lam: float = 0.95):
        self.gamma = gamma
        self.lam   = lam
        self._clear()

    def _clear(self):
        self.states:     list[dict]  = []
        self.actions:    list[dict]  = []   # encoded action tensors
        self.log_probs:  list[float] = []
        self.values:     list[float] = []
        self.rewards:    list[float] = []
        self.dones:      list[bool]  = []

    def add(
        self,
        state_tensors: dict,
        action_tensors: dict,
        log_prob: float,
        value: float,
        reward: float,
        done: bool,
    ):
        self.states.append(state_tensors)
        self.actions.append(action_tensors)
        self.log_probs.append(log_prob)
        self.values.append(value)
        self.rewards.append(reward)
        self.dones.append(done)

    def compute_advantages(self, last_value: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """GAE-λ advantages and discounted returns."""
        T = len(self.rewards)
        adv  = np.zeros(T, dtype=np.float32)
        ret  = np.zeros(T, dtype=np.float32)
        gae  = 0.0
        vals = self.values + [last_value]

        for t in reversed(range(T)):
            mask  = 0.0 if self.dones[t] else 1.0
            delta = self.rewards[t] + self.gamma * vals[t + 1] * mask - vals[t]
            gae   = delta + self.gamma * self.lam * mask * gae
            adv[t]= gae
            ret[t]= gae + vals[t]

        return adv, ret

    def get_batches(self, minibatch_size: int, device: torch.device):
        """Yield shuffled minibatches."""
        T = len(self.rewards)
        indices = np.random.permutation(T)
        for start in range(0, T, minibatch_size):
            idx = indices[start:start + minibatch_size]
            yield idx

    def clear(self):
        self._clear()

    def __len__(self):
        return len(self.rewards)


# ---------------------------------------------------------------------------
# PPO loss
# ---------------------------------------------------------------------------

def ppo_loss(
    out:         LoBNetOutput,
    old_log_probs: torch.Tensor,  # (B,)
    advantages:  torch.Tensor,    # (B,)
    returns:     torch.Tensor,    # (B,)
    action_tensors: dict[str, torch.Tensor],
    clip_eps:    float = 0.2,
    entropy_coef:float = 0.01,
    value_coef:  float = 0.5,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Clipped PPO loss for LoBNet's multi-head policy."""

    B = advantages.shape[0]
    device = advantages.device

    order_labels  = action_tensors["order_types"].to(device)   # (B, MAX_UNITS)
    target_labels = action_tensors["target_idx"].to(device)
    waypoint_xy   = action_tensors["waypoint_xy"].to(device)
    wp_mask       = action_tensors["waypoint_mask"].to(device)

    valid = (order_labels >= 0)

    # ── New log probs ─────────────────────────────────────────────────── #
    # Order log prob
    ol = out.order_logits                                        # (B, N, NUM_ORDERS)
    log_pol_order = F.log_softmax(ol.float(), dim=-1)
    new_lp_order = torch.zeros(B, device=device)
    if valid.any():
        lbl_clamp = order_labels.clamp(min=0)
        per_unit_lp = log_pol_order.gather(
            -1, lbl_clamp.unsqueeze(-1)
        ).squeeze(-1)                                           # (B, N)
        new_lp_order = (per_unit_lp * valid.float()).sum(-1)   # (B,)

    # Waypoint log prob — logits live at CNN-downsampled resolution
    wl = out.waypoint_logits                                    # (B, N, MAX_WP, WG_H*WG_W)
    log_pol_wp = F.log_softmax(wl.float(), dim=-1)
    # Cell-center round-trip: pairs with `(col + 0.5) / GRID_*` encoding.
    wp_col = (waypoint_xy[..., 0] * WAYPOINT_GRID_W).long().clamp(0, WAYPOINT_GRID_W - 1)
    wp_row = (waypoint_xy[..., 1] * WAYPOINT_GRID_H).long().clamp(0, WAYPOINT_GRID_H - 1)
    wp_cell = (wp_row * WAYPOINT_GRID_W + wp_col)              # (B, N, MAX_WP)
    wp_lp = log_pol_wp.gather(-1, wp_cell.unsqueeze(-1)).squeeze(-1)  # (B, N, MAX_WP)
    pos_mask = torch.isin(order_labels, torch.tensor([0, 3, 4], device=device))
    wp_lp_sum = (wp_lp * wp_mask.float() * pos_mask.unsqueeze(-1).float()).sum((-1, -2))
    new_lp_order = new_lp_order + wp_lp_sum

    # Target log prob
    tl = out.target_logits                                      # (B, N, N)
    log_pol_tgt = F.log_softmax(tl.float(), dim=-1)
    seek_shoot = torch.isin(order_labels, torch.tensor([1, 2], device=device))
    tgt_valid  = valid & seek_shoot & (target_labels >= 0)
    tgt_lp     = torch.zeros(B, MAX_UNITS, device=device)
    if tgt_valid.any():
        tgt_clamp = target_labels.clamp(min=0)
        tgt_lp_all = log_pol_tgt.gather(-1, tgt_clamp.unsqueeze(-1)).squeeze(-1)
        tgt_lp = tgt_lp_all * tgt_valid.float()
    new_lp = new_lp_order + tgt_lp.sum(-1)                     # (B,)

    # ── PPO clip ─────────────────────────────────────────────────────── #
    ratio = (new_lp - old_log_probs.to(device)).exp()
    surr1 = ratio * advantages
    surr2 = ratio.clamp(1 - clip_eps, 1 + clip_eps) * advantages
    policy_loss = -torch.min(surr1, surr2).mean()

    # ── Value loss ────────────────────────────────────────────────────── #
    value_pred = out.value.squeeze(-1)                           # (B,)
    value_loss = F.mse_loss(value_pred, returns.to(device))

    # ── Entropy bonus ─────────────────────────────────────────────────── #
    ent_order = -(F.softmax(ol.float(), dim=-1) * log_pol_order).sum(-1)
    entropy = ent_order[valid].mean() if valid.any() else torch.tensor(0.0, device=device)

    total = policy_loss + value_coef * value_loss - entropy_coef * entropy

    metrics = {
        "ppo/policy_loss": policy_loss.item(),
        "ppo/value_loss":  value_loss.item(),
        "ppo/entropy":     entropy.item(),
        "ppo/total":       total.item(),
    }
    return total, metrics


# ---------------------------------------------------------------------------
# Self-play trainer
# ---------------------------------------------------------------------------

class SelfPlayTrainer:
    """
    Runs self-play episodes, collects rollouts, updates the model with PPO.

    The "opponent" is a frozen snapshot of the model updated every
    `opponent_update_interval` PPO epochs to prevent catastrophic forgetting.
    """

    def __init__(
        self,
        model:          LoBNet,
        cfg:            TrainConfig = TRAIN_CFG,
        device:         torch.device = DEVICE,
        n_per_team:     int = 6,
        max_turns:      int = 80,
        opponent_update_interval: int = 10,
    ):
        self.model   = model.to(device)
        self.cfg     = cfg
        self.device  = device
        self.n_per_team = n_per_team

        self.sim = LoBSimulator(max_turns=max_turns)
        self.buffer = RolloutBuffer(gamma=cfg.ppo_gamma, lam=cfg.ppo_lam)

        # Frozen opponent
        self.opponent = copy.deepcopy(model).to(device)
        self.opponent.eval()
        self.opp_interval = opponent_update_interval

        self.optimizer = AdamW(
            model.parameters(), lr=cfg.ppo_lr, weight_decay=1e-5
        )
        self.scheduler = LinearLR(
            self.optimizer, start_factor=1.0, end_factor=0.1,
            total_iters=cfg.ppo_epochs,
        )

        self.ckpt_dir = Path(cfg.checkpoint_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

        try:
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(log_dir=str(self.ckpt_dir / "tb_ppo"))
        except ImportError:
            self.writer = None

        self.global_step = 0
        self.episode_rewards: deque = deque(maxlen=100)

    # ------------------------------------------------------------------ #
    # Main training loop
    # ------------------------------------------------------------------ #

    def train(self, start_epoch: int = 0) -> None:
        print(f"[PPO] Self-play training on {self.device}")

        for epoch in range(start_epoch, self.cfg.ppo_epochs):
            # ── Collect rollouts ──────────────────────────────────────── #
            self._collect_rollouts(self.cfg.ppo_steps_per_epoch)

            # ── PPO update ────────────────────────────────────────────── #
            adv, ret = self.buffer.compute_advantages()
            adv_t = torch.from_numpy(adv).to(self.device)
            ret_t = torch.from_numpy(ret).to(self.device)
            # Normalise advantages
            adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

            metrics = self._ppo_update(adv_t, ret_t)
            self.buffer.clear()
            self.scheduler.step()

            # ── Logging ───────────────────────────────────────────────── #
            if epoch % self.cfg.log_interval == 0:
                avg_rew = np.mean(self.episode_rewards) if self.episode_rewards else 0.0
                print(
                    f"[PPO] epoch {epoch:4d}  "
                    f"avg_reward={avg_rew:.3f}  "
                    f"policy_loss={metrics.get('ppo/policy_loss', 0):.4f}  "
                    f"value_loss={metrics.get('ppo/value_loss', 0):.4f}"
                )
                if self.writer:
                    for k, v in metrics.items():
                        self.writer.add_scalar(k, v, epoch)
                    self.writer.add_scalar("ppo/avg_reward", avg_rew, epoch)

            if epoch % self.cfg.save_interval == 0:
                self.save(epoch)

            # ── Update frozen opponent periodically ───────────────────── #
            if epoch % self.opp_interval == 0:
                self.opponent.load_state_dict(copy.deepcopy(self.model.state_dict()))
                self.opponent.eval()

        self.save("final")

    # ------------------------------------------------------------------ #
    # Rollout collection
    # ------------------------------------------------------------------ #

    def _collect_rollouts(self, n_steps: int) -> None:
        self.model.eval()
        steps = 0

        while steps < n_steps:
            state = self.sim.random_initial_state(n_per_team=self.n_per_team)
            episode_reward = 0.0

            while not state.is_terminal and steps < n_steps:
                # ── Blue action (learning agent) ─────────────────────── #
                blue_state = state.clone()
                blue_state.perspective = Team.BLUE
                blue_tensors = blue_state.to_tensors()

                blue_units = blue_state.units_for(Team.BLUE)
                blue_uids  = [u.uid for u in blue_units]

                blue_inputs = self._numpy_to_tensor_batch(blue_tensors)

                with torch.no_grad():
                    out = self.model(blue_inputs)

                blue_action = self.model.act(blue_tensors, blue_uids, temperature=1.0, device=self.device)

                # Log prob of the chosen action (approximate: order type only for efficiency)
                lp = self._log_prob_approx(out, blue_action, blue_uids)
                val = out.value.item()

                # Encode action tensors for storage
                action_tensors = blue_action.to_tensors(len(blue_uids))

                # ── Red action (frozen opponent) ──────────────────────── #
                red_state = state.clone()
                red_state.perspective = Team.RED
                red_tensors = red_state.to_tensors()
                red_units   = red_state.units_for(Team.RED)
                red_uids    = [u.uid for u in red_units]

                with torch.no_grad():
                    red_action = self.opponent.act(red_tensors, red_uids, temperature=1.0, device=self.device)

                # ── Simulate step ─────────────────────────────────────── #
                next_state = self.sim.step(state, blue_action, red_action)

                # Shaped reward: +org damage dealt - org damage received (scaled)
                reward = _shaped_reward(state, next_state, Team.BLUE)
                done = next_state.is_terminal
                if done:
                    outcome = next_state.outcome_for(Team.BLUE)
                    reward += outcome    # sparse terminal reward
                    episode_reward += outcome

                # Store transition (state tensors only — no object refs)
                self.buffer.add(
                    state_tensors  = {k: v.copy() if isinstance(v, np.ndarray) else v
                                      for k, v in blue_tensors.items()},
                    action_tensors = {k: v.copy() for k, v in action_tensors.items()},
                    log_prob       = lp,
                    value          = val,
                    reward         = reward,
                    done           = done,
                )

                state = next_state
                steps += 1

            self.episode_rewards.append(episode_reward)

        self.model.train()

    # ------------------------------------------------------------------ #
    # PPO update
    # ------------------------------------------------------------------ #

    def _ppo_update(
        self, advantages: torch.Tensor, returns: torch.Tensor
    ) -> dict[str, float]:
        T = len(self.buffer)
        old_log_probs = torch.tensor(self.buffer.log_probs, dtype=torch.float32)

        agg: dict[str, float] = {}
        n_updates = 0

        for _ in range(self.cfg.ppo_update_iters):
            for idx in self.buffer.get_batches(self.cfg.ppo_minibatch, self.device):
                # Build batch
                inputs  = self._stack_state_batch([self.buffer.states[i]  for i in idx])
                actions = self._stack_action_batch([self.buffer.actions[i] for i in idx])

                out = self.model(inputs)
                loss, metrics = ppo_loss(
                    out,
                    old_log_probs[idx],
                    advantages[idx],
                    returns[idx],
                    actions,
                    clip_eps     = self.cfg.ppo_clip_eps,
                    entropy_coef = self.cfg.ppo_entropy_coef,
                    value_coef   = self.cfg.ppo_value_coef,
                )

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.ppo_grad_clip)
                self.optimizer.step()

                for k, v in metrics.items():
                    agg[k] = agg.get(k, 0.0) + v
                n_updates += 1
                self.global_step += 1

        return {k: v / max(n_updates, 1) for k, v in agg.items()}

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #

    def _numpy_to_tensor_batch(self, d: dict) -> dict[str, torch.Tensor]:
        out = {}
        for k, v in d.items():
            if isinstance(v, np.ndarray):
                t = torch.from_numpy(v).unsqueeze(0).to(self.device)
            elif isinstance(v, torch.Tensor):
                t = v.unsqueeze(0).to(self.device)
            else:
                t = torch.tensor(v).unsqueeze(0).to(self.device)
            out[k] = t
        return out

    def _stack_state_batch(self, states: list[dict]) -> dict[str, torch.Tensor]:
        keys = states[0].keys()
        out  = {}
        for k in keys:
            arrs = [torch.from_numpy(s[k]) if isinstance(s[k], np.ndarray)
                    else s[k] for s in states]
            out[k] = torch.stack(arrs).to(self.device)
        return out

    def _stack_action_batch(self, actions: list[dict]) -> dict[str, torch.Tensor]:
        keys = actions[0].keys()
        out  = {}
        for k in keys:
            arrs = [torch.from_numpy(a[k]) if isinstance(a[k], np.ndarray)
                    else a[k] for a in actions]
            out[k] = torch.stack(arrs).to(self.device)
        return out

    def _log_prob_approx(
        self, out: LoBNetOutput, action: ActionBatch, unit_uids: list[int]
    ) -> float:
        """Approximate scalar log prob (order type only) for PPO ratio."""
        lp = 0.0
        log_probs = F.log_softmax(out.order_logits[0].float(), dim=-1)  # (N, NUM_ORDERS)
        for slot, order in enumerate(action.orders[:len(unit_uids)]):
            if slot < log_probs.shape[0]:
                lp += log_probs[slot, order.order_type].item()
        return lp

    def save(self, tag) -> None:
        path = self.ckpt_dir / f"ppo_{tag}.pt"
        torch.save({
            "epoch":        tag,
            "model_state":  self.model.state_dict(),
            "opt_state":    self.optimizer.state_dict(),
        }, path)
        print(f"[PPO] Saved checkpoint → {path}")


# ---------------------------------------------------------------------------
# Reward shaping
# ---------------------------------------------------------------------------

def _shaped_reward(prev: GameState, curr: GameState, team: Team) -> float:
    """
    Dense intermediate reward:
      + enemy org / HP lost  (normalised)
      - own org / HP lost
    """
    opp = team.opponent()

    def total_org(state: GameState, t: Team) -> float:
        return sum(u.org for u in state.units_for(t))

    def total_hp(state: GameState, t: Team) -> float:
        return sum(u.hp for u in state.units_for(t))

    enemy_org_dmg = (total_org(prev, opp) - total_org(curr, opp)) / 100.0
    own_org_dmg   = (total_org(prev, team) - total_org(curr, team)) / 100.0

    return 0.01 * (enemy_org_dmg - own_org_dmg)
