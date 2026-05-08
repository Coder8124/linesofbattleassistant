"""
models/lob_net.py — Lines of Battle Network (LoBNet).

Full policy + value network in the AlphaZero tradition, adapted for:
  • Simultaneous turns (both players plan at once)
  • Continuous map (discretised to GRID_H × GRID_W cells)
  • Variable-size unit sets (up to MAX_UNITS per side)
  • Multi-head action output: order type + position path + enemy target

Policy heads (per own unit):
  1. order_logits  : (MAX_UNITS, NUM_ORDERS)
  2. waypoint_logits: (MAX_UNITS, MAX_WAYPOINTS, WAYPOINT_GRID_H * WAYPOINT_GRID_W)
  3. target_logits : (MAX_UNITS, MAX_UNITS)  — attention over enemy units

Value head:
  scalar ∈ (-1, 1) estimated win probability for the current perspective team.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import (
    GRID_H, GRID_W, MAX_UNITS, NUM_ORDERS, MAX_WAYPOINTS, MODEL_CFG,
    ModelConfig,
)
from models.encoder import SpatialEncoder, UnitTransformerEncoder


# ---------------------------------------------------------------------------
# Output container
# ---------------------------------------------------------------------------

@dataclass
class LoBNetOutput:
    # Policy
    order_logits:    torch.Tensor   # (B, MAX_UNITS, NUM_ORDERS)
    waypoint_logits: torch.Tensor   # (B, MAX_UNITS, MAX_WAYPOINTS, WAYPOINT_GRID_H*WAYPOINT_GRID_W)
    target_logits:   torch.Tensor   # (B, MAX_UNITS, MAX_UNITS)

    # Value
    value:           torch.Tensor   # (B, 1)  ∈ (-1, 1)


# ---------------------------------------------------------------------------
# Policy heads
# ---------------------------------------------------------------------------

class OrderHead(nn.Module):
    """Classifies which of NUM_ORDERS orders each unit should execute."""
    def __init__(self, d_model: int, n_orders: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, n_orders),
        )

    def forward(self, unit_ctx: torch.Tensor) -> torch.Tensor:
        """
        Args:
            unit_ctx : (B, MAX_UNITS, d_model)
        Returns:
            logits   : (B, MAX_UNITS, NUM_ORDERS)
        """
        return self.net(unit_ctx)


class WaypointHead(nn.Module):
    """
    For each unit and each waypoint slot, outputs a distribution over
    the CNN-downsampled WAYPOINT_GRID_H × WAYPOINT_GRID_W cells (= GRID/8).

    Uses a lightweight MLP + a spatial attention map decoded from the spatial
    features so the model can attend to terrain when choosing waypoints.
    """
    def __init__(self, d_model: int, max_waypoints: int, grid_h: int, grid_w: int):
        super().__init__()
        self.max_wp = max_waypoints
        self.grid_cells = grid_h * grid_w

        # Project unit context → waypoint query vectors
        self.query_proj = nn.Linear(d_model, d_model * max_waypoints)

        # Spatial key: project each spatial cell to d_model
        self.key_proj = nn.Linear(d_model, d_model)

        self.scale = d_model ** -0.5

    def forward(
        self,
        unit_ctx:    torch.Tensor,   # (B, MAX_UNITS, d_model)
        spatial_flat: torch.Tensor,  # (B, Hs*Ws, d_model)  Hs=WAYPOINT_GRID_H, Ws=WAYPOINT_GRID_W
    ) -> torch.Tensor:
        """Returns (B, MAX_UNITS, MAX_WAYPOINTS, WAYPOINT_GRID_H*WAYPOINT_GRID_W)"""
        B, N, d = unit_ctx.shape
        G = spatial_flat.shape[1]

        # Queries: (B, N, MAX_WP, d)
        queries = self.query_proj(unit_ctx)                      # (B, N, d * MAX_WP)
        queries = queries.view(B, N, self.max_wp, d)

        # Keys from spatial: (B, G, d)
        keys = self.key_proj(spatial_flat)

        # Attention: (B, N, MAX_WP, d) × (B, G, d)^T → (B, N, MAX_WP, G)
        # Expand keys for broadcasting
        keys_exp = keys.unsqueeze(1).unsqueeze(2)                # (B, 1, 1, G, d)
        queries_exp = queries.unsqueeze(3)                       # (B, N, MAX_WP, 1, d)
        logits = (queries_exp * keys_exp).sum(-1) * self.scale   # (B, N, MAX_WP, G)

        return logits


class TargetHead(nn.Module):
    """
    For each own unit, computes attention logits over all enemy unit slots.
    Used for SEEK and SHOOT orders.
    """
    def __init__(self, d_model: int):
        super().__init__()
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.scale  = d_model ** -0.5

    def forward(
        self,
        own_ctx:   torch.Tensor,    # (B, MAX_UNITS, d_model)   own units
        enemy_ctx: torch.Tensor,    # (B, MAX_UNITS, d_model)   enemy tokens
    ) -> torch.Tensor:
        """Returns logits (B, MAX_UNITS_own, MAX_UNITS_enemy)"""
        q = self.q_proj(own_ctx)    # (B, N_own, d)
        k = self.k_proj(enemy_ctx)  # (B, N_enemy, d)
        logits = torch.bmm(q, k.transpose(1, 2)) * self.scale
        return logits


# ---------------------------------------------------------------------------
# Value head
# ---------------------------------------------------------------------------

class ValueHead(nn.Module):
    def __init__(self, d_model: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, 1),
            nn.Tanh(),  # output ∈ (-1, 1)
        )

    def forward(self, global_vec: torch.Tensor) -> torch.Tensor:
        """
        Args:
            global_vec : (B, d_model)
        Returns:
            value      : (B, 1)
        """
        return self.net(global_vec)


# ---------------------------------------------------------------------------
# Main network
# ---------------------------------------------------------------------------

class LoBNet(nn.Module):
    """
    Lines of Battle neural network.

    Forward pass:
        inputs (dict of tensors) → LoBNetOutput

    Expected input keys (all produced by GameState.to_tensors()):
        terrain_grid : (B, NUM_TERRAIN_CHANNELS, GRID_H, GRID_W)
        own_units    : (B, MAX_UNITS, UNIT_FEAT_DIM)
        enemy_units  : (B, MAX_UNITS, UNIT_FEAT_DIM)
        own_mask     : (B, MAX_UNITS)   bool
        enemy_mask   : (B, MAX_UNITS)   bool
        global_feat  : (B, 8)
    """

    def __init__(self, cfg: ModelConfig = MODEL_CFG):
        super().__init__()
        self.cfg = cfg

        # Encoders
        self.spatial_enc = SpatialEncoder(cfg)
        self.unit_enc    = UnitTransformerEncoder(cfg)

        # Spatial flattening projection (matches d_model)
        # (output of SpatialEncoder is already d_model channels)

        # Policy heads
        self.order_head    = OrderHead(cfg.d_model, cfg.n_order_classes)
        self.waypoint_head = WaypointHead(
            cfg.d_model, cfg.max_waypoints, cfg.grid_h, cfg.grid_w
        )
        self.target_head   = TargetHead(cfg.d_model)

        # Value head
        self.value_head = ValueHead(cfg.d_model, cfg.value_hidden)

        # Enemy unit encoder (shares weights with own unit projection but
        # processes the enemy sequence to get their context vectors for
        # the target head)
        self.enemy_ctx_proj = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.GELU(),
            nn.LayerNorm(cfg.d_model),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.LayerNorm, nn.BatchNorm2d)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, inputs: dict[str, torch.Tensor]) -> LoBNetOutput:
        terrain     = inputs["terrain_grid"]   # (B, C_t, H, W)
        own_units   = inputs["own_units"]      # (B, N, UNIT_DIM)
        enemy_units = inputs["enemy_units"]    # (B, N, UNIT_DIM)
        own_mask    = inputs["own_mask"]       # (B, N) bool
        enemy_mask  = inputs["enemy_mask"]     # (B, N) bool
        global_feat = inputs["global_feat"]    # (B, 8)

        # ── Spatial encoding ──────────────────────────────────────────── #
        spatial = self.spatial_enc(terrain)         # (B, d_model, Hs, Ws)
        Hs, Ws  = spatial.shape[-2], spatial.shape[-1]
        spatial_flat = spatial.flatten(2).transpose(1, 2)  # (B, Hs*Ws, d_model)

        # ── Unit transformer ──────────────────────────────────────────── #
        own_ctx, global_vec = self.unit_enc(
            own_units, enemy_units,
            own_mask, enemy_mask,
            spatial, global_feat,
        )
        # own_ctx    : (B, MAX_UNITS, d_model)
        # global_vec : (B, d_model)

        # Enemy context for target head: simple linear projection from raw features
        # (re-use the unit_enc's embedded enemy tokens indirectly via global_vec)
        # For the target head we need (B, MAX_UNITS_enemy, d_model).
        # We extract them from the unit encoder's internal representations.
        # Simpler: project raw enemy features.
        from env.game_state import UNIT_FEAT_DIM as UFD
        # Lazy-init enemy projector on first call to avoid re-defining in __init__
        enemy_emb = self.unit_enc.enemy_proj(enemy_units)    # (B, N, d_model)
        enemy_ctx = self.enemy_ctx_proj(enemy_emb)           # (B, N, d_model)

        # ── Policy heads ──────────────────────────────────────────────── #
        order_logits    = self.order_head(own_ctx)
        # (B, MAX_UNITS, NUM_ORDERS)

        waypoint_logits = self.waypoint_head(own_ctx, spatial_flat)
        # (B, MAX_UNITS, MAX_WAYPOINTS, WAYPOINT_GRID_H*WAYPOINT_GRID_W)

        target_logits   = self.target_head(own_ctx, enemy_ctx)
        # (B, MAX_UNITS, MAX_UNITS)

        # ── Value head ────────────────────────────────────────────────── #
        value = self.value_head(global_vec)                   # (B, 1)

        return LoBNetOutput(
            order_logits    = order_logits,
            waypoint_logits = waypoint_logits,
            target_logits   = target_logits,
            value           = value,
        )

    # ------------------------------------------------------------------ #
    # Convenience: act from a GameState
    # ------------------------------------------------------------------ #

    def act(
        self,
        state_tensors: dict[str, torch.Tensor],
        unit_uids:     list[int],
        temperature:   float = 1.0,
        device:        torch.device | None = None,
    ):
        """
        Given encoded state tensors (unbatched), return an ActionBatch.
        Adds the batch dim internally.
        """
        from env.action_space import decode_action

        if device is None:
            device = next(self.parameters()).device

        # Add batch dim and move to device
        batch = {
            k: v.unsqueeze(0).to(device) if isinstance(v, torch.Tensor)
               else torch.from_numpy(v).unsqueeze(0).to(device)
            for k, v in state_tensors.items()
        }

        self.eval()
        with torch.no_grad():
            out = self.forward(batch)

        # Move logits back to CPU numpy
        order_np    = out.order_logits[0].cpu().float().numpy()
        waypoint_np = out.waypoint_logits[0].cpu().float().numpy()
        target_np   = out.target_logits[0].cpu().float().numpy()

        return decode_action(order_np, waypoint_np, target_np, unit_uids, temperature)

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
