"""
models/encoder.py — Spatial CNN encoder + Unit Transformer encoder.

Architecture overview:
  ┌─────────────────┐    ┌──────────────────────────┐
  │  TerrainGrid    │    │  Own/Enemy unit features  │
  │ (C_t, H, W)     │    │  (MAX_UNITS, UNIT_DIM)    │
  └────────┬────────┘    └────────────┬─────────────┘
           │ SpatialEncoder           │ linear projection
           ▼                          ▼
  (d_model, H/8, W/8)        (MAX_UNITS, d_model)
           │                          │
           └──────── cross-attn ──────┘
                          │
                    UnitTransformerEncoder
                          │
                   (MAX_UNITS, d_model)   ← per-unit context vectors
                     + global pooling → (d_model,)
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import (
    NUM_TERRAIN_CHANNELS, GRID_H, GRID_W,
    ModelConfig, MODEL_CFG,
)
from env.game_state import UNIT_FEAT_DIM


# ---------------------------------------------------------------------------
# Positional encoding (2D, for spatial grid)
# ---------------------------------------------------------------------------

class PositionalEncoding2D(nn.Module):
    """
    Learnable 2-D positional embedding added to spatial feature maps.
    Shape: (1, d_model, H, W)
    """
    def __init__(self, d_model: int, h: int, w: int):
        super().__init__()
        self.pe = nn.Parameter(torch.zeros(1, d_model, h, w))
        nn.init.trunc_normal_(self.pe, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe


# ---------------------------------------------------------------------------
# Spatial CNN encoder
# ---------------------------------------------------------------------------

class SpatialEncoder(nn.Module):
    """
    Encodes the terrain grid into a spatial feature map.

    Input : (B, NUM_TERRAIN_CHANNELS, GRID_H, GRID_W)
    Output: (B, d_model, GRID_H // 8, GRID_W // 8)
             with positional embeddings baked in
    """

    def __init__(self, cfg: ModelConfig = MODEL_CFG):
        super().__init__()
        channels = [NUM_TERRAIN_CHANNELS] + cfg.cnn_channels
        layers: list[nn.Module] = []
        # Always 4 strides regardless of channel count so output size stays fixed.
        # stride_schedule must have len >= len(cfg.cnn_channels).
        stride_schedule = [2, 2, 2, 1, 1, 1, 1, 1]

        total_stride = 1
        for i in range(len(cfg.cnn_channels)):
            in_c   = channels[i]
            out_c  = channels[i + 1]
            stride = stride_schedule[i]
            total_stride *= stride
            layers += [
                nn.Conv2d(in_c, out_c, kernel_size=cfg.cnn_kernel,
                          stride=stride, padding=cfg.cnn_kernel // 2, bias=False),
                nn.BatchNorm2d(out_c),
                nn.GELU(),
            ]

        self.backbone = nn.Sequential(*layers)
        self.proj = nn.Conv2d(cfg.cnn_channels[-1], cfg.d_model, kernel_size=1)

        # Compute output spatial size from the actual strides used
        import math
        out_h = math.ceil(GRID_H / total_stride)
        out_w = math.ceil(GRID_W / total_stride)
        self.out_h = out_h
        self.out_w = out_w
        self.pos_enc = PositionalEncoding2D(cfg.d_model, out_h, out_w)

    def forward(self, terrain: torch.Tensor) -> torch.Tensor:
        """
        Args:
            terrain: (B, NUM_TERRAIN_CHANNELS, H, W)
        Returns:
            (B, d_model, H//8, W//8)
        """
        x = self.backbone(terrain)
        x = self.proj(x)
        return self.pos_enc(x)


# ---------------------------------------------------------------------------
# Unit Transformer encoder (cross-attention to spatial map)
# ---------------------------------------------------------------------------

class UnitTransformerEncoder(nn.Module):
    """
    Encodes sets of own + enemy units using Transformer self-attention and
    cross-attention to the spatial feature map.

    Input:
        own_units   : (B, MAX_UNITS, UNIT_FEAT_DIM)
        enemy_units : (B, MAX_UNITS, UNIT_FEAT_DIM)
        own_mask    : (B, MAX_UNITS)   True = valid unit
        enemy_mask  : (B, MAX_UNITS)   True = valid unit
        spatial     : (B, d_model, Hs, Ws)

    Output:
        own_ctx     : (B, MAX_UNITS, d_model)  per-own-unit context
        global_vec  : (B, d_model)             global board summary
    """

    def __init__(self, cfg: ModelConfig = MODEL_CFG):
        super().__init__()
        self.d_model = cfg.d_model

        # Linear projections from unit feature space → d_model
        self.own_proj   = nn.Linear(UNIT_FEAT_DIM + 8, cfg.d_model)  # +8 for global feats
        self.enemy_proj = nn.Linear(UNIT_FEAT_DIM, cfg.d_model)

        # Learnable CLS token (board-level summary)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, cfg.d_model))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        # Transformer layers: self-attn among all units, cross-attn to spatial
        self.layers = nn.ModuleList([
            _TransformerBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout)
            for _ in range(cfg.n_layers)
        ])

        # Cross-attention: units attend to spatial feature map
        self.spatial_cross_attn = nn.MultiheadAttention(
            cfg.d_model, cfg.n_heads, dropout=cfg.dropout, batch_first=True
        )
        self.spatial_norm = nn.LayerNorm(cfg.d_model)

        self.out_norm = nn.LayerNorm(cfg.d_model)

    def forward(
        self,
        own_units:   torch.Tensor,
        enemy_units: torch.Tensor,
        own_mask:    torch.Tensor,
        enemy_mask:  torch.Tensor,
        spatial:     torch.Tensor,
        global_feat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, N, _ = own_units.shape

        # Append global features to each own unit token
        gf = global_feat.unsqueeze(1).expand(-1, N, -1)  # (B, N, 8)
        own_input = torch.cat([own_units, gf], dim=-1)   # (B, N, UNIT_FEAT_DIM+8)

        own_emb   = self.own_proj(own_input)              # (B, N, d_model)
        enemy_emb = self.enemy_proj(enemy_units)          # (B, N, d_model)

        # Concatenate: [CLS, own units, enemy units]
        cls = self.cls_token.expand(B, -1, -1)           # (B, 1, d_model)
        tokens = torch.cat([cls, own_emb, enemy_emb], dim=1)  # (B, 1+2N, d_model)

        # Build key padding mask: True means IGNORE (PyTorch convention)
        # CLS is always valid; own/enemy use their masks
        cls_mask    = torch.zeros(B, 1, dtype=torch.bool, device=own_mask.device)
        token_mask  = torch.cat([cls_mask, ~own_mask, ~enemy_mask], dim=1)

        # Transformer self-attention layers
        for layer in self.layers:
            tokens = layer(tokens, src_key_padding_mask=token_mask)

        # Cross-attention: unit tokens attend to spatial patch embeddings
        # Flatten spatial: (B, d_model, Hs, Ws) → (B, Hs*Ws, d_model)
        Hs, Ws = spatial.shape[-2], spatial.shape[-1]
        spatial_seq = spatial.flatten(2).transpose(1, 2)  # (B, H*W, C)

        tokens_x, _ = self.spatial_cross_attn(
            query=tokens,
            key=spatial_seq,
            value=spatial_seq,
        )
        tokens = self.spatial_norm(tokens + tokens_x)
        tokens = self.out_norm(tokens)

        # Split back
        cls_out   = tokens[:, 0, :]                  # (B, d_model)  global
        own_out   = tokens[:, 1 : 1 + N, :]          # (B, N, d_model)

        return own_out, cls_out


# ---------------------------------------------------------------------------
# Transformer block (Pre-LN)
# ---------------------------------------------------------------------------

class _TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn  = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff    = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self, x: torch.Tensor, src_key_padding_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        # Self-attention (pre-LN)
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, key_padding_mask=src_key_padding_mask)
        x = x + attn_out
        # Feed-forward
        x = x + self.ff(self.norm2(x))
        return x
