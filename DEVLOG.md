# DEVLOG

## 2026-05-08 — Stage-1 closure: waypoint resolution fix + training-step verification

### What changed
- `env/action_space.py:decode_action` now interprets waypoint logits at the CNN-downsampled `WAYPOINT_GRID_H × WAYPOINT_GRID_W` resolution and rescales the chosen cell to the **center of the corresponding 8×8 full-grid block**. Previously it did `divmod(cell, GRID_W=128)` on a 144-cell array, producing rows in `{0, 1}` and unusable waypoints.
- `server.py` and `bot_runner.py` previously assumed `UnitOrder.waypoints` were in waypoint-grid coords (divided by `WAYPOINT_GRID_*-1`). They now divide by `GRID_*-1` to match the canonical full-grid convention.
- Stale docstrings claiming `GRID_H × GRID_W` in `models/lob_net.py` and `env/action_space.py` updated to `WAYPOINT_GRID_H × WAYPOINT_GRID_W`.
- `test_smoke.py`: added a regression test that fabricates a logit grid with known argmax cells and asserts greedy decode produces full-grid `(col, row)` at the center of each 8×8 block. The BC-loss check now also runs `loss.backward()` + `AdamW.step()` and asserts a weight tensor actually moved — closes Stage 1.
- 19/19 smoke checks pass on MPS, ~6.8 M-param LoBNet.

### Decision: option B (downsampled head + rescale at decode)
Two ways to fix were on the table:
- **A** — upsample waypoint logits to full `(72, 128)` before flattening. Finer placement, more params + memory, more gradient noise per cell.
- **B** — keep the head at `(9, 16)`, rescale at decode. Cheaper, keeps gradients well-behaved at Napoleonic-scale maps, makes the policy distribution actually meaningful per cell.

Picked **B**. At 8 px per waypoint cell on a `1920×1080` map (canvas), a single waypoint cell already covers ~120 px of the actual screen — finer than the click precision of a Napoleonic order. Going to A would just smear gradient signal over correlated cells without unlocking new tactical resolution.

### Canonical convention now: full-grid waypoints everywhere
| consumer | scale |
|---|---|
| `env/simulator.py` | full-grid `[0, GRID_W-1] × [0, GRID_H-1]` |
| `ActionBatch.to_tensors` (encode) | full-grid (normalises by `GRID_*-1`) |
| `data_collection/parse_game_state.py` (replay) | full-grid |
| `training/mcts.py` round-trip keys | full-grid (uses `GRID_W`) |
| `env/action_space.py:decode_action` | full-grid (post-rescale) |
| `server.py`, `bot_runner.py` | full-grid (now consistent) |

### What's next
- Stage 2 (self-play data generation) is unblocked. The generation loop already exists in `training/self_play.py`; the prerequisite "decode produces legal waypoints" now holds.
- Replay parsing (`data_collection/parse_game_state.py`) still hardcodes `unit_type="line_infantry"`; that limits BC quality but doesn't block Stage 2 self-play.
- Screenshot-advisor track (`docs/superpowers/{specs,plans}/2026-04-24-screenshot-advisor*.md`) is independent of the engine work; the requirements.txt diff for it remains uncommitted but the design is approved.

### Decisions worth revisiting
- The waypoint encode uses `(GRID_W-1)` for normalisation while the loss converts back with `(WAYPOINT_GRID_W-1)`. With center-of-cell decode at `wp_col=15`, the round-trip lands in `wp_col=14` (off-by-one at the boundary). Real-world impact is minimal (one cell at the rightmost column), but if/when we re-train from scratch, switching both ends to a `cell_size`-aware formula (`norm = (col + 0.5) / GRID_W`, `wp_col = floor(norm * WAYPOINT_GRID_W)`) would round-trip cleanly.
- Belief state for fog-of-war is still absent from the schema. Acceptable for v1, but Stage 3 (MCTS with chance nodes for hidden info) will want a slot for it on `GameState`.
