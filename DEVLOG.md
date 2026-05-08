# DEVLOG

## 2026-05-08 — Round-trip cleanup + Stage-2 self-play smoke

### What changed
- **Encode/decode round-trip is now lossless on every cell.** Encode (`env/action_space.py:to_tensors`) switched to cell-center normalisation `(col + 0.5) / GRID_W`. Loss-side decoders (`training/behavioral_clone.py`, `training/self_play.py:ppo_loss`) switched to `floor(norm * WAYPOINT_GRID_*)`. Removes the 1-cell drift at the right/bottom edges that the prior `(GRID_W-1) ↔ (WAYPOINT_GRID_W-1)` mismatch baked in.
- **New smoke check** (`waypoint encode/decode: clean round-trip on every cell`) iterates all `WAYPOINT_GRID_H × WAYPOINT_GRID_W` cells, encodes the center-of-cell full-grid coord, and asserts the loss-side decoder recovers the original cell. Catches the boundary case directly.

### Stage-2 self-play smoke (PPO loop closes end-to-end)
Tiny config: 2 epochs × 16 env steps × 3 units/team × 10-turn cap, MPS, 7.2s.
- 4 episodes collected, terminal rewards `[1.0, 0.0, 1.0, 0.0]` (some episodes hit `max_turns` without conclusion → outcome 0).
- All rewards finite. Policy loss / value loss both finite (~0.36 / ~0.30).
- Weights moved across PPO update.
- Saves and LinearLR scheduler both work.

This means the full Stage-2 path — random init → simultaneous `model.act` decode → simulator step → shaped reward → GAE → PPO update with the new floor-decoder — runs without NaN/inf on Apple Silicon.

### What's next
- Stage 2 *for real*: longer self-play runs (e.g. ppo_epochs=200, ppo_steps_per_epoch=512, n_per_team=6, max_turns=80). Watch for: episode length distribution, draw rate, opponent-update cadence sanity, value-loss not collapsing.
- Replay parser still hardcodes `unit_type="line_infantry"` — limits BC warm-start quality, doesn't block self-play.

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
- ~~The waypoint encode/decode off-by-one at the boundary~~ — fixed in the follow-up entry above.
- Belief state for fog-of-war is still absent from the schema. Acceptable for v1, but Stage 3 (MCTS with chance nodes for hidden info) will want a slot for it on `GameState`.
