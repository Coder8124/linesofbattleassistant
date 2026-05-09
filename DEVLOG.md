# DEVLOG

## 2026-05-09 — Tier-1 evaluation: tournament harness (Stage 1)

### What changed
- **Pre-req: `env/simulator.py:random_initial_state` is now deterministic.** Was using global `random.choice(list(BASE_STATS.keys()))` for unit-type selection while position used the seeded `np.random.default_rng`. Same `map_seed` now reproduces full initial state. Without this the parallel-tournament determinism check is unsatisfiable.
- **`eval/tournament.py`** — `BotProtocol` (Protocol, duck-typed; no ABC), `BotSpec` (frozen dataclass with picklable factory), `MatchResult`, `TournamentResult`, `wilson_interval`, `run_tournament`. Side-balanced by alternation; Wilson 95% CIs; ProcessPoolExecutor parallelism with `mp_context` override; per-match timeout (only enforced when `parallel > 1`); JSONL + `summary.json` output.
- **`eval/bot_registry.py`** — extensible prefix registry. Built-ins: `random:<tag>`, `random:seed=<int>`, `checkpoint:<path>`, `checkpoint:<path>:temp=<float>`. `heuristic:` reserved for Stage 2.
- **`eval/_test_bots.py`** — `HangingBot` lives in the package (not `tests/`) so worker processes can import it for the timeout test.
- **`scripts/tournament.py`** CLI — `python -m scripts.tournament --bot-a SPEC --bot-b SPEC --games N --parallel K --output PATH`.
- **`test_smoke.py`** — five new checks (now 25/25 pass on MPS): simulator determinism; random-vs-random ≈ 50% with CI containing 0.5; side-swap covers each seed from both sides; `parallel=1 == parallel=2` deterministic; hung bot triggers per-match timeout.

### Decisions
- **Side balance by index, not by seed.** Each seed is played from one side; balance comes from the alternation pattern. To force "this exact seed on both sides," callers pass duplicate seeds (`seeds=[0,0,1,1,...]`); the side-swap test exercises this. Doubling the schedule under the hood (so every requested game becomes a Blue+Red pair) was rejected as too surprising relative to the brief's "200 games to get a tight CI" framing.
- **Determinism via per-task global re-seed.** `_run_match` seeds `numpy`, `random`, `torch` from `task.seed` at the top of every call. Bots in their `reset()` then re-seed from `task.seed * 2 + {1,2}` so the two bots' RNG draws are independent yet reproducible. `parallel=1` and `parallel=N` produce identical match-by-match results — verified in the smoke check.
- **`mp_context` plumbing.** macOS Python defaults to `'spawn'`, which re-imports `__main__` in each worker — fatal when the script being run is a smoke test that re-runs every check on import. The harness now accepts `multiprocessing.get_context('fork')` for callers who know fork is safe (no MPS/torch use in workers, no leaked file handles). The default is unchanged.
- **Timeout is parallel-only.** Sequential matches rely on `LoBSimulator.max_turns` to bound wall-clock time. A truly hung `bot.act()` only matters for adversarial / buggy bots, and ProcessPoolExecutor + `future.result(timeout=...)` is the only place we have meaningful interruption authority. Documented the asymmetry in the public docstring.
- **Wilson CI is implemented inline.** Four lines, no scipy dependency.
- **Half-credit aggregation for draws/timeouts.** Both bots get 0.5 in `win_rate`. The CI uses `int(round(counts))` for the binomial input — slight rounding loss but Wilson is robust at small n.

### Side-bias finding worth flagging
The simulator's `step()` at `simulator.py:243-245` awards `Team.BLUE` on `vp_blue >= vp_red` at `max_turns`. Without side-balancing, a 60-game tournament between two random bots returns "bot_a wins 100%" purely from the Blue tiebreak. With side-balancing, the same setup gives:

```
$ python -m scripts.tournament \
    --bot-a random:default --bot-b random:seed=42 \
    --games 60 --n-per-team 3 --max-turns 8 \
    --output runs/tournaments/smoke_random

  random:default     win_rate=0.500   95% CI=[0.377, 0.623]
  random:seed=42     win_rate=0.500   95% CI=[0.377, 0.623]
  draws=0  timeouts=0  matches=60
```

CI contains 0.5. Without the determinism fix to `random_initial_state`, the parallel run would have given different results from sequential, and "this checkpoint is stronger" would have meant nothing reproducible.

### Deferred
- **Heuristic baseline bot** (Stage 2) — registered prefix `heuristic:` reserved.
- **Legality auditor** (Stage 3) — folder skeleton not created; lives at `eval/legality.py` next.
- **Multi-map balancing** — `maps` parameter is plumbed but only `"default"` (empty TerrainGrid) currently exists. Adding a map registry is a separate slice.
- **Elo / TrueSkill** — `TournamentResult.elo_change` is `None`; the field exists for forward compat.
- **Training-loop hook** + **periodic-eval hook** — Stage-4 wiring; both Stage 2 and Stage 3 must land first.
- **Parallel timeout for `parallel=1`** — would require `signal.alarm` (Unix-only) or per-match subprocess; deferred until a real bug demands it.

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
