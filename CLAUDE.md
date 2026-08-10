# Lines of Battle AI Assistant — Claude Instructions

## Workflow
- Always commit after every code change. No exceptions.
- Let the user write their own commit messages unless they explicitly ask me to write one.

## Project Overview
AlphaZero-style ML bot for linesofbattle.net — a simultaneous-turn Napoleonic wargame by Sophie Games.
The game runs as a React + Ionic Capacitor + PixiJS web app.

## Architecture
- `config.py` — hyperparameters, device detection (MPS-first for Apple Silicon)
- `models/lob_net.py` — LoBNet (CNN spatial encoder + Transformer unit encoder), policy + value heads
- `models/encoder.py` — SpatialEncoder, UnitTransformerEncoder
- `env/game_state.py` — Unit, TerrainGrid, GameState dataclasses + tensor encoding
- `env/simulator.py` — physics sim (damage, org, rally, flanking, routing)
- `training/behavioral_clone.py` — BC trainer
- `training/self_play.py` — PPO self-play
- `training/mcts.py` — decoupled UCT MCTS
- `data_collection/` — VideoDownloader, FrameExtractor, GameStateParser (requires scikit-image)
- `server.py` — FastAPI inference server on localhost:5001
- `extension/` — Chrome extension (sidebar panel, content script, background service worker)

## Chrome Extension
The extension reads game state from the React fiber tree via `chrome.scripting.executeScript(world:'MAIN')` in background.js.
Game state lives in `gameContext` inside React fiber memoizedState at ~depth 22 from `#root`.
Key game objects: `gameContext.game.state.units`, `gameContext.gameProxy.userId`, turn state has `{visible, turn, minTurn, maxTurn}`.
Unit schema: `{id, name, pos:{x,y}, player, rotation, type, hp, org, st, am, su, status}`.
Phase detection: `turn.visible === true` means planning phase is active.

## Device
- Apple Silicon M3/M4 Pro — use MPS backend, float16, num_workers=0 in DataLoader

## Important Notes
- `data_collection/__init__.py` must NOT eagerly import GameStateParser (requires scikit-image which may not be installed)
- All functions passed to `chrome.scripting.executeScript(func:...)` must be fully self-contained — no external dependencies, helpers must be inlined

Behavioral guidelines to reduce common LLM coding mistakes. Merge with project-specific instructions as needed.

**Tradeoff:** These guidelines bias toward caution over speed. For trivial tasks, use judgment.

## 1. Think Before Coding

**Don't assume. Don't hide confusion. Surface tradeoffs.**

Before implementing:
- State your assumptions explicitly. If uncertain, ask.
- If multiple interpretations exist, present them - don't pick silently.
- If a simpler approach exists, say so. Push back when warranted.
- If something is unclear, stop. Name what's confusing. Ask.

## 2. Simplicity First

**Minimum code that solves the problem. Nothing speculative.**

- No features beyond what was asked.
- No abstractions for single-use code.
- No "flexibility" or "configurability" that wasn't requested.
- No error handling for impossible scenarios.
- If you write 200 lines and it could be 50, rewrite it.

Ask yourself: "Would a senior engineer say this is overcomplicated?" If yes, simplify.

## 3. Surgical Changes

**Touch only what you must. Clean up only your own mess.**

When editing existing code:
- Don't "improve" adjacent code, comments, or formatting.
- Don't refactor things that aren't broken.
- Match existing style, even if you'd do it differently.
- If you notice unrelated dead code, mention it - don't delete it.

When your changes create orphans:
- Remove imports/variables/functions that YOUR changes made unused.
- Don't remove pre-existing dead code unless asked.

The test: Every changed line should trace directly to the user's request.

## 4. Goal-Driven Execution

**Define success criteria. Loop until verified.**

Transform tasks into verifiable goals:
- "Add validation" → "Write tests for invalid inputs, then make them pass"
- "Fix the bug" → "Write a test that reproduces it, then make it pass"
- "Refactor X" → "Ensure tests pass before and after"

For multi-step tasks, state a brief plan:
```
1. [Step] → verify: [check]
2. [Step] → verify: [check]
3. [Step] → verify: [check]
```

Strong success criteria let you loop independently. Weak criteria ("make it work") require constant clarification.

---

**These guidelines are working if:** fewer unnecessary changes in diffs, fewer rewrites due to overcomplication, and clarifying questions come before implementation rather than after mistakes.


You are not supposed to use the @noreply anthrophic email to credit yourself. no credit