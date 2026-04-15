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
