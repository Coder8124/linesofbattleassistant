# Recording exact training data from live games

Parsing 360p commentary video gives noisy labels (the BC model trained on it
lands at ~random). The extension can instead log **exact** game state straight
from the game's React fiber tree — no computer vision — which is the highest-
quality data source for behavioural cloning.

## Capture

1. Load the extension (`chrome://extensions` → Load unpacked → `extension/`).
2. Open a game on linesofbattle.net and open the side panel.
3. Click **⏺ Record Games**. Each planning phase, one exact state snapshot
   (unit ids, positions, hp/org, types, team) is captured to the buffer.
4. Play your games normally (the recorder just watches).
5. Click **💾 Download Data** to save a `lob_recording_*.jsonl` file.
6. **🗑 Clear Buffer** starts a fresh session.

The buffer persists in `chrome.storage` across popup closes, so you can record
several games before downloading.

## Convert → train

```bash
# snapshots → (state, action) samples (exact uid matching, no CV noise)
python -m scripts.convert_recordings ~/Downloads/lob_recording_*.jsonl --out data/datasets

# behavioural cloning with early stopping
python -m scripts.bc_train_driver --epochs 25 --out checkpoints/bc_best.pt

# evaluate vs random in the simulator
python evaluate.py --checkpoint checkpoints/bc_best.pt
```

Actions are inferred from each unit's exact position change between consecutive
turns (matched by id): moved → `MOVE` to the next position; held + enemy in
range → `SHOOT` the nearest. This is the same label scheme as the video parser
but with clean inputs, so it should exceed the ~0.48 win-rate the video model hit.

More games = better. A few dozen recorded turns already beats hours of video.
