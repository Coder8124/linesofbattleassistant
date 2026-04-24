# Screenshot Advisor — Design

**Date:** 2026-04-24
**Status:** Approved, ready for planning

## Goal

Replace the Chrome-extension-based assistant with a local web app that accepts a Lines of Battle screenshot and returns tactical advice (prose summary + per-unit orders).

The existing Chrome extension (`extension/`) and DOM-reading server (`server.py`) remain in the tree untouched but are no longer the primary entry point.

## Pipeline

```text
image bytes
  → cv2 decode
  → data_collection.parse_game_state.detect_viewport + detect_units
  → build env.game_state.GameState (Blue = "own")
  → LoBNet.act() → list of suggested orders
  → Claude vision call (image + parsed state JSON + LoBNet's orders as "suggestion")
  → structured JSON {summary, per_unit, key_threats}
  → return to page
```

LoBNet is used as a *reference*, not an oracle. Claude is the final author and may agree with, tweak, or override LoBNet's suggestions based on the screenshot.

**CV-failure fallback:** if `detect_units` returns zero units, skip LoBNet and send Claude only the image plus `cv_status=no_units_detected`. Claude still produces advice from pixels alone; `per_unit` may be empty and `summary` carries the whole answer.

## Components

### New

- `advisor/pipeline.py` — orchestrates CV parse → LoBNet → Claude. Public entry point: `advise(image_bytes) -> AdviceResponse` (pure function, no FastAPI dependency).
- `advisor/claude_client.py` — builds the vision request, calls the Anthropic SDK, parses JSON from the response. Retries once on malformed JSON with a stricter reminder prompt.
- `advisor/prompt.py` — system prompt (game rules, order vocabulary, output contract) and user-prompt template that injects parsed state + LoBNet suggestions.
- `advisor/settings.py` — constants: default checkpoint path, Anthropic model id (default `claude-opus-4-7`), host, port. Reads `ANTHROPIC_API_KEY` from env on import and fails loudly if missing.
- `advise_server.py` (project root, next to `server.py`) — FastAPI app. `GET /` serves the HTML page. `POST /advise` accepts `multipart/form-data` with an `image` field and returns the advice JSON. Loads LoBNet once on startup.
- `web/index.html` — single page, drag-drop + paste handler, vanilla JS. No build step.

### Reused

- `data_collection/parse_game_state.py` — `detect_viewport`, `detect_units`.
- `models/lob_net.py` plus checkpoint-loading logic adapted from [server.py:236-257](../../../server.py#L236-L257).
- `env/game_state.py` — `GameState`, `Unit`, `Team`.

### Untouched

- `server.py`, `extension/` — stay in the tree. Not deleted as part of this change.

## Contracts

### `POST /advise` — request

`multipart/form-data`, single field `image` containing PNG or JPEG bytes.

### Claude input context (alongside the image)

```json
{
  "own_units": [
    {"uid": 0, "type": "line_infantry", "x": 0.32, "y": 0.58,
     "hp": 87, "org": 72, "is_routing": false}
  ],
  "enemy_units": [ "...same shape..." ],
  "lobnet_suggestions": [
    {"uid": 0, "order": "move", "target": {"x": 0.45, "y": 0.40},
     "target_unit": null}
  ],
  "cv_status": "ok"
}
```

`cv_status` is one of `"ok"` or `"no_units_detected"`. Coordinates are normalized to `[0, 1]` of the detected viewport.

### Claude output contract (and server response body)

```json
{
  "summary": "Two or three short paragraphs of tactical advice.",
  "per_unit": [
    {"unit": "3rd Line (center)",
     "order": "Move to the ridge NE",
     "reason": "Covers the gap before enemy hussars exploit it"}
  ],
  "key_threats": ["Enemy artillery on right", "Exposed left flank"]
}
```

Unit names in `per_unit` are paraphrased by Claude from uid + screen position into human-friendly labels. When `cv_status=no_units_detected`, `per_unit` may be empty and `summary` carries the whole answer.

### Page rendering

- `key_threats` — bulleted list at the top.
- `summary` — paragraph block below.
- `per_unit` — table with columns `Unit | Order | Reason`.

## Error handling

Only at real boundaries:

- Invalid or unreadable image → `400 {error: "could not decode image"}`.
- Missing `ANTHROPIC_API_KEY` at startup → log and exit.
- Anthropic API error → `502` with the upstream error message passed through to the page.
- Claude returns malformed JSON → one retry with a stricter reminder; second failure → `502`.
- CV parser finds no units → not an error; `cv_status=no_units_detected` flows through the pipeline.

## Testing

One file, `test_advise.py`. Anthropic calls mocked; no network in tests.

- `test_pipeline_happy_path` — uses a real frame from `data/frames/` as input. Asserts non-empty `summary`, non-empty `per_unit`, and that LoBNet's order list appeared in the prompt sent to the mock client.
- `test_pipeline_cv_failure` — feeds a 1×1 blank image. Asserts `cv_status=no_units_detected` was passed to Claude and the pipeline still returns a response.
- `test_advise_endpoint` — FastAPI `TestClient`, POST an image, assert `200` and response JSON shape.

No automated test for the HTML page; visual inspection only.

## Configuration

- `ANTHROPIC_API_KEY` — env var, required.
- `LOB_CHECKPOINT` — env var, optional, defaults to `checkpoints/ppo_final.pt`.
- `LOB_ANTHROPIC_MODEL` — env var, optional, defaults to `claude-opus-4-7`.
- Host / port — constants in `advisor/settings.py` (`127.0.0.1:5001`).

## Assumptions

- User plays the Blue side. The CV parser classifies units by color; "own" is hard-wired to Blue for v1. Adding a side-toggle is out of scope.
- The trained checkpoint was produced against simulator states, not CV-parsed screenshots. Advice quality depends on how well the parsed state maps onto the distribution LoBNet trained on. Treating LoBNet output as a reference rather than ground truth absorbs this gap for v1.

## Out of scope

- Annotated-image output (arrows / overlays on the screenshot).
- Clipboard or folder-watching ingestion.
- Deleting the old Chrome extension or `server.py`.
- Any change to training, data collection, or the LoBNet model itself.
