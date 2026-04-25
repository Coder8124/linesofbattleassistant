# Screenshot Advisor Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a local web app that takes a Lines of Battle screenshot and returns tactical advice (prose summary + per-unit orders + key threats), powered by the existing CV parser + LoBNet + Claude vision.

**Architecture:** FastAPI server with a drag-and-drop HTML page at `/`. `POST /advise` takes an image, runs `detect_viewport` + `detect_units`, builds a `GameState`, runs LoBNet to get suggested orders, then calls Claude with the screenshot + parsed state + LoBNet's suggestions. Returns JSON `{summary, per_unit, key_threats}`.

**Tech Stack:** Python 3.11+, FastAPI, OpenCV, PyTorch (existing), `anthropic` SDK, vanilla HTML/JS.

**Spec:** [docs/superpowers/specs/2026-04-24-screenshot-advisor-design.md](../specs/2026-04-24-screenshot-advisor-design.md)

---

## File Structure

New files:

- `advisor/__init__.py` — empty package marker.
- `advisor/settings.py` — env-var-driven config (API key, model id, checkpoint path, host, port).
- `advisor/prompt.py` — system and user prompt builders.
- `advisor/pipeline.py` — `advise(image_bytes, *, claude_client, model)` pure function. CV parse → LoBNet → Claude call (client injected for testability).
- `advisor/claude_client.py` — real `AnthropicClaudeClient` class wrapping the `anthropic` SDK (vision + JSON parse + retry-once on malformed).
- `advise_server.py` (project root) — FastAPI app. `GET /` serves HTML; `POST /advise` accepts multipart image.
- `web/index.html` — drag-and-drop page, vanilla JS.
- `tests/__init__.py`, `tests/test_advise.py` — pytest tests.

Modified files:

- `requirements.txt` — add `anthropic>=0.40.0`, `python-multipart>=0.0.9` (FastAPI file uploads), `fastapi>=0.110`, `pytest>=8.0`.

Untouched:

- `server.py`, `extension/` — left as-is.

---

## Task 1: Dependencies and package scaffolding

**Files:**

- Modify: `requirements.txt`
- Create: `advisor/__init__.py`
- Create: `tests/__init__.py`

- [ ] **Step 1: Update `requirements.txt`**

Append to the end of `requirements.txt`:

```text

# Screenshot advisor
anthropic>=0.40.0
fastapi>=0.110.0
uvicorn>=0.29.0
python-multipart>=0.0.9
pytest>=8.0.0
httpx>=0.27.0  # required by fastapi.testclient
```

- [ ] **Step 2: Install**

Run: `pip install -r requirements.txt`
Expected: installs succeed, no errors.

- [ ] **Step 3: Create empty package files**

Create `advisor/__init__.py` with exactly this content:

```python
```

Create `tests/__init__.py` with exactly this content:

```python
```

- [ ] **Step 4: Commit**

```bash
git add requirements.txt advisor/__init__.py tests/__init__.py
git commit -m "advisor: add dependencies and package scaffolding"
```

---

## Task 2: `advisor/settings.py`

**Files:**

- Create: `advisor/settings.py`
- Test: `tests/test_settings.py`

Pulls config from environment. Fails loudly at import if `ANTHROPIC_API_KEY` is missing **and** `require_api_key()` is called (not at import, so tests can still run without the key set).

- [ ] **Step 1: Write the failing test**

Create `tests/test_settings.py`:

```python
import os
import importlib

import pytest


def test_defaults(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.delenv("LOB_CHECKPOINT", raising=False)
    monkeypatch.delenv("LOB_ANTHROPIC_MODEL", raising=False)
    from advisor import settings
    importlib.reload(settings)

    assert settings.ANTHROPIC_MODEL == "claude-opus-4-7"
    assert settings.CHECKPOINT_PATH.endswith("checkpoints/ppo_final.pt")
    assert settings.HOST == "127.0.0.1"
    assert settings.PORT == 5001


def test_overrides(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.setenv("LOB_CHECKPOINT", "/tmp/custom.pt")
    monkeypatch.setenv("LOB_ANTHROPIC_MODEL", "claude-sonnet-4-6")
    from advisor import settings
    importlib.reload(settings)

    assert settings.ANTHROPIC_MODEL == "claude-sonnet-4-6"
    assert settings.CHECKPOINT_PATH == "/tmp/custom.pt"


def test_require_api_key_missing(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    from advisor import settings
    importlib.reload(settings)

    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        settings.require_api_key()


def test_require_api_key_present(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-real")
    from advisor import settings
    importlib.reload(settings)

    assert settings.require_api_key() == "sk-real"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_settings.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'advisor.settings'`.

- [ ] **Step 3: Implement `advisor/settings.py`**

Create `advisor/settings.py`:

```python
"""Config for the screenshot advisor. Reads env vars; no import-time side effects."""
from __future__ import annotations

import os


ANTHROPIC_MODEL: str = os.environ.get("LOB_ANTHROPIC_MODEL", "claude-opus-4-7")
CHECKPOINT_PATH: str = os.environ.get(
    "LOB_CHECKPOINT", "checkpoints/ppo_final.pt"
)
HOST: str = os.environ.get("LOB_HOST", "127.0.0.1")
PORT: int = int(os.environ.get("LOB_PORT", "5001"))


def require_api_key() -> str:
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise RuntimeError(
            "ANTHROPIC_API_KEY environment variable is not set. "
            "Export it before starting the advisor server."
        )
    return key
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_settings.py -v`
Expected: 4 tests pass.

- [ ] **Step 5: Commit**

```bash
git add advisor/settings.py tests/test_settings.py
git commit -m "advisor: settings module reads env vars"
```

---

## Task 3: `advisor/prompt.py`

**Files:**

- Create: `advisor/prompt.py`
- Test: `tests/test_prompt.py`

Two functions: `system_prompt()` returns a constant string; `user_prompt(context)` formats the structured-state JSON + LoBNet suggestions into the user message text. Both are pure.

- [ ] **Step 1: Write the failing test**

Create `tests/test_prompt.py`:

```python
import json

from advisor.prompt import system_prompt, user_prompt


def test_system_prompt_mentions_game_and_schema():
    s = system_prompt()
    assert "Lines of Battle" in s
    assert "summary" in s
    assert "per_unit" in s
    assert "key_threats" in s


def test_user_prompt_includes_context_json():
    ctx = {
        "own_units": [{"uid": 0, "type": "line_infantry",
                       "x": 0.5, "y": 0.5, "hp": 90, "org": 80,
                       "is_routing": False}],
        "enemy_units": [],
        "lobnet_suggestions": [{"uid": 0, "order": "move",
                                "target": {"x": 0.6, "y": 0.4},
                                "target_unit": None}],
        "cv_status": "ok",
    }
    prompt = user_prompt(ctx)
    assert "cv_status" in prompt
    assert "ok" in prompt
    assert "line_infantry" in prompt
    # Must contain valid JSON embed
    start = prompt.index("{")
    end = prompt.rindex("}") + 1
    parsed = json.loads(prompt[start:end])
    assert parsed["own_units"][0]["uid"] == 0


def test_user_prompt_cv_failure():
    ctx = {"own_units": [], "enemy_units": [],
           "lobnet_suggestions": [], "cv_status": "no_units_detected"}
    prompt = user_prompt(ctx)
    assert "no_units_detected" in prompt
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_prompt.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'advisor.prompt'`.

- [ ] **Step 3: Implement `advisor/prompt.py`**

Create `advisor/prompt.py`:

```python
"""Prompt templates for the screenshot advisor."""
from __future__ import annotations

import json
from typing import Any


_SYSTEM = """You are a tactical advisor for Lines of Battle, a simultaneous-turn
Napoleonic wargame. You will receive:

1. A screenshot of the current game state from the Blue player's perspective.
2. A structured JSON block listing units parsed from the screenshot and
   suggested orders from an AlphaZero-style policy network (LoBNet). Treat the
   LoBNet suggestions as a reference; agree, tweak, or override them based on
   what you see in the screenshot.

Orders vocabulary (use these verbs in your advice):
  - move            : reposition to a waypoint
  - seek            : approach a specific enemy unit
  - shoot           : fire on a specific enemy unit
  - fire_and_advance: shoot while moving toward a waypoint
  - fallback        : retreat to a waypoint

Coordinate system: x and y are normalized [0, 1] of the game viewport.
x=0 is the left edge, y=0 is the top edge.

If cv_status is "no_units_detected", the CV parser failed and per_unit should
be empty — put all advice in summary and key_threats.

You MUST respond with a single JSON object and nothing else, matching this
schema exactly:

{
  "summary": "<two or three short paragraphs of tactical advice>",
  "per_unit": [
    {"unit": "<human-friendly label>",
     "order": "<imperative sentence>",
     "reason": "<one-sentence justification>"}
  ],
  "key_threats": ["<short phrase>", "..."]
}

No markdown fences, no prose outside the JSON.
"""


def system_prompt() -> str:
    return _SYSTEM


def user_prompt(context: dict[str, Any]) -> str:
    return (
        "Here is the parsed game state and LoBNet's suggested orders. "
        "Use the attached screenshot as the primary source of truth.\n\n"
        + json.dumps(context, indent=2)
    )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_prompt.py -v`
Expected: 3 tests pass.

- [ ] **Step 5: Commit**

```bash
git add advisor/prompt.py tests/test_prompt.py
git commit -m "advisor: system and user prompt templates"
```

---

## Task 4: `advisor/pipeline.py` — CV + LoBNet glue

**Files:**

- Create: `advisor/pipeline.py`
- Test: `tests/test_pipeline.py`

Public API:

```python
def advise(
    image_bytes: bytes,
    *,
    model: LoBNet | None,      # None = skip LoBNet
    claude_client: ClaudeClientProtocol,
) -> dict:
    ...
```

`ClaudeClientProtocol` is defined as a Protocol in this file:

```python
class ClaudeClientProtocol(Protocol):
    def generate(self, image_bytes: bytes, context: dict) -> dict: ...
```

The function:

1. Decodes the image with `cv2.imdecode`. If decode fails → `ValueError("could_not_decode")`.
2. Runs `detect_viewport` + `detect_units` from `data_collection.parse_game_state`.
3. If no units detected → builds `context = {..., cv_status: "no_units_detected"}` and **skips LoBNet**.
4. Otherwise builds a `GameState` (Blue = own), runs `model.act()` if model provided, translates `ActionBatch.orders` into the suggestions list.
5. Calls `claude_client.generate(image_bytes, context)` and returns its dict.

- [ ] **Step 1: Write the failing test**

Create `tests/test_pipeline.py`:

```python
from __future__ import annotations

import io
from dataclasses import dataclass, field

import cv2
import numpy as np
import pytest

from advisor.pipeline import advise


@dataclass
class FakeClaudeClient:
    """Records calls; returns a canned response."""
    calls: list = field(default_factory=list)
    response: dict = field(default_factory=lambda: {
        "summary": "ok", "per_unit": [], "key_threats": []})

    def generate(self, image_bytes, context):
        self.calls.append({"image_len": len(image_bytes),
                           "context": context})
        return self.response


def _make_bytes(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def _synthetic_screenshot() -> bytes:
    """640x360 parchment with one blue and one red blob."""
    img = np.full((360, 640, 3), (180, 200, 220), dtype=np.uint8)
    # Blue blob (BGR): position left-center
    cv2.circle(img, (200, 180), 20, (220, 120, 40), thickness=-1)
    # Red blob: position right-center
    cv2.circle(img, (440, 180), 20, (40, 40, 220), thickness=-1)
    return _make_bytes(img)


def test_happy_path_with_units(monkeypatch):
    fake = FakeClaudeClient()
    img_bytes = _synthetic_screenshot()

    # model=None skips LoBNet for this test; pipeline still must call Claude
    result = advise(img_bytes, model=None, claude_client=fake)

    assert result == fake.response
    assert len(fake.calls) == 1
    ctx = fake.calls[0]["context"]
    assert ctx["cv_status"] == "ok"
    assert len(ctx["own_units"]) + len(ctx["enemy_units"]) >= 1


def test_cv_failure_still_calls_claude():
    fake = FakeClaudeClient()
    # 1x1 pure-black image: CV detects zero units
    img = np.zeros((1, 1, 3), dtype=np.uint8)
    img_bytes = _make_bytes(img)

    result = advise(img_bytes, model=None, claude_client=fake)

    assert result == fake.response
    ctx = fake.calls[0]["context"]
    assert ctx["cv_status"] == "no_units_detected"
    assert ctx["own_units"] == []
    assert ctx["enemy_units"] == []
    assert ctx["lobnet_suggestions"] == []


def test_invalid_image_raises():
    fake = FakeClaudeClient()
    with pytest.raises(ValueError, match="could_not_decode"):
        advise(b"not an image", model=None, claude_client=fake)
    assert fake.calls == []


def test_lobnet_suggestions_included_when_model_provided():
    """If a model is provided and units detected, context.lobnet_suggestions is populated."""
    from config import MODEL_CFG
    from models.lob_net import LoBNet

    model = LoBNet(MODEL_CFG)
    model.eval()

    fake = FakeClaudeClient()
    img_bytes = _synthetic_screenshot()

    advise(img_bytes, model=model, claude_client=fake)

    ctx = fake.calls[0]["context"]
    # At least one friendly detected => at least one suggestion
    if ctx["own_units"]:
        assert len(ctx["lobnet_suggestions"]) >= 1
        sug = ctx["lobnet_suggestions"][0]
        assert "uid" in sug and "order" in sug
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_pipeline.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'advisor.pipeline'`.

- [ ] **Step 3: Implement `advisor/pipeline.py`**

Create `advisor/pipeline.py`:

```python
"""Screenshot → advice glue: CV parse + LoBNet + Claude."""
from __future__ import annotations

from typing import Any, Optional, Protocol

import cv2
import numpy as np

from config import (
    MAX_UNITS, ORDER_TYPES, POSITION_ORDERS, TARGET_ORDERS,
    WAYPOINT_GRID_H, WAYPOINT_GRID_W,
)
from data_collection.parse_game_state import detect_units, detect_viewport
from env.game_state import GameState, Team, Unit


class ClaudeClientProtocol(Protocol):
    def generate(self, image_bytes: bytes, context: dict[str, Any]) -> dict[str, Any]: ...


def advise(
    image_bytes: bytes,
    *,
    model,                           # LoBNet | None
    claude_client: ClaudeClientProtocol,
) -> dict[str, Any]:
    frame = _decode(image_bytes)
    vp = detect_viewport(frame)
    dets = detect_units(frame, vp)

    context = _build_context(dets, model)
    return claude_client.generate(image_bytes, context)


def _decode(image_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("could_not_decode")
    return frame


def _build_context(dets, model) -> dict[str, Any]:
    own_dets = [d for d in dets if d.team == Team.BLUE]
    enemy_dets = [d for d in dets if d.team == Team.RED]

    own_units = [_det_to_json(d, uid=i) for i, d in enumerate(own_dets[:MAX_UNITS])]
    enemy_units = [_det_to_json(d, uid=i) for i, d in enumerate(enemy_dets[:MAX_UNITS])]

    if not dets:
        return {
            "own_units": [],
            "enemy_units": [],
            "lobnet_suggestions": [],
            "cv_status": "no_units_detected",
        }

    suggestions: list[dict[str, Any]] = []
    if model is not None and own_dets:
        suggestions = _run_lobnet(own_dets, enemy_dets, model)

    return {
        "own_units": own_units,
        "enemy_units": enemy_units,
        "lobnet_suggestions": suggestions,
        "cv_status": "ok",
    }


def _det_to_json(det, *, uid: int) -> dict[str, Any]:
    return {
        "uid": uid,
        "type": "line_infantry",
        "x": round(float(det.cx), 4),
        "y": round(float(det.cy), 4),
        "hp": round(float(det.hp) * 100, 1),
        "org": round(float(det.org) * 100, 1),
        "is_routing": bool(det.org < 0.1),
    }


def _run_lobnet(own_dets, enemy_dets, model) -> list[dict[str, Any]]:
    units: list[Unit] = []
    for i, d in enumerate(own_dets[:MAX_UNITS]):
        units.append(Unit(
            uid=i, team=Team.BLUE, unit_type="line_infantry",
            x=d.cx, y=d.cy, hp=d.hp * 100, org=d.org * 100,
            is_routing=(d.org < 0.1),
        ))
    for i, d in enumerate(enemy_dets[:MAX_UNITS]):
        units.append(Unit(
            uid=MAX_UNITS + i, team=Team.RED, unit_type="line_infantry",
            x=d.cx, y=d.cy, hp=d.hp * 100, org=d.org * 100,
            is_routing=(d.org < 0.1),
        ))

    state = GameState(units=units, perspective=Team.BLUE)
    tensors = state.to_tensors()
    uids = [u.uid for u in state.units_for(Team.BLUE)]

    if not uids:
        return []

    action = model.act(tensors, uids, temperature=0.1)

    enemy_units_list = state.units_for(Team.RED)
    out: list[dict[str, Any]] = []
    for order in action.orders:
        order_name = ORDER_TYPES[order.order_type]
        sug: dict[str, Any] = {
            "uid": order.unit_uid,
            "order": order_name,
            "target": None,
            "target_unit": None,
        }
        if order_name in POSITION_ORDERS and order.waypoints:
            col, row = order.waypoints[0]
            sug["target"] = {
                "x": round(col / max(WAYPOINT_GRID_W - 1, 1), 4),
                "y": round(row / max(WAYPOINT_GRID_H - 1, 1), 4),
            }
        elif order_name in TARGET_ORDERS and order.target_idx is not None:
            if order.target_idx < len(enemy_units_list):
                enemy = enemy_units_list[order.target_idx]
                sug["target_unit"] = {
                    "uid": enemy.uid - MAX_UNITS,
                    "x": round(float(enemy.x), 4),
                    "y": round(float(enemy.y), 4),
                }
        out.append(sug)
    return out
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_pipeline.py -v`
Expected: 4 tests pass. The `test_lobnet_suggestions_included_when_model_provided` test constructs an untrained LoBNet — it produces random actions but the test only asserts the *shape* of the output, not quality.

- [ ] **Step 5: Commit**

```bash
git add advisor/pipeline.py tests/test_pipeline.py
git commit -m "advisor: pipeline — CV parse + LoBNet → structured context"
```

---

## Task 5: `advisor/claude_client.py`

**Files:**

- Create: `advisor/claude_client.py`
- Test: `tests/test_claude_client.py`

Real Anthropic wrapper. Uses `anthropic.Anthropic().messages.create(...)`. Sends the image as a base64 `image` content block followed by a `text` block (the user prompt). Parses the response text as JSON. Retries once with a stricter reminder if JSON parsing fails.

- [ ] **Step 1: Write the failing test**

Create `tests/test_claude_client.py`:

```python
from __future__ import annotations

import base64
import json
from unittest.mock import MagicMock

import pytest

from advisor.claude_client import AnthropicClaudeClient


def _fake_response(text: str):
    msg = MagicMock()
    block = MagicMock()
    block.text = text
    msg.content = [block]
    return msg


def test_generate_happy_path(monkeypatch):
    expected = {"summary": "s", "per_unit": [], "key_threats": []}
    fake_sdk = MagicMock()
    fake_sdk.messages.create.return_value = _fake_response(json.dumps(expected))

    client = AnthropicClaudeClient(sdk=fake_sdk, model="claude-opus-4-7")
    result = client.generate(b"\x89PNG\r\n...", {"cv_status": "ok",
                                                 "own_units": [],
                                                 "enemy_units": [],
                                                 "lobnet_suggestions": []})

    assert result == expected
    fake_sdk.messages.create.assert_called_once()
    call_kwargs = fake_sdk.messages.create.call_args.kwargs
    assert call_kwargs["model"] == "claude-opus-4-7"
    # message contains an image + text block
    user_msg = call_kwargs["messages"][0]
    image_blocks = [b for b in user_msg["content"] if b["type"] == "image"]
    text_blocks  = [b for b in user_msg["content"] if b["type"] == "text"]
    assert len(image_blocks) == 1
    assert len(text_blocks) == 1
    assert image_blocks[0]["source"]["type"] == "base64"
    # b64 round-trip
    assert base64.b64decode(image_blocks[0]["source"]["data"]).startswith(b"\x89PNG")


def test_generate_retries_on_bad_json():
    fake_sdk = MagicMock()
    fake_sdk.messages.create.side_effect = [
        _fake_response("not json at all"),
        _fake_response(json.dumps({"summary": "recovered",
                                   "per_unit": [], "key_threats": []})),
    ]
    client = AnthropicClaudeClient(sdk=fake_sdk, model="claude-opus-4-7")
    result = client.generate(b"\x89PNG", {"cv_status": "ok",
                                          "own_units": [],
                                          "enemy_units": [],
                                          "lobnet_suggestions": []})
    assert result["summary"] == "recovered"
    assert fake_sdk.messages.create.call_count == 2


def test_generate_two_failures_raises():
    fake_sdk = MagicMock()
    fake_sdk.messages.create.side_effect = [
        _fake_response("nope"),
        _fake_response("still nope"),
    ]
    client = AnthropicClaudeClient(sdk=fake_sdk, model="claude-opus-4-7")
    with pytest.raises(RuntimeError, match="malformed JSON"):
        client.generate(b"\x89PNG", {"cv_status": "ok",
                                     "own_units": [],
                                     "enemy_units": [],
                                     "lobnet_suggestions": []})
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_claude_client.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'advisor.claude_client'`.

- [ ] **Step 3: Implement `advisor/claude_client.py`**

Create `advisor/claude_client.py`:

```python
"""Anthropic SDK wrapper for the screenshot advisor."""
from __future__ import annotations

import base64
import json
from typing import Any

from advisor.prompt import system_prompt, user_prompt


def _detect_media_type(image_bytes: bytes) -> str:
    if image_bytes.startswith(b"\x89PNG"):
        return "image/png"
    if image_bytes[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if image_bytes[:4] == b"RIFF" and image_bytes[8:12] == b"WEBP":
        return "image/webp"
    return "image/png"  # best-effort default


class AnthropicClaudeClient:
    """Thin wrapper around anthropic.Anthropic. Inject `sdk` for testing."""

    def __init__(self, sdk, model: str, max_tokens: int = 1500):
        self._sdk = sdk
        self._model = model
        self._max_tokens = max_tokens

    def generate(self, image_bytes: bytes, context: dict[str, Any]) -> dict[str, Any]:
        media_type = _detect_media_type(image_bytes)
        b64 = base64.b64encode(image_bytes).decode("ascii")

        messages = [{
            "role": "user",
            "content": [
                {"type": "image",
                 "source": {"type": "base64",
                            "media_type": media_type,
                            "data": b64}},
                {"type": "text", "text": user_prompt(context)},
            ],
        }]

        # First attempt
        resp = self._sdk.messages.create(
            model=self._model,
            max_tokens=self._max_tokens,
            system=system_prompt(),
            messages=messages,
        )
        text = resp.content[0].text
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        # Retry with stricter reminder
        messages.append({"role": "assistant", "content": text})
        messages.append({
            "role": "user",
            "content": "Your previous response was not valid JSON. "
                       "Respond with a single JSON object matching the schema "
                       "and nothing else. No code fences, no prose.",
        })
        resp = self._sdk.messages.create(
            model=self._model,
            max_tokens=self._max_tokens,
            system=system_prompt(),
            messages=messages,
        )
        text = resp.content[0].text
        try:
            return json.loads(text)
        except json.JSONDecodeError as e:
            raise RuntimeError(f"Claude returned malformed JSON twice: {e}") from e


def build_default_client():
    """Factory using the real Anthropic SDK and settings from env."""
    import anthropic
    from advisor import settings

    settings.require_api_key()
    sdk = anthropic.Anthropic()
    return AnthropicClaudeClient(sdk=sdk, model=settings.ANTHROPIC_MODEL)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_claude_client.py -v`
Expected: 3 tests pass.

- [ ] **Step 5: Commit**

```bash
git add advisor/claude_client.py tests/test_claude_client.py
git commit -m "advisor: Anthropic client wrapper with retry-once on bad JSON"
```

---

## Task 6: `advise_server.py` — FastAPI endpoints

**Files:**

- Create: `advise_server.py`
- Test: `tests/test_advise_server.py`

Responsibilities:

- On startup, load the LoBNet checkpoint from `settings.CHECKPOINT_PATH`. If missing, log and continue with `model=None` (pipeline works without LoBNet).
- `GET /` returns the HTML from `web/index.html`.
- `POST /advise` accepts multipart `image` field; calls `advise(bytes, model=..., claude_client=...)`; returns the dict as JSON.
- On `ValueError("could_not_decode")` → `400 {"error": "could_not_decode"}`.
- On any other exception from Claude → `502 {"error": str(e)}`.
- Dependency-injectable: `app.state.model` and `app.state.claude_client` so tests can override.

- [ ] **Step 1: Write the failing test**

Create `tests/test_advise_server.py`:

```python
from __future__ import annotations

import cv2
import numpy as np
from fastapi.testclient import TestClient

from advise_server import create_app


class FakeClient:
    def __init__(self, response=None):
        self.response = response or {"summary": "hi",
                                     "per_unit": [],
                                     "key_threats": []}
        self.calls = 0

    def generate(self, image_bytes, context):
        self.calls += 1
        return self.response


def _png_bytes() -> bytes:
    img = np.full((10, 10, 3), 128, dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes()


def test_root_serves_html():
    app = create_app(model=None, claude_client=FakeClient())
    with TestClient(app) as tc:
        r = tc.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    assert "<html" in r.text.lower()


def test_advise_happy_path():
    fake = FakeClient()
    app = create_app(model=None, claude_client=fake)
    with TestClient(app) as tc:
        r = tc.post("/advise",
                    files={"image": ("s.png", _png_bytes(), "image/png")})
    assert r.status_code == 200
    assert r.json() == fake.response
    assert fake.calls == 1


def test_advise_bad_image():
    app = create_app(model=None, claude_client=FakeClient())
    with TestClient(app) as tc:
        r = tc.post("/advise",
                    files={"image": ("bad.png", b"not an image", "image/png")})
    assert r.status_code == 400
    assert r.json()["error"] == "could_not_decode"


def test_advise_upstream_error():
    class BoomClient:
        def generate(self, *a, **k):
            raise RuntimeError("anthropic 500")

    app = create_app(model=None, claude_client=BoomClient())
    with TestClient(app) as tc:
        r = tc.post("/advise",
                    files={"image": ("s.png", _png_bytes(), "image/png")})
    assert r.status_code == 502
    assert "anthropic 500" in r.json()["error"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_advise_server.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'advise_server'`.

- [ ] **Step 3: Implement `advise_server.py`**

Create `advise_server.py` in the project root:

```python
"""FastAPI app for the Lines of Battle screenshot advisor.

Run:
    export ANTHROPIC_API_KEY=sk-...
    python advise_server.py
"""
from __future__ import annotations

import sys
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse

from advisor.pipeline import advise, ClaudeClientProtocol
from advisor import settings


_WEB_DIR = Path(__file__).parent / "web"


def _load_model():
    """Load the LoBNet checkpoint. Return None if not found."""
    ckpt = Path(settings.CHECKPOINT_PATH)
    if not ckpt.exists():
        print(f"[advise_server] WARNING: checkpoint not found at {ckpt}; "
              f"LoBNet suggestions will be skipped.", file=sys.stderr)
        return None

    import torch
    from config import DEVICE, MODEL_CFG
    from models.lob_net import LoBNet

    model = LoBNet(MODEL_CFG).to(DEVICE)
    state = torch.load(ckpt, map_location=DEVICE)["model_state"]
    model.load_state_dict(state)
    model.eval()
    print(f"[advise_server] loaded LoBNet from {ckpt} ({model.num_parameters:,} params)")
    return model


def create_app(*, model, claude_client: ClaudeClientProtocol) -> FastAPI:
    app = FastAPI(title="Lines of Battle Screenshot Advisor")
    app.state.model = model
    app.state.claude_client = claude_client

    @app.get("/", response_class=HTMLResponse)
    def index():
        html_path = _WEB_DIR / "index.html"
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.post("/advise")
    async def advise_endpoint(image: UploadFile = File(...)):
        image_bytes = await image.read()
        try:
            result = advise(
                image_bytes,
                model=app.state.model,
                claude_client=app.state.claude_client,
            )
        except ValueError as e:
            return JSONResponse(status_code=400, content={"error": str(e)})
        except Exception as e:
            return JSONResponse(status_code=502, content={"error": str(e)})
        return result

    return app


def main():
    import uvicorn
    from advisor.claude_client import build_default_client

    model = _load_model()
    claude_client = build_default_client()
    app = create_app(model=model, claude_client=claude_client)
    print(f"[advise_server] listening on http://{settings.HOST}:{settings.PORT}")
    uvicorn.run(app, host=settings.HOST, port=settings.PORT, log_level="warning")


if __name__ == "__main__":
    main()
```

Also create a placeholder `web/index.html` so `test_root_serves_html` passes — full UI lands in Task 7.

Create `web/index.html`:

```html
<!doctype html>
<html><head><meta charset="utf-8"><title>LoB Advisor</title></head>
<body><h1>Lines of Battle Advisor</h1><p>Placeholder — UI in Task 7.</p></body>
</html>
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_advise_server.py -v`
Expected: 4 tests pass.

- [ ] **Step 5: Run the full test suite**

Run: `pytest tests/ -v`
Expected: all tests pass (settings + prompt + pipeline + claude_client + server).

- [ ] **Step 6: Commit**

```bash
git add advise_server.py web/index.html tests/test_advise_server.py
git commit -m "advisor: FastAPI server with /advise endpoint"
```

---

## Task 7: `web/index.html` — drag-and-drop UI

**Files:**

- Modify: `web/index.html` (replace placeholder)

No automated test — visual inspection only.

UI behavior:

- Drag-and-drop zone. Dropping, pasting (Cmd+V), or clicking-to-select an image fires `/advise`.
- While awaiting response, shows "Thinking…".
- On response: renders `key_threats` as a bulleted list above, `summary` as paragraphs, `per_unit` as a table with columns Unit / Order / Reason.
- On 400/502: renders the `error` field in red.

- [ ] **Step 1: Replace `web/index.html`**

Overwrite `web/index.html` with:

```html
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Lines of Battle Advisor</title>
<style>
  body { font-family: -apple-system, system-ui, sans-serif;
         max-width: 900px; margin: 2rem auto; padding: 0 1rem;
         background: #fafaf7; color: #222; }
  h1 { margin-top: 0; }
  #drop {
    border: 3px dashed #aaa; border-radius: 10px;
    padding: 3rem; text-align: center; color: #666;
    cursor: pointer; transition: background 0.15s;
  }
  #drop.hover { background: #eef5ff; border-color: #3b82f6; }
  #drop input { display: none; }
  #status { margin: 1rem 0; font-style: italic; color: #666; }
  #error  { margin: 1rem 0; color: #b00; white-space: pre-wrap; }
  #preview img { max-width: 100%; margin-top: 1rem; border-radius: 6px; }
  h2 { border-bottom: 1px solid #ddd; padding-bottom: 0.25rem;
       margin-top: 2rem; }
  table { width: 100%; border-collapse: collapse; margin-top: 0.5rem; }
  th, td { text-align: left; padding: 0.5rem;
           border-bottom: 1px solid #eee; vertical-align: top; }
  th { background: #f0efe8; }
  ul.threats { padding-left: 1.2rem; }
</style>
</head>
<body>
<h1>Lines of Battle Advisor</h1>
<p>Drop, paste (Cmd+V), or click to upload a screenshot.</p>

<label id="drop">
  <input type="file" accept="image/*" id="file">
  <span id="drop-text">Drop screenshot here</span>
</label>

<div id="status"></div>
<div id="error"></div>
<div id="preview"></div>

<section id="result" hidden>
  <h2>Key threats</h2>
  <ul id="threats" class="threats"></ul>
  <h2>Summary</h2>
  <div id="summary"></div>
  <h2>Per-unit orders</h2>
  <table>
    <thead><tr><th>Unit</th><th>Order</th><th>Reason</th></tr></thead>
    <tbody id="perunit"></tbody>
  </table>
</section>

<script>
const drop = document.getElementById('drop');
const fileInput = document.getElementById('file');
const dropText = document.getElementById('drop-text');
const statusEl = document.getElementById('status');
const errorEl = document.getElementById('error');
const previewEl = document.getElementById('preview');
const resultEl = document.getElementById('result');

function setStatus(msg) { statusEl.textContent = msg; }
function setError(msg)  { errorEl.textContent  = msg; }

function renderResult(r) {
  document.getElementById('threats').innerHTML =
    (r.key_threats || []).map(t => `<li>${escapeHtml(t)}</li>`).join('');
  document.getElementById('summary').innerHTML =
    (r.summary || '').split(/\n\n+/)
      .map(p => `<p>${escapeHtml(p)}</p>`).join('');
  document.getElementById('perunit').innerHTML =
    (r.per_unit || []).map(u => `
      <tr><td>${escapeHtml(u.unit)}</td>
          <td>${escapeHtml(u.order)}</td>
          <td>${escapeHtml(u.reason)}</td></tr>`).join('');
  resultEl.hidden = false;
}

function escapeHtml(s) {
  return String(s ?? '').replace(/[&<>"']/g, c => (
    {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]
  ));
}

async function send(file) {
  if (!file) return;
  setError(''); resultEl.hidden = true;
  previewEl.innerHTML = `<img src="${URL.createObjectURL(file)}">`;
  setStatus('Thinking…');

  const fd = new FormData();
  fd.append('image', file);
  try {
    const resp = await fetch('/advise', { method: 'POST', body: fd });
    const data = await resp.json();
    if (!resp.ok) {
      setStatus('');
      setError(`Error (${resp.status}): ${data.error || 'unknown'}`);
      return;
    }
    setStatus('');
    renderResult(data);
  } catch (e) {
    setStatus('');
    setError('Network error: ' + e.message);
  }
}

['dragenter','dragover'].forEach(ev =>
  drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add('hover'); }));
['dragleave','drop'].forEach(ev =>
  drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove('hover'); }));
drop.addEventListener('drop', e => {
  const f = e.dataTransfer.files[0];
  if (f) send(f);
});
fileInput.addEventListener('change', e => send(e.target.files[0]));
window.addEventListener('paste', e => {
  const item = [...(e.clipboardData?.items || [])]
    .find(i => i.type.startsWith('image/'));
  if (item) send(item.getAsFile());
});
</script>
</body>
</html>
```

- [ ] **Step 2: Manual smoke test**

Run:

```bash
export ANTHROPIC_API_KEY=sk-...
python advise_server.py
```

Open `http://127.0.0.1:5001` in a browser. Drag in any Lines of Battle screenshot. Expected:

- Preview image appears.
- "Thinking…" status.
- Within ~5-15s: key threats list, summary paragraph(s), per-unit table populated.

If you don't have a Lines of Battle screenshot handy, any JPEG/PNG will do — Claude will return advice grounded in whatever it sees (possibly with `cv_status: no_units_detected`).

- [ ] **Step 3: Commit**

```bash
git add web/index.html
git commit -m "advisor: drag-and-drop UI with key threats, summary, per-unit table"
```

---

## Self-Review

### Spec coverage

| Spec section | Plan task(s) |
|---|---|
| Pipeline (CV → LoBNet → Claude) | Task 4 |
| CV-failure fallback | Task 4 (test_cv_failure_still_calls_claude) |
| `advisor/pipeline.py` | Task 4 |
| `advisor/claude_client.py` | Task 5 |
| `advisor/prompt.py` | Task 3 |
| `advisor/settings.py` + env vars | Task 2 |
| `advise_server.py` (FastAPI) | Task 6 |
| `web/index.html` | Tasks 6 (placeholder), 7 (full UI) |
| Request contract (multipart `image`) | Task 6 (test_advise_happy_path) |
| Claude input context JSON shape | Task 4 (test_*_context) |
| Claude output contract (summary / per_unit / key_threats) | Task 3 (system prompt), Task 7 (UI renders all three) |
| Error handling: invalid image → 400 | Task 6 (test_advise_bad_image) |
| Error handling: Anthropic error → 502 | Task 6 (test_advise_upstream_error) |
| Error handling: malformed JSON retry | Task 5 (test_generate_retries_on_bad_json / two_failures_raises) |
| Missing API key → fail loudly | Task 2 (test_require_api_key_missing) + Task 5 (build_default_client) |
| Testing: `test_pipeline_happy_path` | Task 4 |
| Testing: `test_pipeline_cv_failure` | Task 4 |
| Testing: `test_advise_endpoint` | Task 6 |
| Leaves `server.py` / `extension/` untouched | No task modifies these |
| Assumes user plays Blue | Task 4 (own = Team.BLUE hard-wired) |

All spec sections covered.

### Placeholder scan

No `TBD`/`TODO` entries. Every step that writes code includes the full code. Every test step shows an exact `pytest` invocation and expected outcome.

### Type / naming consistency

- `ClaudeClientProtocol.generate(image_bytes, context) -> dict` — consistent across `pipeline.py`, test fakes, and `claude_client.AnthropicClaudeClient`.
- `advise(image_bytes, *, model, claude_client)` — same signature in Task 4, Task 6, and all tests.
- `create_app(*, model, claude_client)` — same in Task 6 impl and tests.
- Context keys (`own_units`, `enemy_units`, `lobnet_suggestions`, `cv_status`) — consistent between prompt tests, pipeline tests, and spec.
- Response keys (`summary`, `per_unit`, `key_threats`) — consistent in system prompt, UI, tests.
