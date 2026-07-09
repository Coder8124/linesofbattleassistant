/**
 * content.js — Lines of Battle AI Bot (content script)
 *
 * Runs inside linesofbattle.net. On each planning phase:
 *   1. Reads the game state from the page's JavaScript globals.
 *   2. POSTs it to the local Python inference server (localhost:5001).
 *   3. Receives back a list of orders and executes them via game input events.
 *
 * HOW GAME STATE IS READ
 * ─────────────────────
 * linesofbattle.net is a Phaser 3 / custom-canvas game.  We try three
 * strategies in order:
 *   A. window.__lob_state   — if the game exposes a state object directly
 *   B. Phaser game instance — window.game.scene.scenes[0]
 *   C. Canvas pixel scan    — fallback; sends a screenshot to the server
 *      and lets the Python CV pipeline handle state extraction
 *
 * Once the game's internal variable names are known (use DevTools console
 * on linesofbattle.net to inspect window.*), update GAME_STATE_PATH below.
 */

'use strict';

// ── Configuration ──────────────────────────────────────────────────────────

const SERVER_URL   = 'http://localhost:5001/predict';
const POLL_MS      = 1500;   // how often to check if planning phase started
const BOT_TEAM     = 'blue'; // 'blue' or 'red'

// Path to the game's state in the JS global scope.
// Inspect window.* in DevTools on linesofbattle.net and update this.
// Common Phaser patterns:
//   window.game.scene.scenes[0].units
//   window.game.scene.scenes[0].gameState
const GAME_STATE_PATH = null; // set to e.g. ['game','scene','scenes','0'] once known

// ── State ──────────────────────────────────────────────────────────────────

let botEnabled  = false;
let advisorMode = false;
let polling     = false;
let lastTurnId  = -1;

// ── Recording (exact-state training-data capture) ───────────────────────────
let recording       = false;
let recordPolling   = false;
let recordedTurns   = [];   // one live-state snapshot per planning phase
let lastRecordedTurn= -1;
const RECORD_KEY    = 'lob_recorded_turns';

// ── Popup message listener ──────────────────────────────────────────────────

chrome.runtime.onMessage.addListener((msg) => {
  if (msg.type === 'SET_ENABLED') {
    botEnabled  = msg.enabled;
    advisorMode = !!(msg.advisor);
    const label = !msg.enabled ? '⏹ Bot disabled' : msg.advisor ? '📋 Advisor mode' : '▶ Bot enabled';
    log(label);
    if (botEnabled && !polling) startPolling();
  }
  if (msg.type === 'GET_ADVICE') {
    getAdviceNow();
  }
  if (msg.type === 'INSPECT') {
    inspectPageGlobals();
  }
  if (msg.type === 'DEEP_INSPECT') {
    deepInspect();
  }
  if (msg.type === 'READ_GAME_CONTEXT') {
    readGameContext();
  }
  if (msg.type === 'READ_GAME') {
    readGameObject();
  }
  if (msg.type === 'READ_LIVE_STATE') {
    readLiveState();
  }
  if (msg.type === 'SET_RECORDING') {
    setRecording(!!msg.recording);
  }
  if (msg.type === 'DOWNLOAD_RECORDING') {
    downloadRecording();
  }
  if (msg.type === 'CLEAR_RECORDING') {
    recordedTurns = [];
    lastRecordedTurn = -1;
    chrome.storage.local.set({ [RECORD_KEY]: [] });
    log('🗑 Recording buffer cleared');
  }
});

// ── Recording loop ──────────────────────────────────────────────────────────
// Captures one exact game-state snapshot per planning phase. The Python
// converter (scripts/convert_recordings.py) turns consecutive snapshots into
// (state, action) training samples — far cleaner labels than parsing video.

function setRecording(on) {
  recording = on;
  if (on) {
    chrome.storage.local.get([RECORD_KEY], (res) => {
      recordedTurns = Array.isArray(res[RECORD_KEY]) ? res[RECORD_KEY] : [];
      log(`⏺ Recording (${recordedTurns.length} turns buffered)`);
      if (!recordPolling) startRecordLoop();
    });
  } else {
    log(`⏹ Recording stopped (${recordedTurns.length} turns captured)`);
  }
}

function startRecordLoop() {
  recordPolling = true;
  (async function loop() {
    while (recording) {
      await sleep(POLL_MS);
      try {
        const live = await getLiveState();
        if (!live || live.error || !live.turnVisible) continue;
        if (live.turn === lastRecordedTurn) continue;
        lastRecordedTurn = live.turn;
        // Store the full unit list + turn + own-player id; drop display-only fields.
        recordedTurns.push({
          turn:     live.turn,
          myUserId: live.myUserId,
          mapW:     live.mapW,
          mapH:     live.mapH,
          units:    live.units,
        });
        chrome.storage.local.set({ [RECORD_KEY]: recordedTurns });
        log(`⏺ turn ${live.turn} captured (${recordedTurns.length} total)`);
      } catch (e) {
        log('Record error: ' + e.message);
      }
    }
    recordPolling = false;
  })();
}

function downloadRecording() {
  chrome.storage.local.get([RECORD_KEY], (res) => {
    const turns = Array.isArray(res[RECORD_KEY]) ? res[RECORD_KEY] : recordedTurns;
    if (!turns.length) { log('No recorded turns to download'); return; }
    const jsonl = turns.map(t => JSON.stringify(t)).join('\n');
    const blob  = new Blob([jsonl], { type: 'application/x-ndjson' });
    const url   = URL.createObjectURL(blob);
    const a     = document.createElement('a');
    a.href = url;
    a.download = `lob_recording_${Date.now()}.jsonl`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
    log(`💾 Downloaded ${turns.length} turns. Clear buffer from popup to start fresh.`);
  });
}

// ── Polling loop ────────────────────────────────────────────────────────────

function startPolling() {
  polling = true;
  log('Polling for planning phase…');
  (async function loop() {
    while (botEnabled) {
      await sleep(POLL_MS);
      try {
        await tick();
      } catch (e) {
        log('Error: ' + e.message);
      }
    }
    polling = false;
  })();
}

async function getAdviceNow() {
  log('Fetching advice…');
  const live = await getLiveState();
  if (!live || live.error) { log('Could not read game state: ' + (live?.error ?? 'null')); return; }
  const state = liveStateToServerFormat(live);
  log(`  Units: ${state.own_units.length} own / ${state.enemy_units.length} enemy`);
  let orders, value;
  try {
    ({ orders, value } = await fetchOrders(state));
  } catch (e) {
    log('Server error: ' + e.message);
    return;
  }
  showAdvice(orders, value);
}

async function tick() {
  const live = await getLiveState();
  if (!live || live.error) return;

  const phase = { type: live.turnVisible ? 'planning' : 'unknown', turnId: live.turn };
  updateOverlay(phase);

  if (!live.turnVisible) return;
  if (live.turn === lastTurnId) return;

  log(`Turn ${live.turn} — planning phase`);
  lastTurnId = live.turn;

  // 1. Read game state
  const state = liveStateToServerFormat(live);
  log(`  Units detected: ${state.own_units.length} own / ${state.enemy_units.length} enemy`);

  // 2. Ask the model
  let orders, value;
  try {
    ({ orders, value } = await fetchOrders(state));
  } catch (e) {
    log('Server error: ' + e.message + ' — is server.py running?');
    return;
  }

  // 3. Execute or advise
  if (advisorMode) {
    showAdvice(orders, value);
  } else {
    log(`  Executing ${orders.length} orders…`);
    for (const order of orders) {
      await executeOrder(order, state);
      await sleep(120);
    }
    await confirmOrders();
    log('  Orders submitted.');
  }
}

// ── Phase detection ─────────────────────────────────────────────────────────
// Update this once you've inspected the DOM / JS during a real game.

function detectPhase() {
  // Strategy A: look for a known DOM element that appears during planning.
  // Common patterns in LoB: a timer bar, a "Submit Orders" button, etc.
  const submitBtn = document.querySelector(
    '[class*="submit"], [id*="submit"], [class*="order"], button[class*="plan"]'
  );
  if (submitBtn && isVisible(submitBtn)) {
    return { type: 'planning', turnId: getTurnId(), submitEl: submitBtn };
  }

  // Strategy B: check the JS game state for a phase property.
  const jsState = readJSPath(GAME_STATE_PATH);
  if (jsState && jsState.phase === 'planning') {
    return { type: 'planning', turnId: jsState.turn ?? Date.now(), submitEl: null };
  }

  // Strategy C: look for a canvas turn timer (pixel heuristic).
  // This is a last resort — prefer updating Strategy A/B.
  return { type: 'unknown', turnId: -1 };
}

function getTurnId() {
  // Try to read a turn counter from the JS state; fall back to a DOM number.
  const jsState = readJSPath(GAME_STATE_PATH);
  if (jsState?.turn != null) return jsState.turn;
  const turnEl = document.querySelector('[class*="turn"], [id*="turn"]');
  if (turnEl) return parseInt(turnEl.textContent) || Date.now();
  return Date.now();
}

// ── Game state reader ───────────────────────────────────────────────────────

function readGameState(phase) {
  // Try reading from JS globals first.
  const jsState = readJSPath(GAME_STATE_PATH);
  if (jsState && jsState.units) {
    return parseJSState(jsState);
  }

  // Fallback: scan canvas and send pixels to server for CV extraction.
  const canvas = document.querySelector('canvas');
  if (canvas) {
    return { source: 'canvas', imageDataUrl: canvas.toDataURL('image/jpeg', 0.8),
             own_units: [], enemy_units: [], terrain: null };
  }

  return { source: 'unknown', own_units: [], enemy_units: [], terrain: null };
}

function parseJSState(js) {
  /**
   * Convert the game's internal state format into our server's expected format.
   * UPDATE THIS once you know the actual field names from DevTools.
   *
   * Expected server format:
   * {
   *   own_units: [{ uid, x, y, hp, org, unit_type, is_routing }, …],
   *   enemy_units: [...],
   *   turn: int,
   *   vp_own: float,
   *   vp_enemy: float,
   *   source: 'js'
   * }
   */
  const own   = [];
  const enemy = [];

  for (const unit of (js.units ?? [])) {
    const obj = {
      uid:       unit.id ?? 0,
      x:         unit.x  ?? 0.5,      // normalised [0,1]; adjust if game uses pixels
      y:         unit.y  ?? 0.5,
      hp:        unit.hp  ?? 100,
      org:       unit.org ?? 100,
      unit_type: unit.type ?? 'line_infantry',
      is_routing: !!(unit.routing ?? unit.isRouting ?? false),
      angle:     unit.angle ?? unit.rotation ?? 0,
    };
    if ((unit.team ?? unit.player) === BOT_TEAM) own.push(obj);
    else enemy.push(obj);
  }

  return { source: 'js', own_units: own, enemy_units: enemy,
           turn: js.turn ?? 0, vp_own: js.vpBlue ?? 0, vp_enemy: js.vpRed ?? 0 };
}

// ── Live state → server format ──────────────────────────────────────────────

function liveStateToServerFormat(live) {
  const own = [], enemy = [];
  for (const u of (live.units ?? live.units_sample ?? [])) {
    const obj = {
      uid:        u.uid ?? 0,
      x:          u.x  ?? 0.5,
      y:          u.y  ?? 0.5,
      hp:         u.hp  ?? 100,
      org:        u.org ?? 100,
      unit_type:  u.unit_type ?? 'line_infantry',
      is_routing: !!(u.is_routing),
      angle:      u.angle ?? 0,
    };
    if (u.player === live.myUserId) own.push(obj);
    else enemy.push(obj);
  }
  return { source: 'js', own_units: own, enemy_units: enemy, turn: live.turn ?? 0, vp_own: 0, vp_enemy: 0 };
}

// ── Server request ──────────────────────────────────────────────────────────

async function fetchOrders(state) {
  const resp = await fetch(SERVER_URL, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(state),
  });
  if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
  const data = await resp.json();
  return { orders: data.orders, value: data.value };
}

// ── Order execution ─────────────────────────────────────────────────────────
// UPDATE click targets once you know the game's DOM / canvas layout.

async function executeOrder(order, state) {
  const ORDER_KEYS = { 0: '1', 1: '2', 2: '3', 3: '4', 4: '5' };

  // Find the canvas
  const canvas = document.querySelector('canvas');
  if (!canvas) return;

  const rect = canvas.getBoundingClientRect();

  // Helper: click at normalised canvas position
  const clickAt = (nx, ny) => {
    const x = rect.left + nx * rect.width;
    const y = rect.top  + ny * rect.height;
    canvas.dispatchEvent(new MouseEvent('click', { clientX: x, clientY: y, bubbles: true }));
  };

  // 1. Click unit to select it
  clickAt(order.unit_x, order.unit_y);
  await sleep(100);

  // 2. Press order hotkey
  const key = ORDER_KEYS[order.order_type] ?? '1';
  document.dispatchEvent(new KeyboardEvent('keydown', { key, bubbles: true }));
  await sleep(80);

  // 3. Click waypoint or target
  if (order.waypoint_x != null && order.waypoint_y != null) {
    clickAt(order.waypoint_x, order.waypoint_y);
  } else if (order.target_x != null && order.target_y != null) {
    clickAt(order.target_x, order.target_y);
  }
  await sleep(80);
}

async function confirmOrders() {
  // Try pressing Enter, or clicking a submit button if one exists.
  const submitBtn = document.querySelector(
    '[class*="submit"], [id*="submit"], button[class*="plan"]'
  );
  if (submitBtn) {
    submitBtn.click();
  } else {
    document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true }));
  }
}

// ── Page-world bridge ────────────────────────────────────────────────────────
// Content scripts run in an isolated world and can't read page JS globals.
// We ask background.js to use chrome.scripting.executeScript(world:'MAIN')
// which runs in the page's real JS context and bypasses CSP.

function execInMainWorld(type, extra = {}) {
  return new Promise((resolve) => {
    chrome.runtime.sendMessage({ type, ...extra }, (resp) => {
      resolve(resp?.result ?? null);
    });
  });
}

async function inspectPageGlobals() {
  log('Scanning page globals…');
  const globals = await execInMainWorld('EXEC_MAIN_WORLD');
  if (!globals) { log('Inspect failed — check extension permissions'); return; }
  console.log('[LoBBot] Page globals:', globals);
  const lines = Object.entries(globals).map(([k,v]) => `${k}: ${v}`);
  showInspectResults(lines);
}

async function readGameStateFromPage(path) {
  return execInMainWorld('EXEC_READ_PATH', { path });
}

async function getLiveState() {
  return new Promise((resolve) => {
    chrome.runtime.sendMessage({ type: 'GET_LIVE_STATE' }, (resp) => resolve(resp?.result ?? null));
  });
}

async function readLiveState() {
  log('Reading live state…');
  const s = await getLiveState();
  if (!s) { log('Failed'); return; }
  console.log('[LoBBot] Live state:', s);
  const display = { ...s, units: undefined }; // exclude full units array from overlay
  const lines = Object.entries(display)
    .filter(([k]) => k !== 'units')
    .map(([k, v]) => `${k}: ${typeof v === 'object' ? JSON.stringify(v).slice(0, 160) : String(v)}`);
  showInspectResults(lines);
}

async function readGameObject() {
  log('Reading game object…');
  const result = await new Promise((resolve) => {
    chrome.runtime.sendMessage({ type: 'READ_GAME' }, (resp) => resolve(resp?.result ?? null));
  });
  if (!result) { log('Read failed'); return; }
  console.log('[LoBBot] Game object:', result);
  const lines = Object.entries(result).map(([k, v]) =>
    `${k}: ${typeof v === 'object' ? JSON.stringify(v).slice(0, 150) : String(v).slice(0, 150)}`
  );
  showInspectResults(lines);
}

async function readGameContext() {
  log('Reading game context…');
  const result = await new Promise((resolve) => {
    chrome.runtime.sendMessage({ type: 'READ_GAME_CONTEXT' }, (resp) => {
      resolve(resp?.result ?? null);
    });
  });
  if (!result) { log('Read failed'); return; }
  console.log('[LoBBot] Game context:', result);
  const lines = Object.entries(result).map(([k, v]) =>
    `${k}: ${typeof v === 'object' ? JSON.stringify(v).slice(0, 150) : String(v).slice(0, 150)}`
  );
  showInspectResults(lines);
}

async function deepInspect() {
  log('Deep inspecting…');
  const result = await new Promise((resolve) => {
    chrome.runtime.sendMessage({ type: 'DEEP_INSPECT' }, (resp) => {
      resolve(resp?.result ?? null);
    });
  });
  if (!result) { log('Deep inspect failed'); return; }
  console.log('[LoBBot] Deep inspect:', result);
  const lines = Object.entries(result).map(([k, v]) =>
    `${k}: ${typeof v === 'object' ? JSON.stringify(v).slice(0, 120) : String(v).slice(0, 120)}`
  );
  showInspectResults(lines);
}

// ── Helpers ─────────────────────────────────────────────────────────────────

function readJSPath(path) {
  if (!path) return null;
  let obj = window;
  for (const key of path) {
    if (obj == null) return null;
    obj = obj[key];
  }
  return obj ?? null;
}

function isVisible(el) {
  const r = el.getBoundingClientRect();
  return r.width > 0 && r.height > 0 && window.getComputedStyle(el).display !== 'none';
}

function sleep(ms) { return new Promise(r => setTimeout(r, ms)); }

function log(msg) {
  console.log(`[LoBBot] ${msg}`);
  updateOverlayLog(msg);
}

// ── On-page overlay (shows bot status without opening popup) ────────────────

const ORDER_LABELS = ['Move', 'Seek', 'Shoot', 'Fire+Adv', 'Fallback'];

let overlay, overlayLog, overlayStatus, overlayAdvice;

function createOverlay() {
  overlay = document.createElement('div');
  overlay.id = 'lob-bot-overlay';
  overlay.style.cssText = `
    position: fixed; bottom: 12px; right: 12px; z-index: 99999;
    background: rgba(0,0,0,0.88); color: #e8d98b; font: 12px monospace;
    padding: 8px 12px; border-radius: 6px; min-width: 260px; max-width: 380px;
    max-height: 320px; overflow-y: scroll;
    border: 1px solid #7a6a2a; pointer-events: auto; cursor: default;
  `;
  overlayStatus = document.createElement('div');
  overlayStatus.style.fontWeight = 'bold';
  overlayStatus.textContent = '⏹ LoBBot disabled';

  overlayLog = document.createElement('div');
  overlayLog.style.cssText = 'margin-top:4px; font-size:11px; opacity:0.7;';

  overlayAdvice = document.createElement('div');
  overlayAdvice.style.cssText = 'margin-top:6px; font-size:11px; line-height:1.6;';

  overlay.appendChild(overlayStatus);
  overlay.appendChild(overlayLog);
  overlay.appendChild(overlayAdvice);
  document.body.appendChild(overlay);
}

function updateOverlay(phase) {
  if (!overlay) return;
  overlayStatus.textContent = botEnabled
    ? (advisorMode
        ? (phase.type === 'planning' ? '📋 Advisor — planning' : '📋 Advisor — waiting…')
        : (phase.type === 'planning' ? '🟢 Bot — planning' : '🟡 Bot — waiting…'))
    : '⏹ LoBBot disabled';
}

function updateOverlayLog(msg) {
  if (!overlayLog) return;
  overlayLog.textContent = msg.slice(0, 80);
}

function showAdvice(orders, value) {
  if (!overlayAdvice) return;
  if (!orders.length) {
    overlayAdvice.textContent = 'No orders suggested.';
    return;
  }
  const winPct = Math.round((value + 1) / 2 * 100); // value is [-1,1], map to [0,100]
  let html = `<span style="opacity:0.6">Win est: ${winPct}%</span><br>`;
  for (const o of orders) {
    const label = ORDER_LABELS[o.order_type] ?? `Order ${o.order_type}`;
    let detail = '';
    if (o.waypoint_x != null) detail = ` → (${(o.waypoint_x*100).toFixed(0)}%, ${(o.waypoint_y*100).toFixed(0)}%)`;
    else if (o.target_uid != null) detail = ` → unit #${o.target_uid}`;
    html += `U${o.uid}: <b>${label}</b>${detail}<br>`;
  }
  overlayAdvice.innerHTML = html;
  log(`Advice: ${orders.map(o => `U${o.uid}:${ORDER_LABELS[o.order_type]??o.order_type}`).join(' | ')}`);
}

function showInspectResults(lines) {
  if (!overlayAdvice) return;
  if (!lines.length) {
    overlayAdvice.textContent = 'No globals found.';
    return;
  }
  overlayAdvice.innerHTML = '<b>Page globals:</b><br>' +
    lines.map(l => `<span style="opacity:0.85">${l.replace(/</g,'&lt;')}</span>`).join('<br>');
  log(`Found ${lines.length} globals`);
}

// Initialise overlay once DOM is ready
if (document.body) createOverlay();
else document.addEventListener('DOMContentLoaded', createOverlay);
