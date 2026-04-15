'use strict';

// Open the side panel when the toolbar icon is clicked.
chrome.action.onClicked.addListener((tab) => {
  chrome.sidePanel.open({ tabId: tab.id });
});

// Execute a function in the page's MAIN world (bypasses CSP and isolated-world limits).
chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  if (msg.type === 'EXEC_MAIN_WORLD') {
    const tabId = sender.tab?.id;
    if (!tabId) { sendResponse({ error: 'no tab' }); return true; }

    chrome.scripting.executeScript({
      target: { tabId },
      world: 'MAIN',
      func: _mainWorldInspect,
    }).then(results => {
      sendResponse({ result: results[0]?.result ?? null });
    }).catch(e => {
      sendResponse({ error: e.message });
    });

    return true; // keep channel open for async sendResponse
  }

  if (msg.type === 'DEEP_INSPECT') {
    const tabId = sender.tab?.id;
    if (!tabId) { sendResponse({ error: 'no tab' }); return true; }

    chrome.scripting.executeScript({
      target: { tabId },
      world: 'MAIN',
      func: _mainWorldDeepInspect,
    }).then(results => {
      sendResponse({ result: results[0]?.result ?? null });
    }).catch(e => {
      sendResponse({ error: e.message });
    });

    return true;
  }

  if (msg.type === 'GET_LIVE_STATE') {
    const tabId = sender.tab?.id;
    if (!tabId) { sendResponse({ error: 'no tab' }); return true; }
    chrome.scripting.executeScript({
      target: { tabId }, world: 'MAIN', func: _mainWorldGetLiveState,
    }).then(r => sendResponse({ result: r[0]?.result ?? null }))
      .catch(e => sendResponse({ error: e.message }));
    return true;
  }

  if (msg.type === 'READ_GAME') {
    const tabId = sender.tab?.id;
    if (!tabId) { sendResponse({ error: 'no tab' }); return true; }
    chrome.scripting.executeScript({
      target: { tabId }, world: 'MAIN', func: _mainWorldReadGame,
    }).then(r => sendResponse({ result: r[0]?.result ?? null }))
      .catch(e => sendResponse({ error: e.message }));
    return true;
  }

  if (msg.type === 'READ_GAME_CONTEXT') {
    const tabId = sender.tab?.id;
    if (!tabId) { sendResponse({ error: 'no tab' }); return true; }
    chrome.scripting.executeScript({
      target: { tabId }, world: 'MAIN', func: _mainWorldReadGameContext,
    }).then(r => sendResponse({ result: r[0]?.result ?? null }))
      .catch(e => sendResponse({ error: e.message }));
    return true;
  }

  if (msg.type === 'EXEC_READ_PATH') {
    const tabId = sender.tab?.id;
    if (!tabId) { sendResponse({ error: 'no tab' }); return true; }

    chrome.scripting.executeScript({
      target: { tabId },
      world: 'MAIN',
      func: _mainWorldReadPath,
      args: [msg.path],
    }).then(results => {
      sendResponse({ result: results[0]?.result ?? null });
    }).catch(e => {
      sendResponse({ error: e.message });
    });

    return true;
  }
});

// Runs in the page's MAIN world — scans window for non-native objects
function _mainWorldInspect() {
  const skip = new Set([
    'window','self','top','parent','frames','document','location','history',
    'navigator','screen','performance','crypto','console','alert','confirm',
    'prompt','fetch','XMLHttpRequest','WebSocket','Worker','localStorage',
    'sessionStorage','indexedDB','caches','speechSynthesis','customElements',
    'visualViewport','trustedTypes','crossOriginIsolated','isSecureContext',
    'originAgentCluster','scheduler','reportingObserver',
  ]);
  const results = {};
  for (const key of Object.keys(window)) {
    if (skip.has(key)) continue;
    try {
      const val = window[key];
      if (val === null || val === undefined) continue;
      const t = typeof val;
      if (t === 'function') continue;
      if (t === 'object') {
        const keys = Object.keys(val).slice(0, 30);
        results[key] = '{' + keys.join(', ') + '}';
      } else {
        results[key] = String(val).slice(0, 100);
      }
    } catch(e) {}
  }
  return results;
}

// Runs in the page's MAIN world — deep inspects Synapse + React fiber for game state
function _mainWorldDeepInspect() {
  const out = {};

  // 1. Drill into CapacitorUtils.Synapse — use getOwnPropertyNames to catch non-enumerable
  try {
    const synapse = window.CapacitorUtils?.Synapse;
    if (synapse) {
      const enumKeys   = Object.keys(synapse);
      const allKeys    = Object.getOwnPropertyNames(synapse);
      const protoKeys  = Object.getOwnPropertyNames(Object.getPrototypeOf(synapse) ?? {});
      out.Synapse_enum_keys  = enumKeys.slice(0, 50);
      out.Synapse_all_keys   = allKeys.slice(0, 50);
      out.Synapse_proto_keys = protoKeys.filter(k => k !== 'constructor').slice(0, 30);
      out.Synapse_type       = Object.prototype.toString.call(synapse);
      // Try calling common store accessors
      for (const k of ['getState','state','store','get','data','subscribe'].filter(k => typeof synapse[k] === 'function')) {
        try { const v = synapse[k](); out['Synapse.' + k + '()'] = JSON.stringify(v).slice(0, 200); } catch(e) {}
      }
      // Try reading all allKeys values
      for (const k of allKeys.slice(0, 30)) {
        try {
          const v = synapse[k];
          const t = typeof v;
          if (t === 'function') out['Synapse.' + k] = 'fn';
          else if (t === 'object' && v !== null) out['Synapse.' + k] = '{' + Object.getOwnPropertyNames(v).slice(0,15).join(', ') + '}';
          else out['Synapse.' + k] = String(v).slice(0, 120);
        } catch(e) {}
      }
    } else {
      out.Synapse = 'not found';
    }
  } catch(e) { out.Synapse_err = e.message; }

  // 2. Find React fiber — search ALL elements for __reactFiber / __reactContainer keys
  try {
    const fiberPrefixes = ['__reactFiber$', '__reactInternalInstance$', '__reactContainer$'];
    let fiberEl = null, fiberKey = null;

    // Check common root candidates first, then scan body children
    const candidates = [
      document.getElementById('root'),
      document.getElementById('app'),
      document.getElementById('ion-app'),
      document.querySelector('ion-app'),
      document.querySelector('#ionic-app'),
      document.body,
      ...Array.from(document.body.children),
      ...Array.from(document.body.querySelectorAll('div,ion-app,ion-router-outlet')).slice(0, 20),
    ].filter(Boolean);

    for (const el of candidates) {
      const key = Object.keys(el).find(k => fiberPrefixes.some(p => k.startsWith(p)));
      if (key) { fiberEl = el; fiberKey = key; break; }
    }

    if (fiberEl && fiberKey) {
      out.react_fiber_found = `${fiberEl.tagName}#${fiberEl.id || '?'} key=${fiberKey}`;
      const gameKeys = ['unit','turn','phase','player','game','army','order','state','board','troop','battle','map','terrain','command'];
      let fiber = fiberEl[fiberKey];
      let depth = 0;
      const hits = [];

      while (fiber && depth < 500) {
        try {
          // Check memoizedState chain
          let s = fiber.memoizedState;
          while (s) {
            const mv = s.memoizedState ?? s.queue?.lastRenderedState;
            if (mv && typeof mv === 'object' && !Array.isArray(mv)) {
              const keys = Object.keys(mv);
              const match = keys.filter(k => gameKeys.some(g => k.toLowerCase().includes(g)));
              if (match.length) {
                hits.push({ depth, stateKeys: keys.slice(0, 20), matchedKeys: match });
              }
            }
            s = s.next;
          }
          // Check props
          const p = fiber.memoizedProps;
          if (p && typeof p === 'object') {
            const keys = Object.keys(p);
            const match = keys.filter(k => gameKeys.some(g => k.toLowerCase().includes(g)));
            if (match.length) hits.push({ depth, type: 'props', matchedKeys: match, propKeys: keys.slice(0,20) });
          }
        } catch(e) {}

        // Traverse: child first, then sibling, then up to return's sibling
        if (fiber.child) fiber = fiber.child;
        else {
          while (fiber) {
            if (fiber.sibling) { fiber = fiber.sibling; break; }
            fiber = fiber.return;
          }
        }
        depth++;
      }
      out.react_fiber_depth_reached = depth;
      out.react_game_state_hits = hits.slice(0, 15);
    } else {
      out.react_fiber = 'not found on any candidate element';
      out.react_body_keys_sample = Object.keys(document.body).slice(0, 10);
    }
  } catch(e) { out.react_err = e.message; }

  return out;
}

// Runs in the page's MAIN world — extracts gameContext value from React fiber
function _mainWorldReadGameContext() {
  const out = {};

  try {
    const root = document.getElementById('root');
    const fiberKey = Object.keys(root).find(k => k.startsWith('__reactContainer$') || k.startsWith('__reactFiber$'));
    if (!fiberKey) return { error: 'no fiber' };

    let fiber = root[fiberKey];
    let depth = 0;

    while (fiber && depth < 500) {
      try {
        let s = fiber.memoizedState;
        while (s) {
          const mv = s.memoizedState ?? s.queue?.lastRenderedState;
          if (mv && typeof mv === 'object' && !Array.isArray(mv)) {
            const keys = Object.keys(mv);
            // Capture gameContext
            if (keys.includes('gameContext')) {
              const gc = mv.gameContext;
              out.gameContext_keys = Object.keys(gc ?? {}).slice(0, 60);
              // Try to get a safe serializable snapshot
              const snap = {};
              for (const k of out.gameContext_keys.slice(0, 40)) {
                try {
                  const v = gc[k];
                  const t = typeof v;
                  if (t === 'function') snap[k] = 'fn';
                  else if (Array.isArray(v)) snap[k] = `Array(${v.length})`;
                  else if (t === 'object' && v !== null) snap[k] = '{' + Object.keys(v).slice(0,10).join(', ') + '}';
                  else snap[k] = v;
                } catch(e) {}
              }
              out.gameContext_values = snap;
            }
            // Capture any state with 'turn'
            if (keys.some(k => k.toLowerCase().includes('turn'))) {
              out.turn_state_keys = keys;
              const snap = {};
              for (const k of keys.slice(0, 20)) {
                try { const v = mv[k]; snap[k] = typeof v === 'object' ? JSON.stringify(v).slice(0,80) : v; } catch(e) {}
              }
              out.turn_state_values = snap;
            }
          }
          s = s.next;
        }
      } catch(e) {}

      if (fiber.child) fiber = fiber.child;
      else { while (fiber) { if (fiber.sibling) { fiber = fiber.sibling; break; } fiber = fiber.return; } }
      depth++;
    }
  } catch(e) { out.error = e.message; }

  return out;
}

// Runs in the page's MAIN world — reads gameContext.game structure
function _mainWorldReadGame() {
  const out = {};
  try {
    const root = document.getElementById('root');
    const fiberKey = Object.keys(root).find(k => k.startsWith('__reactContainer$') || k.startsWith('__reactFiber$'));
    if (!fiberKey) return { error: 'no fiber' };

    // Walk to find gameContext
    let fiber = root[fiberKey];
    let gc = null;
    let depth = 0;
    while (fiber && depth < 500) {
      try {
        let s = fiber.memoizedState;
        while (s) {
          const mv = s.memoizedState ?? s.queue?.lastRenderedState;
          if (mv && typeof mv === 'object' && mv.gameContext) { gc = mv.gameContext; break; }
          s = s.next;
        }
        if (gc) break;
      } catch(e) {}
      if (fiber.child) fiber = fiber.child;
      else { while (fiber) { if (fiber.sibling) { fiber = fiber.sibling; break; } fiber = fiber.return; } }
      depth++;
    }

    if (!gc) return { error: 'gameContext not found' };

    out.game_keys = Object.keys(gc.game ?? {}).slice(0, 60);
    out.gameProxy_keys = Object.keys(gc.gameProxy ?? {}).slice(0, 60);

    // Try to find units
    const game = gc.game;
    for (const k of Object.keys(game ?? {})) {
      try {
        const v = game[k];
        if (Array.isArray(v) && v.length > 0 && typeof v[0] === 'object') {
          out['game.' + k] = `Array(${v.length}) first=${JSON.stringify(Object.keys(v[0]??{})).slice(0,100)}`;
        } else if (v && typeof v === 'object' && !Array.isArray(v)) {
          const subkeys = Object.keys(v).slice(0, 20);
          out['game.' + k] = '{' + subkeys.join(', ') + '}';
        }
      } catch(e) {}
    }

    // Try orderMaker
    const om = gc.orderMaker;
    if (om) out.orderMaker_keys = Object.keys(om).slice(0, 30);

    // Try entitySelector
    const es = gc.entitySelector;
    if (es) out.entitySelector_keys = Object.keys(es).slice(0, 30);

  } catch(e) { out.error = e.message; }
  return out;
}

// Runs in the page's MAIN world — fully self-contained, no external deps
function _mainWorldGetLiveState() {
  // Walk React fiber tree from root, call visitFn on each fiber node
  function walkFiber(root, visitFn, maxDepth) {
    const fiberKey = Object.keys(root).find(k =>
      k.startsWith('__reactContainer$') || k.startsWith('__reactFiber$'));
    if (!fiberKey) return;
    const seen = new Set();
    let fiber = root[fiberKey];
    let depth = 0;
    while (fiber && depth < maxDepth) {
      if (seen.has(fiber)) break;
      seen.add(fiber);
      visitFn(fiber, depth);
      if (fiber.child) { fiber = fiber.child; }
      else {
        while (fiber) {
          if (fiber.sibling) { fiber = fiber.sibling; break; }
          fiber = fiber.return;
          if (fiber && seen.has(fiber)) { fiber = null; break; }
        }
      }
      depth++;
    }
  }

  try {
    const rootEl = document.getElementById('root');
    if (!rootEl) return { error: 'no #root' };

    let gc = null, turnVisible = false, turn = 0;

    walkFiber(rootEl, (fiber) => {
      try {
        let s = fiber.memoizedState;
        while (s) {
          const mv = s.memoizedState ?? s.queue?.lastRenderedState;
          if (mv && typeof mv === 'object' && !Array.isArray(mv)) {
            if (!gc && mv.gameContext) gc = mv.gameContext;
            if ('visible' in mv && 'turn' in mv && 'minTurn' in mv) {
              turnVisible = mv.visible; turn = mv.turn;
            }
          }
          s = s.next;
        }
      } catch(e) {}
    }, 300);

    if (!gc) return { error: 'gameContext not found in fiber' };

    const game = gc.game;
    const stateUnits = game?.state?.units;
    if (!stateUnits) return { error: 'game.state.units missing', game_keys: Object.keys(game ?? {}) };

    const unitList = Array.isArray(stateUnits) ? stateUnits : Object.values(stateUnits);
    const myUserId = gc.gameProxy?.userId ?? null;

    // Read map dimensions for normalising positions to [0,1]
    const mapData = game?.state?.map ?? {};
    const mapW = mapData.width ?? mapData.cols ?? mapData.w ?? 128;
    const mapH = mapData.height ?? mapData.rows ?? mapData.h ?? 72;

    const units = unitList.slice(0, 60).map((u, i) => {
      const pos = u.pos ?? u.position ?? {};
      const rawX = pos.x ?? pos.col ?? u.x ?? null;
      const rawY = pos.y ?? pos.row ?? u.y ?? null;
      const statusStr = (u.status ?? '').toLowerCase();
      return {
        uid:        u.id ?? u.uid ?? i,
        player:     u.player ?? u.playerId ?? null,
        unit_type:  u.type ?? u.unitType ?? u.kind ?? 'unknown',
        x:          rawX != null ? rawX / mapW : null,
        y:          rawY != null ? rawY / mapH : null,
        raw_x:      rawX,
        raw_y:      rawY,
        hp:         u.hp ?? u.health ?? null,
        org:        u.org ?? u.morale ?? null,
        is_routing: !!(u.isRouting ?? u.routing ?? statusStr.includes('rout') ?? false),
        angle:      u.rotation ?? u.angle ?? u.facing ?? 0,
        status:     u.status ?? null,
        raw_keys:   Object.keys(u).slice(0, 30),
      };
    });

    return { turnVisible, turn, myUserId, mapW, mapH, unitCount: units.length, units_sample: units.slice(0, 3), units };
  } catch(e) { return { error: e.message }; }
}

// Runs in the page's MAIN world — reads a dot-path like ['game','scene','scenes','0']
function _mainWorldReadPath(path) {
  try {
    let obj = window;
    for (const key of path) {
      if (obj == null) return null;
      obj = obj[key];
    }
    return JSON.parse(JSON.stringify(obj ?? null));
  } catch(e) {
    return null;
  }
}
