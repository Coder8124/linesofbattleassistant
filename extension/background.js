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

  // 1. Drill into CapacitorUtils.Synapse
  try {
    const synapse = window.CapacitorUtils?.Synapse;
    if (synapse) {
      const keys = Object.getOwnPropertyNames(synapse).slice(0, 50);
      out.Synapse_keys = keys;
      // Try to stringify top-level values
      for (const k of keys.slice(0, 20)) {
        try {
          const v = synapse[k];
          const t = typeof v;
          if (t === 'function') out['Synapse.' + k] = 'fn';
          else if (t === 'object' && v !== null) out['Synapse.' + k] = '{' + Object.keys(v).slice(0,15).join(', ') + '}';
          else out['Synapse.' + k] = String(v).slice(0, 100);
        } catch(e) {}
      }
    } else {
      out.Synapse = 'not found';
    }
  } catch(e) { out.Synapse_err = e.message; }

  // 2. Find React root and traverse fiber for game-related state
  try {
    const root = document.querySelector('#root') || document.querySelector('[data-reactroot]') || document.body.firstElementChild;
    if (root) {
      const fiberKey = Object.keys(root).find(k => k.startsWith('__reactFiber') || k.startsWith('__reactInternalInstance'));
      if (fiberKey) {
        out.react_fiber_found = true;
        // Walk fiber looking for state with game-like keys
        const gameKeys = ['units','turn','phase','players','game','army','orders','state','gameState','board'];
        let fiber = root[fiberKey];
        let depth = 0;
        const hits = [];
        while (fiber && depth < 200) {
          try {
            const s = fiber.memoizedState;
            if (s && s.memoizedState && typeof s.memoizedState === 'object') {
              const stateKeys = Object.keys(s.memoizedState);
              const match = stateKeys.filter(k => gameKeys.some(g => k.toLowerCase().includes(g)));
              if (match.length) hits.push({ depth, keys: stateKeys.slice(0, 20) });
            }
            // Also check props
            const p = fiber.memoizedProps;
            if (p && typeof p === 'object') {
              const propKeys = Object.keys(p);
              const match = propKeys.filter(k => gameKeys.some(g => k.toLowerCase().includes(g)));
              if (match.length) hits.push({ depth, type: 'props', keys: propKeys.slice(0, 20) });
            }
          } catch(e) {}
          fiber = fiber.child || fiber.sibling || fiber.return?.sibling;
          depth++;
        }
        out.react_game_state_hits = hits.slice(0, 10);
      } else {
        out.react_fiber = 'no fiber key found on root';
      }
    }
  } catch(e) { out.react_err = e.message; }

  return out;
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
