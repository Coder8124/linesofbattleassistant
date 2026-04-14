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
