'use strict';

const SERVER_HEALTH = 'http://localhost:5001/health';

let botEnabled = false;

const toggleBtn  = document.getElementById('toggleBtn');
const advisorBtn = document.getElementById('advisorBtn');
const adviceBtn  = document.getElementById('adviceBtn');
const inspectBtn     = document.getElementById('inspectBtn');
const deepInspectBtn = document.getElementById('deepInspectBtn');
const gameCtxBtn     = document.getElementById('gameCtxBtn');
const readGameBtn    = document.getElementById('readGameBtn');
const liveStateBtn   = document.getElementById('liveStateBtn');
const recordBtn      = document.getElementById('recordBtn');
const downloadBtn    = document.getElementById('downloadBtn');
const clearBtn       = document.getElementById('clearBtn');
const statusEl   = document.getElementById('status');

let recording = false;

// Check server health on popup open
fetch(SERVER_HEALTH)
  .then(r => r.json())
  .then(d => { statusEl.textContent = `Server: ✓ ${d.model} (${d.params})`; })
  .catch(() => { statusEl.textContent = 'Server: ✗ not running'; });

// Restore saved state
chrome.storage.local.get(['botEnabled'], (res) => {
  botEnabled = !!res.botEnabled;
  updateUI();
});

toggleBtn.addEventListener('click', () => {
  botEnabled = !botEnabled;
  chrome.storage.local.set({ botEnabled });
  sendToContent({ type: 'SET_ENABLED', enabled: botEnabled, advisor: false });
  updateUI();
});

advisorBtn.addEventListener('click', () => {
  sendToContent({ type: 'SET_ENABLED', enabled: true, advisor: true });
  statusEl.textContent = 'Advisor mode active';
});

adviceBtn.addEventListener('click', () => {
  sendToContent({ type: 'GET_ADVICE' });
  statusEl.textContent = 'Fetching advice…';
});

inspectBtn.addEventListener('click', () => {
  sendToContent({ type: 'INSPECT' });
  statusEl.textContent = 'Scanning page globals…';
});

deepInspectBtn.addEventListener('click', () => {
  sendToContent({ type: 'DEEP_INSPECT' });
  statusEl.textContent = 'Deep inspecting…';
});

gameCtxBtn.addEventListener('click', () => {
  sendToContent({ type: 'READ_GAME_CONTEXT' });
  statusEl.textContent = 'Reading game context…';
});

readGameBtn.addEventListener('click', () => {
  sendToContent({ type: 'READ_GAME' });
  statusEl.textContent = 'Reading game object…';
});

liveStateBtn.addEventListener('click', () => {
  sendToContent({ type: 'READ_LIVE_STATE' });
  statusEl.textContent = 'Reading live state…';
});

recordBtn.addEventListener('click', () => {
  recording = !recording;
  sendToContent({ type: 'SET_RECORDING', recording });
  recordBtn.textContent = recording ? '⏹ Stop Recording' : '⏺ Record Games';
  recordBtn.classList.toggle('active', recording);
  statusEl.textContent = recording ? 'Recording game turns…' : 'Recording stopped';
});

downloadBtn.addEventListener('click', () => {
  sendToContent({ type: 'DOWNLOAD_RECORDING' });
  statusEl.textContent = 'Downloading recorded data…';
});

clearBtn.addEventListener('click', () => {
  sendToContent({ type: 'CLEAR_RECORDING' });
  statusEl.textContent = 'Recording buffer cleared';
});

function updateUI() {
  if (botEnabled) {
    toggleBtn.textContent = '⏹ Disable Bot';
    toggleBtn.classList.add('active');
  } else {
    toggleBtn.textContent = '▶ Enable Bot';
    toggleBtn.classList.remove('active');
  }
}

function sendToContent(msg) {
  chrome.tabs.query({ active: true, currentWindow: true }, (tabs) => {
    if (tabs[0]) chrome.tabs.sendMessage(tabs[0].id, msg);
  });
}
