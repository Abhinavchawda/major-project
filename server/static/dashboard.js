/* ============================================================
   FL + Hadoop Dashboard — Real-time JavaScript
   Connects to Flask-SocketIO, renders all live panels.
   ============================================================ */

'use strict';

// ── State ──────────────────────────────────────────────────
const nodeMap   = {};   // clientId → slot index 0|1|2
const nodeSlots = [     // SVG positions per slot
  { cx: 160, cy: 52  },
  { cx: 58,  cy: 232 },
  { cx: 262, cy: 232 },
];
let accChart = null;
let socket   = null;

// ── Boot ───────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  initChart();
  connectSocket();
  log('Dashboard initialised — waiting for FL server…', 'info');
});

// ── Socket ─────────────────────────────────────────────────
function connectSocket() {
  socket = io({ transports: ['websocket', 'polling'] });

  socket.on('connect', () => {
    setBadge('connected', '● CONNECTED');
    log('Connected to FL server', 'success');
  });

  socket.on('disconnect', () => {
    setBadge('disconnected', '● DISCONNECTED');
    log('Lost connection to server', 'error');
  });

  socket.on('connect_error', () => {
    setBadge('connecting', '● CONNECTING…');
  });

  socket.on('system_state',      onSystemState);
  socket.on('training_progress', onTrainingProgress);
  socket.on('client_registered', onClientRegistered);
  socket.on('round_complete',    onRoundComplete);
  socket.on('mapreduce_event',   onMapReduceEvent);
}

// ── Event handlers ─────────────────────────────────────────

function onSystemState(data) {
  updateStats(data);
  updateProgressPanel(data.clients || {});
  updateHDFS(data.hdfs_blocks || []);
  updateRoundHistory(data.round_history || []);
  updateAccuracyChart(data.round_history || []);
  updateTopology(data.clients || {});
  document.getElementById('last-update').textContent =
    'Updated ' + new Date().toLocaleTimeString();
}

function onTrainingProgress(data) {
  const { client_id, progress, status } = data;
  updateProgressCard(client_id, progress, status);
  updateNodeCircle(client_id, status);
  updateEdge(client_id, status);

  if (status === 'training_started') {
    animateMR('map');
    log(`[${client_id}] Map phase — local training started`, 'info');
  } else if (status === 'evaluating') {
    animateMR('shuffle');
  } else if (status === 'sending_weights') {
    animateMR('reduce');
    spawnParticle(client_id);
    log(`[${client_id}] Reduce phase — sending weights to server`, 'warn');
  } else if (status === 'idle') {
    log(`[${client_id}] Training complete ✓`, 'success');
  }
}

function onClientRegistered(data) {
  log(`Client registered: ${data.client_id} — ${data.hdfs_blocks} HDFS blocks`, 'info');
  assignSlot(data.client_id);
}

function onRoundComplete(data) {
  const acc = data.accuracy != null ? (data.accuracy * 100).toFixed(2) + '%' : 'N/A';
  log(`Round ${data.round} complete — Global accuracy: ${acc}`, 'success');
  resetMR();
}

function onMapReduceEvent(data) {
  addMRJob(data.phase, data.client_id, data.job_id);
}

// ── Stats ──────────────────────────────────────────────────
function updateStats(data) {
  setText('stat-nodes',    Object.keys(data.clients || {}).length);
  setText('stat-round',    data.round || 0);
  setText('stat-blocks',   (data.hdfs_blocks || []).length);

  const acc = data.global_accuracy;
  setText('stat-accuracy', acc != null ? (acc * 100).toFixed(2) + '%' : '–');
}

// ── Progress panel ─────────────────────────────────────────
function updateProgressPanel(clients) {
  const area = document.getElementById('progress-area');
  if (!Object.keys(clients).length) {
    area.innerHTML = `<div class="empty-state">
      <i class="bi bi-hourglass-split fs-2 d-block mb-2"></i>Waiting for client nodes…</div>`;
    return;
  }

  // Build/update cards
  for (const [cid, info] of Object.entries(clients)) {
    assignSlot(cid);
    ensureProgressCard(area, cid, info);
    syncProgressCard(cid, info.progress || 0, info.status || 'idle', info);
  }
}

function ensureProgressCard(container, cid, info) {
  if (document.getElementById(`pc-${cid}`)) return;

  const div = document.createElement('div');
  div.id = `pc-${cid}`;
  div.className = 'prog-card idle';
  div.innerHTML = `
    <div class="d-flex justify-content-between align-items-center mb-1">
      <span class="fw-bold">${cid}</span>
      <span id="pc-badge-${cid}" class="badge bg-secondary">idle</span>
    </div>
    <div class="d-flex justify-content-between" style="font-size:.75rem; color:var(--muted);">
      <span id="pc-ds-${cid}"><i class="bi bi-file-earmark-text me-1"></i>${
        (info.dataset?.dataset || 'unknown').replace('.csv', '')}</span>
      <span>Rounds: <b id="pc-rounds-${cid}">${info.rounds_participated || 0}</b>
            &nbsp;|&nbsp; Acc: <b id="pc-acc-${cid}">${
        info.last_accuracy != null ? (info.last_accuracy * 100).toFixed(2) + '%' : '–'}</b></span>
    </div>
    <div class="prog-bar-wrap mt-1">
      <div id="pb-${cid}" class="prog-bar bg-secondary" style="width:0%"></div>
    </div>`;
  container.appendChild(div);
}

function syncProgressCard(cid, progress, status, info) {
  const card  = document.getElementById(`pc-${cid}`);
  const bar   = document.getElementById(`pb-${cid}`);
  const badge = document.getElementById(`pc-badge-${cid}`);
  if (!card) return;

  // Card border class
  card.className = 'prog-card ' + statusClass(status);

  // Progress bar
  if (bar) {
    bar.style.width = progress + '%';
    bar.className   = 'prog-bar ' + barColor(status);
  }

  // Badge
  if (badge) {
    badge.className = 'badge ' + badgeBg(status);
    badge.textContent = statusLabel(status);
  }

  // Accuracy / rounds
  const accEl    = document.getElementById(`pc-acc-${cid}`);
  const roundsEl = document.getElementById(`pc-rounds-${cid}`);
  if (accEl && info?.last_accuracy != null)
    accEl.textContent = (info.last_accuracy * 100).toFixed(2) + '%';
  if (roundsEl && info?.rounds_participated != null)
    roundsEl.textContent = info.rounds_participated;
}

function updateProgressCard(cid, progress, status) {
  const card  = document.getElementById(`pc-${cid}`);
  const bar   = document.getElementById(`pb-${cid}`);
  const badge = document.getElementById(`pc-badge-${cid}`);
  if (!card) return;
  card.className = 'prog-card ' + statusClass(status);
  if (bar)   { bar.style.width = progress + '%'; bar.className = 'prog-bar ' + barColor(status); }
  if (badge) { badge.className = 'badge ' + badgeBg(status); badge.textContent = statusLabel(status); }
}

// ── Topology ───────────────────────────────────────────────
function assignSlot(cid) {
  if (cid in nodeMap) return;
  nodeMap[cid] = Object.keys(nodeMap).length % 3;
}

function updateTopology(clients) {
  const entries = Object.entries(clients);
  entries.forEach(([cid, info], i) => {
    assignSlot(cid);
    updateNodeCircle(cid, info.status || 'idle');
  });
  renderNodeList(clients);
}

function updateNodeCircle(cid, status) {
  const slot   = nodeMap[cid];
  if (slot === undefined) return;
  const circle = document.getElementById(`cn-${slot}`);
  const sub    = document.getElementById(`cn${slot}-sub`);
  if (circle) circle.className.baseVal = 'node-client ' + topoClass(status);
  if (sub)    sub.textContent = status?.replace(/_/g, ' ') || 'idle';
}

function updateEdge(cid, status) {
  const slot = nodeMap[cid];
  if (slot === undefined) return;
  const edge = document.getElementById(`edge-${slot}`);
  if (!edge) return;
  if (status === 'sending_weights' || status === 'training_started') {
    edge.classList.add('active');
  } else if (status === 'idle') {
    edge.classList.remove('active');
  }
}

function renderNodeList(clients) {
  const list = document.getElementById('node-list');
  list.innerHTML = Object.entries(clients).map(([cid, info]) => `
    <div class="node-row">
      <span><span class="dot-${statusClass(info.status)}">●</span> ${cid}</span>
      <span style="color:var(--muted)">${(info.dataset?.dataset || 'unknown').replace('.csv','')}</span>
      <span style="color:var(--muted)">Rnd: ${info.rounds_participated || 0}</span>
    </div>`).join('');
}

// ── Particle animation ─────────────────────────────────────
function spawnParticle(cid) {
  const slot = nodeMap[cid];
  if (slot === undefined) return;
  const prt  = document.getElementById(`prt-${slot}`);
  if (!prt) return;

  const from = nodeSlots[slot];
  const to   = { cx: 160, cy: 145 };
  let   t    = 0;

  prt.setAttribute('opacity', '1');
  prt.setAttribute('cx', from.cx);
  prt.setAttribute('cy', from.cy);

  const tick = () => {
    t += 0.025;
    if (t >= 1) { prt.setAttribute('opacity', '0'); return; }
    prt.setAttribute('cx', from.cx + (to.cx - from.cx) * t);
    prt.setAttribute('cy', from.cy + (to.cy - from.cy) * t);
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

// ── HDFS ───────────────────────────────────────────────────
function updateHDFS(blocks) {
  const tbody = document.getElementById('hdfs-body');
  if (!blocks.length) {
    tbody.innerHTML = '<tr><td colspan="4" class="text-center text-muted">No blocks</td></tr>';
    return;
  }
  tbody.innerHTML = blocks.slice(0, 30).map(b => `
    <tr>
      <td><code style="color:var(--cyan);font-size:.68rem">${b.id}</code></td>
      <td><span style="color:var(--muted)">${b.datanode}</span></td>
      <td>${(b.size_rows || 0).toLocaleString()}</td>
      <td><span style="color:var(--green)">✓</span></td>
    </tr>`).join('');
}

// ── Accuracy chart ─────────────────────────────────────────
function initChart() {
  const ctx = document.getElementById('acc-chart').getContext('2d');
  accChart = new Chart(ctx, {
    type: 'line',
    data: {
      labels: [],
      datasets: [{
        label: 'Global Accuracy',
        data: [],
        borderColor: '#3fb950',
        backgroundColor: 'rgba(63,185,80,.12)',
        tension: 0.45,
        fill: true,
        pointRadius: 5,
        pointBackgroundColor: '#3fb950',
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        y: {
          beginAtZero: false,
          min: 0, max: 1,
          ticks: {
            color: '#7d8590',
            callback: v => (v * 100).toFixed(0) + '%',
          },
          grid: { color: '#21262d' },
        },
        x: {
          ticks: { color: '#7d8590' },
          grid: { color: '#21262d' },
        },
      },
      plugins: {
        legend: { labels: { color: '#e6edf3', font: { size: 12 } } },
        tooltip: {
          callbacks: { label: ctx => 'Accuracy: ' + (ctx.raw * 100).toFixed(2) + '%' },
        },
      },
    },
  });
}

function updateAccuracyChart(history) {
  if (!accChart || !history.length) return;
  accChart.data.labels   = history.map(r => `R${r.round}`);
  accChart.data.datasets[0].data = history.map(r => r.accuracy ?? 0);
  accChart.update('none');
}

// ── Round history ──────────────────────────────────────────
function updateRoundHistory(history) {
  const tbody = document.getElementById('round-body');
  if (!history.length) {
    tbody.innerHTML = '<tr><td colspan="4" class="text-center text-muted">No rounds yet</td></tr>';
    return;
  }
  tbody.innerHTML = [...history].reverse().map(r => {
    const acc = r.accuracy != null ? r.accuracy : null;
    const accHtml = acc != null
      ? `<span class="${acc > .9 ? 'acc-good' : acc > .7 ? 'acc-ok' : 'acc-bad'}">${(acc*100).toFixed(2)}%</span>`
      : '–';
    return `<tr>
      <td><span style="color:var(--blue);font-weight:700">R${r.round}</span></td>
      <td>${(r.clients || []).join(', ') || '–'}</td>
      <td>${accHtml}</td>
      <td style="color:var(--muted)">${r.timestamp ? new Date(r.timestamp*1000).toLocaleTimeString() : '–'}</td>
    </tr>`;
  }).join('');
}

// ── MapReduce tracker ──────────────────────────────────────
const MR_PHASES = ['map', 'shuffle', 'reduce'];

function animateMR(phase) {
  const idx = MR_PHASES.indexOf(phase);
  MR_PHASES.forEach((p, i) => {
    const bar = document.getElementById(`mr-${p}`);
    const pct = document.getElementById(`mr-${p}-pct`);
    const val = i <= idx ? 100 : 0;
    if (bar) bar.style.width = val + '%';
    if (pct) pct.textContent = val + '%';
  });
}

function resetMR() {
  setTimeout(() => {
    MR_PHASES.forEach(p => {
      const bar = document.getElementById(`mr-${p}`);
      const pct = document.getElementById(`mr-${p}-pct`);
      if (bar) bar.style.width = '0%';
      if (pct) pct.textContent = '0%';
    });
  }, 2500);
}

function addMRJob(phase, clientId, jobId) {
  const list = document.getElementById('mr-jobs');
  // Clear "no jobs" placeholder
  if (list.children.length === 1 && !list.firstChild.classList?.contains('mr-job')) {
    list.innerHTML = '';
  }

  const item = document.createElement('div');
  item.className = 'mr-job';
  const phaseIcon  = { map: 'bi-map',     shuffle: 'bi-shuffle', reduce: 'bi-funnel' };
  const phaseColor = { map: 'text-primary', shuffle: 'text-warning', reduce: 'text-danger' };
  item.innerHTML = `
    <span><i class="bi ${phaseIcon[phase] || 'bi-gear'} ${phaseColor[phase] || ''} me-1"></i>
          <b>${jobId || 'job'}</b> <span style="color:var(--muted)">${phase?.toUpperCase()}</span></span>
    <span style="color:var(--muted)">${clientId}</span>
    <span id="mj-${jobId}" style="color:var(--green);font-size:.7rem">running</span>`;

  list.insertBefore(item, list.firstChild);
  while (list.children.length > 6) list.removeChild(list.lastChild);

  // Mark done after 3 s
  setTimeout(() => {
    const lbl = document.getElementById(`mj-${jobId}`);
    if (lbl) { lbl.textContent = 'done'; lbl.style.color = 'var(--muted)'; }
  }, 3000);
}

// ── Event log ──────────────────────────────────────────────
function log(msg, type = 'info') {
  const el    = document.getElementById('event-log');
  const entry = document.createElement('div');
  entry.className = 'log ' + type;
  entry.textContent = `[${new Date().toLocaleTimeString()}] ${msg}`;
  el.insertBefore(entry, el.firstChild);
  while (el.children.length > 80) el.removeChild(el.lastChild);
}

// ── Helpers ────────────────────────────────────────────────
function setText(id, val) {
  const el = document.getElementById(id);
  if (el) el.textContent = val;
}

function setBadge(cls, text) {
  const el = document.getElementById('conn-badge');
  if (!el) return;
  el.className = 'status-badge ' + cls;
  el.textContent = text;
}

function statusClass(s) {
  if (!s || s === 'idle' || s === 'registered') return 'idle';
  if (s === 'training' || s === 'training_started') return 'training';
  if (s === 'sending_weights') return 'sending';
  if (s === 'evaluating') return 'training';
  return 'done';
}

function topoClass(s) {
  if (!s || s === 'idle' || s === 'registered') return 'idle';
  if (s === 'training' || s === 'training_started' || s === 'evaluating') return 'training';
  if (s === 'sending_weights') return 'sending';
  return 'done';
}

function barColor(s) {
  if (s === 'training' || s === 'training_started') return 'bg-warning';
  if (s === 'sending_weights') return 'bg-primary';
  if (s === 'evaluating') return 'bg-info';
  if (s === 'idle' && parseInt(document.getElementById('stat-round')?.textContent) > 0) return 'bg-success';
  return 'bg-secondary';
}

function badgeBg(s) {
  if (s === 'training' || s === 'training_started') return 'bg-warning text-dark';
  if (s === 'sending_weights') return 'bg-primary';
  if (s === 'evaluating') return 'bg-info text-dark';
  if (s === 'idle') return 'bg-success';
  return 'bg-secondary';
}

function statusLabel(s) {
  const map = {
    registered: 'Registered', idle: 'Idle',
    data_loaded: 'Loading', training_started: 'Training',
    training: 'Training', evaluating: 'Evaluating',
    sending_weights: 'Sending',
  };
  return map[s] || s || 'Unknown';
}
