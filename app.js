// Wiring: paintable grid -> NN -> visualization.

const GRID_N = 32;
const INPUT_SIZE = GRID_N * GRID_N;
const HIDDEN_N = 16;
const OUT_N = 10;

// ---------- DOM / canvases ----------
const gridCanvas = document.getElementById('grid');
const gctx = gridCanvas.getContext('2d');
const netCanvas = document.getElementById('network');
const nctx = netCanvas.getContext('2d');
const lossCanvas = document.getElementById('loss');
const lctx = lossCanvas.getContext('2d');

// Offscreen canvas used to rasterize 32x32 heatmaps, then scaled up to tiles.
const offCanvas = document.createElement('canvas');
offCanvas.width = GRID_N;
offCanvas.height = GRID_N;
const offCtx = offCanvas.getContext('2d');

// ---------- State ----------
const net = new NeuralNet(INPUT_SIZE, HIDDEN_N, OUT_N);
const input = new Float32Array(INPUT_SIZE);
let dataset = [];
let selectedLabel = null;
let stepCount = 0;
let lossHistory = [];
let currentLR = 0.2;
let training = false;
let needsRedraw = true;

// ---------- Layout constants for the network canvas ----------
const NET_W = 620;
const NET_H = 560;
const TILE = 60;
const TILE_GAP = 12;
const HIDDEN_COLS = 4;
const HIDDEN_ROWS = 4;
const HIDDEN_X0 = 90;
const HIDDEN_Y0 = 40;
const OUT_X = 560;
const OUT_Y0 = 40;
const OUT_Y_STEP = (NET_H - 80) / 9;
const OUT_R = 16;

function hiddenPos(j) {
  const row = Math.floor(j / HIDDEN_COLS);
  const col = j % HIDDEN_COLS;
  return {
    x: HIDDEN_X0 + col * (TILE + TILE_GAP),
    y: HIDDEN_Y0 + row * (TILE + TILE_GAP),
  };
}

function outputPos(k) {
  return { x: OUT_X, y: OUT_Y0 + k * OUT_Y_STEP };
}

// ---------- Painting the input grid ----------
let isPainting = false;
let eraseMode = false;

function gridCoord(e) {
  const rect = gridCanvas.getBoundingClientRect();
  const x = ((e.clientX - rect.left) / rect.width) * GRID_N;
  const y = ((e.clientY - rect.top) / rect.height) * GRID_N;
  return { x, y };
}

function paintAt(e) {
  const { x, y } = gridCoord(e);
  const radius = 1.8;
  const r2 = radius * radius;
  for (let dy = -2; dy <= 2; dy++) {
    for (let dx = -2; dx <= 2; dx++) {
      const cx = Math.floor(x) + dx;
      const cy = Math.floor(y) + dy;
      if (cx < 0 || cx >= GRID_N || cy < 0 || cy >= GRID_N) continue;
      const ddx = (cx + 0.5) - x;
      const ddy = (cy + 0.5) - y;
      const d2 = ddx * ddx + ddy * ddy;
      if (d2 > r2) continue;
      const falloff = 1 - d2 / r2;
      const intensity = falloff * falloff;
      const idx = cy * GRID_N + cx;
      if (eraseMode) {
        input[idx] = Math.max(0, input[idx] - intensity);
      } else {
        input[idx] = Math.min(1, input[idx] + intensity * 0.9);
      }
    }
  }
  runForward();
  updateAddButton();
  needsRedraw = true;
}

gridCanvas.addEventListener('pointerdown', (e) => {
  isPainting = true;
  eraseMode = e.shiftKey || e.button === 2;
  gridCanvas.setPointerCapture(e.pointerId);
  paintAt(e);
  e.preventDefault();
});
gridCanvas.addEventListener('pointermove', (e) => { if (isPainting) paintAt(e); });
gridCanvas.addEventListener('pointerup', (e) => {
  isPainting = false;
  try { gridCanvas.releasePointerCapture(e.pointerId); } catch (_) {}
});
gridCanvas.addEventListener('pointercancel', () => { isPainting = false; });
gridCanvas.addEventListener('contextmenu', (e) => e.preventDefault());

// ---------- Drawing the grid canvas ----------
function drawGrid() {
  const img = offCtx.createImageData(GRID_N, GRID_N);
  for (let i = 0; i < INPUT_SIZE; i++) {
    const v = Math.floor(input[i] * 255);
    img.data[i * 4] = v;
    img.data[i * 4 + 1] = v;
    img.data[i * 4 + 2] = v;
    img.data[i * 4 + 3] = 255;
  }
  offCtx.putImageData(img, 0, 0);
  gctx.imageSmoothingEnabled = false;
  gctx.fillStyle = '#000';
  gctx.fillRect(0, 0, 320, 320);
  gctx.drawImage(offCanvas, 0, 0, 320, 320);

  // Faint grid lines so the 32x32 structure is visible
  gctx.strokeStyle = 'rgba(255,255,255,0.04)';
  gctx.lineWidth = 1;
  gctx.beginPath();
  for (let i = 1; i < GRID_N; i++) {
    const p = Math.round(i * 10) + 0.5;
    gctx.moveTo(p, 0); gctx.lineTo(p, 320);
    gctx.moveTo(0, p); gctx.lineTo(320, p);
  }
  gctx.stroke();
}

// ---------- Drawing the network canvas ----------
function weightColor(t) {
  // t in [-1, 1]. Returns [r, g, b] for a red(+) / blue(-) diverging map.
  const a = Math.max(-1, Math.min(1, t));
  if (a >= 0) {
    return [
      Math.floor(30 + 225 * a),
      Math.floor(30 * (1 - a)),
      Math.floor(50 * (1 - a)),
    ];
  }
  const s = -a;
  return [
    Math.floor(30 * (1 - s)),
    Math.floor(40 * (1 - s) + 80 * s),
    Math.floor(60 + 195 * s),
  ];
}

function drawHiddenTile(j) {
  const pos = hiddenPos(j);
  const row = j * INPUT_SIZE;
  let maxAbs = 1e-6;
  for (let i = 0; i < INPUT_SIZE; i++) {
    const a = Math.abs(net.W1[row + i]);
    if (a > maxAbs) maxAbs = a;
  }
  const img = offCtx.createImageData(GRID_N, GRID_N);
  for (let i = 0; i < INPUT_SIZE; i++) {
    const t = net.W1[row + i] / maxAbs;
    const [r, g, b] = weightColor(t);
    img.data[i * 4] = r;
    img.data[i * 4 + 1] = g;
    img.data[i * 4 + 2] = b;
    img.data[i * 4 + 3] = 255;
  }
  offCtx.putImageData(img, 0, 0);
  nctx.imageSmoothingEnabled = false;
  nctx.drawImage(offCanvas, pos.x, pos.y, TILE, TILE);

  // border
  nctx.strokeStyle = '#2a2f3a';
  nctx.lineWidth = 1;
  nctx.strokeRect(pos.x + 0.5, pos.y + 0.5, TILE - 1, TILE - 1);

  // label
  nctx.fillStyle = '#8b93a7';
  nctx.font = '10px ui-monospace, Menlo, monospace';
  nctx.textAlign = 'left';
  nctx.textBaseline = 'alphabetic';
  nctx.fillText('h' + j, pos.x, pos.y - 3);

  // activation bar (right side)
  const act = Math.min(1, net.h[j] / 4);
  const barX = pos.x + TILE + 2;
  nctx.fillStyle = '#1f232c';
  nctx.fillRect(barX, pos.y, 4, TILE);
  if (act > 0) {
    nctx.fillStyle = '#7ee787';
    nctx.fillRect(barX, pos.y + TILE - act * TILE, 4, act * TILE);
  }
}

function drawConnections() {
  let maxAbs = 1e-6;
  for (let i = 0; i < net.W2.length; i++) {
    const a = Math.abs(net.W2[i]);
    if (a > maxAbs) maxAbs = a;
  }

  // Build list of edges sorted by |weight| ascending so strong ones draw last (on top)
  const edges = [];
  for (let k = 0; k < OUT_N; k++) {
    for (let j = 0; j < HIDDEN_N; j++) {
      const w = net.W2[k * HIDDEN_N + j];
      edges.push({ k, j, w, abs: Math.abs(w) });
    }
  }
  edges.sort((a, b) => a.abs - b.abs);

  for (const { k, j, w } of edges) {
    const t = w / maxAbs;
    const a = Math.abs(t);
    if (a < 0.04) continue;
    const hp = hiddenPos(j);
    const op = outputPos(k);
    const hx = hp.x + TILE + 6;
    const hy = hp.y + TILE / 2;
    const ox = op.x - OUT_R;
    const oy = op.y;
    const alpha = 0.12 + a * 0.7;
    const color = w >= 0 ? `rgba(255, 107, 107, ${alpha})` : `rgba(90, 169, 255, ${alpha})`;
    nctx.strokeStyle = color;
    nctx.lineWidth = 0.4 + a * 2.6;
    nctx.beginPath();
    nctx.moveTo(hx, hy);
    nctx.lineTo(ox, oy);
    nctx.stroke();
  }
}

function drawOutputs() {
  let maxI = 0;
  for (let k = 1; k < OUT_N; k++) if (net.out[k] > net.out[maxI]) maxI = k;

  for (let k = 0; k < OUT_N; k++) {
    const op = outputPos(k);
    const prob = net.out[k];
    const fill = Math.max(0.08, prob);
    nctx.beginPath();
    nctx.arc(op.x, op.y, OUT_R, 0, Math.PI * 2);
    nctx.fillStyle = `rgba(126, 231, 135, ${fill})`;
    nctx.fill();
    nctx.lineWidth = k === maxI ? 2 : 1;
    nctx.strokeStyle = k === maxI ? '#7ee787' : '#3a4050';
    nctx.stroke();

    nctx.fillStyle = prob > 0.4 ? '#0b0d12' : '#e6e8ee';
    nctx.font = 'bold 15px ui-monospace, Menlo, monospace';
    nctx.textAlign = 'center';
    nctx.textBaseline = 'middle';
    nctx.fillText(String(k), op.x, op.y);
  }
}

function drawInputLabel() {
  nctx.fillStyle = '#8b93a7';
  nctx.font = '11px ui-monospace, Menlo, monospace';
  nctx.textAlign = 'center';
  nctx.textBaseline = 'middle';
  nctx.fillText('1024', 40, NET_H / 2 - 8);
  nctx.fillText('inputs', 40, NET_H / 2 + 8);
  nctx.fillText('(grid)', 40, NET_H / 2 + 24);

  // arrow
  nctx.strokeStyle = '#3a4050';
  nctx.fillStyle = '#3a4050';
  nctx.lineWidth = 1;
  nctx.beginPath();
  nctx.moveTo(65, NET_H / 2);
  nctx.lineTo(HIDDEN_X0 - 8, NET_H / 2);
  nctx.stroke();
  nctx.beginPath();
  nctx.moveTo(HIDDEN_X0 - 8, NET_H / 2);
  nctx.lineTo(HIDDEN_X0 - 14, NET_H / 2 - 4);
  nctx.lineTo(HIDDEN_X0 - 14, NET_H / 2 + 4);
  nctx.closePath();
  nctx.fill();

  // section labels
  nctx.fillStyle = '#5a6375';
  nctx.font = '10px ui-monospace, Menlo, monospace';
  nctx.textAlign = 'center';
  nctx.fillText('hidden · ReLU (weight = receptive field)',
    HIDDEN_X0 + (TILE + TILE_GAP) * HIDDEN_COLS / 2 - TILE_GAP / 2,
    HIDDEN_Y0 + HIDDEN_ROWS * (TILE + TILE_GAP) + 6);
  nctx.fillText('output', OUT_X, OUT_Y0 + 9 * OUT_Y_STEP + 34);
  nctx.fillText('softmax', OUT_X, OUT_Y0 + 9 * OUT_Y_STEP + 48);
}

function drawNetwork() {
  nctx.clearRect(0, 0, NET_W, NET_H);
  drawInputLabel();
  drawConnections();
  for (let j = 0; j < HIDDEN_N; j++) drawHiddenTile(j);
  drawOutputs();
}

// ---------- Output bars / prediction panel ----------
function buildOutputBars() {
  const container = document.getElementById('output-bars');
  container.innerHTML = '';
  for (let k = 0; k < OUT_N; k++) {
    const row = document.createElement('div');
    row.className = 'bar-row';
    row.dataset.digit = k;
    row.innerHTML = `
      <span class="bar-digit">${k}</span>
      <span class="bar-track"><span class="bar-fill"></span></span>
      <span class="bar-val">0%</span>
    `;
    container.appendChild(row);
  }
}

function updateOutputBars() {
  let maxI = 0;
  for (let k = 1; k < OUT_N; k++) if (net.out[k] > net.out[maxI]) maxI = k;
  const hasDrawing = anyInput();

  document.getElementById('pred-digit').textContent = hasDrawing ? String(maxI) : '–';
  document.getElementById('pred-conf').textContent = hasDrawing
    ? (net.out[maxI] * 100).toFixed(1) + '%'
    : '0%';

  const rows = document.querySelectorAll('.bar-row');
  rows.forEach((row, k) => {
    const fill = row.querySelector('.bar-fill');
    const val = row.querySelector('.bar-val');
    fill.style.width = (net.out[k] * 100).toFixed(2) + '%';
    val.textContent = (net.out[k] * 100).toFixed(1) + '%';
    row.classList.toggle('pred', hasDrawing && k === maxI);
    row.classList.toggle('target', k === selectedLabel);
  });
}

// ---------- Loss sparkline ----------
function drawLoss() {
  lctx.clearRect(0, 0, 280, 100);
  if (lossHistory.length < 1) {
    lctx.fillStyle = '#5a6375';
    lctx.font = '11px ui-monospace, Menlo, monospace';
    lctx.textAlign = 'center';
    lctx.textBaseline = 'middle';
    lctx.fillText('no training yet', 140, 50);
    return;
  }
  let maxLoss = 0.01;
  for (const l of lossHistory) if (l > maxLoss) maxLoss = l;

  // baseline
  lctx.strokeStyle = '#2a2f3a';
  lctx.lineWidth = 1;
  lctx.beginPath();
  lctx.moveTo(0, 95);
  lctx.lineTo(280, 95);
  lctx.stroke();

  lctx.strokeStyle = '#7ee787';
  lctx.lineWidth = 1.5;
  lctx.beginPath();
  for (let i = 0; i < lossHistory.length; i++) {
    const x = lossHistory.length === 1 ? 140 : (i / (lossHistory.length - 1)) * 280;
    const y = 95 - (lossHistory[i] / maxLoss) * 85;
    if (i === 0) lctx.moveTo(x, y);
    else lctx.lineTo(x, y);
  }
  lctx.stroke();

  document.getElementById('step-count').textContent = String(stepCount);
  document.getElementById('loss-value').textContent =
    lossHistory[lossHistory.length - 1].toFixed(4);
}

// ---------- Label buttons ----------
function buildLabelButtons() {
  const container = document.getElementById('label-buttons');
  container.innerHTML = '';
  for (let k = 0; k < OUT_N; k++) {
    const b = document.createElement('button');
    b.textContent = String(k);
    b.addEventListener('click', () => {
      selectedLabel = (selectedLabel === k) ? null : k;
      updateLabelButtons();
      updateAddButton();
      needsRedraw = true;
    });
    container.appendChild(b);
  }
}

function updateLabelButtons() {
  const buttons = document.querySelectorAll('#label-buttons button');
  buttons.forEach((b, i) => {
    b.classList.toggle('selected', i === selectedLabel);
  });
}

function updateAddButton() {
  document.getElementById('add-example').disabled =
    selectedLabel === null || !anyInput();
}

function anyInput() {
  for (let i = 0; i < INPUT_SIZE; i++) if (input[i] > 0.02) return true;
  return false;
}

// ---------- Dataset ----------
function renderDataset() {
  const container = document.getElementById('dataset-thumbs');
  container.innerHTML = '';
  dataset.forEach((ex, i) => {
    const div = document.createElement('div');
    div.className = 'thumb';
    div.title = `example ${i} · label ${ex.label} (click to load, × to remove)`;

    const c = document.createElement('canvas');
    c.width = GRID_N; c.height = GRID_N;
    const cctx = c.getContext('2d');
    const img = cctx.createImageData(GRID_N, GRID_N);
    for (let p = 0; p < INPUT_SIZE; p++) {
      const v = Math.floor(ex.input[p] * 255);
      img.data[p * 4] = v;
      img.data[p * 4 + 1] = v;
      img.data[p * 4 + 2] = v;
      img.data[p * 4 + 3] = 255;
    }
    cctx.putImageData(img, 0, 0);
    div.appendChild(c);

    const lbl = document.createElement('div');
    lbl.className = 'thumb-label';
    lbl.textContent = String(ex.label);
    div.appendChild(lbl);

    const rm = document.createElement('div');
    rm.className = 'thumb-remove';
    rm.textContent = '×';
    rm.addEventListener('click', (e) => {
      e.stopPropagation();
      dataset.splice(i, 1);
      renderDataset();
    });
    div.appendChild(rm);

    div.addEventListener('click', () => {
      input.set(ex.input);
      selectedLabel = ex.label;
      updateLabelButtons();
      updateAddButton();
      runForward();
      needsRedraw = true;
    });

    container.appendChild(div);
  });
  document.getElementById('dataset-count').textContent = String(dataset.length);
  document.getElementById('train-1').disabled = dataset.length === 0;
  document.getElementById('train-100').disabled = dataset.length === 0;
}

// ---------- Forward pass on current drawing ----------
function runForward() {
  net.forward(input);
}

// ---------- Button handlers ----------
document.getElementById('clear').addEventListener('click', () => {
  input.fill(0);
  runForward();
  updateAddButton();
  needsRedraw = true;
});

document.getElementById('reset').addEventListener('click', () => {
  net.reset();
  lossHistory = [];
  stepCount = 0;
  runForward();
  needsRedraw = true;
});

document.getElementById('add-example').addEventListener('click', () => {
  if (selectedLabel === null || !anyInput()) return;
  dataset.push({
    input: new Float32Array(input),
    label: selectedLabel,
  });
  renderDataset();
});

document.getElementById('clear-dataset').addEventListener('click', () => {
  dataset = [];
  renderDataset();
});

document.getElementById('train-1').addEventListener('click', () => {
  if (training || dataset.length === 0) return;
  const loss = net.trainStep(dataset, currentLR);
  stepCount++;
  lossHistory.push(loss);
  if (lossHistory.length > 200) lossHistory.shift();
  runForward();
  needsRedraw = true;
});

document.getElementById('train-100').addEventListener('click', async () => {
  if (training || dataset.length === 0) return;
  training = true;
  setTrainButtonsDisabled(true);
  for (let s = 0; s < 100; s++) {
    const loss = net.trainStep(dataset, currentLR);
    stepCount++;
    lossHistory.push(loss);
    if (lossHistory.length > 200) lossHistory.shift();
    if (s % 3 === 0 || s === 99) {
      runForward();
      needsRedraw = true;
      await new Promise((r) => setTimeout(r, 8));
    }
  }
  training = false;
  setTrainButtonsDisabled(false);
});

function setTrainButtonsDisabled(d) {
  document.getElementById('train-1').disabled = d || dataset.length === 0;
  document.getElementById('train-100').disabled = d || dataset.length === 0;
  document.getElementById('reset').disabled = d;
}

document.getElementById('lr').addEventListener('input', (e) => {
  currentLR = parseFloat(e.target.value);
  document.getElementById('lr-value').textContent = currentLR.toFixed(2);
});

// ---------- Render loop ----------
function render() {
  if (needsRedraw) {
    needsRedraw = false;
    drawGrid();
    drawNetwork();
    updateOutputBars();
    drawLoss();
  }
  requestAnimationFrame(render);
}

// ---------- Init ----------
function init() {
  buildLabelButtons();
  buildOutputBars();
  renderDataset();
  runForward();
  needsRedraw = true;
  requestAnimationFrame(render);
}

init();
