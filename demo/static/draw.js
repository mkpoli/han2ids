import { selectElements } from './elements.js';

const CANVAS_SIZE = 448;
const EXPORT_SIZE = 256;
const AUTO_READ_MS = 650;

export function createDrawPad(
  deps,
  els = selectElements([
    'inputModeSwitch',
    'startDraw',
    'dropEmpty',
    'imageEditor',
    'cutControls',
    'drawPad',
    'drawCanvas',
    'drawControls',
    'drawUndo',
    'drawClear',
    'drawRecognize',
  ]),
) {
  let mode = 'image';
  /** @type {{ points: { x: number, y: number, t: number, p: number | null }[], width: number }[]} */
  let strokes = [];
  let activeStroke = null;
  let activePointerId = null;
  let strokeOriginMs = 0;
  let lastPointerType = 'mouse';
  let autoTimer = 0;

  const ctx = els.drawCanvas?.getContext('2d');
  if (els.drawCanvas) {
    els.drawCanvas.width = CANVAS_SIZE;
    els.drawCanvas.height = CANVAS_SIZE;
  }

  function syncModeUi() {
    const drawing = mode === 'draw';
    if (els.inputModeSwitch) {
      for (const btn of els.inputModeSwitch.querySelectorAll('button[data-mode]')) {
        btn.setAttribute('aria-pressed', String(btn.dataset.mode === mode));
      }
    }
    if (els.drawPad) els.drawPad.hidden = !drawing;
    if (els.drawControls) els.drawControls.hidden = !drawing;
    if (drawing) {
      if (els.dropEmpty) els.dropEmpty.hidden = true;
      if (els.imageEditor) els.imageEditor.hidden = true;
      if (els.cutControls) els.cutControls.hidden = true;
    } else {
      deps.onExitDraw?.();
    }
    syncButtons();
  }

  function syncButtons() {
    const empty = strokes.length === 0;
    if (els.drawUndo) els.drawUndo.disabled = empty;
    if (els.drawClear) els.drawClear.disabled = empty;
    if (els.drawRecognize) els.drawRecognize.disabled = empty;
  }

  function setMode(next) {
    const normalized = next === 'draw' ? 'draw' : 'image';
    if (normalized === mode) return;
    mode = normalized;
    syncModeUi();
  }

  function redraw() {
    if (!ctx) return;
    ctx.clearRect(0, 0, CANVAS_SIZE, CANVAS_SIZE);
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.strokeStyle = '#111';
    ctx.fillStyle = '#111';
    for (const stroke of strokes) {
      drawStroke(ctx, stroke, 1);
    }
    if (activeStroke) {
      drawStroke(ctx, activeStroke, 1);
    }
  }

  function drawStroke(target, stroke, scale) {
    const pts = stroke.points;
    if (!pts.length) return;
    const width = stroke.width * scale;
    target.lineWidth = width;
    if (pts.length === 1) {
      target.beginPath();
      target.arc(pts[0].x * scale, pts[0].y * scale, width / 2, 0, Math.PI * 2);
      target.fill();
      return;
    }
    target.beginPath();
    target.moveTo(pts[0].x * scale, pts[0].y * scale);
    for (let i = 1; i < pts.length - 1; i += 1) {
      const mx = ((pts[i].x + pts[i + 1].x) / 2) * scale;
      const my = ((pts[i].y + pts[i + 1].y) / 2) * scale;
      target.quadraticCurveTo(pts[i].x * scale, pts[i].y * scale, mx, my);
    }
    const last = pts[pts.length - 1];
    target.lineTo(last.x * scale, last.y * scale);
    target.stroke();
  }

  function canvasPoint(event) {
    const rect = els.drawCanvas.getBoundingClientRect();
    const now = performance.now();
    if (!strokeOriginMs) strokeOriginMs = now;
    const pressure = typeof event.pressure === 'number' && event.pressure > 0 ? Math.round(event.pressure * 1000) / 1000 : null;
    return {
      x: ((event.clientX - rect.left) / Math.max(1, rect.width)) * CANVAS_SIZE,
      y: ((event.clientY - rect.top) / Math.max(1, rect.height)) * CANVAS_SIZE,
      t: Math.max(0, Math.round(now - strokeOriginMs)),
      p: pressure,
    };
  }

  function snapshotDrawing() {
    const rect = els.drawCanvas?.getBoundingClientRect();
    const round4 = n => Math.round((n / CANVAS_SIZE) * 10000) / 10000;
    const normStrokes = [];
    const times = [];
    const pressures = [];
    let hasPressure = false;
    for (const stroke of strokes) {
      const s = [];
      const ts = [];
      const ps = [];
      for (const pt of stroke.points) {
        s.push([round4(pt.x), round4(pt.y)]);
        ts.push(pt.t);
        ps.push(pt.p);
        if (pt.p !== null) hasPressure = true;
      }
      normStrokes.push(s);
      times.push(ts);
      pressures.push(ps);
    }
    return {
      strokes: normStrokes,
      times,
      pressure: hasPressure ? pressures : null,
      pointer: lastPointerType,
      width: Math.round(rect?.width || CANVAS_SIZE),
      height: Math.round(rect?.height || CANVAS_SIZE),
    };
  }

  function scheduleRecognize() {
    clearTimeout(autoTimer);
    if (!strokes.length) return;
    autoTimer = setTimeout(() => {
      submitDrawing();
    }, AUTO_READ_MS);
  }

  function exportFile() {
    return new Promise(resolve => {
      const out = document.createElement('canvas');
      out.width = EXPORT_SIZE;
      out.height = EXPORT_SIZE;
      const octx = out.getContext('2d');
      octx.fillStyle = '#fff';
      octx.fillRect(0, 0, EXPORT_SIZE, EXPORT_SIZE);
      octx.lineCap = 'round';
      octx.lineJoin = 'round';
      octx.strokeStyle = '#000';
      octx.fillStyle = '#000';
      const scale = EXPORT_SIZE / CANVAS_SIZE;
      for (const stroke of strokes) {
        drawStroke(octx, stroke, scale);
      }
      out.toBlob(blob => {
        if (!blob) {
          resolve(null);
          return;
        }
        resolve(new File([blob], 'drawn.png', { type: 'image/png' }));
      }, 'image/png');
    });
  }

  async function submitDrawing() {
    clearTimeout(autoTimer);
    if (!strokes.length) return;
    const drawing = snapshotDrawing();
    const file = await exportFile();
    if (file) deps.onDrawn?.(file, drawing);
  }

  els.drawCanvas?.addEventListener('pointerdown', event => {
    if (event.button !== 0 && event.pointerType === 'mouse') return;
    event.preventDefault();
    clearTimeout(autoTimer);
    activePointerId = event.pointerId;
    lastPointerType = event.pointerType || 'mouse';
    if (!strokes.length) strokeOriginMs = performance.now();
    els.drawCanvas.setPointerCapture?.(event.pointerId);
    const pressure = event.pointerType === 'pen' && event.pressure > 0 ? 0.75 + event.pressure * 0.65 : 1;
    activeStroke = { points: [canvasPoint(event)], width: 16 * pressure };
    redraw();
  });

  els.drawCanvas?.addEventListener('pointermove', event => {
    if (!activeStroke || event.pointerId !== activePointerId) return;
    event.preventDefault();
    const pt = canvasPoint(event);
    const prev = activeStroke.points[activeStroke.points.length - 1];
    if (Math.hypot(pt.x - prev.x, pt.y - prev.y) < 2) return;
    activeStroke.points.push(pt);
    redraw();
  });

  function finishStroke(event) {
    if (!activeStroke || event.pointerId !== activePointerId) return;
    strokes.push(activeStroke);
    activeStroke = null;
    activePointerId = null;
    redraw();
    syncButtons();
    scheduleRecognize();
  }

  els.drawCanvas?.addEventListener('pointerup', finishStroke);
  els.drawCanvas?.addEventListener('pointercancel', finishStroke);

  els.drawUndo?.addEventListener('click', () => {
    clearTimeout(autoTimer);
    if (!strokes.length) return;
    strokes.pop();
    redraw();
    syncButtons();
    if (strokes.length) scheduleRecognize();
  });

  els.drawClear?.addEventListener('click', () => {
    clearTimeout(autoTimer);
    strokes = [];
    activeStroke = null;
    strokeOriginMs = 0;
    redraw();
    syncButtons();
    deps.onClear?.();
  });

  els.drawRecognize?.addEventListener('click', () => {
    submitDrawing();
  });

  els.inputModeSwitch?.addEventListener('click', event => {
    const btn = event.target instanceof Element ? event.target.closest('button[data-mode]') : null;
    if (!btn) return;
    setMode(btn.dataset.mode);
  });

  els.startDraw?.addEventListener('click', () => {
    setMode('draw');
  });

  syncButtons();

  return {
    isDrawing: () => mode === 'draw',
    setMode,
    syncModeUi,
  };
}
