import { initTheme } from './theme.js';
import { createLanguage } from './language.js';
import { createListbox } from './listbox.js';

const MEASURES = ['exact', 'top5'];
const els = {
  measures: document.querySelector('#measures'),
  tracks: document.querySelector('#tracks'),
  coverage: document.querySelector('#coverage-count'),
  coverageStatus: document.querySelector('#coverage-sort-status'),
  coverageReset: document.querySelector('#coverage-reset'),
  coverageFolded: document.querySelector('#coverage-folded'),
  kpi: document.querySelector('#kpi-strip'),
  viz: document.querySelector('#viz-panel'),
  setBars: document.querySelector('#set-bars'),
  setImages: document.querySelector('#set-images'),
  setLegend: document.querySelector('#set-legend'),
  toolbar: document.querySelector('#arena-toolbar'),
  search: document.querySelector('#board-search'),
};
let data = null;
let measure = new URLSearchParams(location.search).get('measure') === 'top5' ? 'top5' : 'exact';
let showFolded = false;

const board = document.querySelector('#board');
const strokeChainMetrics = ['exact', 'pure', 'embedded', 'attested', 'synthetic', 'normalized', 'chainSim', 'chainValid'];
const sources = ['zitools'];
const trackSelector = document.querySelector('#board-track');
const viewSelector = document.querySelector('#board-view');
const params = new URLSearchParams(location.search);
const track = ['styles', 'stroke-chain'].includes(params.get('track')) ? params.get('track') : 'clean';
const view = params.get('view') === 'top5' ? 'top5' : 'exact';
trackSelector.querySelector(`[value="${track}"]`).checked = true;
viewSelector.querySelector(`[value="${view}"]`).checked = true;

const isStrokeChainTrack = () => trackSelector.querySelector(':checked').value === 'stroke-chain';
const columns = () => (isStrokeChainTrack() ? strokeChainMetrics : sources);
let boards;
let sortKey = columns().includes(params.get('sort')) ? params.get('sort') : columns()[0];
let boardDir = params.get('dir') === 'ascending' ? 'ascending' : 'descending';
let categoryFilter = 'all';
let chartMode = 'bars';
let searchQuery = '';
let highlightedModel = null;
let selectedSet = params.get('set') ?? 'chujianbo-crops';
let coverageView = params.has('set') ? 'bars' : 'table';

// Two-way sort state for the Benchmark coverage matrix:
// kind: 'default' | 'reader' | 'images' | 'track'
let matrixSort = { kind: 'default', id: null, dir: 'descending' };

const SUPPORTS_INVOKER = 'commandForElement' in HTMLButtonElement.prototype;

function classifyModel(name) {
  if (/^han2ids\b/i.test(name)) return 'han2ids';
  if (/^(Claude|DeepSeek|GPT|Gemini|Qwen|Grok)\b/i.test(name)) return 'vlm';
  return 'ocr';
}

function categoryBadgeText(cat) {
  if (cat === 'han2ids') return 'han2ids';
  if (cat === 'vlm') return 'VLM';
  return 'OCR';
}

function reorderNodes(container, orderedNodes) {
  const move = Object.hasOwn(Element.prototype, 'moveBefore')
    ? node => container.moveBefore(node, null)
    : node => container.append(node);
  for (const node of orderedNodes) move(node);
}

function withTableTransition(table, update) {
  if (table && typeof table.startViewTransition === 'function') {
    table.startViewTransition(update);
  } else if (typeof document.startViewTransition === 'function') {
    document.startViewTransition(update);
  } else {
    update();
  }
}

// Feature-detected roving tabindex fallback for role="toolbar" when focusgroup is unsupported
function initToolbarFallback(bar) {
  if (!bar || 'focusGroup' in HTMLElement.prototype) return;
  const items = () => [...bar.querySelectorAll('button:not([hidden])')];
  const list = items();
  list.forEach((b, i) => { b.tabIndex = i ? -1 : 0; });
  bar.addEventListener('focusin', ({ target }) => {
    const current = items();
    if (current.includes(target)) current.forEach(b => { b.tabIndex = b === target ? 0 : -1; });
  });
  bar.addEventListener('keydown', event => {
    const current = items();
    const idx = current.indexOf(document.activeElement);
    if (idx < 0) return;
    const rtl = getComputedStyle(bar).direction === 'rtl';
    let next = -1;
    if (event.key === 'ArrowRight') next = (idx + (rtl ? -1 : 1) + current.length) % current.length;
    else if (event.key === 'ArrowLeft') next = (idx + (rtl ? 1 : -1) + current.length) % current.length;
    else if (event.key === 'Home') next = 0;
    else if (event.key === 'End') next = current.length - 1;
    if (next >= 0) {
      event.preventDefault();
      current[next].focus();
    }
  });
}

function syncToolbarState() {
  if (!els.toolbar) return;
  for (const btn of els.toolbar.querySelectorAll('button[data-filter]')) {
    btn.setAttribute('aria-pressed', String(btn.dataset.filter === categoryFilter));
  }
  for (const btn of els.toolbar.querySelectorAll('button[data-chart]')) {
    btn.setAttribute('aria-pressed', String(btn.dataset.chart === chartMode));
  }
}

if (els.toolbar) {
  initToolbarFallback(els.toolbar);
  els.toolbar.addEventListener('click', event => {
    const btn = event.target.closest('button');
    if (!btn) return;
    if (btn.dataset.filter) {
      categoryFilter = btn.dataset.filter;
      syncToolbarState();
      renderBoard();
    } else if (btn.dataset.chart) {
      chartMode = btn.dataset.chart;
      syncToolbarState();
      renderBoard();
    }
  });
}

if (els.search) {
  els.search.addEventListener('input', () => {
    searchQuery = els.search.value.trim().toLowerCase();
    renderBoard();
  });
}

if (els.coverageFolded) {
  els.coverageFolded.addEventListener('click', () => {
    showFolded = !showFolded;
    if (matrixSort.kind === 'reader' && !visibleReaders().some(reader => reader.id === matrixSort.id)) {
      matrixSort = { kind: 'default', id: null, dir: 'descending' };
      if (els.coverageStatus) els.coverageStatus.textContent = `${t('bench.coverage')}: default order`;
    }
    renderTracks();
  });
}

if (els.coverageReset) {
  els.coverageReset.addEventListener('click', () => {
    const table = document.querySelector('#coverage-table');
    matrixSort = { kind: 'default', id: null, dir: 'descending' };
    if (table) applyMatrixSortInPlace(table, t('bench.title'));
  });
}

function setHighlight(modelName) {
  highlightedModel = modelName;
  for (const el of document.querySelectorAll('[data-model-row]')) {
    el.dataset.highlighted = String(Boolean(modelName && el.dataset.modelRow === modelName));
  }
}

function updateBoardUrl() {
  const url = new URL(location.href);
  const selected = trackSelector.querySelector(':checked').value;
  url.searchParams.set('track', selected);
  if (selected === 'stroke-chain') url.searchParams.delete('view');
  else url.searchParams.set('view', viewSelector.querySelector(':checked').value);
  url.searchParams.set('sort', sortKey);
  if (boardDir === 'ascending') url.searchParams.set('dir', 'ascending');
  else url.searchParams.delete('dir');
  history.replaceState(history.state, '', url);
}

function updateBoard() {
  updateBoardUrl();
  renderBoard();
}

trackSelector.addEventListener('change', () => {
  if (!columns().includes(sortKey)) sortKey = columns()[0];
  boardDir = 'descending';
  board.scrollLeft = 0;
  updateBoard();
});
viewSelector.addEventListener('change', () => {
  if (!columns().includes(sortKey)) sortKey = columns()[0];
  boardDir = 'descending';
  board.scrollLeft = 0;
  updateBoard();
});

async function loadBoard() {
  try {
    const response = await fetch(new URL('./leaderboard-sources-v1.json', import.meta.url));
    if (!response.ok) throw new Error(response.statusText);
    boards = await response.json();
    renderBoard();
  } catch {
    board.replaceChildren(element('p', { textContent: t('bench.failed'), dataset: { i18n: 'bench.failed' } }));
  }
}

function scoreCell(value, best, props = {}) {
  const text = value.toFixed(2) + '%';
  return element('td', props, [value === best ? element('strong', { textContent: text }) : text]);
}

function metricLabel(key) {
  const labels = {
    zitools: 'zi.tools',
    pure: t('bench.sc.pure'),
    embedded: t('bench.sc.embedded'),
    attested: t('bench.sc.attested'),
    synthetic: t('bench.sc.synthetic'),
    normalized: t('bench.sc.normalized'),
    chainSim: t('bench.sc.chainSim'),
    chainValid: t('bench.sc.chainValid'),
  };
  return labels[key] ?? t(`bench.measure.${key}`);
}

function renderKpiStrip(allEntries, mode, isStrokeChain = false) {
  if (!els.kpi) return;
  const cleanEntries = allEntries.filter(e => !e.overlap);
  const pickBest = (list, fn) => list.reduce((best, cur) => (!best || fn(cur) > fn(best) ? cur : best), null);
  const overall = pickBest(cleanEntries, e => e.scores[sortKey]);
  const cards = [];

  if (overall) {
    cards.push({
      eyebrow: t('bench.kpi.leader'),
      sub: metricLabel(sortKey),
      model: overall.model,
      cat: overall.cat,
      value: overall.scores[sortKey],
    });
  }

  if (isStrokeChain) {
    const bestPure = pickBest(cleanEntries, e => e.scores.pure);
    const bestEmb = pickBest(cleanEntries, e => e.scores.embedded);
    const bestSynth = pickBest(cleanEntries, e => e.scores.synthetic);
    if (bestPure) cards.push({ eyebrow: t('bench.sc.pure'), sub: '#1', model: bestPure.model, cat: bestPure.cat, value: bestPure.scores.pure });
    if (bestEmb) cards.push({ eyebrow: t('bench.sc.embedded'), sub: '#1', model: bestEmb.model, cat: bestEmb.cat, value: bestEmb.scores.embedded });
    if (bestSynth) cards.push({ eyebrow: t('bench.sc.synthetic'), sub: '#1', model: bestSynth.model, cat: bestSynth.cat, value: bestSynth.scores.synthetic });
  } else {
    const ocrs = cleanEntries.filter(e => e.cat === 'ocr');
    const bestOcr = pickBest(ocrs, e => e.scores[sortKey]);
    if (bestOcr) cards.push({ eyebrow: t('bench.filter.ocr'), sub: '#1', model: bestOcr.model, cat: bestOcr.cat, value: bestOcr.scores[sortKey] });
  }

  if (!isStrokeChain) {
    const vlms = cleanEntries.filter(e => e.cat === 'vlm');
    const bestVlm = pickBest(vlms, e => e.scores[sortKey]);
    if (bestVlm) {
      cards.push({
        eyebrow: t('bench.kpi.vlm'),
        sub: metricLabel(sortKey),
        model: bestVlm.model,
        cat: 'vlm',
        value: bestVlm.scores[sortKey],
      });
    } else {
      const ocrs = cleanEntries.filter(e => e.cat === 'ocr');
      const bestOcr = pickBest(ocrs, e => e.scores[sortKey]);
      if (bestOcr) {
        cards.push({
          eyebrow: t('bench.filter.ocr'),
          sub: '#1',
          model: bestOcr.model,
          cat: 'ocr',
          value: bestOcr.scores[sortKey],
        });
      }
    }
  }

  els.kpi.replaceChildren(...cards.map(c => {
    const btn = element('button', {
      type: 'button',
      className: 'kpi-card',
      dataset: { cat: c.cat },
    }, [
      element('div', { className: 'kpi-top' }, [
        element('span', { className: 'kpi-eyebrow', textContent: c.eyebrow }),
        element('span', { className: 'kpi-sub', textContent: c.sub }),
      ]),
      element('div', { className: 'kpi-value', textContent: `${c.value.toFixed(2)}%` }),
      element('div', { className: 'kpi-model' }, [
        element('span', { className: 'cat-dot', dataset: { cat: c.cat }, ariaHidden: 'true' }),
        element('span', { textContent: c.model }),
      ]),
    ]);
    btn.addEventListener('pointerenter', () => setHighlight(c.model));
    btn.addEventListener('pointerleave', () => setHighlight(null));
    btn.addEventListener('click', () => {
      setHighlight(c.model);
      const row = board.querySelector(`tr[data-model-row="${CSS.escape(c.model)}"]`);
      if (row) row.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    });
    return btn;
  }));
}

function svgEl(tag, attrs = {}, children = []) {
  const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
  node.append(...children);
  return node;
}

/** Ranked bars, best first. Readers trained on test characters stay in order without a rank. */
function barRows(entries, valueOf, bestScore, detailOf = null) {
  let rank = 0;
  let previous = null;
  let position = 0;
  return entries.map(entry => {
    const val = valueOf(entry);
    let rankText = '—';
    let rankTier = '0';
    if (!entry.overlap) {
      position += 1;
      if (val !== previous) rank = position;
      previous = val;
      rankText = String(rank);
      rankTier = String(rank <= 3 ? rank : 0);
    }
    const delta = val - bestScore;
    const detail = detailOf?.(entry);
    const name = [element('span', { className: 'viz-name-text', textContent: entry.model })];
    if (entry.overlap) name.push(element('span', {
      className: 'overlap-pill overlap-pill-compact', textContent: '⚠', title: t('bench.overlap'), 'aria-label': t('bench.overlap'),
    }));
    const fills = [element('div', { className: 'viz-fill', style: `inline-size:${Math.max(2, detail?.solid ?? val)}%` })];
    if (detail) fills.unshift(element('div', { className: 'viz-fill viz-fill-soft', style: `inline-size:${Math.max(2, detail.soft)}%` }));
    return element('div', {
      className: 'viz-bar-row',
      dataset: { cat: entry.cat, modelRow: entry.model, ...(entry.overlap && { overlap: 'true' }) },
    }, [
      element('span', { className: 'viz-rank', dataset: { rank: rankTier }, textContent: rankText }),
      element('span', {
        className: 'viz-name', title: [entry.model, detail?.note, entry.overlap && t('bench.overlap')].filter(Boolean).join(' · '),
      }, name),
      element('div', { className: 'viz-track' }, fills),
      element('span', { className: 'viz-score', textContent: `${val.toFixed(2)}%` }),
      element('span', {
        className: 'viz-delta',
        textContent: detail ? detail.text : (entry.overlap || delta === 0 ? '—' : delta.toFixed(2)),
      }),
    ]);
  });
}

function renderViz(entries, mode, bestScore, isStrokeChain = false) {
  if (!els.viz) return;
  if (chartMode === 'none' || !entries.length) {
    els.viz.hidden = true;
    els.viz.replaceChildren();
    return;
  }
  els.viz.hidden = false;

  if (chartMode === 'bars') {
    const head = element('div', { className: 'viz-head' }, [
      element('span', { className: 'viz-title', textContent: metricLabel(sortKey) }),
      element('div', { className: 'viz-legend' }, [
        element('span', {}, [element('span', { className: 'cat-dot', dataset: { cat: 'han2ids' } }), 'han2ids']),
        element('span', {}, [element('span', { className: 'cat-dot', dataset: { cat: 'ocr' } }), t('bench.filter.ocr')]),
        element('span', {}, [element('span', { className: 'cat-dot', dataset: { cat: 'vlm' } }), t('bench.filter.vlm')]),
      ]),
    ]);
    const rows = barRows(entries, entry => entry.scores[sortKey], bestScore);
    for (const row of rows) {
      row.addEventListener('pointerenter', () => setHighlight(row.dataset.modelRow));
      row.addEventListener('pointerleave', () => setHighlight(null));
    }
    els.viz.replaceChildren(head, element('div', { className: 'viz-bars' }, rows));
    return;
  }

  // Scatter mode: Pure vs Embedded (stroke-chain), or Exact vs Top-5 (zi.tools)
  const xKey = isStrokeChain ? 'pure' : 'ziExact';
  const yKey = isStrokeChain ? 'embedded' : 'ziTop5';
  const xLabel = isStrokeChain ? `${t('bench.sc.pure')} (%)` : `${t('bench.measure.exact')} (%)`;
  const yLabel = isStrokeChain ? `${t('bench.sc.embedded')} (%)` : `${t('bench.measure.top5')} (%)`;

  const W = 720, H = 290, padL = 54, padR = 28, padT = 20, padB = 38;
  const xs = entries.map(e => e.scores[xKey]);
  const ys = entries.map(e => e.scores[yKey]);
  const minVal = Math.max(0, Math.floor((Math.min(...xs, ...ys) - 5) / 10) * 10);
  const maxVal = Math.min(100, Math.ceil((Math.max(...xs, ...ys) + 3) / 10) * 10);
  const span = Math.max(10, maxVal - minVal);
  const sx = v => padL + ((v - minVal) / span) * (W - padL - padR);
  const sy = v => H - padB - ((v - minVal) / span) * (H - padT - padB);

  const readout = element('span', { className: 'viz-readout', textContent: `${yLabel} vs ${xLabel}` });
  const head = element('div', { className: 'viz-head' }, [
    readout,
    element('div', { className: 'viz-legend' }, [
      element('span', {}, [element('span', { className: 'cat-dot', dataset: { cat: 'han2ids' } }), 'han2ids']),
      element('span', {}, [element('span', { className: 'cat-dot', dataset: { cat: 'ocr' } }), t('bench.filter.ocr')]),
      element('span', {}, [element('span', { className: 'cat-dot', dataset: { cat: 'vlm' } }), t('bench.filter.vlm')]),
    ]),
  ]);

  const svg = svgEl('svg', { viewBox: `0 0 ${W} ${H}`, class: 'viz-scatter', role: 'img', 'aria-label': `${yLabel} vs ${xLabel}` });
  const step = span <= 30 ? 5 : 10;
  for (let v = minVal; v <= maxVal; v += step) {
    const gx = sx(v), gy = sy(v);
    svg.append(
      svgEl('line', { x1: padL, y1: gy, x2: W - padR, y2: gy, class: 'scatter-grid' }),
      svgEl('line', { x1: gx, y1: padT, x2: gx, y2: H - padB, class: 'scatter-grid' }),
      svgEl('text', { x: padL - 8, y: gy + 4, 'text-anchor': 'end', class: 'scatter-tick' }, [String(v)]),
      svgEl('text', { x: gx, y: H - padB + 16, 'text-anchor': 'middle', class: 'scatter-tick' }, [String(v)]),
    );
  }
  // Diagonal y=x parity line
  svg.append(
    svgEl('line', { x1: sx(minVal), y1: sy(minVal), x2: sx(maxVal), y2: sy(maxVal), class: 'scatter-parity' }),
    svgEl('text', { x: (padL + W - padR) / 2, y: H - 6, 'text-anchor': 'middle', class: 'scatter-axis' }, [xLabel]),
    svgEl('text', { x: 14, y: (padT + H - padB) / 2, 'text-anchor': 'middle', transform: `rotate(-90 14 ${(padT + H - padB) / 2})`, class: 'scatter-axis' }, [yLabel]),
  );

  // Plot points with bounding-box label collision avoidance
  const compactName = name => name
    .replace(/^han2ids\s+/i, '')
    .replace(/\s*\(Kushim-Jiang\)/i, '')
    .replace(/\s*\(Long20k\)/i, '')
    .replace(/\s*\(fang718\)/i, '')
    .replace(/Hanzi IDS/i, '')
    .replace(/v1\.0\.0/i, 'v1')
    .replace(/\(two views\)/i, '2v')
    .replace(/\(reranked\)/i, 'rerank')
    .replace(/DeepSeek-V4\.1-Flash-1214/i, 'DeepSeek-1214')
    .replace(/Claude Opus 5\.5/i, 'Opus 5.5')
    .trim();

  const boxes = [];
  const overlaps = b => boxes.some(a => !(b.x2 < a.x1 || b.x1 > a.x2 || b.y2 < a.y1 || b.y1 > a.y2));
  const candidates = [
    [10, -8, 'start'],
    [10, 14, 'start'],
    [-10, -8, 'end'],
    [-10, 14, 'end'],
    [10, -22, 'start'],
    [-10, -22, 'end'],
    [10, 26, 'start'],
    [-10, 26, 'end'],
    [0, -18, 'middle'],
    [0, 24, 'middle'],
  ];

  // Deduplicate exact overlapping points' labels slightly
  for (const entry of entries) {
    const cx = sx(entry.scores[xKey]);
    const cy = sy(entry.scores[yKey]);
    const shortLabel = compactName(entry.model);
    const lw = shortLabel.length * 6.4 + 6;
    const lh = 13;
    let chosen = null;
    for (const [ox, oy, anchor] of candidates) {
      const lx = cx + ox;
      const ly = cy + oy;
      const x1 = anchor === 'start' ? lx : anchor === 'end' ? lx - lw : lx - lw / 2;
      const box = { x1, y1: ly - lh + 3, x2: x1 + lw, y2: ly + 3 };
      if (box.x1 >= padL - 4 && box.x2 <= W - 4 && box.y1 >= 4 && box.y2 <= H - padB + 4 && !overlaps(box)) {
        chosen = { lx, ly, anchor, box };
        break;
      }
    }
    if (!chosen) {
      const lx = cx + 10, ly = cy - 10;
      chosen = { lx, ly, anchor: 'start', box: { x1: lx, y1: ly - lh, x2: lx + lw, y2: ly } };
    }
    boxes.push(chosen.box);
    const dist = Math.hypot(chosen.lx - cx, chosen.ly - cy);
    const children = [];
    if (dist > 18) {
      children.push(svgEl('line', { x1: cx, y1: cy, x2: chosen.lx, y2: chosen.ly - 3, class: 'scatter-leader' }));
    }
    children.push(
      svgEl('circle', { cx, cy, r: 6 }),
      svgEl('text', { x: chosen.lx, y: chosen.ly, 'text-anchor': chosen.anchor, class: 'scatter-label' }, [shortLabel]),
    );
    const g = svgEl('g', { class: 'scatter-point', 'data-cat': entry.cat, 'data-model-row': entry.model, tabindex: '0', role: 'button', 'aria-label': `${entry.model}: ${xLabel} ${entry.scores[xKey].toFixed(2)}%, ${yLabel} ${entry.scores[yKey].toFixed(2)}%` }, children);
    const show = () => {
      setHighlight(entry.model);
      readout.textContent = `${entry.model} · ${yLabel.replace(' (%)', '')} ${entry.scores[yKey].toFixed(2)}% · ${xLabel.replace(' (%)', '')} ${entry.scores[xKey].toFixed(2)}%`;
    };
    const hide = () => {
      setHighlight(null);
      readout.textContent = `${yLabel} vs ${xLabel}`;
    };
    g.addEventListener('pointerenter', show);
    g.addEventListener('focus', show);
    g.addEventListener('pointerleave', hide);
    g.addEventListener('blur', hide);
    svg.append(g);
  }
  els.viz.replaceChildren(head, svg);
}

function sortBoardInPlace(table, metric) {
  if (metric === sortKey) {
    boardDir = boardDir === 'descending' ? 'ascending' : 'descending';
  } else {
    sortKey = metric;
    boardDir = 'descending';
  }
  updateBoardUrl();
  const tbody = table.tBodies[0];
  const metrics = columns();
  const colIdx = metrics.indexOf(sortKey) + 2;
  const factor = boardDir === 'ascending' ? 1 : -1;
  const rows = [...tbody.rows];
  rows.sort((a, b) => {
    const oa = a.dataset.overlap === 'true' ? 1 : 0;
    const ob = b.dataset.overlap === 'true' ? 1 : 0;
    if (oa !== ob) return oa - ob;
    const va = Number(a.cells[colIdx].dataset.value);
    const vb = Number(b.cells[colIdx].dataset.value);
    return factor * (va - vb);
  });
  const cleanRows = rows.filter(tr => tr.dataset.overlap !== 'true');
  const bestInCol = cleanRows.length ? Math.max(...cleanRows.map(tr => Number(tr.cells[colIdx].dataset.value))) : 0;
  withTableTransition(table, () => {
    reorderNodes(tbody, rows);
    for (const th of table.tHead.rows[0].cells) th.removeAttribute('aria-sort');
    table.tHead.rows[0].cells[colIdx].setAttribute('aria-sort', boardDir);
    let rank = 0;
    let prevCleanVal = null;
    let cleanIdx = 0;
    rows.forEach(tr => {
      const overlap = tr.dataset.overlap === 'true';
      const val = Number(tr.cells[colIdx].dataset.value);
      const badge = tr.cells[0].querySelector('.rank-badge');
      if (badge) {
        if (overlap) {
          badge.textContent = '—';
          badge.dataset.rank = '0';
        } else {
          cleanIdx += 1;
          if (prevCleanVal === null || val !== prevCleanVal) rank = cleanIdx;
          prevCleanVal = val;
          badge.textContent = String(rank);
          badge.dataset.rank = String(rank <= 3 ? rank : 0);
        }
      }
      for (let c = 2; c < tr.cells.length; c++) {
        const cell = tr.cells[c];
        const deltaEl = cell.querySelector('.score-delta');
        if (deltaEl) deltaEl.remove();
        if (c === colIdx) {
          cell.className = 'board-active';
          cell.style.setProperty('--score', cell.dataset.value + '%');
          const d = Number(cell.dataset.value) - bestInCol;
          if (!overlap && d < 0) cell.append(element('small', { className: 'score-delta', textContent: d.toFixed(2) }));
        } else {
          cell.className = '';
          cell.style.removeProperty('--score');
        }
      }
    });
  });
  // Keep KPI strip and chart synced with new sortKey
  if (boards) {
    const selected = trackSelector.querySelector(':checked').value;
    const isStrokeChain = selected === 'stroke-chain';
    const mode = viewSelector.querySelector(':checked').value;
    const allEntries = boards[selected].entries.map(entry => ({
      model: entry.model, path: entry.path, cat: classifyModel(entry.model),
      overlap: Boolean(entry.overlap),
      scores: isStrokeChain
        ? entry.scores
        : { ...entry.comparison[mode], ziExact: entry.comparison.exact.zitools, ziTop5: entry.comparison.top5.zitools },
    }));
    const filtered = filterEntries(allEntries).sort((a, b) => {
      const oa = a.overlap ? 1 : 0;
      const ob = b.overlap ? 1 : 0;
      if (oa !== ob) return oa - ob;
      return factor * (a.scores[sortKey] - b.scores[sortKey]);
    });
    renderKpiStrip(allEntries, mode, isStrokeChain);
    renderViz(filtered, mode, bestInCol, isStrokeChain);
  }
}

function filterEntries(allEntries) {
  return allEntries.filter(e => {
    if (categoryFilter !== 'all' && e.cat !== categoryFilter) return false;
    if (searchQuery && !e.model.toLowerCase().includes(searchQuery)) return false;
    return true;
  });
}

function renderBoard() {
  if (!boards) return;
  const selected = trackSelector.querySelector(':checked').value;
  const isStrokeChain = selected === 'stroke-chain';
  viewSelector.hidden = isStrokeChain;
  const leaderboard = boards[selected];
  const mode = viewSelector.querySelector(':checked').value;
  const metrics = columns();
  if (!metrics.includes(sortKey)) sortKey = metrics[0];
  const labelledBy = isStrokeChain ? `board-heading label-${selected}` : `board-heading label-${selected} label-${mode}`;
  board.dataset.view = isStrokeChain ? 'stroke-chain' : mode;
  board.setAttribute('aria-labelledby', labelledBy);
  const { images, characters } = leaderboard;
  const locale = document.documentElement.lang;
  const count = document.querySelector('#board-count');
  const summary = t('bench.count', {
    images: images.toLocaleString(locale), characters: characters.toLocaleString(locale),
  });
  if (count.textContent !== summary) count.textContent = summary;

  const allEntries = leaderboard.entries.map(entry => ({
    model: entry.model, path: entry.path, cat: classifyModel(entry.model),
    overlap: Boolean(entry.overlap),
    scores: isStrokeChain
      ? entry.scores
      : { ...entry.comparison[mode], ziExact: entry.comparison.exact.zitools, ziTop5: entry.comparison.top5.zitools },
  }));
  const factor = boardDir === 'ascending' ? 1 : -1;
  const entries = filterEntries(allEntries).sort((a, b) => {
    const oa = a.overlap ? 1 : 0;
    const ob = b.overlap ? 1 : 0;
    if (oa !== ob) return oa - ob;
    return factor * (a.scores[sortKey] - b.scores[sortKey]);
  });
  const cleanEntries = entries.filter(e => !e.overlap);
  const best = Object.fromEntries(metrics.map(key => [key, cleanEntries.length ? Math.max(...cleanEntries.map(e => e.scores[key])) : 0]));

  renderKpiStrip(allEntries, mode, isStrokeChain);
  renderViz(entries, mode, best[sortKey], isStrokeChain);

  const headings = ['rank', 'model'].map(key =>
    element('th', { scope: 'col', textContent: t(`bench.${key}`) }));
  for (const key of metrics) {
    const button = element('button', {
      type: 'button',
      textContent: metricLabel(key),
      commandfor: 'board-table',
      command: '--sort',
      'aria-description': 'Sortable',
      dataset: { metric: key },
    });
    button.addEventListener('focus', () => {
      const left = headings[1].getBoundingClientRect().right + 6;
      const right = board.getBoundingClientRect().right - 6;
      const rect = button.getBoundingClientRect();
      if (rect.left < left) board.scrollLeft -= left - rect.left;
      else if (rect.right > right) board.scrollLeft += rect.right - right;
    });
    headings.push(element('th', {
      scope: 'col', ...(key === sortKey && { 'aria-sort': boardDir }),
    }, [button]));
  }

  let rank = 0;
  let prevCleanVal = null;
  let cleanIdx = 0;
  const rows = entries.map(({ model, path, cat, overlap, scores }) => {
    let rankText = '—';
    let rankTier = '0';
    if (!overlap) {
      cleanIdx += 1;
      if (prevCleanVal === null || scores[sortKey] !== prevCleanVal) rank = cleanIdx;
      prevCleanVal = scores[sortKey];
      rankText = String(rank);
      rankTier = String(rank <= 3 ? rank : 0);
    }
    const link = element('a', {
      href: `https://github.com/mkpoli/han2ids/blob/main/benchmark/${path}`,
      textContent: model, title: t('bench.predictions'),
    });
    const catPill = element('span', { className: 'model-cat-pill', dataset: { cat }, textContent: categoryBadgeText(cat) });
    const modelChildren = [link, catPill];
    if (overlap) {
      modelChildren.push(element('span', { className: 'overlap-pill', textContent: t('bench.overlap') }));
    }
    const cells = metrics.map(key => {
      const cell = scoreCell(scores[key], overlap ? -1 : best[key], { dataset: { value: String(scores[key]), cat } });
      if (key === sortKey) {
        cell.className = 'board-active';
        cell.style.setProperty('--score', scores[key] + '%');
        const d = scores[key] - best[key];
        if (!overlap && d < 0) cell.append(element('small', { className: 'score-delta', textContent: d.toFixed(2) }));
      }
      return cell;
    });
    const tr = element('tr', { dataset: { cat, modelRow: model, ...(overlap && { overlap: 'true' }) } }, [
      element('td', {}, [element('span', { className: 'rank-badge', dataset: { rank: rankTier }, textContent: rankText })]),
      element('th', { scope: 'row' }, [element('div', { className: 'model-cell' }, modelChildren)]),
      ...cells,
    ]);
    tr.addEventListener('pointerenter', () => setHighlight(model));
    tr.addEventListener('pointerleave', () => setHighlight(null));
    return tr;
  });

  const table = element('table', { id: 'board-table', 'aria-labelledby': labelledBy }, [
    element('thead', {}, [element('tr', {}, headings)]),
    element('tbody', {}, rows),
  ]);
  table.addEventListener('command', event => {
    if (event.command === '--sort' && event.source?.dataset?.metric) {
      sortBoardInPlace(table, event.source.dataset.metric);
    }
  });
  if (!SUPPORTS_INVOKER) {
    for (const button of table.tHead.querySelectorAll('button[command="--sort"]')) {
      button.addEventListener('click', () => sortBoardInPlace(table, button.dataset.metric));
    }
  }
  board.replaceChildren(table);
  if (highlightedModel) setHighlight(highlightedModel);
}

initTheme();
const language = createLanguage({ onTranslationsChanged: render });
const t = (...args) => language.t(...args);
language.start();
const boardReady = loadBoard();
const coverageReady = fetch(new URL('./coverage-v1.json', import.meta.url))
  .then(response => (response.ok ? response.json() : Promise.reject(new Error(`HTTP ${response.status}`))))
  .then(loaded => {
    data = loaded;
    renderTracks();
  })
  .catch(() => {
    els.tracks.textContent = t('bench.failed');
  });

if (location.hash === '#coverage') {
  Promise.all([boardReady, coverageReady, document.fonts.ready]).then(() => {
    if (location.hash === '#coverage') document.querySelector('#coverage').scrollIntoView();
  });
}

function element(tag, props = {}, children = []) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key === 'dataset') Object.assign(node.dataset, value);
    else if (key in node) node[key] = value;
    else node.setAttribute(key, value);
  }
  node.append(...children);
  return node;
}

function renderMeasures() {
  const legend = els.measures.querySelector('legend');
  els.measures.replaceChildren(legend, ...MEASURES.map(key => {
    const input = element('input', { type: 'radio', name: 'measure', value: key, checked: key === measure });
    input.addEventListener('change', () => {
      measure = key;
      updateCoverageUrl();
      renderTracks();
    });
    return element('label', { className: 'ui-segment' }, [
      input,
      element('span', { className: 'ui-segment-face', textContent: t(`bench.report.${key}`) }),
    ]);
  }));
}

function render() {
  renderBoard();
  renderMeasures();
  renderTracks();
}

function compareNullableNumbers(a, b, dir, tieA, tieB) {
  const aHas = a != null && !Number.isNaN(a);
  const bHas = b != null && !Number.isNaN(b);
  if (aHas && !bHas) return -1;
  if (!aHas && bHas) return 1;
  if (!aHas && !bHas) return tieA - tieB;
  if (a !== b) return dir === 'ascending' ? a - b : b - a;
  return tieA - tieB;
}

function visibleReaders() {
  return data.readers.filter(reader => showFolded || !reader.folded);
}

function applyMatrixSortInPlace(table, announceLabel = null) {
  if (!data || !table) return;
  const { tracks } = data;
  const readers = visibleReaders();
  const readerIndex = new Map(readers.map((r, i) => [r.id, i]));
  const trackIndex = new Map(tracks.map((tr, i) => [tr.id, i]));
  const trackById = new Map(tracks.map(tr => [tr.id, tr]));

  let orderedReaderIds = readers.map(r => r.id);
  if (matrixSort.kind === 'track') {
    const activeTrack = trackById.get(matrixSort.id);
    if (activeTrack) {
      orderedReaderIds = [...orderedReaderIds].sort((a, b) => {
        const va = activeTrack.rows[a]?.[measure];
        const vb = activeTrack.rows[b]?.[measure];
        return compareNullableNumbers(va, vb, matrixSort.dir, readerIndex.get(a), readerIndex.get(b));
      });
    }
  }

  const headerRow = table.tHead.rows[1];
  const headerByReader = new Map([...headerRow.cells].map(th => [th.dataset.reader, th]));
  const footRow = table.tFoot.rows[0];
  const footByReader = new Map([...footRow.cells].slice(2).map(td => [td.dataset.reader, td]));

  withTableTransition(table, () => {
    table.dataset.colSorted = String(matrixSort.kind === 'track');
    reorderNodes(headerRow, orderedReaderIds.map(id => headerByReader.get(id)));
    reorderNodes(footRow, orderedReaderIds.map(id => footByReader.get(id)));

    for (const tbody of table.tBodies) {
      const sourceRow = tbody.querySelector('tr.matrix-source');
      const dataRows = [...tbody.querySelectorAll('tr[data-track]')];
      for (const tr of dataRows) {
        const cellsByReader = new Map([...tr.cells].slice(2).map(td => [td.dataset.reader, td]));
        reorderNodes(tr, orderedReaderIds.map(id => cellsByReader.get(id)));
      }
      if (matrixSort.kind === 'reader') {
        dataRows.sort((a, b) => {
          const ta = trackById.get(a.dataset.track);
          const tb = trackById.get(b.dataset.track);
          const va = ta.rows[matrixSort.id]?.[measure];
          const vb = tb.rows[matrixSort.id]?.[measure];
          return compareNullableNumbers(va, vb, matrixSort.dir, trackIndex.get(ta.id), trackIndex.get(tb.id));
        });
      } else if (matrixSort.kind === 'images') {
        dataRows.sort((a, b) => {
          const ta = trackById.get(a.dataset.track);
          const tb = trackById.get(b.dataset.track);
          return compareNullableNumbers(ta.images, tb.images, matrixSort.dir, trackIndex.get(ta.id), trackIndex.get(tb.id));
        });
      } else {
        dataRows.sort((a, b) => trackIndex.get(a.dataset.track) - trackIndex.get(b.dataset.track));
      }
      reorderNodes(tbody, [sourceRow, ...dataRows]);
    }

    for (const th of table.querySelectorAll('th[aria-sort]')) th.removeAttribute('aria-sort');
    for (const el of table.querySelectorAll('[data-sort-active]')) el.removeAttribute('data-sort-active');

    if (matrixSort.kind === 'reader') {
      const th = headerByReader.get(matrixSort.id);
      if (th) th.setAttribute('aria-sort', matrixSort.dir);
      for (const td of table.querySelectorAll(`tbody td[data-reader="${CSS.escape(matrixSort.id)}"]`)) {
        td.dataset.sortActive = 'true';
      }
    } else if (matrixSort.kind === 'images') {
      const th = table.tHead.rows[0].cells[1];
      if (th) th.setAttribute('aria-sort', matrixSort.dir);
    } else if (matrixSort.kind === 'track') {
      const tr = table.querySelector(`tbody tr[data-track="${CSS.escape(matrixSort.id)}"]`);
      if (tr) {
        tr.dataset.sortActive = 'true';
        tr.cells[0].setAttribute('aria-sort', matrixSort.dir);
      }
    }
  });

  if (els.coverageReset) els.coverageReset.hidden = matrixSort.kind === 'default';
  if (announceLabel && els.coverageStatus) {
    els.coverageStatus.textContent = matrixSort.kind === 'default'
      ? `${t('bench.coverage')}: default order`
      : `Sorted by ${announceLabel}, ${matrixSort.dir}`;
  }
}

function handleMatrixSort(table, button) {
  const kind = button.dataset.sortKind;
  const id = button.dataset.sortId || null;
  if (kind === 'default') {
    matrixSort = { kind: 'default', id: null, dir: 'descending' };
  } else if (matrixSort.kind === kind && matrixSort.id === id) {
    matrixSort = { kind, id, dir: matrixSort.dir === 'descending' ? 'ascending' : 'descending' };
  } else {
    matrixSort = { kind, id, dir: 'descending' };
  }
  applyMatrixSortInPlace(table, button.dataset.sortLabel || button.textContent.trim());
}

const readerMethod = reader => (reader.method === 'vs_ids' ? 'vs_ids' : t(`bench.report.${reader.method}`));
const trackName = track => (track.id === 'casia-hwdb11-test' ? 'CASIA-HWDB1.1' : t(`bench.track.${track.id}`));
const publicTracks = () => data.tracks.filter(track => track.dialect === 'zitools');

const setPicker = createListbox({
  button: document.querySelector('#set-button'),
  list: document.querySelector('#set-list'),
  value: document.querySelector('#set-value'),
  onChange: selectSet,
});

function selectSet(id) {
  selectedSet = id;
  updateCoverageUrl();
  renderSet();
}

/** The address names a set only while its ranking is shown, and a measure only when it is top 5. */
function updateCoverageUrl() {
  const url = new URL(location.href);
  if (coverageView === 'bars') url.searchParams.set('set', selectedSet);
  else url.searchParams.delete('set');
  if (measure === 'top5') url.searchParams.set('measure', measure);
  else url.searchParams.delete('measure');
  history.replaceState(history.state, '', url);
}

const coverageSection = document.querySelector('#coverage');
const coverageViews = document.querySelector('#coverage-view');

function showCoverageView() {
  coverageSection.dataset.view = coverageView;
  document.querySelector('#set-panel').hidden = coverageView !== 'bars';
}

coverageViews.querySelector(`[value="${coverageView}"]`).checked = true;
coverageViews.addEventListener('change', event => {
  coverageView = event.target.value;
  updateCoverageUrl();
  showCoverageView();
});
showCoverageView();

function renderSet() {
  const tracks = publicTracks();
  const track = tracks.find(({ id }) => id === selectedSet) ?? tracks[0];
  if (track.id !== selectedSet) {
    selectedSet = track.id;
    updateCoverageUrl();
  }
  const entries = data.readers
    .filter(reader => Object.hasOwn(track.rows, reader.id))
    .map(reader => ({
      model: reader.name.replace(/ \((?!Long20k)[^)]*\)$/, ''),
      cat: reader.group === 'han2ids' ? 'han2ids' : 'ocr',
      overlap: reader.overlap,
      note: readerMethod(reader),
      scores: track.rows[reader.id],
    }))
    .sort((a, b) => b.scores[measure] - a.scores[measure]);
  setPicker.update(tracks.map(item => ({ value: item.id, label: trackName(item) })), track.id);
  els.setImages.textContent = `${t('bench.images')} · ${track.images.toLocaleString(document.documentElement.lang)}`;
  els.setLegend.replaceChildren(
    element('span', {}, [element('span', { className: 'cat-dot' }), 'han2ids']),
    element('span', {}, [element('span', { className: 'cat-dot', dataset: { cat: 'ocr' } }), t('bench.filter.ocr')]),
    ...MEASURES.map(key => element('span', {}, [
      element('span', { className: `bar-key${key === 'top5' ? ' bar-key-soft' : ''}` }), t(`bench.report.${key}`),
    ])),
  );
  els.setBars.replaceChildren(...barRows(entries, entry => entry.scores[measure], 0, entry => ({
    solid: entry.scores.exact,
    soft: entry.scores.top5,
    note: entry.note,
    text: `${entry.scores[measure === 'exact' ? 'top5' : 'exact'].toFixed(2)}%`,
  })));
}

function renderTracks() {
  if (!data) return;
  renderSet();
  const { tracks } = data;
  const readers = visibleReaders();
  const locale = document.documentElement.lang;
  const cells = tracks.reduce((total, track) => total + readers.filter(r => Object.hasOwn(track.rows, r.id)).length, 0);
  if (els.coverageFolded) {
    const folded = data.readers.filter(reader => reader.folded).length;
    els.coverageFolded.hidden = !folded;
    els.coverageFolded.setAttribute('aria-pressed', String(showFolded));
    els.coverageFolded.querySelector('[data-count]').textContent = `+${folded}`;
  }
  els.coverage.textContent = `${t('bench.archive')} · ${cells} / ${tracks.length * readers.length}`;

  const resetBtn = element('button', {
    type: 'button',
    className: 'matrix-sort-btn matrix-reset-btn',
    commandfor: 'coverage-table',
    command: '--sort',
    'aria-description': 'Sortable',
    dataset: { sortKind: 'default', sortLabel: t('bench.title') },
    textContent: t('bench.title'),
  });
  const imagesBtn = element('button', {
    type: 'button',
    className: 'matrix-sort-btn',
    commandfor: 'coverage-table',
    command: '--sort',
    'aria-description': 'Sortable',
    dataset: { sortKind: 'images', sortLabel: t('bench.images') },
  }, [element('span', { textContent: t('bench.images') })]);
  const groups = [
    element('th', { scope: 'col', rowSpan: 2 }, [resetBtn]),
    element('th', { scope: 'col', rowSpan: 2, className: 'matrix-n' }, [imagesBtn]),
  ];
  for (const group of ['han2ids', 'external']) {
    const count = readers.filter(reader => reader.group === group).length;
    if (count) groups.push(element('th', {
      scope: 'colgroup', colSpan: count, dataset: { group },
      textContent: group === 'han2ids' ? group : t('bench.external'),
    }));
  }
  const description = reader => [reader.name, readerMethod(reader), reader.overlap ? t('bench.overlap') : ''].filter(Boolean).join(' · ');
  const headings = readers.map(reader => {
    const labelChildren = [
      element('span', { textContent: reader.label }),
      element('small', { textContent: reader.detail || readerMethod(reader) }),
    ];
    if (reader.overlap) {
      labelChildren.push(element('span', { className: 'overlap-pill', textContent: t('bench.overlap') }));
    }
    const btn = element('button', {
      type: 'button',
      className: 'matrix-sort-btn matrix-col-btn',
      commandfor: 'coverage-table',
      command: '--sort',
      'aria-description': 'Sortable',
      title: description(reader),
      dataset: { sortKind: 'reader', sortId: reader.id, sortLabel: reader.name },
    }, labelChildren);
    return element('th', {
      scope: 'col',
      dataset: { reader: reader.id, group: reader.group, ...(reader.overlap && { overlap: 'true' }) },
    }, [btn]);
  });
  const visibleTracks = publicTracks();
  const coverage = readers.map(reader => {
    const count = visibleTracks.filter(track => Object.hasOwn(track.rows, reader.id)).length;
    return element('td', { dataset: { reader: reader.id }, textContent: `${count}/${visibleTracks.length}` });
  });
  const bodies = ['zitools'].map(dialect => {
    const rows = visibleTracks.map(track => {
      const name = trackName(track);
      const cleanReaders = readers.filter(r => !r.overlap && Object.hasOwn(track.rows, r.id));
      const best = cleanReaders.length ? Math.max(...cleanReaders.map(r => track.rows[r.id][measure])) : -1;
      const values = readers.map(reader => {
        const scores = track.rows[reader.id];
        if (!scores) return element('td', {
          className: 'matrix-empty', title: t('bench.missing'), dataset: { reader: reader.id },
        }, [
          element('span', { ariaHidden: 'true', textContent: '—' }),
          element('span', { className: 'ui-visually-hidden', textContent: t('bench.missing') }),
        ]);
        const value = scores[measure].toFixed(2) + '%';
        const raw = measure === 'exact' && scores.rawExact != null
          ? `${t('bench.report.raw')} ${scores.rawExact.toFixed(2)}%` : '';
        const title = [description(reader), name, t(`bench.report.${measure}`), value, raw].filter(Boolean).join(' · ');
        const cell = scoreCell(scores[measure], reader.overlap ? -1 : best, {
          dataset: { group: reader.group, reader: reader.id, value: String(scores[measure]), ...(reader.overlap && { overlap: 'true' }) },
          title, 'aria-label': title,
        });
        if (raw && scores.rawExact !== scores.exact) cell.append(element('small', { textContent: raw }));
        cell.style.setProperty('--score', scores[measure] + '%');
        return cell;
      });
      const rowBtn = element('button', {
        type: 'button',
        className: 'matrix-sort-btn matrix-row-btn',
        commandfor: 'coverage-table',
        command: '--sort',
        'aria-description': 'Sortable',
        dataset: { sortKind: 'track', sortId: track.id, sortLabel: name },
      }, [
        element('span', { textContent: name }),
        element('small', { className: 'matrix-mobile-n', textContent: `n=${track.images.toLocaleString(locale)}` }),
      ]);
      return element('tr', { dataset: { track: track.id } }, [
        element('th', { scope: 'row' }, [rowBtn]),
        element('td', { className: 'matrix-n', textContent: track.images.toLocaleString(locale) }),
        ...values,
      ]);
    });
    return element('tbody', {}, [
      element('tr', { className: 'matrix-source' }, [
        element('th', { scope: 'rowgroup', colSpan: headings.length + 2 }, [
          element('span', { textContent: 'zi.tools' }),
        ]),
      ]),
      ...rows,
    ]);
  });
  const left = els.tracks.scrollLeft;
  const top = els.tracks.scrollTop;
  const table = element('table', {
    id: 'coverage-table',
    'aria-label': `${t(`bench.report.${measure}`)} · ${t('bench.methods')}`,
  }, [
    element('thead', {}, [
      element('tr', { className: 'matrix-groups' }, groups),
      element('tr', {}, headings),
    ]),
    ...bodies,
    element('tfoot', {}, [element('tr', {}, [
      element('th', { scope: 'row', textContent: t('bench.tracks') }),
      element('td', { className: 'matrix-n' }), ...coverage,
    ])]),
  ]);
  table.addEventListener('command', event => {
    if (event.command === '--sort' && event.source?.dataset?.sortKind) {
      handleMatrixSort(table, event.source);
    }
  });
  if (!SUPPORTS_INVOKER) {
    for (const button of table.querySelectorAll('button[command="--sort"]')) {
      button.addEventListener('click', () => handleMatrixSort(table, button));
    }
  }
  els.tracks.replaceChildren(table);
  if (matrixSort.kind !== 'default') applyMatrixSortInPlace(table);
  else if (els.coverageReset) els.coverageReset.hidden = true;
  els.tracks.scrollTo(left, top);
}
