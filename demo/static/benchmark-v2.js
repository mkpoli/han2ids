import { initTheme } from './theme.js';
import { createLanguage } from './language.js';

const MEASURES = ['exact', 'top5'];
const els = {
  measures: document.querySelector('#measures'),
  tracks: document.querySelector('#tracks'),
  coverage: document.querySelector('#coverage-count'),
  coverageStatus: document.querySelector('#coverage-sort-status'),
};
let data = null;
let measure = MEASURES[0];

const board = document.querySelector('#board');
const v1Metrics = ['exact', 'sameAxis', 'top5', 'f1', 'tree'];
const sources = ['either', 'zitools', 'babelstone'];
const trackSelector = document.querySelector('#board-track');
const viewSelector = document.querySelector('#board-view');
const params = new URLSearchParams(location.search);
const track = params.get('track') === 'styles' ? 'styles' : 'clean';
const view = ['top5', 'v1'].includes(params.get('view')) ? params.get('view') : 'exact';
trackSelector.querySelector(`[value="${track}"]`).checked = true;
viewSelector.querySelector(`[value="${view}"]`).checked = true;

const columns = () => viewSelector.querySelector(':checked').value === 'v1' ? v1Metrics : sources;
let boards;
let sortKey = columns().includes(params.get('sort')) ? params.get('sort') : columns()[0];
let boardDir = params.get('dir') === 'ascending' ? 'ascending' : 'descending';

// Two-way sort state for the Benchmark coverage matrix:
// kind: 'default' | 'reader' (sort task rows by model) | 'images' (sort task rows by n) | 'track' (sort model cols by task)
let matrixSort = { kind: 'default', id: null, dir: 'descending' };

const SUPPORTS_INVOKER = 'commandForElement' in HTMLButtonElement.prototype;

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

function updateBoardUrl() {
  const url = new URL(location.href);
  url.searchParams.set('track', trackSelector.querySelector(':checked').value);
  url.searchParams.set('view', viewSelector.querySelector(':checked').value);
  url.searchParams.set('sort', sortKey);
  if (boardDir === 'ascending') url.searchParams.set('dir', 'ascending');
  else url.searchParams.delete('dir');
  history.replaceState(history.state, '', url);
}

function updateBoard() {
  updateBoardUrl();
  renderBoard();
}

trackSelector.addEventListener('change', updateBoard);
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
    const va = Number(a.cells[colIdx].dataset.value);
    const vb = Number(b.cells[colIdx].dataset.value);
    return factor * (va - vb);
  });
  withTableTransition(table, () => {
    reorderNodes(tbody, rows);
    for (const th of table.tHead.rows[0].cells) {
      th.removeAttribute('aria-sort');
    }
    const activeTh = table.tHead.rows[0].cells[colIdx];
    activeTh.setAttribute('aria-sort', boardDir);
    let rank = 1;
    rows.forEach((tr, index) => {
      const val = Number(tr.cells[colIdx].dataset.value);
      if (index && val !== Number(rows[index - 1].cells[colIdx].dataset.value)) rank = index + 1;
      tr.cells[0].textContent = String(rank);
      for (let c = 2; c < tr.cells.length; c++) {
        const cell = tr.cells[c];
        if (c === colIdx) {
          cell.className = 'board-active';
          cell.style.setProperty('--score', cell.dataset.value + '%');
        } else {
          cell.className = '';
          cell.style.removeProperty('--score');
        }
      }
    });
  });
}

function renderBoard() {
  if (!boards) return;
  const selected = trackSelector.querySelector(':checked').value;
  const leaderboard = boards[selected];
  const mode = viewSelector.querySelector(':checked').value;
  const metrics = columns();
  const labelledBy = `board-heading label-${selected} label-${mode}`;
  board.dataset.view = mode;
  board.setAttribute('aria-labelledby', labelledBy);
  const { images, characters } = leaderboard;
  const locale = document.documentElement.lang;
  const count = document.querySelector('#board-count');
  const summary = t('bench.count', {
    images: images.toLocaleString(locale), characters: characters.toLocaleString(locale),
  });
  if (count.textContent !== summary) count.textContent = summary;
  const headings = ['rank', 'model'].map(key =>
    element('th', { scope: 'col', textContent: t(`bench.${key}`) }));
  const labels = { either: t('bench.either'), zitools: 'zi.tools', babelstone: 'BabelStone' };
  for (const key of metrics) {
    const button = element('button', {
      type: 'button',
      textContent: labels[key] ?? t(`bench.measure.${key}`),
      commandfor: 'board-table',
      command: '--sort',
      'aria-description': 'Sortable',
      dataset: { metric: key },
      ...(key === 'either' && { title: mode === 'top5' ? t('bench.eitherTop5Tip') : t('bench.eitherTip') }),
    });
    button.addEventListener('focus', () => {
      // Native keyboard scrolling cannot see the sticky model column.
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

  const factor = boardDir === 'ascending' ? 1 : -1;
  const entries = leaderboard.entries.map(entry => ({
    model: entry.model, path: entry.path,
    scores: mode === 'v1' ? entry.scores : entry.comparison[mode],
  })).sort((a, b) => factor * (a.scores[sortKey] - b.scores[sortKey]));
  const best = Object.fromEntries(metrics.map(key => [key, Math.max(...entries.map(e => e.scores[key]))]));
  let rank = 1;
  const rows = entries.map(({ model, path, scores }, index) => {
    if (index && scores[sortKey] !== entries[index - 1].scores[sortKey]) rank = index + 1;
    const link = element('a', {
      href: `https://github.com/mkpoli/han2ids/blob/main/benchmark/${path}`,
      textContent: model, title: t('bench.predictions'),
    });
    const cells = metrics.map(key => {
      const cell = scoreCell(scores[key], best[key], { dataset: { value: String(scores[key]) } });
      if (key === sortKey) {
        cell.className = 'board-active';
        cell.style.setProperty('--score', scores[key] + '%');
      }
      return cell;
    });
    return element('tr', {}, [
      element('td', { textContent: rank }),
      element('th', { scope: 'row' }, [link]),
      ...cells,
    ]);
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

// Both tables change the position of the fragment after the initial navigation.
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

function applyMatrixSortInPlace(table, announceLabel = null) {
  if (!data || !table) return;
  const { tracks, readers } = data;
  const readerIndex = new Map(readers.map((r, i) => [r.id, i]));
  const trackIndex = new Map(tracks.map((tr, i) => [tr.id, i]));
  const trackById = new Map(tracks.map(tr => [tr.id, tr]));

  // Compute desired reader column order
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

  // Reorder model columns across thead[1], all tbody data rows, and tfoot[0]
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

    // Update aria-sort and active highlights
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

function renderTracks() {
  if (!data) return;
  const { tracks, readers } = data;
  const locale = document.documentElement.lang;
  const cells = tracks.reduce((total, track) => total + Object.keys(track.rows).length, 0);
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
  const method = reader => reader.method === 'vs_ids' ? 'vs_ids' : t(`bench.report.${reader.method}`);
  const description = reader => `${reader.name} · ${method(reader)}`;
  const headings = readers.map(reader => {
    const btn = element('button', {
      type: 'button',
      className: 'matrix-sort-btn matrix-col-btn',
      commandfor: 'coverage-table',
      command: '--sort',
      'aria-description': 'Sortable',
      title: description(reader),
      dataset: { sortKind: 'reader', sortId: reader.id, sortLabel: reader.name },
    }, [
      element('span', { textContent: reader.label }),
      element('small', { textContent: reader.detail || method(reader) }),
    ]);
    return element('th', {
      scope: 'col',
      dataset: { reader: reader.id, group: reader.group },
    }, [btn]);
  });
  const coverage = readers.map(reader => {
    const count = tracks.filter(track => Object.hasOwn(track.rows, reader.id)).length;
    return element('td', { dataset: { reader: reader.id }, textContent: `${count}/${tracks.length}` });
  });
  const bodies = ['zitools', 'babelstone'].map(dialect => {
    const rows = tracks.filter(track => track.dialect === dialect).map(track => {
      const name = track.id === 'casia-hwdb11-test' ? 'CASIA-HWDB1.1' : t(`bench.track.${track.id}`);
      const best = Math.max(...Object.values(track.rows).map(scores => scores[measure]));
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
        const cell = scoreCell(scores[measure], best, {
          dataset: { group: reader.group, reader: reader.id, value: String(scores[measure]) },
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
          element('span', { textContent: dialect === 'zitools' ? 'zi.tools' : 'BabelStone' }),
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
  els.tracks.scrollTo(left, top);
}
