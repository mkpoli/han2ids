import { initTheme } from './theme.js';
import { createLanguage } from './language.js';

function scoring(reader, key) {
  if (reader.id === 'vitnest2') return key === 'exact' ? 'vs_ids' : 'vs_ids @5';
  return t(`bench.measure.${key}`);
}

const MEASURES = ['exact', 'top5'];
const els = {
  measures: document.querySelector('#measures'),
  tracks: document.querySelector('#tracks'),
  tip: document.querySelector('#tip'),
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

function updateBoard() {
  const url = new URL(location.href);
  url.searchParams.set('track', trackSelector.querySelector(':checked').value);
  url.searchParams.set('view', viewSelector.querySelector(':checked').value);
  url.searchParams.set('sort', sortKey);
  history.replaceState(history.state, '', url);
  renderBoard();
}

trackSelector.addEventListener('change', updateBoard);
viewSelector.addEventListener('change', () => {
  if (!columns().includes(sortKey)) sortKey = columns()[0];
  board.scrollLeft = 0;
  updateBoard();
});

async function loadBoard() {
  try {
    const response = await fetch(new URL('./leaderboard.json', import.meta.url));
    if (!response.ok) throw new Error(response.statusText);
    boards = await response.json();
    renderBoard();
  } catch {
    board.replaceChildren(element('p', { textContent: t('bench.failed'), dataset: { i18n: 'bench.failed' } }));
  }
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
      type: 'button', textContent: labels[key] ?? t(`bench.measure.${key}`), dataset: { metric: key },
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
    button.addEventListener('click', () => {
      sortKey = key;
      updateBoard();
      board.querySelector(`[data-metric="${key}"]`).focus({ preventScroll: true });
    });
    headings.push(element('th', {
      scope: 'col', ...(key === sortKey && { 'aria-sort': 'descending' }),
    }, [button]));
  }

  const entries = leaderboard.entries.map(entry => ({
    model: entry.model, path: entry.path,
    scores: mode === 'v1' ? entry.scores : entry.comparison[mode],
  })).sort((a, b) => b.scores[sortKey] - a.scores[sortKey]);
  let rank = 1;
  const rows = entries.map(({ model, path, scores }, index) => {
    if (index && scores[sortKey] !== entries[index - 1].scores[sortKey]) rank = index + 1;
    const link = element('a', {
      href: `https://github.com/mkpoli/han2ids/blob/main/benchmark/${path}`,
      textContent: model, title: t('bench.predictions'),
    });
    const cells = metrics.map(key => {
      const cell = element('td', { textContent: scores[key].toFixed(2) + '%' });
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
  board.replaceChildren(element('table', { 'aria-labelledby': labelledBy }, [
    element('thead', {}, [element('tr', {}, headings)]),
    element('tbody', {}, rows),
  ]));
}

initTheme();
const language = createLanguage({ onTranslationsChanged: render });
const t = (...args) => language.t(...args);
language.start();
loadBoard();

fetch(new URL('./benchmark.json', import.meta.url))
  .then(response => (response.ok ? response.json() : Promise.reject(new Error(`HTTP ${response.status}`))))
  .then(loaded => {
    data = loaded;
    renderTracks();
  })
  .catch(() => {
    els.tracks.textContent = t('bench.failed');
  });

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

const percent = value => `${value.toFixed(1)}%`;
const shortName = reader => reader.short || (reader.group === 'han2ids' ? reader.name.replace('han2ids ', '') : reader.name);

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
      element('span', { className: 'ui-segment-face', textContent: t(`bench.measure.${key}`) }),
    ]);
  }));
}

function showTip(row, reader, scores) {
  const pairs = MEASURES.filter(key => key in scores).flatMap(key => [
    element('span', { textContent: scoring(reader, key) }),
    element('span', { textContent: percent(scores[key]) }),
  ]);
  els.tip.replaceChildren(element('strong', { textContent: reader.name }), ...pairs);
  els.tip.hidden = false;
  const box = row.getBoundingClientRect();
  const tip = els.tip.getBoundingClientRect();
  const left = Math.min(Math.max(8, box.right - tip.width), innerWidth - tip.width - 8);
  const above = box.top - tip.height - 6;
  els.tip.style.left = `${left}px`;
  els.tip.style.top = `${above > 8 ? above : box.bottom + 6}px`;
}

function panel(track) {
  const shown = measure;
  const present = data.readers.filter(reader => track.rows[reader.id]);
  const latest = present.filter(reader => reader.group === 'han2ids').at(-1);
  const rows = present.map(reader => {
    const scores = track.rows[reader.id];
    const value = scores[shown] ?? 0;
    const row = element('li', {
      className: 'bench-row', tabIndex: 0,
      dataset: { group: reader.group, overlap: String(Boolean(reader.overlap)), latest: String(reader === latest) },
    }, [
      element('span', { className: 'bench-name', textContent: shortName(reader) + (reader.id === 'vitnest2' ? ' · vs_ids' : ''), title: reader.name }),
      element('span', { className: 'bench-track' }, [
        element('span', { className: 'bench-bar', style: `inline-size:${value}%` }),
      ]),
      element('span', { className: 'bench-value', textContent: percent(value) }),
    ]);
    row.setAttribute('aria-label', `${reader.name}: ${scoring(reader, shown)} ${percent(value)}`);
    for (const type of ['pointerenter', 'focus']) row.addEventListener(type, () => showTip(row, reader, scores));
    for (const type of ['pointerleave', 'blur']) row.addEventListener(type, () => { els.tip.hidden = true; });
    return row;
  });

  const table = element('table', {}, [
    element('thead', {}, [element('tr', {}, [
      element('th', { scope: 'col', textContent: t('bench.reader') }),
      ...MEASURES.map(key => element('th', { scope: 'col', textContent: t(`bench.measure.${key}`) })),
    ])]),
    element('tbody', {}, present.map(reader => element('tr', {}, [
      element('td', { textContent: reader.name }),
      ...MEASURES.map(key => element('td', { textContent: percent(track.rows[reader.id][key]) + (reader.id === 'vitnest2' ? ' vs_ids' : '') })),
    ]))),
  ]);

  const dialectChip = track.dialect === 'zitools' ? 'zi.tools' : 'BabelStone';
  return element('section', { className: 'ui-card bench-panel' }, [
    element('div', { className: 'bench-panel-head' }, [
      element('h2', { textContent: t(`bench.track.${track.id}`) }),
      element('div', { className: 'bench-chips' }, [
        element('span', { className: 'ui-chip', textContent: t(`bench.measure.${shown}`) }),
        element('span', {
          className: 'ui-chip',
          textContent: dialectChip,
          dataset: track.dialect === 'zitools' ? { variant: 'accent' } : {},
        }),
      ]),
      element('span', {
        className: 'bench-count',
        textContent: `n=${track.images.toLocaleString(document.documentElement.lang)}`,
      }),
    ]),
    element('ul', { className: 'bench-chart' }, rows),
    element('div', { className: 'bench-axis', ariaHidden: 'true' }, [
      element('span', { className: 'bench-ticks' }, [0, 25, 50, 75, 100].map(tick => element('span', { textContent: String(tick) }))),
    ]),
    element('details', { className: 'bench-table', open: Boolean(document.querySelector(`#table-${track.id}`)?.open), id: `table-${track.id}` }, [
      element('summary', { textContent: t('bench.table') }),
      element('div', { className: 'bench-scroll' }, [table]),
    ]),
  ]);
}

function render() {
  renderBoard();
  renderMeasures();
  renderTracks();
}

function renderTracks() {
  if (!data) return;
  els.tip.hidden = true;
  els.tracks.replaceChildren(...data.tracks.map(panel));
}
