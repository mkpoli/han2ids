import { initTheme } from './theme.js';
import { createLanguage } from './language.js';

const MEASURES = ['exact', 'top5'];
const els = {
  measures: document.querySelector('#measures'),
  tracks: document.querySelector('#tracks'),
  coverage: document.querySelector('#coverage-count'),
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
  const best = Object.fromEntries(metrics.map(key => [key, Math.max(...entries.map(e => e.scores[key]))]));
  let rank = 1;
  const rows = entries.map(({ model, path, scores }, index) => {
    if (index && scores[sortKey] !== entries[index - 1].scores[sortKey]) rank = index + 1;
    const link = element('a', {
      href: `https://github.com/mkpoli/han2ids/blob/main/benchmark/${path}`,
      textContent: model, title: t('bench.predictions'),
    });
    const cells = metrics.map(key => {
      const cell = scoreCell(scores[key], best[key]);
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

function renderTracks() {
  if (!data) return;
  const { tracks, readers } = data;
  const locale = document.documentElement.lang;
  const cells = tracks.reduce((total, track) => total + Object.keys(track.rows).length, 0);
  els.coverage.textContent = `${t('bench.archive')} · ${cells} / ${tracks.length * readers.length}`;
  const groups = [
    element('th', { scope: 'col', rowSpan: 2, textContent: t('bench.title') }),
    element('th', { scope: 'col', rowSpan: 2, className: 'matrix-n', textContent: t('bench.images') }),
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
  const headings = readers.map(reader => element('th', {
    scope: 'col', title: description(reader), 'aria-label': description(reader),
  }, [
    element('span', { textContent: reader.label }),
    element('small', { textContent: reader.detail || method(reader) }),
  ]));
  const coverage = readers.map(reader => {
    const count = tracks.filter(track => Object.hasOwn(track.rows, reader.id)).length;
    return element('td', { textContent: `${count}/${tracks.length}` });
  });
  const bodies = ['zitools', 'babelstone'].map(dialect => {
    const rows = tracks.filter(track => track.dialect === dialect).map(track => {
      const name = track.id === 'casia-hwdb11-test' ? 'CASIA-HWDB1.1' : t(`bench.track.${track.id}`);
      const best = Math.max(...Object.values(track.rows).map(scores => scores[measure]));
      const values = readers.map(reader => {
        const scores = track.rows[reader.id];
        if (!scores) return element('td', { className: 'matrix-empty', title: t('bench.missing') }, [
          element('span', { ariaHidden: 'true', textContent: '—' }),
          element('span', { className: 'ui-visually-hidden', textContent: t('bench.missing') }),
        ]);
        const value = scores[measure].toFixed(2) + '%';
        const raw = measure === 'exact' && scores.rawExact != null
          ? `${t('bench.report.raw')} ${scores.rawExact.toFixed(2)}%` : '';
        const title = [description(reader), name, t(`bench.report.${measure}`), value, raw].filter(Boolean).join(' · ');
        const cell = scoreCell(scores[measure], best, {
          dataset: { group: reader.group }, title, 'aria-label': title,
        });
        if (raw && scores.rawExact !== scores.exact) cell.append(element('small', { textContent: raw }));
        cell.style.setProperty('--score', scores[measure] + '%');
        return cell;
      });
      return element('tr', { dataset: { track: track.id } }, [
        element('th', { scope: 'row' }, [
          element('span', { textContent: name }),
          element('small', { className: 'matrix-mobile-n', textContent: `n=${track.images.toLocaleString(locale)}` }),
        ]),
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
  els.tracks.replaceChildren(element('table', { 'aria-label': `${t(`bench.report.${measure}`)} · ${t('bench.methods')}` }, [
    element('thead', {}, [element('tr', {}, groups), element('tr', {}, headings)]),
    ...bodies,
    element('tfoot', {}, [element('tr', {}, [
      element('th', { scope: 'row', textContent: t('bench.tracks') }),
      element('td', { className: 'matrix-n' }), ...coverage,
    ])]),
  ]));
  els.tracks.scrollTo(left, top);
}
