import { initTheme } from './theme.js';
import { createLanguage } from './language.js';
import { createFiles } from './files.js';
import { createStage } from './stage.js';
import { createQueue } from './queue.js';
import { createReading } from './reading.js';
import { createDisplay } from './display.js';
import { createDrawPad } from './draw.js';
import { precomposeReadings } from './recompose.js';
import { recordDrawing } from './record.js';
import { RAW } from './prepare.js';

initTheme();
const DIALECT_KEY = 'han2ids.dialect';
let currentDialect = (() => {
  try {
    return localStorage.getItem(DIALECT_KEY) === 'raw' ? 'raw' : 'zitools';
  } catch {
    return 'zitools';
  }
})();
const dialectSwitch = document.getElementById('dialect-switch');
function syncDialectButtons() {
  if (!dialectSwitch) return;
  for (const button of dialectSwitch.querySelectorAll('button[data-dialect]')) {
    button.setAttribute('aria-pressed', String(button.dataset.dialect === currentDialect));
  }
}
syncDialectButtons();
const language = createLanguage({ onTranslationsChanged() {
  files.syncExamples(); queue.renderQueue(); stage.renderStage(); display.renderResult(); display.clearLive();
} });
const t = (...args) => language.t(...args);
const files = createFiles({ t, onError: error => reading.showError(error), onSourceLoaded(source, { keepMode = false, drawing = null, externalUrl = null } = {}) {
  display.clearError();
  if (drawing) source.drawing = drawing;
  if (externalUrl) source.externalUrl = externalUrl;
  if (!keepMode && drawPad.isDrawing()) drawPad.setMode('image');
  const items = queue.add(source);
  queue.selectItem(items[0].id);
  queue.renderQueue();
  if (drawPad.isDrawing()) drawPad.syncModeUi();
  reading.enqueue(items, { priority: Boolean(drawing) });
} });
const drawPad = createDrawPad({
  onDrawn(file, drawing) {
    files.loadFile(file, { keepMode: true, drawing });
  },
  onExitDraw() {
    stage.renderStage();
  },
});
const queue = createQueue({ t, getSource: id => files.getSource(id), onSelect({ scroll }) {
  display.clearCopied();
  reading.cancelScheduled();
  if (!drawPad.isDrawing()) stage.renderStage();
  queue.renderQueue({ scroll });
  display.renderResult();
} });
const stage = createStage({
  t, selectedItem: () => queue.selectedItem(), itemsOf: id => queue.itemsOf(id),
  getSource: id => files.getSource(id), sourceUrl: source => files.sourceUrl(source),
  bitmapFor: source => files.bitmapFor(source), selectItem: id => queue.selectItem(id),
  scheduleRead: delay => reading.scheduleRead(delay), cancelScheduled: () => reading.cancelScheduled(),
  onCropChanged: item => reading.cropChanged(item), showError: error => reading.showError(error),
  clearError: () => display.clearError(),
  onCleanChanged() {
    for (const item of queue.all()) reading.cropChanged(item);
    reading.enqueue(queue.all());
  },
  onQuickCut(source, found) {
    files.updateAnalysis(source, found);
    const items = queue.replaceSource(source, found.boxes);
    queue.selectItem(items[0].id);
    queue.renderQueue();
    reading.enqueue(items);
  },
});
const display = createDisplay({ t, selectedItem: () => queue.selectedItem(),
  getSource: id => files.getSource(id), itemsOf: id => queue.itemsOf(id), isLoading: () => reading.isLoading(),
  onPickCandidate(item, reading, place) {
    const drawing = files.getSource(item.sourceId)?.drawing;
    if (!drawing) return;
    recordDrawing({
      ...drawing,
      dialect: currentDialect,
      predicted: item.readings[0]?.ids ?? null,
      picked: reading.ids,
      place,
      locale: document.documentElement.lang || null,
    });
  } });
const reading = createReading({
  selectedItem: () => queue.selectedItem(), byId: id => queue.byId(id), isDragging: () => stage.isDragging(),
  getSource: id => files.getSource(id), bitmapFor: source => files.bitmapFor(source),
  makeThumb: (item, view) => queue.makeThumb(item, view),
  prepareOptions: () => (stage.isClean() ? {} : RAW),
  dialect: () => currentDialect,
  showModelProgress: fraction => display.showModelProgress(fraction), hideModelProgress: () => display.hideModelProgress(),
  setStatus: (key, kind) => display.setStatus(key, kind), showError: error => display.showError(error),
  announceReading: item => display.announceReading(item),
  touch(item) {
    queue.updateRow(item); stage.renderBoxes();
    if (item.phase === 'done' && item.thumbUrl && item.readings.length) {
      precomposeReadings(item.thumbUrl, item.readings);
    }
    if (item.phase === 'done' && !item.recorded) {
      const drawing = files.getSource(item.sourceId)?.drawing;
      if (drawing) {
        item.recorded = true;
        recordDrawing({
          ...drawing,
          dialect: currentDialect,
          predicted: item.readings[0]?.ids ?? null,
          picked: null,
          place: 0,
          locale: document.documentElement.lang || null,
        });
      }
    }
    if (item.id === queue.selectedItem()?.id) display.renderResult();
  },
  cropInvalidated(item) {
    display.clearCopied();
    queue.updateRow(item); stage.renderBoxes(); display.renderResult();
  },
  loadInference: () => import('./inference.js'),
});
dialectSwitch?.addEventListener('click', event => {
  const button = event.target instanceof Element ? event.target.closest('button[data-dialect]') : null;
  if (!button) return;
  const next = button.dataset.dialect === 'zitools' ? 'zitools' : 'raw';
  if (next === currentDialect) return;
  currentDialect = next;
  try { localStorage.setItem(DIALECT_KEY, currentDialect); } catch {}
  syncDialectButtons();
  const items = queue.all();
  if (items.length) {
    const selected = queue.selectedItem();
    const ordered = selected ? [selected, ...items.filter(item => item.id !== selected.id)] : items;
    for (const item of ordered) reading.cropChanged(item);
    reading.enqueue(ordered);
  }
});
language.start();
