import { selectElements } from './elements.js';
import { modelInput } from './model-input.js';

export function createReading(deps, els = selectElements(['recognize'])) {
  const READ_DELAY = 280;
  let readTimer = 0;
  let pending = [];
  let modelLoaded = false;
  let loading = false;
  let progress = null;
  let pumping = false;

  els.recognize.addEventListener('click', () => {
    clearTimeout(readTimer);
    const item = deps.selectedItem();
    if (item) enqueue([item], { priority: true });
  });

  function scheduleRead(delay = READ_DELAY) {
    clearTimeout(readTimer);
    const item = deps.selectedItem();
    if (!item || deps.isDragging()) return;
    readTimer = setTimeout(() => enqueue([item], { priority: true }), delay);
  }

  function enqueue(items, { priority = false } = {}) {
    for (const item of items) {
      item.phase = 'queued';
      item.errorKey = null;
      const idx = pending.indexOf(item.id);
      if (priority) {
        if (idx >= 0) pending.splice(idx, 1);
        pending.unshift(item.id);
      } else if (idx < 0) {
        pending.push(item.id);
      }
      deps.touch(item);
    }
    pump();
  }

  let inference = null;

  function loadInference() {
    if (!inference) inference = deps.loadInference();
    return inference;
  }

  async function pump() {
    if (pumping) return;
    pumping = true;
    try {
      while (pending.length) {
        const item = deps.byId(pending.shift());
        if (item) await readItem(item);
      }
    } finally {
      pumping = false;
    }
  }

  async function readItem(item) {
    const seq = ++item.seq;
    item.phase = 'reading';
    item.errorKey = null;
    deps.touch(item);

    const source = deps.getSource(item.sourceId);
    let input;
    try {
      const bitmap = await deps.bitmapFor(source);
      if (item.seq !== seq) return;
      const prepared = modelInput(bitmap, source, item.crop, {
        ...deps.prepareOptions(),
        rotation: item.rotation ?? 0,
      });
      input = prepared.input;
      await deps.makeThumb(item, prepared.view);
    } catch {
      if (item.seq === seq) fail(item, 'error.cut');
      return;
    }

    const firstLoad = !modelLoaded;
    if (firstLoad) {
      loading = true;
      progress = null;
      deps.showModelProgress(null);
      if (item.id === deps.selectedItem()?.id) deps.setStatus('status.loading', 'busy');
    }

    try {
      const { recognize } = await loadInference();
      const readings = await recognize(input, {
        dialect: deps.dialect?.() ?? 'zitools',
        onProgress(fraction) {
          if (!firstLoad || !loading) return;
          progress = fraction;
          deps.showModelProgress(progress);
        },
      });
      modelLoaded = true;
      loading = false;
      deps.hideModelProgress();
      if (item.seq !== seq) return;
      if (!readings.length) {
        fail(item, 'error.noReading');
        return;
      }
      item.readings = readings;
      item.activeReading = 0;
      item.phase = 'done';
      deps.touch(item);
      if (item.id === deps.selectedItem()?.id) {
        deps.announceReading(readings[0]);
      }
    } catch (error) {
      loading = false;
      deps.hideModelProgress();
      if (item.seq !== seq) return;
      fail(item, error?.name === 'ModelLoadError' || !modelLoaded ? 'error.model' : 'error.read');
    }
  }

  function fail(item, key) {
    item.phase = 'error';
    item.errorKey = key;
    deps.touch(item);
  }


  function cropChanged(item) {
    item.seq += 1;
    item.readings = [];
    item.phase = 'queued';
    item.errorKey = null;
    deps.cropInvalidated(item);
  }
  function showError(error) {
    clearTimeout(readTimer);
    loading = false;
    deps.hideModelProgress();
    deps.showError(error);
  }
  return { scheduleRead, enqueue, cropChanged, showError,
    cancelScheduled: () => clearTimeout(readTimer), isLoading: () => loading };

}
