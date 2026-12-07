import { selectElements } from './elements.js';
import { analyseImage } from './detect.js';
import { uid } from './identity.js';

export function createFiles(deps, els = selectElements(['chooseFile', 'fileInput', 'replaceImage', 'stage', 'imageEditor', 'sampleStrip', 'queueExamples'])) {
  const sources = new Map();
  const bitmaps = new Map();
  let clock = 0;
  const BITMAPS = 4;

  els.chooseFile.addEventListener('click', () => els.fileInput.click());
  els.replaceImage.addEventListener('click', () => els.fileInput.click());

  els.fileInput.addEventListener('change', () => {
    const [file] = els.fileInput.files;
    els.fileInput.value = '';
    if (file) loadFile(file);
  });

  els.stage.addEventListener('click', event => {
    if (!els.imageEditor.hidden) return;
    if (event.target.closest('button, a, input, label, #draw-pad')) return;
    els.fileInput.click();
  });

  async function loadSample(name, label) {
    try {
      const response = await fetch(`./samples/${name}`, { cache: 'no-cache' });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const blob = await response.blob();
      await loadFile(new File([blob], label, { type: blob.type || 'image/png' }));
    } catch {
      deps.onError({ titleKey: 'error.sample.title', detailKey: 'error.sample.detail' });
    }
  }

  function handleSampleClick(event) {
    const button = event.target instanceof Element ? event.target.closest('button[data-sample]') : null;
    if (!button) return;
    const name = button.getAttribute('data-sample');
    const label = button.getAttribute('data-sample-label') || name;
    if (name) loadSample(name, label);
  }

  function syncExamples() {
    if (!els.queueExamples || !els.sampleStrip) return;
    const chips = [];
    for (const source of els.sampleStrip.querySelectorAll('button[data-sample]')) {
      const chip = document.createElement('button');
      chip.type = 'button';
      chip.className = 'ui-chip';
      chip.setAttribute('data-interactive', '');
      chip.dataset.sample = source.getAttribute('data-sample') || '';
      chip.dataset.sampleLabel = source.getAttribute('data-sample-label') || '';
      const lang = source.getAttribute('lang');
      if (lang) chip.setAttribute('lang', lang);
      chip.textContent = source.textContent;
      chips.push(chip);
    }
    els.queueExamples.replaceChildren(...chips);
  }

  els.sampleStrip?.addEventListener('click', handleSampleClick);
  els.queueExamples?.addEventListener('click', handleSampleClick);
  syncExamples();

  function hasFiles(event) {
    return [...(event.dataTransfer?.types ?? [])].includes('Files');
  }

  for (const type of ['dragenter', 'dragover']) {
    window.addEventListener(type, event => {
      if (!hasFiles(event)) return;
      event.preventDefault();
      els.stage.classList.add('is-dragover');
    });
  }

  window.addEventListener('dragleave', event => {
    if (!event.relatedTarget) els.stage.classList.remove('is-dragover');
  });

  window.addEventListener('drop', event => {
    if (!hasFiles(event)) return;
    event.preventDefault();
    els.stage.classList.remove('is-dragover');
    const file = [...(event.dataTransfer?.files ?? [])].find(isImageFile);
    if (file) loadFile(file);
  });

  window.addEventListener('paste', event => {
    const data = event.clipboardData;
    if (!data) return;
    const item = [...data.items].find(item => item.type.startsWith('image/'));
    const file = item ? item.getAsFile() : [...data.files].find(isImageFile);
    if (!file) return;
    event.preventDefault();
    loadFile(file);
  });

  function isImageFile(file) {
    return Boolean(file) && (file.type.startsWith('image/') || /\.(png|jpe?g|webp|gif|avif)$/i.test(file.name));
  }

  async function loadFile(file, options) {
    if (!isImageFile(file)) {
      deps.onError({ titleKey: 'error.imageType.title', detailKey: 'error.imageType.detail' });
      return;
    }

    let source;
    try {
      source = await addSource(file);
    } catch {
      deps.onError({ titleKey: 'error.open.title', detailKey: 'error.open.detail' });
      return;
    }

    deps.onSourceLoaded(source, options);
  }

  async function addSource(file) {
    const bitmap = await createImageBitmap(file);
    const id = uid();
    const found = analyseImage(bitmap);
    const source = {
      id,
      name: file.name || deps.t('source.pasted'),
      type: file.type || 'image/png',
      blob: file,
      width: bitmap.width,
      height: bitmap.height,
      url: '',
      transparent: found.transparent,
      inkLight: found.inkLight,
      inkBox: found.inkBox,
      boxes: found.boxes,
    };
    keepBitmap(id, bitmap);
    sources.set(id, source);
    return source;
  }

  function sourceUrl(source) {
    if (!source.url) source.url = URL.createObjectURL(source.blob);
    return source.url;
  }

  function keepBitmap(id, bitmap) {
    bitmaps.set(id, { bitmap, used: ++clock });
    while (bitmaps.size > BITMAPS) {
      let oldest = null;
      for (const [key, entry] of bitmaps) {
        if (key === id) continue;
        if (!oldest || entry.used < oldest[1].used) oldest = [key, entry];
      }
      if (!oldest) break;
      oldest[1].bitmap.close?.();
      bitmaps.delete(oldest[0]);
    }
  }

  async function bitmapFor(source) {
    const cached = bitmaps.get(source.id);
    if (cached) {
      cached.used = ++clock;
      return cached.bitmap;
    }
    const bitmap = await createImageBitmap(source.blob);
    keepBitmap(source.id, bitmap);
    return bitmap;
  }

  function updateAnalysis(source, found) {
    source.inkBox = found.inkBox;
    source.boxes = found.boxes;
    source.transparent = found.transparent;
    source.inkLight = found.inkLight;
  }

  return { getSource: id => sources.get(id), sourceUrl, bitmapFor, updateAnalysis, loadFile, syncExamples };
}
