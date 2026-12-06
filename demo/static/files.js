import { selectElements } from './elements.js';
import { analyseImage } from './detect.js';
import { uid } from './identity.js';

export function createFiles(deps, els = selectElements(['chooseFile', 'fileInput', 'replaceImage', 'stage', 'imageEditor', 'sampleStrip', 'exampleMenu', 'addExample', 'exampleMenuList'])) {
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
    if (event.target.closest('button, a, input, label')) return;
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

  els.sampleStrip?.addEventListener('click', event => {
    const button = event.target instanceof Element ? event.target.closest('button[data-sample]') : null;
    if (!button) return;
    const name = button.getAttribute('data-sample');
    const label = button.getAttribute('data-sample-label') || name;
    if (name) loadSample(name, label);
  });

  function closeExampleMenu() {
    if (!els.exampleMenuList || els.exampleMenuList.hidden) return;
    els.exampleMenuList.hidden = true;
    els.addExample?.setAttribute('aria-expanded', 'false');
  }

  function openExampleMenu() {
    if (!els.exampleMenuList || !els.sampleStrip) return;
    const items = [];
    for (const source of els.sampleStrip.querySelectorAll('button[data-sample]')) {
      const item = document.createElement('button');
      item.type = 'button';
      item.className = 'ui-menu-item example-menu-item';
      item.setAttribute('role', 'menuitem');
      item.dataset.sample = source.getAttribute('data-sample') || '';
      item.dataset.sampleLabel = source.getAttribute('data-sample-label') || '';
      const lang = source.getAttribute('lang');
      if (lang) item.setAttribute('lang', lang);
      item.textContent = source.textContent;
      items.push(item);
    }
    els.exampleMenuList.replaceChildren(...items);
    els.exampleMenuList.hidden = false;
    els.addExample?.setAttribute('aria-expanded', 'true');
  }

  els.addExample?.addEventListener('click', event => {
    event.stopPropagation();
    if (els.exampleMenuList?.hidden) openExampleMenu();
    else closeExampleMenu();
  });

  els.exampleMenuList?.addEventListener('click', event => {
    const button = event.target instanceof Element ? event.target.closest('button[data-sample]') : null;
    if (!button) return;
    const name = button.dataset.sample;
    const label = button.dataset.sampleLabel || name;
    closeExampleMenu();
    if (name) loadSample(name, label);
  });

  document.addEventListener('click', event => {
    if (!els.exampleMenu || els.exampleMenuList?.hidden) return;
    if (event.target instanceof Node && els.exampleMenu.contains(event.target)) return;
    closeExampleMenu();
  });

  document.addEventListener('keydown', event => {
    if (event.key === 'Escape' && !els.exampleMenuList?.hidden) {
      closeExampleMenu();
      els.addExample?.focus();
    }
  });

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

  async function loadFile(file) {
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

    deps.onSourceLoaded(source);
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

  return { getSource: id => sources.get(id), sourceUrl, bitmapFor, updateAnalysis };
}
