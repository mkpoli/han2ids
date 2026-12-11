import { selectElements } from './elements.js';
import { analyseImage } from './detect.js';
import { uid } from './identity.js';
import { GENRES, EXAMPLES } from './examples.js';

const SHUFFLE_SVG = '<svg viewBox="0 0 24 24" width="13" height="13" aria-hidden="true" focusable="false"><path fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" d="M16 3h5v5M4 20 21 3M21 16v5h-5M15 15l6 6M4 4l5 5"/></svg>';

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

  let activeGenre = GENRES[0].id;
  let randomLoading = false;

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

  async function loadRandomAtlas(style = '') {
    if (randomLoading) return;
    randomLoading = true;
    syncExamples();
    try {
      const query = style ? `?style=${encodeURIComponent(style)}` : '';
      const metaRes = await fetch(`./api/glyph-atlas/random${query}`, { cache: 'no-store' });
      if (!metaRes.ok) throw new Error(`HTTP ${metaRes.status}`);
      const meta = await metaRes.json();
      if (!meta?.imageUrl) throw new Error('Missing imageUrl');
      const imgRes = await fetch(meta.imageUrl, { cache: 'force-cache' });
      if (!imgRes.ok) throw new Error(`HTTP ${imgRes.status}`);
      const blob = await imgRes.blob();
      const parts = [meta.label || meta.id, meta.source, meta.year ? String(meta.year) : ''].filter(Boolean);
      const name = parts.join(' · ') || `glyph-atlas-${meta.id}.webp`;
      await loadFile(new File([blob], name, { type: blob.type || 'image/webp' }), {
        externalUrl: meta.cropUrl || null,
      });
    } catch {
      deps.onError({ titleKey: 'error.atlas.title', detailKey: 'error.atlas.detail' });
    } finally {
      randomLoading = false;
      syncExamples();
    }
  }

  function handleExampleClick(event) {
    const target = event.target instanceof Element ? event.target : null;
    if (!target) return;
    const genreBtn = target.closest('button[data-genre]');
    if (genreBtn) {
      const next = genreBtn.getAttribute('data-genre');
      if (next && next !== activeGenre) {
        activeGenre = next;
        syncExamples();
      }
      return;
    }
    const randomBtn = target.closest('button[data-atlas-random]');
    if (randomBtn) {
      loadRandomAtlas(randomBtn.getAttribute('data-atlas-style') || '');
      return;
    }
    const sampleBtn = target.closest('button[data-sample]');
    if (!sampleBtn) return;
    const name = sampleBtn.getAttribute('data-sample');
    const label = sampleBtn.getAttribute('data-sample-label') || name;
    if (name) loadSample(name, label);
  }

  function renderPicker(container) {
    if (!container) return;
    const tabs = document.createElement('div');
    tabs.className = 'example-genres';
    tabs.setAttribute('role', 'tablist');
    for (const genre of GENRES) {
      const tab = document.createElement('button');
      tab.type = 'button';
      tab.className = 'example-genre-tab';
      tab.setAttribute('role', 'tab');
      tab.setAttribute('aria-selected', String(genre.id === activeGenre));
      tab.dataset.genre = genre.id;
      tab.textContent = deps.t(genre.labelKey);
      tabs.append(tab);
    }

    const chips = document.createElement('div');
    chips.className = 'example-chips';
    for (const item of EXAMPLES) {
      if (item.genre !== activeGenre) continue;
      const chip = document.createElement('button');
      chip.type = 'button';
      chip.className = 'ui-chip example-chip';
      chip.setAttribute('data-interactive', '');
      chip.dataset.sample = item.file;
      chip.dataset.sampleLabel = item.fileLabel;
      if (item.lang) chip.setAttribute('lang', item.lang);
      const thumb = document.createElement('img');
      thumb.className = 'example-thumb';
      thumb.src = `./samples/${item.file}`;
      thumb.alt = '';
      thumb.width = 20;
      thumb.height = 20;
      thumb.loading = 'lazy';
      thumb.decoding = 'async';
      const label = document.createElement('span');
      label.className = 'example-label';
      label.textContent = item.labelKey ? deps.t(item.labelKey) : item.text;
      chip.append(thumb, label);
      chips.append(chip);
    }

    const atlasRow = document.createElement('div');
    atlasRow.className = 'example-atlas-row';
    const randomBtn = document.createElement('button');
    randomBtn.type = 'button';
    randomBtn.className = 'ui-chip atlas-random-chip';
    randomBtn.setAttribute('data-interactive', '');
    randomBtn.setAttribute('data-atlas-random', '');
    randomBtn.disabled = randomLoading;
    randomBtn.innerHTML = `${SHUFFLE_SVG}<span></span>`;
    randomBtn.querySelector('span').textContent = randomLoading
      ? deps.t('drop.atlasLoading')
      : deps.t('drop.atlasRandom');
    atlasRow.append(randomBtn);

    container.replaceChildren(tabs, chips, atlasRow);
  }

  function syncExamples() {
    renderPicker(els.sampleStrip);
    renderPicker(els.queueExamples);
  }

  els.sampleStrip?.addEventListener('click', handleExampleClick);
  els.queueExamples?.addEventListener('click', handleExampleClick);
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
      source = await addSource(file, options);
    } catch {
      deps.onError({ titleKey: 'error.open.title', detailKey: 'error.open.detail' });
      return;
    }

    deps.onSourceLoaded(source, options);
  }

  async function addSource(file, options = {}) {
    const bitmap = await createImageBitmap(file);
    const id = uid();
    const found = analyseImage(bitmap);
    const singleGlyph = Boolean(options?.drawing || options?.singleGlyph);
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
      boxes: singleGlyph ? [] : found.boxes,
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
