import { selectElements } from './elements.js';
import { clamp } from './geometry.js';
import { renderIds } from './render-ids.js';
import { getCachedComparison, recomposeAndCompare } from './recompose.js';
import { codePointLabel } from './lookup-core.js';
import { getCachedLookup, lookupReading, rccUrl } from './lookup.js';

export function createDisplay(deps, els = selectElements(['modelLoad', 'modelProgress', 'modelProgressText', 'resultEmpty', 'resultBody', 'resultError', 'readingStatus', 'candidates', 'idsText', 'inputTile', 'modelView', 'composedTile', 'composedView', 'similarityChip', 'unifiedRow', 'unifiedText', 'copyUnified', 'characterRow', 'characterList', 'resultCard', 'errorTitle', 'errorDetail', 'openWorkshop', 'scoreChip', 'validityChip', 'copyIds', 'sourceChip', 'candidateList', 'readingStatusText', 'liveStatus'])) {
  let copied = false;
  let copyFailed = false;
  let copyField = 'ids';
  let copyTimer;
  let lastCopyAnnouncement = '';
  let compareSeq = 0;
  let lastCompareKey = '';
  let lastCompareResult = null;
  let copiedCharacter = '';
  let characterTimer;

  function showModelProgress(fraction) {
    els.modelLoad.hidden = false;
    els.modelProgress.hidden = fraction === null;
    if (fraction === null) {
      els.modelProgressText.textContent = '—';
      return;
    }
    const percent = Math.floor(clamp(fraction, 0, 1) * 100);
    els.modelProgress.value = percent;
    els.modelProgressText.textContent = `${percent}%`;
  }

  function hideModelProgress() {
    els.modelLoad.hidden = true;
  }
  function copyLabel(field = 'ids') {
    if (field !== copyField) return deps.t('reading.copy');
    return copied ? deps.t('reading.copied') : copyFailed ? deps.t('reading.copyFailed') : deps.t('reading.copy');
  }

  function renderResult() {
    const item = deps.selectedItem();
    if (!item) {
      els.resultEmpty.hidden = false;
      els.resultBody.hidden = true;
      els.resultError.hidden = true;
      els.readingStatus.hidden = true;
      els.candidates.hidden = true;
      els.idsText.replaceChildren();
      els.composedTile.hidden = true;
      els.similarityChip.hidden = true;
      els.characterRow.hidden = true;
      lastCompareKey = '';
      lastCompareResult = null;
      return;
    }

    const activeIndex = Math.min(item.activeReading ?? 0, Math.max(0, item.readings.length - 1));
    const reading = item.readings[activeIndex];
    els.resultBody.hidden = !reading;
    els.resultEmpty.hidden = Boolean(reading) || item.phase === 'error';
    els.resultError.hidden = item.phase !== 'error';
    els.resultCard.setAttribute('aria-busy', String(item.phase === 'reading'));

    if (item.phase === 'error' && item.errorKey) {
      els.errorTitle.textContent = deps.t(`${item.errorKey}.title`);
      els.errorDetail.textContent = deps.t(`${item.errorKey}.detail`);
    }

    if (reading) {
      renderIds(els.idsText, reading.ids, { scopes: true });
      if (item.thumbUrl && els.modelView.getAttribute('src') !== item.thumbUrl) els.modelView.src = item.thumbUrl;
      els.inputTile.hidden = !item.thumbUrl;
      els.modelView.hidden = !item.thumbUrl;
      syncRecompose(item.thumbUrl, reading.ids);
      els.openWorkshop.href = `https://ids.mkpo.li/?ids=${encodeURIComponent(reading.ids)}`;
      const score = Math.round(reading.score * 1000) / 10;
      els.scoreChip.textContent = deps.t('reading.score', { value: score.toFixed(1) });
      els.scoreChip.title = deps.t('reading.scoreHint');
      els.validityChip.textContent = reading.valid ? deps.t('reading.valid') : deps.t('reading.invalid');
      els.validityChip.dataset.variant = reading.valid ? 'accent' : 'danger';
      els.copyIds.textContent = copyLabel();
      const unified = reading.unified && reading.unified !== reading.ids ? reading.unified : '';
      els.unifiedRow.hidden = !unified;
      renderIds(els.unifiedText, unified);
      els.copyUnified.textContent = copyLabel('unified');
      syncCharacters(reading);

      const source = deps.getSource(item.sourceId);
      els.sourceChip.hidden = false;
      const sourceLabel = deps.itemsOf(item.sourceId).length > 1
        ? `${source.name} · ${item.index}`
        : source.name;
      if (source.externalUrl) {
        const link = document.createElement('a');
        link.className = 'source-link';
        link.href = source.externalUrl;
        link.target = '_blank';
        link.rel = 'noreferrer';
        link.textContent = sourceLabel;
        els.sourceChip.replaceChildren(link);
      } else {
        els.sourceChip.textContent = sourceLabel;
      }
      els.sourceChip.title = source.name;

      const hasMultiple = item.readings.length > 1;
      els.candidateList.replaceChildren(...(hasMultiple ? item.readings.map((cand, index) => candidateRow(item, cand, index, index === activeIndex)) : []));
      els.candidates.hidden = !hasMultiple;
    } else {
      els.sourceChip.hidden = true;
      els.candidates.hidden = true;
      els.composedTile.hidden = true;
      els.similarityChip.hidden = true;
      els.characterRow.hidden = true;
      lastCompareKey = '';
      lastCompareResult = null;
    }

    if (item.phase === 'reading') setStatus(deps.isLoading() ? 'status.loading' : 'status.reading', 'busy');
    else if (item.phase === 'error') setStatus('status.error', 'error');
    else if (item.phase === 'queued') setStatus('status.queued', 'idle');
    else setStatus('status.ready', 'idle');
  }

  function characterEntry(character) {
    const entry = document.createElement('span');
    entry.className = 'character-entry';
    const glyph = document.createElement('span');
    glyph.className = 'character-glyph';
    glyph.lang = 'zh-Hani';
    glyph.textContent = character;
    const code = document.createElement('code');
    code.className = 'character-code';
    code.textContent = codePointLabel(character);
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'ui-button';
    button.dataset.size = 'xs';
    button.textContent = deps.t(copiedCharacter === character ? 'reading.copied' : 'reading.copyCharacter');
    button.dataset.character = character;
    button.addEventListener('click', () => copyCharacter(character));
    entry.append(glyph, code, button);
    return entry;
  }

  function recordLink({ id, code }) {
    const link = document.createElement('a');
    link.className = 'character-record';
    link.href = rccUrl(id, document.documentElement.lang);
    link.target = '_blank';
    link.rel = 'noreferrer';
    link.title = deps.t('reading.rccOpen', { code });
    const text = document.createElement('code');
    text.textContent = code;
    const mark = document.createElement('span');
    mark.setAttribute('aria-hidden', 'true');
    mark.textContent = '↗';
    link.append(text, mark);
    return link;
  }

  function syncCharacters(reading) {
    const found = getCachedLookup(reading, { rcc: true });
    if (!found) {
      els.characterRow.hidden = true;
      if (reading.valid) {
        lookupReading(reading, { rcc: true }).then(result => {
          if (result && currentReading() === reading) syncCharacters(reading);
        });
      }
      return;
    }
    if (found.characters.length) {
      const focused = els.characterList.contains(document.activeElement) ? document.activeElement.dataset.character : undefined;
      els.characterList.replaceChildren(...found.characters.map(characterEntry));
      if (focused) [...els.characterList.querySelectorAll('button')].find(button => button.dataset.character === focused)?.focus();
    } else {
      const none = document.createElement('span');
      none.className = 'character-none';
      none.textContent = deps.t('reading.unencoded');
      els.characterList.replaceChildren(none, ...found.records.map(recordLink));
    }
    els.characterRow.hidden = false;
  }

  function currentReading() {
    const item = deps.selectedItem();
    if (!item) return null;
    return item.readings[Math.min(item.activeReading ?? 0, Math.max(0, item.readings.length - 1))] ?? null;
  }

  async function copyCharacter(character) {
    let succeeded = true;
    try {
      await navigator.clipboard.writeText(character);
    } catch {
      succeeded = false;
    }
    clearTimeout(characterTimer);
    copiedCharacter = succeeded ? character : '';
    const reading = currentReading();
    if (reading) syncCharacters(reading);
    els.liveStatus.textContent = succeeded ? `${deps.t('reading.copied')}: ${character}` : deps.t('reading.copyFailed');
    characterTimer = setTimeout(() => {
      copiedCharacter = '';
      const shown = currentReading();
      if (shown) syncCharacters(shown);
    }, 1600);
  }

  function applyCompareResult(result) {
    if (!result) {
      els.composedTile.hidden = true;
      els.similarityChip.hidden = true;
      return;
    }
    if (els.composedView.getAttribute('src') !== result.dataUrl) els.composedView.src = result.dataUrl;
    els.composedTile.hidden = false;
    const pct = Math.round(result.score * 100);
    const cos = Math.round(result.cosine * 100);
    const dice = Math.round(result.dice * 100);
    els.similarityChip.textContent = deps.t('reading.similarity', { value: String(pct) });
    els.similarityChip.title = deps.t('reading.similarityHint', { cosine: String(cos), dice: String(dice) });
    if (result.score >= 0.72) els.similarityChip.dataset.variant = 'accent';
    else delete els.similarityChip.dataset.variant;
    els.similarityChip.hidden = false;
  }

  function syncRecompose(thumbUrl, ids) {
    if (!thumbUrl || !ids) {
      els.composedTile.hidden = true;
      els.similarityChip.hidden = true;
      lastCompareKey = '';
      lastCompareResult = null;
      return;
    }
    const key = `${thumbUrl}::${ids}`;
    const cached = getCachedComparison(thumbUrl, ids);
    if (cached !== undefined) {
      lastCompareKey = key;
      lastCompareResult = cached;
      applyCompareResult(cached);
      return;
    }
    if (key === lastCompareKey) {
      applyCompareResult(lastCompareResult);
      return;
    }
    lastCompareKey = key;
    lastCompareResult = null;
    els.composedTile.hidden = true;
    els.similarityChip.hidden = true;
    const token = ++compareSeq;
    recomposeAndCompare(thumbUrl, ids, { priority: true }).then(result => {
      if (token !== compareSeq || key !== lastCompareKey) return;
      lastCompareResult = result;
      applyCompareResult(result);
    });
  }

  function candidateRow(item, reading, index, active) {
    const row = document.createElement('li');
    row.className = 'candidate-item';

    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'ui-list-row candidate-button';
    if (active) {
      button.setAttribute('aria-current', 'true');
      button.dataset.selected = 'true';
    }

    const rank = document.createElement('span');
    rank.className = 'candidate-rank';
    rank.textContent = String(index + 1);

    const preview = document.createElement('img');
    preview.className = 'candidate-thumb';
    preview.width = 28;
    preview.height = 28;
    preview.alt = '';
    preview.hidden = true;

    const ids = document.createElement('span');
    ids.className = 'candidate-ids';
    ids.title = reading.ids;
    renderIds(ids, reading.ids);

    const meta = document.createElement('span');
    meta.className = 'ui-list-row-note candidate-meta';
    meta.textContent = `${(reading.score * 100).toFixed(1)}%`;

    const character = document.createElement('span');
    character.className = 'candidate-character';
    character.lang = 'zh-Hani';
    character.hidden = true;

    button.append(rank, preview, ids, character, meta);
    button.addEventListener('click', () => {
      if ((item.activeReading ?? 0) === index) return;
      item.activeReading = index;
      copied = false;
      copyFailed = false;
      deps.onPickCandidate?.(item, reading, index);
      renderResult();
    });

    if (reading.valid) {
      const applyCharacter = found => {
        const [first] = found?.characters ?? [];
        if (!first) return;
        character.textContent = first;
        character.title = codePointLabel(first);
        character.hidden = false;
      };
      const known = getCachedLookup(reading);
      if (known) applyCharacter(known);
      else lookupReading(reading).then(found => { if (button.isConnected) applyCharacter(found); });
    }

    if (item.thumbUrl && reading.ids) {
      const applyCandidate = res => {
        if (!res) return;
        preview.src = res.dataUrl;
        preview.hidden = false;
        const pct = Math.round(res.score * 100);
        meta.textContent = `${(reading.score * 100).toFixed(1)}% · ${pct}%`;
      };
      const cached = getCachedComparison(item.thumbUrl, reading.ids);
      if (cached !== undefined) {
        applyCandidate(cached);
      } else {
        recomposeAndCompare(item.thumbUrl, reading.ids, { priority: true }).then(res => {
          if (!button.isConnected) return;
          applyCandidate(res);
        });
      }
    }

    row.append(button);
    return row;
  }
  function setStatus(key, kind) {
    els.readingStatus.hidden = false;
    els.readingStatus.dataset.state = kind;
    els.readingStatusText.textContent = deps.t(key);
  }

  function clearError() {
    els.resultError.hidden = true;
  }

  function showError({ titleKey, detailKey }) {
    els.resultError.hidden = false;
    els.errorTitle.textContent = deps.t(titleKey);
    els.errorDetail.textContent = deps.t(detailKey);
    setStatus('status.error', 'error');
    els.liveStatus.textContent = deps.t(titleKey);
  }

  /* ---------- Copy ---------- */

  async function copy(field) {
    const item = deps.selectedItem();
    const activeIndex = Math.min(item?.activeReading ?? 0, Math.max(0, (item?.readings.length ?? 1) - 1));
    const reading = item?.readings[activeIndex];
    const text = reading?.[field];
    if (!text) return;
    if (field === 'ids') deps.onPickCandidate?.(item, reading, activeIndex);
    copyField = field;
    let succeeded = true;
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      succeeded = false;
    }
    clearTimeout(copyTimer);
    copied = succeeded;
    copyFailed = !succeeded;
    renderResult();
    const message = deps.t(succeeded ? 'live.copied' : 'reading.copyFailed');
    const announcement = lastCopyAnnouncement === message ? `${message}\u00a0` : message;
    lastCopyAnnouncement = announcement;
    els.liveStatus.textContent = announcement;
    copyTimer = setTimeout(() => {
      if (els.liveStatus.textContent === announcement) els.liveStatus.textContent = '';
      copied = false;
      copyFailed = false;
      renderResult();
    }, 1600);
  }

  els.copyIds.addEventListener('click', () => copy('ids'));
  els.copyUnified.addEventListener('click', () => copy('unified'));

  function announceReading(reading) {
    copied = false;
    copyFailed = false;
    els.copyIds.textContent = copyLabel();
    els.liveStatus.textContent = deps.t('live.read', { ids: reading.ids, score: (Math.round(reading.score * 1000) / 10).toFixed(1) });
  }

  return { renderResult, showModelProgress, hideModelProgress, setStatus, clearError, showError, clearCopied: () => { copied = false; copyFailed = false; }, clearLive: () => { els.liveStatus.textContent = ''; }, announceReading };
}
