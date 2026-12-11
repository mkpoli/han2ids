// Client of the lookup worker: the encoded characters or compendium records of a reading.

const RCC_ORIGIN = 'https://rare.glyphatlas.org';
const RCC_LOCALES = new Set(['en', 'ja', 'zh-Hant', 'zh-Hans', 'ko', 'vi']);
const MAX_CACHE = 600;
const RETRY_AFTER_MS = 30_000;

let worker = null;
let sequence = 0;
const pending = new Map();
const settled = new Map();
const inFlight = new Map();
const failed = new Map();

function start() {
  if (worker) return worker;
  worker = new Worker(new URL('./lookup-worker.js', import.meta.url), { type: 'module' });
  worker.onmessage = event => {
    const { requestId, result, error } = event.data || {};
    const item = pending.get(requestId);
    if (!item) return;
    pending.delete(requestId);
    if (error) item.reject(new Error(error));
    else item.resolve(result);
  };
  worker.onerror = event => {
    for (const item of pending.values()) item.reject(new Error('The lookup worker failed.'));
    pending.clear();
    worker?.terminate();
    worker = null;
    event.preventDefault?.();
  };
  return worker;
}

function keyOf(reading, rcc) {
  return `${rcc ? 1 : 0}\0${reading.ids}\0${reading.unified ?? ''}`;
}

/** The answer already known for a reading, or undefined. */
export function getCachedLookup(reading, { rcc = false } = {}) {
  if (!reading?.ids) return undefined;
  return settled.get(keyOf(reading, rcc)) ?? (rcc ? undefined : settled.get(keyOf(reading, true)));
}

/**
 * Characters a valid reading names, trying its own spelling and then its unified spelling. With
 * `rcc`, a reading that names none is matched against the Rare Character Compendium.
 * @param {{ ids: string, unified?: string, valid?: boolean }} reading
 * @param {{ rcc?: boolean }} [options]
 * @returns {Promise<{ characters: string[], records: { id: number, code: string }[] } | null>}
 */
export function lookupReading(reading, { rcc = false } = {}) {
  if (!reading?.ids || reading.valid === false) return Promise.resolve(null);
  const cached = getCachedLookup(reading, { rcc });
  if (cached) return Promise.resolve(cached);
  const key = keyOf(reading, rcc);
  if (Date.now() - (failed.get(key) ?? -Infinity) < RETRY_AFTER_MS) return Promise.resolve(null);
  const running = inFlight.get(key);
  if (running) return running;
  const requestId = ++sequence;
  const promise = new Promise((resolve, reject) => {
    pending.set(requestId, { resolve, reject });
    start().postMessage({ requestId, sequences: [reading.ids, reading.unified], rcc });
  }).then(result => {
    if (settled.size >= MAX_CACHE) settled.delete(settled.keys().next().value);
    settled.set(key, result);
    return result;
  }).catch(() => {
    failed.set(key, Date.now());
    return null;
  }).finally(() => inFlight.delete(key));
  inFlight.set(key, promise);
  return promise;
}

/** Link to a compendium record in the reader's locale. */
export function rccUrl(id, locale = 'en') {
  return `${RCC_ORIGIN}/${RCC_LOCALES.has(locale) ? locale : 'en'}/entry/${id}`;
}
