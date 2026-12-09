// Re-compose predicted IDS with han-compose and compare visual similarity against the input glyph.

const SERIF_EXPORT = 'https://ids-input-composer.mkpoli.workers.dev/6290a89809fd-serif-compose-layout-v4-serif-f7/';
const GRID = 64;
const PAD = 6;
const KERNEL = [0.06136, 0.24477, 0.38774, 0.24477, 0.06136]; // 1D Gaussian, sigma ~1.05
const MAX_CACHE = 400;
const BG_CONCURRENCY = 4;

let composerPromise = null;
const svgCache = new Map();
const resultCache = new Map();
const inFlight = new Map();
const highQueue = [];
const primaryQueue = [];
const lowQueue = [];
let activeWorkers = 0;

function loadComposer() {
  if (!composerPromise) {
    composerPromise = import('./vendor/han-compose.js').then(mod => ({
      compose: mod.compose,
      drawingSvg: mod.drawingSvg,
      source: mod.fromUrl(SERIF_EXPORT),
    }));
  }
  return composerPromise;
}

/**
 * Re-compose an IDS string into a crisp serif SVG data URL using han-compose.
 * Returns null if the sequence cannot be composed.
 * @param {string} ids
 * @returns {Promise<{ svg: string, dataUrl: string } | null>}
 */
export async function composeIds(ids) {
  if (!ids) return null;
  if (svgCache.has(ids)) return svgCache.get(ids);
  try {
    const { compose, drawingSvg, source } = await loadComposer();
    const drawing = await compose(source, ids, { fontStyle: 'serif' });
    if (!drawing || (!drawing.d && !(drawing.parts && drawing.parts.length))) {
      svgCache.set(ids, null);
      return null;
    }
    const svg = drawingSvg(drawing, { fill: '#000' });
    const dataUrl = `data:image/svg+xml;charset=utf-8,${encodeURIComponent(svg)}`;
    const result = { svg, dataUrl };
    svgCache.set(ids, result);
    return result;
  } catch {
    return null;
  }
}

function loadImage(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.decoding = 'async';
    img.onload = () => resolve(img);
    img.onerror = reject;
    img.src = src;
  });
}

/**
 * Rasterize an image onto a normalized GRID x GRID ink map (0 = paper, 1 = ink),
 * tightly cropped to its ink bounding box and centered with uniform aspect scaling.
 * @param {HTMLImageElement} img
 * @returns {Float32Array | null}
 */
function rasterizeNormalizedInk(img) {
  const probe = document.createElement('canvas');
  probe.width = GRID;
  probe.height = GRID;
  const pctx = probe.getContext('2d', { willReadFrequently: true });
  pctx.fillStyle = '#fff';
  pctx.fillRect(0, 0, GRID, GRID);
  pctx.drawImage(img, 0, 0, GRID, GRID);
  const raw = pctx.getImageData(0, 0, GRID, GRID).data;

  let minX = GRID, minY = GRID, maxX = -1, maxY = -1;
  for (let y = 0; y < GRID; y += 1) {
    for (let x = 0; x < GRID; x += 1) {
      const i = (y * GRID + x) * 4;
      const lum = (0.299 * raw[i] + 0.587 * raw[i + 1] + 0.114 * raw[i + 2]) / 255;
      if (1 - lum > 0.12) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }
  if (maxX < minX || maxY < minY) return null;

  const bw = maxX - minX + 1;
  const bh = maxY - minY + 1;
  const inner = GRID - 2 * PAD;
  const scale = inner / Math.max(bw, bh);
  const dw = Math.max(1, bw * scale);
  const dh = Math.max(1, bh * scale);
  const dx = (GRID - dw) / 2;
  const dy = (GRID - dh) / 2;

  const norm = document.createElement('canvas');
  norm.width = GRID;
  norm.height = GRID;
  const nctx = norm.getContext('2d', { willReadFrequently: true });
  nctx.fillStyle = '#fff';
  nctx.fillRect(0, 0, GRID, GRID);
  nctx.drawImage(probe, minX, minY, bw, bh, dx, dy, dw, dh);
  const data = nctx.getImageData(0, 0, GRID, GRID).data;

  const ink = new Float32Array(GRID * GRID);
  for (let p = 0; p < GRID * GRID; p += 1) {
    const i = p * 4;
    const lum = (0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2]) / 255;
    ink[p] = Math.max(0, Math.min(1, 1 - lum));
  }
  return ink;
}

/**
 * Separable 5-tap Gaussian blur on a square ink map.
 * @param {Float32Array} src
 * @param {number} size
 * @returns {Float32Array}
 */
export function blurInk(src, size = GRID) {
  const tmp = new Float32Array(size * size);
  const out = new Float32Array(size * size);
  const half = (KERNEL.length - 1) >> 1;
  for (let y = 0; y < size; y += 1) {
    const row = y * size;
    for (let x = 0; x < size; x += 1) {
      let sum = 0;
      for (let k = -half; k <= half; k += 1) {
        const cx = x + k < 0 ? 0 : x + k >= size ? size - 1 : x + k;
        sum += src[row + cx] * KERNEL[k + half];
      }
      tmp[row + x] = sum;
    }
  }
  for (let y = 0; y < size; y += 1) {
    for (let x = 0; x < size; x += 1) {
      let sum = 0;
      for (let k = -half; k <= half; k += 1) {
        const cy = y + k < 0 ? 0 : y + k >= size ? size - 1 : y + k;
        sum += tmp[cy * size + x] * KERNEL[k + half];
      }
      out[y * size + x] = sum;
    }
  }
  return out;
}

/**
 * Compare two normalized ink maps with blurred cosine + soft Dice similarity.
 * @param {Float32Array} a
 * @param {Float32Array} b
 * @param {number} size
 * @returns {{ score: number, cosine: number, dice: number }}
 */
export function compareInkMaps(a, b, size = GRID) {
  const ba = blurInk(blurInk(a, size), size);
  const bb = blurInk(blurInk(b, size), size);
  let dot = 0;
  let normA = 0;
  let normB = 0;
  let sumMin = 0;
  let sumA = 0;
  let sumB = 0;
  for (let i = 0; i < ba.length; i += 1) {
    const va = ba[i];
    const vb = bb[i];
    dot += va * vb;
    normA += va * va;
    normB += vb * vb;
    sumMin += va < vb ? va : vb;
    sumA += va;
    sumB += vb;
  }
  const cosine = normA > 0 && normB > 0 ? dot / (Math.sqrt(normA) * Math.sqrt(normB)) : 0;
  const dice = sumA + sumB > 0 ? (2 * sumMin) / (sumA + sumB) : 0;
  const score = Math.max(0, Math.min(1, 0.55 * cosine + 0.45 * dice));
  return { score, cosine, dice };
}

function cacheKey(originalUrl, ids) {
  return `${originalUrl}::${ids}`;
}

function storeResult(key, value) {
  if (resultCache.size >= MAX_CACHE) {
    const oldest = resultCache.keys().next().value;
    if (oldest !== undefined) resultCache.delete(oldest);
  }
  resultCache.set(key, value);
}

/**
 * Synchronous cache lookup for an already-composed comparison.
 * @param {string} originalUrl
 * @param {string} ids
 * @returns {{ dataUrl: string, score: number, cosine: number, dice: number } | null | undefined}
 */
export function getCachedComparison(originalUrl, ids) {
  if (!originalUrl || !ids) return undefined;
  return resultCache.get(cacheKey(originalUrl, ids));
}

async function computeComparison(originalUrl, ids) {
  const composed = await composeIds(ids);
  if (!composed) return null;
  try {
    const [origImg, compImg] = await Promise.all([loadImage(originalUrl), loadImage(composed.dataUrl)]);
    const origInk = rasterizeNormalizedInk(origImg);
    const compInk = rasterizeNormalizedInk(compImg);
    if (!origInk || !compInk) return { dataUrl: composed.dataUrl, score: 0, cosine: 0, dice: 0 };
    const metrics = compareInkMaps(origInk, compInk, GRID);
    return { dataUrl: composed.dataUrl, ...metrics };
  } catch {
    return { dataUrl: composed.dataUrl, score: 0, cosine: 0, dice: 0 };
  }
}

function nextJob() {
  if (highQueue.length) return highQueue.shift();
  if (primaryQueue.length) return primaryQueue.shift();
  if (lowQueue.length) return lowQueue.shift();
  return null;
}

function pumpQueue() {
  while (activeWorkers < BG_CONCURRENCY) {
    const job = nextJob();
    if (!job) break;
    activeWorkers += 1;
    computeComparison(job.originalUrl, job.ids)
      .then(result => {
        storeResult(job.key, result);
        job.resolve(result);
      })
      .catch(() => {
        storeResult(job.key, null);
        job.resolve(null);
      })
      .finally(() => {
        inFlight.delete(job.key);
        activeWorkers -= 1;
        if (highQueue.length || primaryQueue.length || lowQueue.length) setTimeout(pumpQueue, 0);
      });
  }
}

function promote(queue, key, target) {
  const idx = queue.findIndex(job => job.key === key);
  if (idx >= 0) {
    const [job] = queue.splice(idx, 1);
    target.push(job);
    return true;
  }
  return false;
}

/**
 * Compose `ids` via han-compose and compute visual similarity against `originalUrl`.
 * Uses a 3-tier queue: active/selected (`high`) > top-1 of all items (`primary`) > background alternatives (`low`).
 * @param {string} originalUrl
 * @param {string} ids
 * @param {{ priority?: boolean | 'high' | 'primary' | 'low' }} [options]
 * @returns {Promise<{ dataUrl: string, score: number, cosine: number, dice: number } | null>}
 */
export function recomposeAndCompare(originalUrl, ids, { priority = false } = {}) {
  if (!originalUrl || !ids) return Promise.resolve(null);
  const tier = priority === true || priority === 'high' ? 'high' : priority === 'primary' ? 'primary' : 'low';
  const key = cacheKey(originalUrl, ids);
  if (resultCache.has(key)) return Promise.resolve(resultCache.get(key));
  const existing = inFlight.get(key);
  if (existing) {
    if (tier === 'high') {
      promote(primaryQueue, key, highQueue) || promote(lowQueue, key, highQueue);
    } else if (tier === 'primary') {
      promote(lowQueue, key, primaryQueue);
    }
    return existing;
  }
  const promise = new Promise(resolve => {
    const job = { key, originalUrl, ids, resolve };
    if (tier === 'high') highQueue.push(job);
    else if (tier === 'primary') primaryQueue.push(job);
    else lowQueue.push(job);
  });
  inFlight.set(key, promise);
  pumpQueue();
  return promise;
}

/**
 * Queue background pre-composition for all readings of an item:
 * top-1 runs in `primary` tier (ahead of all background alternatives), rest in `low` tier.
 * @param {string} originalUrl
 * @param {{ ids?: string }[]} readings
 */
export function precomposeReadings(originalUrl, readings) {
  if (!originalUrl || !Array.isArray(readings) || !readings.length) return;
  if (readings[0]?.ids) void recomposeAndCompare(originalUrl, readings[0].ids, { priority: 'primary' });
  for (let i = 1; i < readings.length; i += 1) {
    if (readings[i]?.ids) void recomposeAndCompare(originalUrl, readings[i].ids, { priority: 'low' });
  }
}
