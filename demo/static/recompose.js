// Re-compose predicted IDS with han-compose and compare visual similarity against the input glyph.

const SERIF_EXPORT = 'https://ids-input-composer.mkpoli.workers.dev/6290a89809fd-serif-compose-layout-v4-serif-f7/';
const GRID = 64;
const PAD = 6;
const KERNEL = [0.06136, 0.24477, 0.38774, 0.24477, 0.06136]; // 1D Gaussian, sigma ~1.05

let composerPromise = null;
const svgCache = new Map();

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

/**
 * Compose `ids` via han-compose and compute visual similarity against `originalUrl`.
 * @param {string} originalUrl
 * @param {string} ids
 * @returns {Promise<{ dataUrl: string, score: number, cosine: number, dice: number } | null>}
 */
export async function recomposeAndCompare(originalUrl, ids) {
  if (!originalUrl || !ids) return null;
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
