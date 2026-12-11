// Serve the han2ids OCR page at /ocr, with its assets at the site root behind the Worker,
// and record handwriting strokes sent from Draw mode to D1 at POST /ocr/api/record.

const LIMIT = 60_000;
const EVENTS = 20;
const MAX_STROKES = 400;
const MAX_POINTS = 20_000;
const DAY = 86_400_000;
const GLYPH_ATLAS_ORIGIN = 'https://glyphatlas.org';
const GLYPH_ATLAS_MEDIA = /^\/atlas\/media\/([a-f0-9]{64})\.webp$/;
const GLYPH_ATLAS_STYLES = new Set(['formal', 'cursive']);
const SINGLE_HANZI = /^\p{Script=Han}$/u;
const MAX_SEED = 2_147_483_647;

const COLUMNS = [
  'at', 'session', 'dialect', 'predicted', 'picked', 'place',
  'strokes', 'stroke_count', 'times', 'pressure', 'pointer',
  'width', 'height', 'locale',
];

const text = (value, max = 4000) => (typeof value === 'string' && value.length <= max ? value : null);
const number = value => (typeof value === 'number' && Number.isFinite(value) ? Math.round(value) : null);
const json = value => (value === undefined || value === null ? null : JSON.stringify(value));

function validStroke(points) {
  return Array.isArray(points) && points.length > 0 && points.length <= MAX_POINTS;
}

function validTime(value) {
  if (typeof value !== 'string') return null;
  const ms = Date.parse(value);
  if (!Number.isFinite(ms) || ms > Date.now() + DAY || ms < Date.now() - 30 * DAY) return null;
  return new Date(ms).toISOString();
}

function drawingRow(event, fallbackAt) {
  if (!event || typeof event !== 'object' || event.type !== 'drawing') return null;
  const strokes = event.strokes;
  if (!Array.isArray(strokes) || !strokes.length || strokes.length > MAX_STROKES) return null;
  if (!strokes.every(validStroke)) return null;
  let totalPoints = 0;
  for (const stroke of strokes) {
    totalPoints += stroke.length;
    if (totalPoints > MAX_POINTS) return null;
  }
  const at = validTime(event.at) ?? fallbackAt;
  return [
    at,
    text(event.session, 128),
    text(event.dialect, 32),
    text(event.predicted, 256),
    text(event.picked, 256),
    number(event.place),
    JSON.stringify(strokes),
    strokes.length,
    json(event.times),
    json(event.pressure),
    text(event.pointer, 32),
    number(event.width),
    number(event.height),
    text(event.locale, 32),
  ];
}

async function readBody(request) {
  if (Number(request.headers.get('content-length') ?? 0) > LIMIT) return null;
  if (!request.body) return '';
  const reader = request.body.getReader();
  const decoder = new TextDecoder();
  let body = '';
  let bytes = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    bytes += value.byteLength;
    if (bytes > LIMIT) {
      await reader.cancel();
      return null;
    }
    body += decoder.decode(value, { stream: true });
  }
  return body + decoder.decode();
}

async function handleRecord(request, env) {
  if (request.method !== 'POST') {
    return new Response('POST only', { status: 405, headers: { Allow: 'POST', 'Cache-Control': 'no-store' } });
  }
  if (env.RECORD) {
    const { success } = await env.RECORD.limit({ key: request.headers.get('cf-connecting-ip') ?? 'unknown' });
    if (!success) {
      return new Response('slow down', { status: 429, headers: { 'Retry-After': '60', 'Cache-Control': 'no-store' } });
    }
  }
  const db = env.DB;
  if (!db) return new Response('no database', { status: 503, headers: { 'Cache-Control': 'no-store' } });
  const body = await readBody(request);
  if (body === null) return new Response('too large', { status: 413, headers: { 'Cache-Control': 'no-store' } });
  let payload;
  try {
    payload = JSON.parse(body);
  } catch {
    return new Response('bad json', { status: 400, headers: { 'Cache-Control': 'no-store' } });
  }
  const events = Array.isArray(payload) ? payload : [payload];
  if (events.length > EVENTS) return new Response('too many', { status: 413, headers: { 'Cache-Control': 'no-store' } });
  const at = new Date().toISOString();
  const marks = COLUMNS.map(() => '?').join(', ');
  const sql = `INSERT INTO drawings (${COLUMNS.join(', ')}) VALUES (${marks})`;
  const statements = [];
  for (const event of events) {
    const values = drawingRow(event, at);
    if (!values) continue;
    statements.push(db.prepare(sql).bind(...values));
  }
  if (!statements.length) return new Response('nothing to record', { status: 400, headers: { 'Cache-Control': 'no-store' } });
  await db.batch(statements);
  return Response.json({ stored: statements.length }, { headers: { 'Cache-Control': 'no-store' } });
}

async function handleGlyphAtlasRandom(request) {
  if (request.method !== 'GET') {
    return new Response('GET only', { status: 405, headers: { Allow: 'GET', 'Cache-Control': 'no-store' } });
  }
  const url = new URL(request.url);
  const styleParam = url.searchParams.get('style') || '';
  const style = GLYPH_ATLAS_STYLES.has(styleParam) ? styleParam : '';

  let candidates = [];
  for (let attempt = 0; attempt < 3 && !candidates.length; attempt++) {
    const seed = Math.floor(Math.random() * MAX_SEED);
    const upstream = new URL('/atlas', GLYPH_ATLAS_ORIGIN);
    upstream.searchParams.set('category', 'kanji');
    upstream.searchParams.set('limit', '36');
    upstream.searchParams.set('seed', String(seed));
    if (style) upstream.searchParams.set('style', style);

    let response;
    try {
      response = await fetch(upstream.href, {
        headers: { Accept: 'application/json', 'User-Agent': 'han2ids-ocr/1.0' },
      });
    } catch {
      return Response.json({ error: 'Glyph Atlas unavailable' }, { status: 502, headers: { 'Cache-Control': 'no-store' } });
    }
    if (!response.ok) {
      return Response.json({ error: `Glyph Atlas HTTP ${response.status}` }, { status: 502, headers: { 'Cache-Control': 'no-store' } });
    }
    let data;
    try {
      data = await response.json();
    } catch {
      return Response.json({ error: 'Invalid Glyph Atlas response' }, { status: 502, headers: { 'Cache-Control': 'no-store' } });
    }
    candidates = (Array.isArray(data?.items) ? data.items : []).filter(item => {
      if (!item || item.withheld) return false;
      if (item.category !== 'kanji') return false;
      if (item.script && item.script !== 'han') return false;
      if (typeof item.label !== 'string' || !SINGLE_HANZI.test(item.label)) return false;
      return typeof item.image === 'string' && GLYPH_ATLAS_MEDIA.test(item.image);
    });
  }
  if (!candidates.length) {
    return Response.json({ error: 'No Hanzi crop found' }, { status: 502, headers: { 'Cache-Control': 'no-store' } });
  }
  const pick = candidates[Math.floor(Math.random() * candidates.length)];
  const hash = pick.image.match(GLYPH_ATLAS_MEDIA)[1];
  return Response.json({
    id: pick.id,
    label: pick.label,
    source: typeof pick.source === 'string' ? pick.source : '',
    year: typeof pick.year === 'number' ? pick.year : null,
    style: typeof pick.style === 'string' ? pick.style : '',
    licence: typeof pick.licence === 'string' ? pick.licence : '',
    cropUrl: `${GLYPH_ATLAS_ORIGIN}/crop/${encodeURIComponent(pick.id)}`,
    imageUrl: `./api/glyph-atlas/media/${hash}.webp`,
  }, { headers: { 'Cache-Control': 'no-store' } });
}

async function handleGlyphAtlasMedia(request, hash) {
  if (request.method !== 'GET' && request.method !== 'HEAD') {
    return new Response('GET only', { status: 405, headers: { Allow: 'GET, HEAD', 'Cache-Control': 'no-store' } });
  }
  let response;
  try {
    response = await fetch(`${GLYPH_ATLAS_ORIGIN}/atlas/media/${hash}.webp`, {
      method: request.method,
      headers: { Accept: 'image/webp,image/*;q=0.8', 'User-Agent': 'han2ids-ocr/1.0' },
    });
  } catch {
    return new Response('Upstream error', { status: 502, headers: { 'Cache-Control': 'no-store' } });
  }
  if (!response.ok) {
    return new Response('Not found', { status: response.status === 404 ? 404 : 502, headers: { 'Cache-Control': 'no-store' } });
  }
  return new Response(response.body, {
    status: 200,
    headers: {
      'Content-Type': response.headers.get('Content-Type') || 'image/webp',
      'Cache-Control': 'public, max-age=86400, immutable',
      'X-Content-Type-Options': 'nosniff',
    },
  });
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.pathname === '/ocr/api/record') {
      return handleRecord(request, env);
    }
    if (url.pathname === '/ocr/api/glyph-atlas/random') {
      return handleGlyphAtlasRandom(request);
    }
    const mediaMatch = url.pathname.match(/^\/ocr\/api\/glyph-atlas\/media\/([a-f0-9]{64})\.webp$/);
    if (mediaMatch) {
      return handleGlyphAtlasMedia(request, mediaMatch[1]);
    }
    if (request.method !== 'GET' && request.method !== 'HEAD') {
      return new Response('Method Not Allowed', { status: 405, headers: { 'Cache-Control': 'no-store' } });
    }
    if (url.pathname === '/ocr') {
      return Response.redirect(new URL(`/ocr/${url.search}`, url.origin).href, 308);
    }
    if (url.pathname === '/ocr/' || url.pathname.startsWith('/ocr/')) {
      const path = url.pathname === '/ocr/' ? '/' : url.pathname.slice(4);
      const target = new URL(path + url.search, url.origin);
      const response = await env.ASSETS.fetch(new Request(target, request));
      const result = new Response(response.body, response);
      // The asset store answers from the site root; keep its redirects under /ocr.
      const location = response.headers.get('Location');
      if (response.status >= 300 && response.status < 400 && location) {
        const next = new URL(location, target);
        if (next.origin === url.origin) result.headers.set('Location', `/ocr${next.pathname}${next.search}`);
      }
      if (response.ok || response.status === 304) {
        // Asset URLs are unversioned; validate stored bytes against the current deployment.
        if (!/(?:^|,)\s*no-store\s*(?:,|$)/i.test(response.headers.get('Cache-Control') || '')) {
          result.headers.set('Cache-Control', 'no-cache');
        }
      } else {
        result.headers.set('Cache-Control', 'no-store');
      }
      return result;
    }
    return new Response('Not found', { status: 404, headers: { 'Cache-Control': 'no-store' } });
  },
};
