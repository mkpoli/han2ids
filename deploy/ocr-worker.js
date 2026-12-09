// Serve the han2ids OCR page at /ocr, with its assets at the site root behind the Worker,
// and record handwriting strokes sent from Draw mode to D1 at POST /ocr/api/record.

const LIMIT = 60_000;
const EVENTS = 20;
const MAX_STROKES = 400;
const MAX_POINTS = 20_000;
const DAY = 86_400_000;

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

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.pathname === '/ocr/api/record') {
      return handleRecord(request, env);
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
