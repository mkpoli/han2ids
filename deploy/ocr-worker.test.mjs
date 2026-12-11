import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';

const source = await readFile(new URL('./ocr-worker.js', import.meta.url), 'utf8');
const { default: worker } = await import(`data:text/javascript,${encodeURIComponent(source)}`);

function assets(status, headers = {}) {
  const calls = [];
  return {
    calls,
    env: { ASSETS: { fetch(request) {
      calls.push(request);
      return new Response(status === 304 ? null : 'asset', { status, headers });
    } } },
  };
}

for (const path of ['/models/encoder-int8.onnx', '/models/itos.json', '/ort/ort.wasm.min.mjs', '/ort/ort-wasm-simd-threaded.wasm', '/fonts/han2ids-glyphs.woff2', '/app.js', '/']) {
  test(`revalidates unversioned ${path}`, async () => {
    const mock = assets(200, { etag: '"v1"', 'content-type': 'application/octet-stream' });
    const response = await worker.fetch(new Request(`https://example.com/ocr${path}?lang=en`), mock.env);
    assert.equal(response.headers.get('cache-control'), 'no-cache');
    assert.equal(response.headers.get('etag'), '"v1"');
    assert.equal(response.headers.get('content-type'), 'application/octet-stream');
    assert.equal(await response.text(), 'asset');
    assert.equal(mock.calls[0].url, `https://example.com${path}?lang=en`);
  });
}

for (const status of [206, 304]) {
  test(`preserves ${status} revalidation and range responses`, async () => {
    const mock = assets(status, { etag: '"v1"', 'content-range': 'bytes 0-4/10' });
    const response = await worker.fetch(new Request('https://example.com/ocr/models/a.onnx', {
      method: 'HEAD', headers: { 'if-none-match': '"v1"', range: 'bytes=0-4' },
    }), mock.env);
    assert.equal(response.status, status);
    assert.equal(response.headers.get('cache-control'), 'no-cache');
    assert.equal(response.headers.get('etag'), '"v1"');
    assert.equal(mock.calls[0].method, 'HEAD');
    assert.equal(mock.calls[0].headers.get('if-none-match'), '"v1"');
    assert.equal(mock.calls[0].headers.get('range'), 'bytes=0-4');
  });
}

for (const status of [404, 429, 500, 503]) {
  test(`does not cache asset error ${status}`, async () => {
    const mock = assets(status, { 'cache-control': 'public, max-age=86400' });
    const response = await worker.fetch(new Request('https://example.com/ocr/models/a.onnx'), mock.env);
    assert.equal(response.status, status);
    assert.equal(response.headers.get('cache-control'), 'no-store');
  });
}

test('retains a stricter no-store asset policy', async () => {
  const mock = assets(200, { 'cache-control': 'private, no-store' });
  const response = await worker.fetch(new Request('https://example.com/ocr/app.js'), mock.env);
  assert.equal(response.headers.get('cache-control'), 'private, no-store');
});

test('does not cache routing and method errors', async () => {
  for (const [path, method, status] of [['/other', 'GET', 404], ['/ocr/', 'POST', 405]]) {
    const response = await worker.fetch(new Request(`https://example.com${path}`, { method }), {});
    assert.equal(response.status, status);
    assert.equal(response.headers.get('cache-control'), 'no-store');
  }
});

test('redirects the OCR root with its query', async () => {
  const response = await worker.fetch(new Request('https://example.com/ocr?lang=ja'), {});
  assert.equal(response.status, 308);
  assert.equal(response.headers.get('location'), 'https://example.com/ocr/?lang=ja');
});

test('keeps asset redirects under the OCR prefix', async () => {
  for (const location of ['/benchmark', 'https://example.com/benchmark']) {
    const mock = assets(307, { location });
    const response = await worker.fetch(new Request('https://example.com/ocr/benchmark.html?lang=ja'), mock.env);
    assert.equal(response.status, 307);
    assert.equal(response.headers.get('location'), '/ocr/benchmark');
    assert.equal(response.headers.get('cache-control'), 'no-store');
  }
  const elsewhere = assets(302, { location: 'https://other.example/x' });
  const response = await worker.fetch(new Request('https://example.com/ocr/x'), elsewhere.env);
  assert.equal(response.headers.get('location'), 'https://other.example/x');
});

function mockDb() {
  const inserted = [];
  return {
    inserted,
    DB: {
      prepare(sql) {
        return {
          bind(...values) {
            return { sql, values };
          },
        };
      },
      async batch(statements) {
        inserted.push(...statements);
        return statements.map(() => ({ success: true }));
      },
    },
  };
}

test('POST /ocr/api/record stores valid drawing batches in D1', async () => {
  const db = mockDb();
  const payload = [{
    type: 'drawing',
    session: 'sess-1',
    dialect: 'zitools',
    predicted: '⿰日月',
    picked: '⿰日月',
    place: 0,
    strokes: [[[0.1, 0.2], [0.1, 0.8]]],
    times: [[0, 120]],
    pressure: [[0.5, 0.6]],
    pointer: 'pen',
    width: 320,
    height: 320,
    locale: 'en',
  }];
  const response = await worker.fetch(new Request('https://example.com/ocr/api/record', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify(payload),
  }), { DB: db.DB });
  assert.equal(response.status, 200);
  assert.deepEqual(await response.json(), { stored: 1 });
  assert.equal(db.inserted.length, 1);
  assert.equal(db.inserted[0].values[3], '⿰日月');
  assert.equal(db.inserted[0].values[7], 1);
});

test('POST /ocr/api/record enforces method, DB presence, rate limit, and validation', async () => {
  const getResp = await worker.fetch(new Request('https://example.com/ocr/api/record', { method: 'GET' }), {});
  assert.equal(getResp.status, 405);

  const noDb = await worker.fetch(new Request('https://example.com/ocr/api/record', {
    method: 'POST',
    body: JSON.stringify({ type: 'drawing', strokes: [[[0, 0]]] }),
  }), {});
  assert.equal(noDb.status, 503);

  const limited = await worker.fetch(new Request('https://example.com/ocr/api/record', {
    method: 'POST',
    body: '{}',
  }), { RECORD: { async limit() { return { success: false }; } } });
  assert.equal(limited.status, 429);

  const db = mockDb();
  const badJson = await worker.fetch(new Request('https://example.com/ocr/api/record', {
    method: 'POST',
    body: '{bad',
  }), { DB: db.DB });
  assert.equal(badJson.status, 400);

  const emptyStrokes = await worker.fetch(new Request('https://example.com/ocr/api/record', {
    method: 'POST',
    body: JSON.stringify({ type: 'drawing', strokes: [] }),
  }), { DB: db.DB });
  assert.equal(emptyStrokes.status, 400);
});

test('GET /ocr/api/glyph-atlas/random filters strictly to single-Hanzi crops and rewrites image URL', async () => {
  const hash = 'a'.repeat(64);
  const origFetch = globalThis.fetch;
  let seenUrl = '';
  globalThis.fetch = async (url) => {
    seenUrl = String(url);
    return Response.json({
      items: [
        { id: 'kana1', label: 'の', category: 'kana', script: 'kana', withheld: false, image: `/atlas/media/${hash}.webp` },
        { id: 'blank1', label: '', category: 'kanji', script: 'han', withheld: false, image: `/atlas/media/${hash}.webp` },
        { id: 'tangut1', label: '𗀀', category: 'kanji', script: 'tangut', withheld: false, image: `/atlas/media/${hash}.webp` },
        { id: 'punct1', label: '、', category: 'kanji', script: 'han', withheld: false, image: `/atlas/media/${hash}.webp` },
        { id: 'c1g0025', label: '行', category: 'kanji', script: 'han', withheld: false, source: '東参名勝案内', year: 1901, style: 'ming', licence: 'PDM-1.0', image: `/atlas/media/${hash}.webp` },
      ],
    });
  };
  try {
    const resp = await worker.fetch(new Request('https://example.com/ocr/api/glyph-atlas/random?style=formal'), {});
    assert.equal(resp.status, 200);
    assert.equal(resp.headers.get('cache-control'), 'no-store');
    assert.match(seenUrl, /^https:\/\/glyphatlas\.org\/atlas\?category=kanji&limit=36&seed=\d+&style=formal$/);
    const body = await resp.json();
    assert.equal(body.id, 'c1g0025');
    assert.equal(body.label, '行');
    assert.equal(body.cropUrl, 'https://glyphatlas.org/crop/c1g0025');
    assert.equal(body.imageUrl, `./api/glyph-atlas/media/${hash}.webp`);
  } finally {
    globalThis.fetch = origFetch;
  }
});

test('GET /ocr/api/glyph-atlas/media proxies valid 64-hex hashes and rejects invalid paths', async () => {
  const hash = 'b'.repeat(64);
  const origFetch = globalThis.fetch;
  globalThis.fetch = async (url) => {
    assert.equal(String(url), `https://glyphatlas.org/atlas/media/${hash}.webp`);
    return new Response(new Uint8Array([1, 2, 3]), { status: 200, headers: { 'content-type': 'image/webp' } });
  };
  try {
    const ok = await worker.fetch(new Request(`https://example.com/ocr/api/glyph-atlas/media/${hash}.webp`), {});
    assert.equal(ok.status, 200);
    assert.equal(ok.headers.get('content-type'), 'image/webp');
    assert.match(ok.headers.get('cache-control') || '', /immutable/);
    const bad = await worker.fetch(new Request('https://example.com/ocr/api/glyph-atlas/media/not-a-hash.webp'), assets(404).env);
    assert.equal(bad.status, 404);
  } finally {
    globalThis.fetch = origFetch;
  }
});
