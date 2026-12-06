import assert from 'node:assert/strict';
import test from 'node:test';
import { compareInkMaps } from '../static/recompose.js';

function makeBar(size, x0, x1, y0, y1) {
  const map = new Float32Array(size * size);
  for (let y = y0; y < y1; y += 1) {
    for (let x = x0; x < x1; x += 1) map[y * size + x] = 1;
  }
  return map;
}

test('identical ink maps score 100%', () => {
  const a = makeBar(32, 6, 26, 12, 18);
  const res = compareInkMaps(a, a, 32);
  assert.ok(res.score > 0.999, `expected ~1.0, got ${res.score}`);
});

test('slightly shifted stroke still scores high due to blur tolerance', () => {
  const a = makeBar(32, 6, 26, 12, 17);
  const b = makeBar(32, 7, 27, 13, 18);
  const res = compareInkMaps(a, b, 32);
  assert.ok(res.score > 0.75, `expected >0.75, got ${res.score}`);
});

test('disjoint strokes score low', () => {
  const a = makeBar(32, 4, 10, 4, 28);
  const b = makeBar(32, 22, 28, 4, 28);
  const res = compareInkMaps(a, b, 32);
  assert.ok(res.score < 0.1, `expected <0.1, got ${res.score}`);
});
