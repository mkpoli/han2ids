import test from 'node:test';
import assert from 'node:assert/strict';

import { normalizeRotation, rotatedDimensions } from '../static/model-input.js';

test('normalizeRotation wraps angles cleanly into [0, 360)', () => {
  assert.equal(normalizeRotation(0), 0);
  assert.equal(normalizeRotation(90), 90);
  assert.equal(normalizeRotation(-90), 270);
  assert.equal(normalizeRotation(450), 90);
  assert.equal(normalizeRotation(-15), 345);
  assert.equal(normalizeRotation(Number.NaN), 0);
});

test('rotatedDimensions preserves exact sizes for cardinal turns and bounds oblique angles', () => {
  assert.deepEqual(rotatedDimensions(120, 80, 0), { width: 120, height: 80 });
  assert.deepEqual(rotatedDimensions(120, 80, 180), { width: 120, height: 80 });
  assert.deepEqual(rotatedDimensions(120, 80, 90), { width: 80, height: 120 });
  assert.deepEqual(rotatedDimensions(120, 80, 270), { width: 80, height: 120 });
  const diag = rotatedDimensions(100, 100, 45);
  assert.ok(diag.width >= 141 && diag.width <= 143);
  assert.equal(diag.width, diag.height);
});
