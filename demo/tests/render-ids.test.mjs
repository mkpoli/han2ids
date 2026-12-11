import test from 'node:test';
import assert from 'node:assert/strict';

import { tokenizeWithPaths, computeScopes, isCustomToken } from '../static/render-ids.js';

test('tokenizeWithPaths assigns preorder tree paths for nested IDS', () => {
  const tokens = tokenizeWithPaths('⿰𠤕⿱龴疋');
  assert.deepEqual(
    tokens.map(t => [t.text, t.path, t.operator, t.custom]),
    [
      ['⿰', [], true, false],
      ['𠤕', [0], false, false],
      ['⿱', [1], true, false],
      ['龴', [1, 0], false, false],
      ['疋', [1, 1], false, false],
    ],
  );
});

test('tokenizeWithPaths marks unencoded and parameterized tokens cleanly', () => {
  const tokens = tokenizeWithPaths('⿻[1:]#(一丨){53}');
  assert.deepEqual(
    tokens.map(t => [t.text, t.path, t.operator, t.custom]),
    [
      ['⿻[1:]', [], true, false],
      ['#(一丨)', [0], false, true],
      ['{53}', [1], false, true],
    ],
  );
  assert.equal(isCustomToken('&CDP-8964;'), true);
  assert.equal(isCustomToken('日'), false);
});

test('computeScopes assigns inner operator to lane 0 and outer operator to lane 1', () => {
  const tokens = tokenizeWithPaths('⿰𠤕⿱龴疋');
  const bounds = tokens.map((_, i) => ({ left: i * 24, right: (i + 1) * 24, inkLeft: 2 }));
  const scopes = computeScopes(tokens, bounds);
  assert.equal(scopes.length, 2);

  const outer = scopes.find(s => s.path.length === 0);
  const inner = scopes.find(s => s.path.join('.') === '1');
  assert.ok(outer && inner);
  assert.equal(inner.lane, 0);
  assert.equal(outer.lane, 1);
  assert.equal(inner.segments.length, 2);
  assert.equal(outer.segments.length, 2);
  // Outer second segment spans the entire inner subtree (box 2..4).
  assert.equal(outer.segments[1].d, 'M 50.5 10 H 117.5');
});
