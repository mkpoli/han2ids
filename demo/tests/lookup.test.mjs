import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import { gunzipSync } from 'node:zlib';
import { TABLES, codePointLabel, createLookup } from '../static/lookup-core.js';

const data = file => new URL(`../static/data/${file}`, import.meta.url);

function shippedLookup(fetcher) {
  return createLookup({
    loadVendor: () => import('../static/vendor/ids-lookup.js'),
    loadTables: () => Promise.all(TABLES.map(async ([file, source]) => [gunzipSync(await readFile(data(file))).toString('utf8'), source])),
    fetch: fetcher,
  });
}

const noNetwork = async () => { throw new Error('unexpected request'); };

test('code point labels cover the supplementary planes', () => {
  assert.equal(codePointLabel('術'), 'U+8853');
  assert.equal(codePointLabel('𰻞'), 'U+30EDE');
});

test('a description resolves to its encoded character', async () => {
  const lookup = shippedLookup(noNetwork);
  assert.deepEqual((await lookup(['⿲彳朮亍'])).characters, ['術']);
  assert.deepEqual((await lookup(['⿰⿱匕矢⿱龴疋'])).characters, ['疑']);
  assert.deepEqual((await lookup(['川'])).characters, ['川']);
});

test('zi.tools spellings and regrouped descriptions resolve', async () => {
  const lookup = shippedLookup(noNetwork);
  assert.deepEqual((await lookup(['⿴行韋'])).characters, ['衛']);
  assert.deepEqual((await lookup(['⿸尼日'])).characters, ['㞓']);
  assert.deepEqual((await lookup(['⿰吕吕'])).characters, ['㗊']);
});

test('the unified spelling is tried after the reading itself', async () => {
  const lookup = shippedLookup(noNetwork);
  assert.deepEqual((await lookup(['⿰火氷', '⿲彳圭亍'])).characters, ['街']);
});

test('an unencoded description asks the compendium only on request', async () => {
  const asked = [];
  const lookup = shippedLookup(async url => {
    asked.push(String(url));
    return new Response(JSON.stringify([{ id: 2097 }, { id: 16 }]), { headers: { 'content-type': 'application/json' } });
  });
  assert.deepEqual(await lookup(['⿰火氷']), { characters: [], records: [] });
  assert.equal(asked.length, 0);
  assert.deepEqual(await lookup(['⿰火氷'], { rcc: true }), {
    characters: [],
    records: [{ id: 16, code: 'R+0010' }, { id: 2097, code: 'R+0831' }],
  });
  assert.equal(asked.length, 1);
  assert.ok(asked[0].startsWith('https://rare.glyphatlas.org/api/match?ids='));
});
