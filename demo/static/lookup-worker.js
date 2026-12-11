import { TABLES, createLookup } from './lookup-core.js';

async function tableText(file) {
  const response = await fetch(new URL(`./data/${file}`, import.meta.url));
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  const bytes = new Uint8Array(await response.arrayBuffer());
  // A server that declares the gzip encoding has already inflated the body.
  if (bytes[0] !== 0x1f || bytes[1] !== 0x8b) return new TextDecoder().decode(bytes);
  const inflated = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
  return new Response(inflated).text();
}

const lookup = createLookup({
  loadVendor: () => import('./vendor/ids-lookup.js'),
  loadTables: () => Promise.all(TABLES.map(async ([file, source]) => [await tableText(file), source])),
});

self.onmessage = async event => {
  const { requestId, sequences, rcc } = event.data || {};
  try {
    self.postMessage({ requestId, result: await lookup(sequences, { rcc }) });
  } catch (error) {
    self.postMessage({ requestId, error: String(error?.message ?? error) });
  }
};
