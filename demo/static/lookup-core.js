// The encoded characters and Rare Character Compendium records a description names.

/** The description tables, merged in this order: [file, source]. */
export const TABLES = [
  ['babelstone-ids.tsv.gz', 'babelstone'],
  ['yi-bai-ids.tsv.gz', 'zitools'],
  ['ids-project.tsv.gz', 'project'],
];

const MAX_CHARACTERS = 6;

/** U+XXXX for every code point of `text`. */
export function codePointLabel(text) {
  return [...text].map(char => `U+${char.codePointAt(0).toString(16).toUpperCase().padStart(4, '0')}`).join(' ');
}

function distinct(sequences) {
  return [...new Set(sequences.map(text => (text ?? '').trim()).filter(Boolean))];
}

/**
 * @param {{ loadVendor: () => Promise<any>, loadTables: () => Promise<[string, string][]>, fetch?: typeof fetch }} deps
 *   `loadTables` resolves to [text, source] pairs in merge order.
 */
export function createLookup({ loadVendor, loadTables, fetch: fetcher }) {
  let ready = null;
  const encodedCache = new Map();

  function load() {
    ready ??= Promise.all([loadVendor(), loadTables()]).then(([vendor, texts]) => {
      let table = null;
      for (const [text, source] of texts) {
        const parsed = vendor.parseIdsTable(text, source);
        table = table ? vendor.mergeIdsTables(table, parsed) : parsed;
      }
      return { vendor, adapter: vendor.babelStoneAdapter({ table }) };
    }).catch(error => {
      ready = null;
      throw error;
    });
    return ready;
  }

  async function encoded(adapter, sequence) {
    if ([...sequence].length === 1) return /\p{Ideographic}/u.test(sequence) ? [sequence] : [];
    if (!encodedCache.has(sequence)) {
      const found = await adapter.encoded(sequence).catch(() => []);
      encodedCache.set(sequence, found.filter(char => char !== sequence).slice(0, MAX_CHARACTERS));
    }
    return encodedCache.get(sequence);
  }

  /**
   * Resolve the spellings of one reading, in order of preference. The compendium is asked only
   * when no spelling names an encoded character and `rcc` is set.
   * @param {string[]} sequences
   * @param {{ rcc?: boolean }} [options]
   * @returns {Promise<{ characters: string[], records: { id: number, code: string }[] }>}
   */
  return async function lookup(sequences, { rcc = false } = {}) {
    const spellings = distinct(sequences);
    if (!spellings.length) return { characters: [], records: [] };
    const { vendor, adapter } = await load();
    for (const sequence of spellings) {
      const characters = await encoded(adapter, sequence);
      if (characters.length) return { characters, records: [] };
    }
    if (rcc) {
      for (const sequence of spellings) {
        const matches = await vendor.matchRcc(sequence, fetcher ? { fetch: fetcher } : {});
        if (matches.length) return { characters: [], records: matches.map(({ id }) => ({ id, code: vendor.rccCode(id) })) };
      }
    }
    return { characters: [], records: [] };
  };
}
