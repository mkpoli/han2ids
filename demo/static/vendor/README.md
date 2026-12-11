# Vendored bundles

## `ids-lookup.js`

The encoded-character lookup of the IDS Workshop and its Rare Character Compendium client.

- Source: [mkpoli/ids-input](https://github.com/mkpoli/ids-input) at commit
  `60c576e4c0a06b6015da042917e7f890805f33c8` (2026-12-11), which includes the structural
  reassociation of [#1169](https://github.com/mkpoli/ids-input/pull/1169) and
  [#1170](https://github.com/mkpoli/ids-input/pull/1170).
- Exports: `babelStoneAdapter`, `mergeIdsTables`, `parseIdsTable` from `src/adapter/babelstone.js`;
  `matchRcc`, `rccCode`, `rccUrl` from `demo/lib/rcc.js`.
- Built from an entry file that re-exports those names, kept outside the ids-input checkout:
  `bun build entry.js --minify --format esm --target browser --outfile ids-lookup.js`.
- Licence: MIT, Copyright (c) 2026 mkpoli.
- SHA-256: `d218109509b12bff076302f9dd524fc7d75bc0190d99e9373073c203b8b853ab`.
