# Glyph face

`han2ids-glyphs.woff2` draws the sequence text, including components outside the BMP that the
reader's installed fonts often miss.

- Source: [Jigmo](https://kamichikoichi.github.io/jigmo/) 2025-09-12 by Koichi Kamichi, CC0 1.0.
  The three volumes (`Jigmo.ttf`, `Jigmo2.ttf`, `Jigmo3.ttf`) were subset to their own characters
  first and merged, then subset to the checkpoint's 10,419 output characters, including the IDS
  operators. Every output character is covered.
- Licence: CC0 1.0; the text is in `LICENSES/Jigmo-CC0.txt` in the repository root.
- SHA-256: `0db70518dc987678b74e224498c628188366fa29c23bb89d541ca4e70361406c`.
- Size: 1.8 MB.

The subset was made with `fontTools.merge.Merger` and `pyftsubset --flavor=woff2`, with layout
features and hinting dropped. The UI keeps the system sans face; only readings use this file.

## Printed forms

`han2ids-forms.woff2` draws 鄕 with its variation selectors U+E0101 and U+E0102, which the merged
face above does not carry. The stylesheet lists it first, limited to U+9115 and the selectors.

- Source: `Jigmo.ttf` from the same Jigmo release, CC0 1.0.
- Made with `pyftsubset Jigmo.ttf --unicodes=U+9115,U+E0101,U+E0102 --flavor=woff2 --no-hinting --layout-features=''`.
- SHA-256: `bba4a179586b8b5d14248625f1c8f5d274bd97bf836a44d1f32e70844f74cc9d`.
- Size: 1.3 kB.

## IDS operators, strokes, and parts

Four small subsets provide the `IDS Operators`, `IDS Strokes`, and `IDS Parts` families so operators, CJK strokes, radicals, and supplementary-plane components render consistently with IDS Workshop across platforms:

- `NotoSansCJKjp-ids-operators.woff2` (2.0 kB, U+2FF0–U+2FFB, SIL OFL 1.1, SHA-256 `d2b33d199ce5ad6edbf8b9f1ab11e719cb306a8d63ac5f07fddb5fde70cf2890`).
- `Jigmo-ids-operators.woff2` (1.6 kB, U+2FFC–U+2FFF, CC0 1.0, SHA-256 `6d0b56a57d435cfc59c1dda56cbeb123ec081f0b586898bfe5b2c0d31399ef50`).
- `NotoSansCJKjp-ids-strokes.woff2` (3.4 kB, U+2B1A, U+31C0–U+31E3, SIL OFL 1.1, SHA-256 `e3ea312d1d245659c453e4956ee56168b9da7733819e2f346307a20997749dfa`).
- `Plangothic-ids-parts.woff2` (434 kB, U+2E80–U+2EFF, U+31E4–U+31EF, U+20000–U+3FFFF, SIL OFL 1.1, SHA-256 `d9b29a6c0e8ab9b2df2d502619ba5716a1bdf9996d61eabfa445425fefc515a1`).
- `Plangothic-ids-project.woff2` (4.7 kB, U+3136B, U+33473 `𳑳`, SIL OFL 1.1).
