# Terms

The code is MIT.

The model reads glyph images rendered from these fonts:

- Noto Serif CJK JP, © 2017–2024 Adobe, SIL Open Font License 1.1.
- IPAmj Mincho Ver.006.01, IPA Font License v1.0; the licence is in
  `LICENSES/IPA-Font-License.txt`. IPAmj明朝 is a registered trademark of IPA.
- Jigmo 2025-09-12, Koichi Kamichi, CC0 1.0.

The benchmark's style track also uses Noto Sans CJK JP and Shippori Mincho B1 ExtraBold.
Shippori Mincho is © 2021 The Shippori Mincho Project Authors, SIL Open Font License 1.1;
see the [font's license](https://github.com/fontdasu/ShipporiMincho/blob/master/OFL.txt).
The GenWan Serif track renders 源雲明體 2.100 TW by ButTaiwan, derived from Source Han Serif
(© 2014–2019 Adobe), SIL Open Font License 1.1;
see the [font repository](https://github.com/ButTaiwan/genwan-font).
The benchmark bundles contain rendered images, not font programs.

The v1 labels are BabelStone IDS by Andrew West, public domain. `data/babelstone-ids.tsv.gz` is a
compiled copy of that file.

The demo's character lookup, the BabelStone reranking table and the benchmark's
`benchmark/zitools-lv1.tsv` use Yi Bai's IDS dataset,
MIT, Copyright (c) 2021 Yi Bai. See `LICENSES/yi-bai-ids-MIT.txt`. `demo/static/data/README.md` lists the tables and their hashes.

The v0.6 weights, the LoRA adapters and all weights from v0.9 are also trained on glyph images from the HNG basic dataset
(漢字字体規範史データセット, <https://github.com/chise/hng-basic-data>), CC BY-SA 4.0 or GPL-2.0-or-later,
and the weights from v0.10 on handwriting drawn from the stroke medians in MakeMeAHanzi's `graphics.txt`
(<https://github.com/skishore/makemeahanzi>), derived from Arphic PL KaitiM GB and Arphic PL UKai
under the Arphic Public License. The labels include Yi Bai's IDS dataset from v0.8-superset.

The benchmark evaluator's assigned-character ranges are derived from Unicode 17.0.0
`UnicodeData.txt`, © 1991–2026 Unicode, Inc., under the Unicode License v3; see
`LICENSES/Unicode-License-v3.txt`.

The variant matcher reads `IVD_Sequences.txt` of the Unicode Ideographic Variation Database and
`StandardizedVariants.txt` of the Unicode Character Database, © Unicode, Inc., under the Unicode
License v3. Neither file is bundled; `docs/variant-match.md` gives their editions and hashes.

The model weights are derived from renders of the fonts above. Check the font terms before
redistributing weights or generated data.
