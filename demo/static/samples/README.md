# Samples

| File | Contents | Source |
| --- | --- | --- |
| `sample-yi.png` | 疑, 256 × 256 | Added with the demo page in commit `8868bbd`; its face is not recorded. |
| `sheet-grid.png` | 明 曼 / 川 二, 448 × 448 | `demo/make_samples.py`, IPAmj Mincho Ver.006.01. |
| `sheet-row.png` | 疑 明 謝 鬱, 864 × 240 | `demo/make_samples.py`, IPAmj Mincho Ver.006.01. |
| `glyph-chuan.png` | 川, 240 × 240 | `demo/make_samples.py`, IPAmj Mincho Ver.006.01. |
| `glyph-ge.png` | 葛, 240 × 240 | `demo/make_samples.py`, IPAmj Mincho Ver.006.01. |
| `glyph-yu.png` | 鬱, 240 × 240 | `demo/make_samples.py`, IPAmj Mincho Ver.006.01. |
| `glyph-zhao-scan.png` | 照 (simulated scan), 240 × 240 | `demo/make_samples.py`, IPAmj Mincho Ver.006.01 with 52 px downscale, blur, paper tone, and grain. |
| `glyph-sans.png` | 漢 (sans-serif), 240 × 240 | `demo/make_samples.py`, Noto Sans CJK Regular. |
| `glyph-kai.png` | 道 (kai script), 240 × 240 | `demo/make_samples.py`, KaiTi. |
| `glyph-extb.png` | 𪚥 (CJK Ext-B), 240 × 240 | `demo/make_samples.py`, Jigmo2. |
| `glyph-inverted.png` | 龍 (white-on-dark), 240 × 240 | `demo/make_samples.py`, inverted IPAmj Mincho on dark charcoal ground. |
| `glyph-handwriting.png` | 客 (handwritten), 224 × 224 | Brush-pen stroke render from MakeMeAHanzi medians (`bench-v2/handwriting/hw-00005.png`). |
| `glyph-woodblock.png` | 勅 (woodblock), 224 × 224 | Real historical woodblock crop (`v0.6-corpus/historical/val/hist-val-000000.png`). |
| `unseen-novel-fire-ice.png` | ⿰火氷 (unseen non-Unicode), 240 × 240 | Composed with `han-compose` serif strokes (absent from Unicode and training). |
| `unseen-novel-rain-dragon.png` | ⿱雨龍 (unseen non-Unicode), 240 × 240 | Composed with `han-compose` serif strokes (absent from Unicode and training). |
| `unseen-biang.png` | 𰻞 (CJK Ext-G, U+30EDE), 240 × 240 | Jigmo3 (CC0 1.0), unseen in training vocabulary. |
| `unseen-taito.png` | 𱍐 (CJK Ext-G, U+31350), 240 × 240 | Jigmo3 (CC0 1.0), unseen in training vocabulary. |
| `unseen-exth.png` | 𱠀 (CJK Ext-H, U+31800), 240 × 240 | Jigmo3 (CC0 1.0), unseen in training vocabulary. |
| `hist-ming-1901.png` | 行 (1901 print crop), 51 × 52 | Glyph Atlas `c1g0025`, *東参名勝案内* (1901), PDM-1.0. |
| `hist-running-1798.png` | 海 (1798 running hand), 100 × 98 | Glyph Atlas `3vg009y`, *蝦夷草紙* (1798), PDM-1.0. |
| `sheet-historical.png` | Historical multi-glyph contact sheet, 768 × 512 | Benchmark contact sheet (`build/bench-v2/evidence-crops-1000/contact-sheet.png`). |

The sheets carry the four structures the cut has to survive: a left-right pair whose halves are
separate shapes (明), stacked tiers (曼), repeated separate strokes (川) and a short wide glyph
whose ink fills a tenth of its cell (二).

- Font: [IPAmj Mincho](https://moji.or.jp/mojikiban/font/) Ver.006.01, Information-technology
  Promotion Agency, Japan. Fetched and checksummed by `scripts/fetch_fonts.py`; the same face the
  reader is trained on.
- Licence: IPA Font License Agreement v1.0. It places no condition on printed matter or digital
  documents produced with the font, which is what these renders are.

```sh
uv run python demo/make_samples.py --font cache/fonts/ipamj/ipamjm.ttf
```
