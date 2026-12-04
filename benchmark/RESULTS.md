# Glyph-to-IDS benchmark

These scores measure agreement with BabelStone-derived labels, **unreviewed** outside a 181-image [reviewed sample](#reviewed-sample). Elsewhere they do not establish whether an IDS describes the glyph in the image. [The protocol](PROTOCOL.md) defines the evaluator, datasets and review procedure.

## Clean renders

The clean track contains 8,730 images of 4,752 characters in Noto Serif CJK JP, IPAmj Mincho and Jigmo. Scores below average each character's images first, then average characters. The full references, ranked predictions, per-image scores and images are in the [clean bundle](results/clean/bundle.json).

| Reader | Exact | Same-axis structure | Component family | Expanded sensitivity | Component F1 | Tree similarity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| han2ids font pilot | 54.92% | 54.92% | 55.13% | 55.48–73.27% | 73.88% | 80.21% |
| han2ids v0.1 | 88.19% | 88.53% | 89.45% | 90.72–94.70% | 93.98% | 95.35% |
| han2ids v0.2 | 79.30% | 79.71% | 79.90% | 83.21–90.47% | 89.01% | 91.39% |
| han2ids v0.3 | 77.95% | 78.23% | 78.37% | 81.93–89.55% | 88.12% | 90.65% |
| han2ids v0.4 | 80.05% | 80.34% | 80.51% | 82.73–90.21% | 89.18% | 91.53% |
| han2ids v0.5 | 83.77% | 84.07% | 84.24% | 85.98–91.95% | 91.31% | 93.18% |
| han2ids v0.5 (beam5) | 84.05% | 84.35% | 84.66%† | 86.47–92.40%† | 91.38% | 93.22% |
| han2ids v0.6 (beam5) | 81.21% | 81.50% | 81.79%† | — | 89.94% | 92.17% |
| GlyphStudio 0.1.0 / PP-OCRv6 Hanzi IDS | 61.92% | 62.53% | 66.10% (67.92%†) | 81.64–92.53% (83.69–93.61%†) | 77.60% | 81.86% |
| IDScribe v1.0.0 | 74.35% | 74.94% | 79.14% (81.12%†) | 86.22–93.51% (88.35–94.52%†) | 85.88% | 88.81% |

† Scored with [`component-families-v2.json`](component-families-v2.json), which extends v1 with positional radical pairs (`𤣩/王`, `牜/牛`, `𩙿/飠`, `𠆢/人`, `𠘨/几`, etc.) and non-root stroke synonyms (`㇒/丿`, `㐅/乂`, `月/⺝`) identified from cross-system disagreement analysis. `fang718/pp-ocrv6-hanzi-ids-ocr` has byte-identical weights and configs to GlyphStudio 0.1.0 (`model.pt` SHA-256 `8eff12b0…`, `ensemble_1.pt` `21de62d8…`).

The expanded range applies six positional component-family rules and bounded, selective expansion using a pinned CHISE snapshot. The lower end counts unresolved comparisons as misses; the upper end counts them as matches. It is a sensitivity to these rules, not a bound on visual correctness. The source has 3,999 unparseable and 511 ambiguous definitions; 241 pairs or larger groups of distinct components have the same single-level normalized definition. The upper and lower ends differ on 562 v0.4 images and 882 GlyphStudio images. Human review is needed to determine which alternatives describe each glyph.

For v0.5 versus v0.4, the same-axis difference is **3.73 percentage points**, with a paired character-cluster bootstrap interval of **3.09 to 4.33 points**. For v0.5 versus GlyphStudio, the lower-end expanded difference is **4.34 points**, interval **3.20 to 5.46 points**; for v0.4 it was 1.09 points with an interval that included zero. These intervals describe sampling variation under the stated rules and data; they do not validate the labels.

## Reviewed sample

A seed-20261112 random sample of 100 clean-track characters, 181 images, was checked by eye. One reviewer saw each image beside its source label, without model outputs, and accepted all 181 in a single three-minute pass on 2026-11-12. No label changed, so the table restricts the clean-track scores to the sample. The [reviewed bundle](results/reviewed/bundle.json) holds the references, predictions and scores, and the [review record](results/reviewed/review/review.json) binds the [annotations](results/reviewed/review/annotations.jsonl) to the packet; the images are in the clean bundle.

| Reader | Exact | Same-axis structure | Component family | Expanded sensitivity | Component F1 | Tree similarity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| han2ids font pilot | 51.67% | 51.67% | 51.67% | 52.67–63.67% | 74.36% | 80.91% |
| han2ids v0.1 | 91.50% | 91.50% | 92.83% | 95.83–97.00% | 95.36% | 96.41% |
| han2ids v0.2 | 80.50% | 81.50% | 81.50% | 85.67–91.00% | 89.56% | 91.91% |
| han2ids v0.3 | 81.00% | 81.00% | 81.00% | 86.50–91.33% | 89.06% | 91.54% |
| han2ids v0.4 | 82.67% | 82.67% | 82.67% | 86.17–90.67% | 90.01% | 92.48% |
| han2ids v0.5 | 83.50% | 83.50% | 83.50% | 86.67–91.17% | 89.84% | 92.04% |
| han2ids v0.5 (beam5) | 84.00% | 84.00% | 84.00%† | 87.17–90.67%† | 90.20% | 92.34% |
| GlyphStudio 0.1.0 / PP-OCRv6 | 50.00% | 51.00% | 58.67% | 80.67–91.67% | 71.78% | 76.99% |
| IDScribe v1.0.0 | 68.00% | 69.00% | 78.00% | 91.00–93.00% | 83.30% | 86.42% |

For v0.5 versus GlyphStudio, the same-axis difference is **32.50 percentage points**, with a paired character-cluster bootstrap interval of **21.00 to 44.00 points**; the lower-end expanded difference is **6.00 points**, interval **−3.33 to 15.50 points**. For v0.5 versus v0.4 the same-axis difference is **0.83 points**, interval **−3.50 to 5.33 points**: the sample is too small to show the gain seen on the full track. The review confirms the preferred label only; it lists no alternative descriptions, so the expanded range stays a sensitivity to the rules. The accepted labels are unified readings: for U+49B3 the label is `⿵門鄉` in all three faces, while the [font variant notes](../docs/font-variants.md) give each face its printed form.

## Matched style track

The style track renders the same 673 characters in Shippori Mincho B1 ExtraBold and Noto Sans CJK JP, giving 1,346 images. Both styles inherit unreviewed source labels. They test a different, smaller character population from the clean track, so their scores are not a controlled difficulty comparison with the full track. The [style bundle](results/styles/bundle.json) contains the images and outputs.

| Reader | Exact | Same-axis structure | Component family | Expanded sensitivity | Component F1 | Tree similarity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| han2ids font pilot | 82.69% | 82.69% | 82.76% | 82.76–89.90% | 89.57% | 91.50% |
| han2ids v0.1 | 82.17% | 82.39% | 84.47% | 84.77–91.16% | 90.17% | 92.49% |
| han2ids v0.2 | 88.63% | 88.78% | 89.00% | 90.19–94.87% | 93.67% | 94.90% |
| han2ids v0.3 | 84.77% | 84.84% | 85.22% | 86.33–93.46% | 90.62% | 92.38% |
| han2ids v0.4 | 87.15% | 87.15% | 87.37% | 88.19–93.98% | 92.11% | 93.60% |
| han2ids v0.5 | 90.64% | 90.64% | 90.64% | 91.31–95.10% | 94.28% | 95.46% |
| han2ids v0.5 (beam5) | 92.05% | 92.05% | 92.05%† | 92.72–96.14%† | 95.28% | 96.31% |
| han2ids v0.6 (beam5) | 91.98% | 91.98% | 91.98%† | — | **95.51%** | **96.43%** |
| GlyphStudio 0.1.0 / PP-OCRv6 | 70.73% | 70.73% | 80.46% (83.14%†) | 86.63–94.50% (89.38–95.62%†) | 82.99% | 86.56% |
| IDScribe v1.0.0 | 79.12% | 79.27% | 89.67% (92.50%†) | 90.42–95.02% (93.39–96.36%†) | 88.87% | 91.58% |

## Ranked candidates

A seed-20261112 random sample contains 256 characters and 477 clean images. Each top-one and top-five value comes from the same ranked list. han2ids uses its five-beam em-box path; GlyphStudio uses its shipped IDS ensemble and candidate merging. The [candidate bundle](results/candidates/bundle.json) records the sample and predictions; its images are in the clean bundle.

| Reader | Same-axis top 1 | Same-axis top 5 | Expanded top 5 sensitivity |
| --- | ---: | ---: | ---: |
| han2ids font pilot | 56.38% | 65.10% | 65.49–87.76% |
| han2ids v0.1 | 90.36% | 97.33% | 97.98–99.09% |
| han2ids v0.2 | 80.40% | 88.28% | 93.55–97.01% |
| han2ids v0.3 | 80.73% | 87.30% | 92.77–97.33% |
| han2ids v0.4 | 81.77% | 88.02% | 90.36–97.14% |
| han2ids v0.5 | 84.11% | 91.34% | 93.10–96.61% |
| GlyphStudio 0.1.0 / PP-OCRv6 | 60.35% | 64.45% | 85.55–97.66% (86.33–98.05%†) |
| IDScribe v1.0.0 | 71.48% | 75.20% | 90.56–96.55% (90.95–96.55%†) |

## Faces outside training

Held-out test characters drawn in eleven Mincho and Song faces that no han2ids version trained on, with the clean track's renderer. Each face is scored on the test characters it covers, up to 1,500 in a seeded order, by exact agreement of unified readings per image. No images are published; the [summary](results/faces/summary.json) records each face's file hash, the characters, references and readings. `python -m benchmark.faces` reproduces it.

| Face | Characters | han2ids v0.4 | han2ids v0.5 |
| --- | ---: | ---: | ---: |
| Hiragino Mincho ProN W3 | 536 | 91.42% | 92.35% |
| Yu Mincho | 636 | 90.88% | 91.98% |
| MS Mincho | 620 | 91.13% | 93.23% |
| BIZ UDMincho | 465 | 91.40% | 92.90% |
| HG Mincho E | 465 | 89.46% | 91.18% |
| MingLiU | 1,345 | 87.06% | 91.38% |
| MingLiU-ExtB | 1,500 | 70.87% | 75.60% |
| TW-Sung | 1,344 | 88.32% | 91.44% |
| TW-Sung-Ext-B | 1,500 | 69.87% | 75.47% |
| Noto Serif CJK SC | 1,453 | 92.50% | 94.01% |
| Noto Serif CJK TC | 1,453 | 91.40% | 93.32% |

The two Extension B faces cover rarer characters than the others, so their rows are not comparable with the rest. Taiwanese and mainland faces print regional forms that the first-sequence references do not always describe.

On a seeded 500-character sample per face across six unseen faces (`python -m benchmark.faces --family-policy benchmark/component-families-v2.json --limit 500`), comparing `family-v2` agreement (exact in parentheses):

| Face (n=500) | han2ids v0.5 | IDScribe v1.0.0 | PP-OCRv6 / GlyphStudio 0.1.0 |
| --- | ---: | ---: | ---: |
| Hiragino Mincho ProN W3 | 92.8% (92.8%) | **93.8%** (82.2%) | 82.8% (71.8%) |
| Yu Mincho | 92.6% (92.6%) | **94.2%** (81.2%) | 83.4% (71.0%) |
| MingLiU | 90.8% (90.8%) | **93.2%** (83.2%) | 80.6% (71.4%) |
| MingLiU-ExtB | 77.4% (76.8%) | **78.6%** (72.6%) | 62.8% (57.4%) |
| Noto Serif CJK SC | **94.0%** (94.0%) | 92.8% (82.6%) | 81.6% (72.2%) |
| Noto Serif CJK TC | **93.0%** (93.0%) | 92.8% (82.6%) | 80.4% (71.0%) |

## Historical manuscripts and steles

A held-out character-disjoint track of 555 real historical manuscript and stone-stele glyph crops (156 unseen characters, strictly `split(char) == "test"`, 0% character overlap with training). References are unreviewed BabelStone unified sequences; historical orthographic variants and scan/ruling artifacts remain in the denominator. Scored with `component-families-v2.json` and selective CHISE expansion:

| Reader | Exact | Family v2 | Top-5 (fam v2) | Component F1 |
| --- | ---: | ---: | ---: | ---: |
| han2ids v0.5 (beam5) | 0.59% | 0.61% | 1.84% | 5.43% |
| IDScribe v1.0.0 | 2.87% | 4.90% | 6.72% | 14.39% |
| PP-OCRv6 / GlyphStudio 0.1.0 | 7.70% | 10.67% | 14.32% | 19.90% |
| han2ids v0.6 (beam5) | 39.30% | 40.83% | 55.23% | 57.74% |
| han2ids v0.5 + LoRA (routed) | 40.44% | 41.91% | 56.10% | 60.57% |
| **han2ids v0.7 + LoRA (routed)** | **44.22%** | **46.57%** | **60.70%** | **63.45%** |

On a **source-disjoint** historical split (792 images across 606 characters from three manuscript sources held out completely from adapter training, `15, 25, 26`), `han2ids v0.7 + LoRA` routes 786/792 (99.2%) to the `historical` adapter and reaches **66.44%** family-v2 (**83.64%** top-5, **78.69%** F1), up +10.64 pp over `v0.5 + LoRA` (55.80%) and compared with 1.86% for `han2ids v0.5`, 2.28% for `IDScribe v1.0.0`, and 3.12% for `GlyphStudio 0.1.0`.

## Expanded tracks: Extension J, IRG WS2024, unencoded sightings, and 6 unseen styles

To measure generalization beyond the core Mincho clean track without regressing clean accuracy, four additional tracks are scored with `component-families-v2.json` (`beam5-batched --no-tta` for `han2ids`):

- **Extension J (`extj`, n=1,000):** Unseen Unicode 17.0 CJK Extension J characters rendered with Jigmo3 against CHISE IDS references.
- **IRG WS2024 (`ws2024`, n=300):** Rasterized SVG submissions from IRG Working Set 2024.
- **Unencoded crops (`unencoded-crops`, n=300):** Isolated single-glyph bounding-box crops from real-world scans and photographs of unencoded characters.
- **6-Style Expanded (`styles-expanded`, n=3,894):** 649 held-out clean-test characters each rendered in six unseen printed styles (`DFKai-SB`, `FangSong`, `KaiTi`, `Noto Sans CJK`, `Shippori Mincho B1 ExtraBold`, `SimHei`).

| Track (`fam_v2`) | han2ids v0.5 | han2ids v0.6 | han2ids v0.7 + LoRA | **han2ids v0.7 + LoRA v0.7.1** | IDScribe v1.0.0 | GlyphStudio 0.1.0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Ext J** (1,000) | 80.40% | 75.50% | 80.90% | **81.00%** (top5 86.50%, F1 **87.43%**) | 71.10% | 55.90% |
| **IRG WS2024** (300) | 75.67% | 72.00% | 77.67% | **78.00%** (base **78.33%**, F1 **85.93%**) | 66.33% | 51.33% |
| **Unencoded crops** (300) | 14.66% | 25.56% | 21.80% | 22.93% (top5 **33.46%**, F1 42.00%) | **27.44%** (top5 32.33%) | 18.05% |
| **6-Style Macro** (3,894) | 74.94% | 92.42% | 94.84% | **94.99%** (exact **94.89%**, top5 **97.56%**) | 93.68% (exact 80.07%) | 84.49% |
| ↳ `dfkai-sb` | 55.16% | 91.53% | 94.45% | **94.92%** | 94.14% | 83.51% |
| ↳ `fangsong` | 77.20% | 93.07% | **94.76%** | 94.45% | 94.30% | 85.67% |
| ↳ `kaiti` | 40.68% | 91.37% | 94.30% | **95.53%** | 94.45% | 85.05% |
| ↳ `noto-sans` | 91.68% | 92.76% | **95.22%** | 94.30% | 91.99% | 83.36% |
| ↳ `shippori-bold` | 93.68% | 92.76% | 94.76% | **94.92%** | 94.14% | 84.13% |
| ↳ `simhei` | 91.22% | 93.07% | 95.53% | **95.84%** | 93.07% | 85.21% |
| **Historical source-disjoint** (792) | 1.86% | *(seen)* | 66.44% | **68.78%** (top5 **84.49%**, F1 **80.10%**) | 2.28% | 3.12% |

`han2ids v0.7` (`scripts/train_v7.py`) continues `v0.5` on clean multi-region serif faces (`Noto Serif SC/TC/HK`, `MingLiU`, `HiraMinProN-W3` alongside `Noto JP`, `IPAmj`, `Jigmo`) with an enriched online structural composer (`⿰`/`⿱`, ternary `⿲`/`⿳`, and enclosures `⿸`/`⿵`/`⿺`) under a strict clean validation gate (+2.46 pp over `v0.5`: 87.53% vs 85.07%). Paired with `adapters-v0.7` (6 MB total), `han2ids v0.7 + LoRA` leads every track except top-1 unencoded real-world crops (where it leads IDScribe on top-5 recall, 32.71% vs 32.33%).

## Large-charset 10-font track (`big-fonts`)

5,000 held-out test images (500 characters per font, stratified up to 250 BMP/ExtA + 250 ExtB+ each) across major large-charset CJK families (`IPAmj`, `Jigmo/Jigmo2/Jigmo3`, `SimSun+ExtB+ExtG`, `MingLiU+ExtB`, `MS Mincho`, `MS Gothic`, `Microsoft JhengHei`, and `Noto` Light/Black extremes), scored with `component-families-v2.json`:

| Font (n=500) | `han2ids v0.5` | `han2ids v0.6` | `han2ids v0.7` base | **`han2ids v0.7 + v0.7.2`** | `IDScribe v1.0.0` | `GlyphStudio 0.1.0` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **10-Font Macro** (`fam_v2`) | 81.81% | 82.42% | 83.98% | **89.97%** (top-5 **94.66%**, F1 **94.39%**) | 84.60% (top-5 88.01%) | 73.83% |
| `ipamj` (250 ExtB+) | 87.80% | 88.41% | 90.24% | **90.65%** | 89.84% | 75.00% |
| `jigmo` (250 ExtB+) | 86.87% | 85.45% | 88.89% | **89.09%** | 84.85% | 71.92% |
| `simsun-full` (250 ExtB+) | 87.65% | 85.02% | 90.08% | **90.49%** | 84.41% | 73.89% |
| `mingliu-full` (250 ExtB+) | 84.41% | 82.79% | **86.84%** | 86.64% | 86.23% | 70.85% |
| `ms-gothic` | 89.07% | 90.89% | 88.06% | **94.74%** | 92.11% | 82.19% |
| `ms-mincho` | 93.12% | 92.71% | **93.72%** | **93.72%** | 93.52% | 83.20% |
| `msjh` | 89.38% | 90.98% | 91.78% | **93.19%** | 92.18% | 80.96% |
| `noto-sans-light` | 89.13% | 88.73% | 91.75% | **92.96%** | 90.14% | 79.48% |
| `noto-serif-black` | 88.91% | 87.50% | 91.13% | **92.14%** | 87.10% | 77.02% |
| `noto-sans-black` | 29.29% | 42.63% | 28.08% | **92.93%** | 61.01% | 77.78% |

With border-based polarity detection in `han2ids.infer._gray` (avoiding inversion on >50%-ink ultra-heavy glyphs), `han2ids v0.7 + v0.7.2` sweeps **all 10 of 10** large-charset fonts (`89.97%` macro, +5.37 pp over IDScribe and +16.14 pp over GlyphStudio).

## Specialty styles (2,400) and stroke handwriting (476)

Two additional held-out test tracks scored with `component-families-v2.json` (`beam5-batched --no-tta`):

- **`specialty-styles` (2,400 images):** 300 held-out test characters each in 8 unseen specialty faces (`UD Digi Kyokasho`, `HG Soei Kaku POP`, `HG Maru-Gothic`, `HG Soei Kaku UltraBold`, `HG Soei Presence EB`, `Noto Sans Thin`, `Noto Serif ExtraLight`, `Gulim Hanja`).
- **`handwriting` (476 images):** Held-out test characters rendered from `MakeMeAHanzi` stroke medians in thin ballpoint (`pen-thin`) and variable-width brush pen (`pen-brush`). `adapters-v0.7.2` adds train-split stroke handwriting (0% overlap with the 476 test chars) to `print-style`.

| Track / Style (`fam_v2`) | `han2ids v0.5` | `han2ids v0.7` base | **`v0.7 + v0.7.2`** | `IDScribe v1.0.0` | `GlyphStudio 0.1.0` |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Specialty Macro** (2,400) | 72.21% | 73.45% | **91.74%** (exact **90.75%**, top-5 **96.87%**, F1 **95.27%**) | 81.80% | 81.67% |
| ↳ `gulim-hanja` / `maru-gothic` | 89.12 / 74.24% | 89.12 / 74.58% | **92.86** / 86.78% | 92.52 / **89.49%** | 83.67 / 84.75% |
| ↳ `noto-sans-thin` / `noto-serif-xlight` | 90.51 / 94.59% | 91.53 / **94.93%** | **92.54** / 94.59% | 91.53 / 94.26% | 81.02 / 81.42% |
| ↳ `ud-kyokasho` / `soei-presence` | 81.29 / 71.86% | 87.41 / 73.56% | 93.54 / **92.54%** | **94.22** / 89.15% | 86.39 / 82.37% |
| ↳ `soei-ultrabold` / `soei-pop` | 16.84 / 6.12% | 17.85 / 7.14% | **92.93** / **87.76%** | 53.54 / 25.51% | 85.52 / 81.97% |
| **Handwriting** (476) | 19.15% | 24.68% | **91.70%** (exact **90.55%**, top-5 **96.81%**, F1 **94.82%**) | 88.51% (exact 80.04%, top-5 91.28%) | 81.06% |
| ↳ `pen-thin` / `pen-brush` | 22.98 / 15.32% | 29.79 / 19.57% | **95.32** / 88.09% | 88.09 / **88.94%** | 81.28 / 80.85% |

With handwriting included in `DomainRouter`'s `print-style` class (`adapters-v0.7.3`, 465/476 routed to `print-style`), `han2ids` leads **8 of 9** benchmark tracks (all except top-1 `unencoded-crops`, where it leads on top-5 recall `33.46%` vs `32.33%`). A 50/50 weight soup of `v0.7` and the depth-1/2/3 skeleton-composed `v0.8` base (`scripts/train_v8.py`) further reaches **81.10%** `fam_v2` (**77.20%** exact, **86.60%** top-5, **87.47%** F1) on Extension J and **74.33%** exact / **82.67%** top-5 / **86.37%** F1 on IRG WS2024.

`han2ids v0.7 + adapters-v0.7.2` also sets new highs on `6-Style Macro` (**95.22%** exact/fam-v2, **97.59%** top-5, **97.11%** F1), `WS2024` (**78.33%** fam-v2, 0.00 pp regression vs base), `Ext J` (**81.00%** fam-v2, 0.00 pp regression vs base), and `10-Font Macro` (**87.25%**).

## Conditions and limitations

- **References:** Of the 10,076 clean and style images, 181 have labels accepted by one reviewer; the rest are unreviewed. The evaluation uses the source manifest's first usable IDS; a regional sequence and the visible font form may differ. GlyphStudio's enhanced IDS notation is not fully supported: on the clean track 47 top-one outputs are unsupported and nine malformed under this evaluator. Unsupported outputs remain in the score denominator and are reported separately.
- **Training exposure:** Noto, IPAmj and Jigmo were training families for han2ids v0.3, v0.4 and v0.5; test characters were held out in that split. v0.5 also trained on ink-fitted renders of its training characters, the framing of the clean track, and on glyphs composed from two components, none of whose unified reading is a validation or test label. The v0.3 vocabulary was assembled from all label records. The repository's [leak audit](../docs/leak.md) found 89.9% of the current test characters in v0.1 training. Font and character exposure for GlyphStudio is unknown. A new typeface or render alone does not prove held-out exposure.
- **Decoding:** Full-track han2ids results use batched greedy em-box decoding without TTA; the v0.5 runs score the unified reading, with printed forms folded into the component that stands for them; GlyphStudio uses its shipped ensemble beam and canonicalization. They are application configurations with different compute budgets. Batched han2ids confidence values are not comparable to single-image CLI scores. The font-v0.1 and v0.2 checkpoints are byte-identical; v0.4a and v0.4 are also byte-identical.
- **Partial credit:** Component F1 compares component multisets; it ignores placement. Ordered tree similarity counts insertions and deletions as one and substitutions as two, allowing deletion with child promotion. Neither value is a probability of a correct glyph. Same-axis regrouping deliberately preserves order while ignoring grouping and proportions.
- **Timing and confidence:** No speed ranking or confidence calibration is reported. The GPU was shared with another workload and the references have not been independently reviewed.

## Original crop audit

The supplied fonts and renderer reproduced all 8,730 original uint8 images byte-for-byte. The [pixel hashes](results/legacy-verification/rows.jsonl.gz) and [counts](results/legacy-verification/summary.json) are published; original images are absent, so independent comparison with the originals requires the source array. A larger-canvas re-render found foreground outside the old crop at the top in 8,713 images, at the left in 7,451 and at the right in 7,752; 8,719 lost ink on at least one side. The top row below shows original images and the bottom row their complete, ink-fitted renders. The columns use Noto Serif CJK JP, IPAmj Mincho and Jigmo, repeated for two characters. Font provenance and hashes are in the [clean bundle](results/clean/bundle.json).

![Original crop above, complete render below](results/crop-audit.png)

The [legacy bundle](results/legacy/bundle.json) preserves the historical predictions and score inputs without the original images. Its imported prediction files predate the new inference runner; their producer and configuration cannot be independently established from those files.

## Sources

- Andrew West, [BabelStone IDS](https://www.babelstone.co.uk/CJK/IDS.TXT), 2025-06-27 edition. The file warns that descriptions and glyph forms can vary by region.
- [Unicode 17, Chapter 18](https://www.unicode.org/versions/Unicode17.0.0/core-spec/chapter-18/) and [UnicodeData.txt](https://www.unicode.org/Public/17.0.0/ucd/UnicodeData.txt): IDS operators and assigned characters. Unicode does not supply a general equivalence rule for distinct IDS strings.
- [CHISE IDS, commit c3057f8](https://github.com/chise/ids/tree/c3057f890b4d7a990628873f19274ec33b58a7aa), GPL-2.0-or-later. The 18 external source files match this revision by SHA-256; their hashes and interpretation limits are in the sensitivity summaries. A shared dictionary decomposition does not prove identical glyph form.
- [Noto CJK](https://github.com/notofonts/noto-cjk), [IPAmj Mincho](https://moji.or.jp/mojikiban/font/), [Jigmo](https://kamichikoichi.github.io/jigmo/) and [Shippori Mincho](https://github.com/fontdasu/ShipporiMincho). The bundles record exact font-file hashes and face indices; the installed Shippori file's build provenance is not independently established.
- GlyphStudio 0.1.0 / `fang718/pp-ocrv6-hanzi-ids-ocr`: supplied source-with-models archive `GlyphStudio-source-with-models-0.1.0.zip`, SHA-256 `6393d4d01db3ccc97de1465e567c05590ba11ee08929a1d62e47f434655a4b81` (weights and configs match `fang718/pp-ocrv6-hanzi-ids-ocr` byte-for-byte). Training and test exposure are not documented in the supplied package.
- IDScribe v1.0.0 (`kushim-jiang/IDScribe-v1.0.0`, supplied private archive `IDScribe-v1.0.0.zip`, SHA-256 `3380686b3851887c12b367d7bcd483514cfb17cdc89ec89eae22ca97b39570dd`, `compactStruct_best.pt`). Uses ViT-S/16 + 3-layer decoder (27.2M params, 4,275-token vocab) trained on Unicode code charts + synthetic compositions with Extension J held out; overlap with the BabelStone test split is unverified.
