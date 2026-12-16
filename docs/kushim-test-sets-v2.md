# Kushim Jiang OCR IDS Test Sets v2 Evaluation

Evaluation of `han2ids v0.13-zitools` and `han2ids v0.7` (single view, beam 5, `max_len=28`, no TTA) on Kushim Jiang's `test_sets_images_ids_v2.zip` (`yedict-data` `bfffb7e`, 漢字海 push `328f868`, 2026-12-08; archive SHA-256 `9c6c12a727399ce3e25db662d64985c6a42403dcafaae2e12e831af3674d2e6d`, 31,977 PNGs). Machine-readable results live in [`kushim-test-sets-v2.json`](kushim-test-sets-v2.json).

## Summary

| Track | Images | Reference | `v0.13-zitools` exact (raw / zi-norm) | `v0.13-zitools` top-5 | `v0.7` exact (raw / zi-norm) | `v0.7` top-5 |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| `ws2024` | 4,674 | Kushim `ids` | **81.69%** / **81.69%** | **85.19%** | 75.10% / 76.85% | 81.90% |
| `ws2024` | 4,674 | `official_ids` | **77.36%** / **77.83%** | **82.95%** | 75.52% / 76.91% | 81.58% |
| `hanzihai` | 22,898 | Kushim `ids` (all) | **61.59%** / **61.59%** | **72.24%** | 51.42% / 52.87% | 62.16% |
| `hanzihai` | 22,166 | Kushim `ids` (pure std) | — / **62.94%** | — | — / 54.62% | — |
| `extj` | 4,405 | Kushim `ids` (stroke-level) | 1.25% / 1.25% | 2.27% | 1.23% / 1.25% | 2.38% |
| `extj` | 1,022 | Shallow `zi.tools` overlap | — / **79.06%** | **86.01%** | — / 77.20% | 83.17% |

## Notes

- **`ws2024` (IRG WS2024 zero-shot, 4,674 images):** 4,655/4,674 `ids` rows (99.6%) and all 4,674 `official_ids` rows use standard Unicode IDS. `v0.13-zitools` leads `v0.7` by 4.84 percentage points on Kushim's `ids` (81.93% on the pure-standard subset) and 0.92 points on `official_ids`.
- **`hanzihai` (漢字海 128×128 grayscale sprites, 22,898 images):** 22,166/22,898 rows (96.8%) use standard Unicode IDS; 732 rows use `#(...)`, `[...]`, or `{...}` extensions. `v0.13-zitools` leads `v0.7` by 8.72 points exact and 10.08 points top-5.
- **`extj` (CJK Extension J holdout, 4,405 images):** Kushim's `extj/labels.jsonl` uses fully expanded stroke-level decompositions (`#(...)` on 3,641 rows and recursive stroke expansions on the rest, e.g., `𲎳`: `⿱⿱一二⿰⿱一二⿱一二` vs `v0.13-zitools` `⿱三⿰三三`; `𲎵`: `⿰⿸⿻#(P)一口⿱⿱一#(P)⿴囗一` vs `⿰右百`). Direct string comparison against stroke-level labels therefore scores ~1.25%; against shallow `zi.tools` Ext J references on the 1,022-image overlap, `v0.13-zitools` scores **79.06%** exact / **86.01%** top-5 and `v0.7` scores **77.20%** / **83.17%**.
- **Extraction caveat:** `extj/images/` contains 4-byte UTF-8 Ext J filenames (`𲎰_U.png`, etc.). Standard Linux `unzip` mangles these under CP437; extract with Python's `zipfile` module to preserve UTF-8 paths.
