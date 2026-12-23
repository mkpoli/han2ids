# Benchmark coverage

The [coverage table](https://ids.mkpo.li/ocr/benchmark#coverage) shows archived exact match and top-five recall by image. A dash means the archive has no result for that model and track. The [competition leaderboard](../../LEADERBOARD.md) scores separate submissions on two fixed image sets and averages by character.

## Reading the scores

The row groups identify the reference convention. Normalization, decoder settings and potential training overlap vary across runs. The table preserves reported percentages and gives no overall rank. Model training overlap is unknown unless independently documented.

| Readers | Archived scoring |
| --- | --- |
| han2ids v0.6 | Six [v0.6](../../LEADERBOARD.md#han2ids-v06) runs with five beams on one padded view. Both references and predictions use [unified forms](../../../src/han2ids/forms.py). |
| han2ids v0.7 through v0.10 | Five beams, unified readings, up to 24 tokens. The v0.8 and v0.9 columns use the clean checkpoints. |
| han2ids v0.11 through v0.15 | Seven zi.tools tracks, seven book-crop tracks and the GenWan track each. On the zi.tools tracks, v0.12 through v0.15 report zi.tools-normalized exact match, with separate raw exact scores in the archive. The v0.11 normalization is uncertain. The v0.14 and v0.15 columns use the soup checkpoints. |
| IDScribe and PP-OCRv6 | Archived exact and top-five percentages. Normalization details are uncertain. |
| ids-ocr vitnest2 | Scored with the reader’s `vs_ids` comparison. Its score can include nonidentical strings. |
| ids-ocr v1.1-1221, v1.1-1222, v1.1-1223 and v1.1-1223-hand | Single-view grammar-constrained beam 5 on [`Kushim-Jiang/ids-ocr`](https://huggingface.co/Kushim-Jiang/ids-ocr) tags `v1.1-1221` (`c0b650a7`), `v1.1-1222` (`ac0034f4`, clean v6), `v1.1-1223` (`9e6db101`, 90% handwriting joint model and 10% clean v6) and `v1.1-1223-hand` (`30ef90e7`, handwriting specialist). Scored by strict match against the track reference(s). Extension J and public code charts are in the training inventory. The 1223 checkpoints also train on the CASIA-HWDB1.0, 1.1 and 1.2 training images, which cover the characters of the CASIA-HWDB1.1 track. |
| OpenGlyph-Omni (Long20k) | One answer per image, so exact match equals top-five recall. A reading counts only when it is identical to a reference. Its release links BabelStone IDS among its public datasets, and overlap with the references is uncertain. |
| CHISE with OvisOCR3, Claude Opus 5.5 and DeepSeek-V4.1-Flash | No archive tracks yet. The [competition leaderboard](../../LEADERBOARD.md) has their scores. |

For example, v0.13 scores 80.10% normalized and 77.80% raw on CJK Extension J. The table shows the reported result with the archive’s raw value below it when the numbers differ. For v0.13 and v0.14, raw means unified component forms before zi.tools conversion. The [zi.tools guide](../../../docs/zitools.md) describes the output notation.

## Yongle Dadian manuscript

The track holds all 4,289 single-character crops from 永樂大典 juan 2272, covering 1,335 characters. Each crop is cleaned before reading: column rules, red punctuation and fragments of neighbouring glyphs are removed, and the 110 glyphs written in red ink are read from the green channel. As on the other book-crop tracks, a reading counts when it matches the BabelStone or the zi.tools reference. On the uncleaned crops v0.14 scores 25.86% exact and the external readers score below 2%.

## v0.6 image overlap

The December 2026 archive audit compared PNG SHA-256 values against the 11,720 distinct image hashes in the v0.6 historical training pool. The [trainer](../../../scripts/train_v6.py) filters that pool, so these counts measure possible exposure. The table omits both historical scores for v0.6.

| Evaluation set | Images | Matching training images |
| --- | ---: | ---: |
| Historical woodblocks, separate sources | 792 | 721 |
| Historical woodblocks, separate characters | 555 | 1 |
| Six reported archive tracks | 10,794 | 0 |
| Public competition tracks | 1,823 | 0 |

The audit verified each matching PNG byte for byte. All 721 matches on the separate-source track also share the same character and IDS label with the training pool. The single duplicate on the separate-character track has different character and IDS labels.

The local training input manifest has SHA-256 `aa61676700bfc60057203996d60e0ca1c60410cebaf61aa717fac050a6204518`. The [summary](han2ids.json) records v0.6 hit counts and hashes of the recovered inputs, references, predictions and runner.

## Gongkuiji woodblock crops

The 4,339 crops come from a Song woodblock edition of 《攻媿集》, one image per labelled character. The source crops include column rules and parts of the glyphs above and below, so every reader is scored on crops passed through the [glyph isolation script](../../../scripts/isolate_glyph.py). The script also reads the crops of the glyphs above and below, which come from the same page, to decide which glyph each stroke belongs to. han2ids, IDScribe, PP-OCRv6 and OpenGlyph-Omni use strict match against either reference, and vitnest2 uses `vs_ids`.

The labels follow a normalized e-text, while the print often uses a variant form such as 箇 for 個. A reader that reads the printed variant correctly is counted as wrong on this track. The v0.6 column is omitted because these crops were not screened against its training pool.

## GenWan Serif ink spread

The track renders 1,000 characters in each of the five weights of [源雲明體 (GenWan Serif) 2.100](https://github.com/ButTaiwan/genwan-font), 5,000 images, with the [track script](../../../scripts/build_genwan_track.py). The font redraws Source Han Serif with outlines that imitate ink spreading on letterpress paper. Training includes Noto Serif CJK renders of the same base design, so the characters come only from the han2ids held-out test split. Scoring follows the book-crop tracks, and the v0.6 column is omitted. The only reference for 弓 is a BabelStone placeholder sequence, so its five images count as misses for every reader.

## Chujianbo Tongjia Huishi crops

The 3,391 scorable crops (from 3,399 total headword crops; seven CJK Extension J characters without BabelStone or yi-bai lv1 references and one non-Han symbol `◑` are excluded) come from 《楚简帛通假汇释》, covering 1,967 single Unicode characters and 1,424 unencoded IDS entries (`chujianbo-unencoded`), with 133 alternate forms. As on the other book-crop tracks, han2ids, IDScribe, PP-OCRv6, ids-ocr v1.1 and OpenGlyph-Omni use strict match against any reference (BabelStone, zi.tools or alternate), and vitnest2 uses `vs_ids`.

## Sources and reproduction

The project’s December 2026 aggregate snapshots cover 23 tracks and 44,082 image entries. The [han2ids summary](han2ids.json) records counts and versions. The [external summary](competitors.json) references tracks by name and omits per-run counts.

| Snapshot | SHA-256 |
| --- | --- |
| han2ids | `c7c73cec4a279f8d82cffaa228d3ce6ff31e3c29b80c48d955147cf950205bfb` |
| External readers | `9e0b209780e4875777730510c9db918a02ddea13175db43332d345d8dd005144` |

The digests cover the exact bytes of the two committed JSON files. The snapshots support rebuilding the table. They lack per-image predictions and full training histories, so the original runs cannot be independently audited from these files alone. See the [model and dataset credits](../../../NOTICE.md), [IDScribe and ids-ocr](https://github.com/Kushim-Jiang/ocr) and [PP-OCRv6](https://huggingface.co/fang718/pp-ocrv6-hanzi-ids-ocr).

Run from the repository root with Python 3.10 or newer.

```sh
python3 demo/make_benchmark.py
python3 -m unittest tests.test_benchmark_coverage
```
