# Benchmark coverage

The [coverage table](https://ids.mkpo.li/ocr/benchmark#coverage) shows archived exact match and top-five recall by image. A dash means the archive has no result for that model and track. The [competition leaderboard](../../LEADERBOARD.md) scores separate submissions on two fixed image sets and averages by character.

## Reading the scores

The row groups identify the reference convention. Normalization, decoder settings and potential training overlap vary across runs. The table preserves reported percentages and gives no overall rank. Model training overlap is unknown unless independently documented.

| Readers | Archived scoring |
| --- | --- |
| han2ids v0.6 | Six [v0.6](../../LEADERBOARD.md#han2ids-v06) runs with five beams on one padded view. Both references and predictions use [unified forms](../../../src/han2ids/forms.py). |
| han2ids v0.7 through v0.10 | Five beams, unified readings, up to 24 tokens. The v0.8 and v0.9 columns use the clean checkpoints. |
| han2ids v0.11 through v0.13 | Seven zi.tools tracks each. v0.12 and v0.13 report zi.tools-normalized exact match, with separate raw exact scores in the archive. The v0.11 normalization is uncertain. |
| IDScribe and PP-OCRv6 | Archived exact and top-five percentages. Normalization details are uncertain. |
| ids-ocr vitnest2 | Four tracks scored with the reader’s `vs_ids` comparison. Its score can include nonidentical strings. |

For example, v0.13 scores 80.10% normalized and 77.80% raw on CJK Extension J. The table shows the reported result with the archive’s raw value below it when the numbers differ. For v0.13, raw means unified component forms before zi.tools conversion. The [zi.tools guide](../../../docs/zitools.md) describes the output notation.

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

## Sources and reproduction

The project’s December 2026 aggregate snapshots cover 18 tracks and 25,639 image entries. The [han2ids summary](han2ids.json) records counts and versions. The [external summary](competitors.json) references tracks by name and omits per-run counts.

| Snapshot | SHA-256 |
| --- | --- |
| han2ids | `bac09fe866103f4ddd519eff2c1c4ee1781e261e144a15bcf513df05d5be0e6c` |
| External readers | `4e7e94300ae4c12a0900ae617c8f7e688711d05ea298a0823c2b7258c783eda2` |

The digests cover the exact bytes of the two committed JSON files. The snapshots support rebuilding the table. They lack per-image predictions and full training histories, so the original runs cannot be independently audited from these files alone. See the [model and dataset credits](../../../NOTICE.md), [IDScribe and ids-ocr](https://github.com/Kushim-Jiang/ocr) and [PP-OCRv6](https://huggingface.co/fang718/pp-ocrv6-hanzi-ids-ocr).

Run from the repository root with Python 3.10 or newer.

```sh
python3 demo/make_benchmark.py
python3 -m unittest tests.test_benchmark_coverage
```
