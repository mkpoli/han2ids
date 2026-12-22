# IDS OCR leaderboard

**IDS OCR · source comparison** · 1,823 glyph images · two tracks · zi.tools and BabelStone · public, unreviewed labels

**Either source** counts a first choice that exactly matches either reference for the same image. For 璋, zi.tools gives `⿰王章` and BabelStone gives `⿰𤣩章`. Each earns one hit in the combined column and a hit in its own column.

[Clean renders](https://ids.mkpo.li/ocr/benchmark?track=clean) use the [ranked candidate sample](results/candidates/dataset/subset.json). [Other styles](https://ids.mkpo.li/ocr/benchmark?track=styles) pairs each character in [Shippori Mincho B1 ExtraBold and Noto Sans CJK JP](results/styles/dataset/fonts.json). The character sets differ, so each track has its own ranking.

<!-- standings -->

### Clean renders · 477 images · 256 characters

| Rank | Model · predictions | Either source | zi.tools | BabelStone |
| ---: | :--- | ---: | ---: | ---: |
| 1 | [han2ids v0.14-zitools](entries/han2ids-v014-zitools.jsonl) | **89.45%** | **89.45%** | 76.82% |
| 2 | [han2ids v0.14 (reranked)](entries/han2ids-v014-babelstone.jsonl) | 89.32% | 85.29% | 80.86% |
| 3 | [han2ids v0.7](entries/han2ids-v07.jsonl) | 87.50% | 76.17% | **86.33%** |
| 3 | [han2ids v0.7 (two views)](entries/han2ids-v07-pooled.jsonl) | 87.50% | 76.17% | **86.33%** |
| 5 | [han2ids v0.15-zitools](entries/han2ids-v015-zitools.jsonl) | 87.24% | 87.24% | 74.93% |
| 5 | [han2ids v0.15 (reranked)](entries/han2ids-v015-babelstone.jsonl) | 87.24% | 82.49% | 79.69% |
| 7 | [han2ids v0.13-zitools](entries/han2ids-v013-zitools.jsonl) | 87.11% | 87.11% | 74.09% |
| 8 | [han2ids v0.13 (reranked)](entries/han2ids-v013-babelstone.jsonl) | 86.98% | 82.68% | 78.39% |
| 9 | [han2ids v0.5](results/candidates/runs/candidates-han-v05/predictions.jsonl) | 85.09% | 73.37% | 84.11% |
| 10 | [IDScribe v1.0.0 (Kushim-Jiang)](entries/idscribe-v1.jsonl) | 85.03% | 85.03% | 70.70% |
| 11 | [han2ids v0.6](entries/han2ids-v06.jsonl) | 83.01% | 72.27% | 81.84% |
| 12 | [OpenGlyph-Omni (Long20k)](entries/openglyph-omni.jsonl) | 76.89% | 75.39% | 69.01% |
| 13 | [PP-OCRv6 Hanzi IDS (fang718)](results/candidates/runs/candidates-glyphstudio/predictions.jsonl) | 72.07% | 72.07% | 59.57% |
| 14 | [Claude Opus 5.5](entries/claude-opus-5-5.jsonl) | 48.83% | 47.92% | 42.84% |
| 15 | [DeepSeek-V4.1-Flash-1214](entries/deepseek-v4.1-flash-1214.jsonl) | 42.45% | 41.54% | 38.28% |
| — | [ids-ocr v1.1-1221 (Kushim-Jiang)](entries/ids-ocr-v11-1221.jsonl) *(trained on test characters)* | 83.40% | 83.40% | 69.34% |
| — | [ids-ocr v1.1-1222 (Kushim-Jiang)](entries/ids-ocr-v11-1222.jsonl) *(trained on test characters)* | 74.41% | 74.22% | 63.15% |

<details>
<summary>BabelStone v1</summary>

| Rank | Model · predictions | Exact | Same-axis structure | Top 5 | Component F1 | Tree similarity |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 1 | [han2ids v0.7](entries/han2ids-v07.jsonl) | **86.33%** | **86.33%** | **92.38%** | **92.40%** | **93.82%** |
| 1 | [han2ids v0.7 (two views)](entries/han2ids-v07-pooled.jsonl) | **86.33%** | **86.33%** | 92.19% | 92.28% | 93.69% |
| 3 | [han2ids v0.5](results/candidates/runs/candidates-han-v05/predictions.jsonl) | 84.11% | 84.11% | 90.82% | 91.15% | 92.94% |
| 4 | [han2ids v0.6](entries/han2ids-v06.jsonl) | 81.84% | 81.97% | 87.50% | 90.56% | 92.32% |
| 5 | [han2ids v0.14 (reranked)](entries/han2ids-v014-babelstone.jsonl) | 80.86% | 81.25% | 87.43% | 88.86% | 90.68% |
| 6 | [han2ids v0.15 (reranked)](entries/han2ids-v015-babelstone.jsonl) | 79.69% | 80.08% | 86.20% | 87.70% | 89.67% |
| 7 | [han2ids v0.13 (reranked)](entries/han2ids-v013-babelstone.jsonl) | 78.39% | 78.78% | 86.91% | 87.46% | 89.64% |
| 8 | [han2ids v0.14-zitools](entries/han2ids-v014-zitools.jsonl) | 76.82% | 77.21% | 87.43% | 86.78% | 89.28% |
| 9 | [han2ids v0.15-zitools](entries/han2ids-v015-zitools.jsonl) | 74.93% | 75.33% | 86.20% | 85.28% | 88.05% |
| 10 | [han2ids v0.13-zitools](entries/han2ids-v013-zitools.jsonl) | 74.09% | 74.48% | 86.91% | 85.25% | 88.16% |
| 11 | [IDScribe v1.0.0 (Kushim-Jiang)](entries/idscribe-v1.jsonl) | 70.70% | 71.48% | 74.35% | 84.08% | 86.95% |
| 12 | [OpenGlyph-Omni (Long20k)](entries/openglyph-omni.jsonl) | 69.01% | 69.01% | 69.01% | 82.06% | 86.39% |
| 13 | [PP-OCRv6 Hanzi IDS (fang718)](results/candidates/runs/candidates-glyphstudio/predictions.jsonl) | 59.57% | 60.35% | 63.48% | 76.11% | 80.39% |
| 14 | [Claude Opus 5.5](entries/claude-opus-5-5.jsonl) | 42.84% | 42.84% | 42.84% | 64.01% | 72.39% |
| 15 | [DeepSeek-V4.1-Flash-1214](entries/deepseek-v4.1-flash-1214.jsonl) | 38.28% | 38.67% | 38.28% | 62.03% | 72.01% |
| — | [ids-ocr v1.1-1221 (Kushim-Jiang)](entries/ids-ocr-v11-1221.jsonl) *(trained on test characters)* | 69.34% | 69.73% | 76.24% | 83.19% | 86.27% |
| — | [ids-ocr v1.1-1222 (Kushim-Jiang)](entries/ids-ocr-v11-1222.jsonl) *(trained on test characters)* | 63.15% | 64.13% | 69.60% | 78.01% | 81.95% |

</details>

### Other styles · 1,346 images · 673 characters

| Rank | Model · predictions | Either source | zi.tools | BabelStone |
| ---: | :--- | ---: | ---: | ---: |
| 1 | [IDScribe v1.0.0 (Kushim-Jiang)](entries/styles/idscribe-v1.jsonl) | **96.58%** | **96.58%** | 79.12% |
| 2 | [han2ids v0.15-zitools](entries/styles/han2ids-v015-zitools.jsonl) | 95.62% | 95.17% | 79.72% |
| 2 | [han2ids v0.15 (reranked)](entries/styles/han2ids-v015-babelstone.jsonl) | 95.62% | 86.85% | 88.04% |
| 4 | [han2ids v0.14-zitools](entries/styles/han2ids-v014-zitools.jsonl) | 95.25% | 94.87% | 79.42% |
| 4 | [han2ids v0.14 (reranked)](entries/styles/han2ids-v014-babelstone.jsonl) | 95.25% | 86.40% | 87.89% |
| 6 | [han2ids v0.13-zitools](entries/styles/han2ids-v013-zitools.jsonl) | 94.65% | 94.28% | 79.05% |
| 6 | [han2ids v0.13 (reranked)](entries/styles/han2ids-v013-babelstone.jsonl) | 94.65% | 85.96% | 87.37% |
| 8 | [han2ids v0.7 (two views)](entries/styles/han2ids-v07-pooled.jsonl) | 93.09% | 77.79% | **92.35%** |
| 9 | [han2ids v0.5](entries/styles/han2ids-v05.jsonl) | 93.02% | 77.86% | 92.05% |
| 10 | [han2ids v0.6](entries/styles/han2ids-v06.jsonl) | 92.79% | 77.56% | 91.98% |
| 11 | [han2ids v0.7](entries/styles/han2ids-v07.jsonl) | 92.57% | 77.41% | 91.83% |
| 12 | [PP-OCRv6 Hanzi IDS (fang718)](results/styles/runs/styles-glyphstudio/predictions.jsonl.gz) | 86.33% | 85.81% | 70.73% |
| 13 | [OpenGlyph-Omni (Long20k)](entries/styles/openglyph-omni.jsonl) | 83.66% | 80.98% | 72.07% |
| — | [ids-ocr v1.1-1221 (Kushim-Jiang)](entries/styles/ids-ocr-v11-1221.jsonl) *(trained on test characters)* | 96.81% | 96.73% | 79.20% |
| — | [ids-ocr v1.1-1222 (Kushim-Jiang)](entries/styles/ids-ocr-v11-1222.jsonl) *(trained on test characters)* | 82.62% | 82.54% | 67.90% |

<details>
<summary>BabelStone v1</summary>

| Rank | Model · predictions | Exact | Same-axis structure | Top 5 | Component F1 | Tree similarity |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 1 | [han2ids v0.7 (two views)](entries/styles/han2ids-v07-pooled.jsonl) | **92.35%** | **92.35%** | **96.66%** | 95.42% | 96.38% |
| 2 | [han2ids v0.5](entries/styles/han2ids-v05.jsonl) | 92.05% | 92.05% | 95.99% | 95.28% | 96.31% |
| 3 | [han2ids v0.6](entries/styles/han2ids-v06.jsonl) | 91.98% | 91.98% | 96.29% | **95.51%** | **96.43%** |
| 4 | [han2ids v0.7](entries/styles/han2ids-v07.jsonl) | 91.83% | 91.83% | 96.51% | 95.23% | 96.28% |
| 5 | [han2ids v0.15 (reranked)](entries/styles/han2ids-v015-babelstone.jsonl) | 88.04% | 88.04% | 91.08% | 93.22% | 94.71% |
| 6 | [han2ids v0.14 (reranked)](entries/styles/han2ids-v014-babelstone.jsonl) | 87.89% | 87.89% | 91.23% | 93.12% | 94.62% |
| 7 | [han2ids v0.13 (reranked)](entries/styles/han2ids-v013-babelstone.jsonl) | 87.37% | 87.37% | 91.08% | 92.87% | 94.44% |
| 8 | [han2ids v0.15-zitools](entries/styles/han2ids-v015-zitools.jsonl) | 79.72% | 79.72% | 91.08% | 89.02% | 91.89% |
| 9 | [han2ids v0.14-zitools](entries/styles/han2ids-v014-zitools.jsonl) | 79.42% | 79.42% | 91.23% | 88.84% | 91.73% |
| 10 | [IDScribe v1.0.0 (Kushim-Jiang)](entries/styles/idscribe-v1.jsonl) | 79.12% | 79.27% | 81.05% | 88.87% | 91.58% |
| 11 | [han2ids v0.13-zitools](entries/styles/han2ids-v013-zitools.jsonl) | 79.05% | 79.05% | 91.08% | 88.59% | 91.55% |
| 12 | [OpenGlyph-Omni (Long20k)](entries/styles/openglyph-omni.jsonl) | 72.07% | 72.07% | 72.07% | 84.58% | 88.59% |
| 13 | [PP-OCRv6 Hanzi IDS (fang718)](results/styles/runs/styles-glyphstudio/predictions.jsonl.gz) | 70.73% | 70.73% | 72.88% | 82.99% | 86.56% |
| — | [ids-ocr v1.1-1221 (Kushim-Jiang)](entries/styles/ids-ocr-v11-1221.jsonl) *(trained on test characters)* | 79.20% | 79.35% | 82.39% | 88.93% | 91.64% |
| — | [ids-ocr v1.1-1222 (Kushim-Jiang)](entries/styles/ids-ocr-v11-1222.jsonl) *(trained on test characters)* | 67.90% | 68.28% | 74.89% | 81.38% | 85.56% |

</details>

### Stroke chains · 210 images · 105 glyphs (pure + embedded)

| Rank | Model · predictions | Exact (lv1) | Pure | Embedded | Attested | Synthetic | Normalized | Chain sim | Valid #() |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | [PP-OCRv6 Hanzi IDS (fang718)](entries/stroke-chain/ppocrv6.jsonl) | **27.14%** | 8.89% | 40.83% | 49.07% | **3.92%** | **27.14%** | 46.73% | 57.14% |
| 2 | [han2ids v0.13-zitools](entries/stroke-chain/han2ids-v013-zitools.jsonl) | 26.19% | 0.00% | **45.83%** | **50.93%** | 0.00% | 26.19% | 29.24% | 30.95% |
| 2 | [han2ids v0.12-zitools](entries/stroke-chain/han2ids-v012-zitools.jsonl) | 26.19% | 0.00% | **45.83%** | **50.93%** | 0.00% | 26.19% | 30.19% | 31.90% |
| 2 | [ids-ocr vitnest2 (Kushim-Jiang)](entries/stroke-chain/vitnest2.jsonl) | 26.19% | **47.78%** | 10.00% | 47.22% | **3.92%** | **27.14%** | **59.53%** | **89.52%** |
| 2 | [han2ids v0.15-zitools](entries/stroke-chain/han2ids-v015-zitools.jsonl) | 26.19% | 0.00% | **45.83%** | **50.93%** | 0.00% | 26.19% | 27.60% | 28.10% |
| 6 | [han2ids v0.11-zitools](entries/stroke-chain/han2ids-v011-zitools.jsonl) | 25.71% | 0.00% | 45.00% | 50.00% | 0.00% | 25.71% | 26.15% | 26.67% |
| 6 | [han2ids v0.14-zitools](entries/stroke-chain/han2ids-v014-zitools.jsonl) | 25.71% | 0.00% | 45.00% | 50.00% | 0.00% | 25.71% | 28.53% | 30.00% |
| 8 | [DeepSeek-V4.1-Flash-1214](entries/stroke-chain/deepseek-v4.1-flash-1214.jsonl) | 6.67% | 14.44% | 0.83% | 11.11% | 1.96% | 6.67% | 25.98% | 37.14% |
| 9 | [OpenGlyph-Omni (Long20k)](entries/stroke-chain/openglyph-omni.jsonl) | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| 9 | [han2ids v0.7](entries/stroke-chain/han2ids-v07.jsonl) | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| — | [ids-ocr v1.1-1221 (Kushim-Jiang)](entries/stroke-chain/ids-ocr-v11-1221.jsonl) *(trained on test characters)* | 48.57% | 46.67% | 50.00% | 86.11% | 8.82% | 48.57% | 62.75% | 70.00% |
| — | [ids-ocr v1.1-1222 (Kushim-Jiang)](entries/stroke-chain/ids-ocr-v11-1222.jsonl) *(trained on test characters)* | 36.67% | 36.67% | 36.67% | 70.37% | 0.98% | 36.67% | 56.10% | 69.05% |

<!-- /standings -->

## Run the benchmark

Use Python 3.10 or newer. The preparation and scoring commands use the standard library. Download the [repository](https://github.com/mkpoli/han2ids) at the revision containing this guide and run these commands from the repository root.

```sh
python3 -m benchmark.leaderboard prepare challenge
python3 -m benchmark.leaderboard score benchmark/entries/idscribe-v1.jsonl
```

The first command verifies the input manifest and each PNG against SHA-256 hashes, then writes the images and `challenge/inputs.jsonl` to a new directory. The second reports exact match and top-five recall under `comparison` for each source and their union. The `scores` field contains the original BabelStone v1 measures.

For matched styles or stroke chains, select the same track during preparation and scoring.

```sh
python3 -m benchmark.leaderboard prepare --track styles challenge-styles
python3 -m benchmark.leaderboard score --track styles benchmark/entries/styles/idscribe-v1.jsonl

python3 -m benchmark.leaderboard prepare --track stroke-chain challenge-stroke-chain
python3 -m benchmark.leaderboard score --track stroke-chain benchmark/entries/stroke-chain/han2ids-v013-zitools.jsonl
```

Give your recognizer only the pixels listed in the chosen input manifest. Copy the opaque sample ID to your output. Write one UTF-8 JSON object per line in `predictions.jsonl`, with one to five ranked IDS strings or an explicit failure. These are two possible outputs for the first image.

```json
{"sample_id":"01fd01ea1dce0a4d6ca8ededb120b58877c839deaa998ad8acaff40464960195","status":"ok","candidates":[{"rank":1,"text":"⿻山一"},{"rank":2,"text":"⿻凵一"}]}
```

```json
{"sample_id":"01fd01ea1dce0a4d6ca8ededb120b58877c839deaa998ad8acaff40464960195","status":"error","candidates":[]}
```

```sh
python3 -m benchmark.leaderboard score predictions.jsonl
# For a submission to the other styles track
python3 -m benchmark.leaderboard score --track styles predictions-styles.jsonl
```

## Submit a model

Open a pull request with the prediction file in [entries](entries/) for clean renders or [entries/styles](entries/styles/) for other styles, a model name and path relative to `benchmark/` (such as `entries/reader-v1.jsonl`) in the [clean](entries/models.json) or [styles](entries/styles/models.json) registry, and a run note below. Include the model version, weights or release link, inference command, preprocessing, decoding, IDS conversion, external resources and any known training or tuning overlap. For a pipeline, identify each stage and the underlying weights.

Run `python3 -m benchmark.leaderboard build` and commit the regenerated `benchmark/LEADERBOARD.md` and `demo/static/leaderboard-sources-v1.json`. Maintainers reproduce scores from the submitted predictions with the leaderboard scorer and review the run note before listing the entry. Submit data only, with permission to redistribute it.

## Ranking rules

- Generate predictions from the image alone. Sample IDs, hashes, reference labels and other entries' outputs may never supply answers. Runs trained or tuned on these evaluation images or their answer pairs belong outside the ranking.
- Every sample must appear once. Missing, extra or repeated IDs invalidate the submission. Ranks start at 1 and are consecutive. Repeated strings consume a slot. Failed reads score zero.
- Exact match compares the first prediction with the selected reference. Top 5 counts a hit anywhere in the submitted list. Either source gives at most one hit per image, including when both labels match. The scorer applies no dialect conversion. Report any conversion used by the reader.
- Same-axis structure compares the first prediction with the reference after flattening nested rows or columns. For example, `⿲木日月` and `⿰木⿰日月` agree structurally. Changing the component order, axis or any other operator still counts as a miss.
- Each character contributes equally after averaging its available font images. Default rank uses either-source exact match rounded to two decimal percentage points. Selecting another score ranks by that column, with equal scores sharing a rank.
- BabelStone v1 uses the original exact ranking and [frozen scorer](PROTOCOL.md). Its same-axis, component F1 and tree similarity measures use the first prediction against BabelStone.
- Both sources can disagree with a rendered glyph or omit a valid decomposition. Source agreement alone cannot establish glyph accuracy. Training exposure remains uncertain. See the [font and label credits](../NOTICE.md), [sampling record](results/candidates/dataset/subset.json), [source and review notes](RESULTS.md#ranked-candidates) and [training overlap audit](../docs/leak.md).

### Reference data

The comparison (`ids-ocr-sources-v1`) scores fixed predictions from the `ids-ocr-v1` image sets. The v1 manifests supply the BabelStone labels. [Yi Bai’s lv1 subset](zitools-lv1.tsv) supplies one zi.tools reading for each of the 887 distinct characters across the two tracks.

The sources differ for 44 of 256 clean characters and 124 of 673 other-style characters. Primary readings can differ from regional font forms. Three zi.tools labels (身, 𦣝, 𪠈) use extended notation that some readers cannot emit.

The [extractor](../scripts/build_zitools_references.py) uses the [training loader](../scripts/train_v9.py) to select the first lv1 decomposition and remove source annotations. It preserves stroke chains and operator parameters. The comparison uses submitted strings unchanged, so each reader’s decoding and conversion choices affect its scores.

The stroke-chain track (`ids-ocr-stroke-chain-v1`) evaluates `yi-bai/ids` `lv1` `#(...)` stroke-chain generation across 210 images of 105 distinct glyphs (each rendered in serif and sans): 24 attested pure stroke-chain characters and 30 attested embedded stroke-chain characters rendered in Noto Serif/Sans CJK SC, paired with 21 novel unencoded pure stroke chains and 30 novel unencoded embedded stroke-chain compositions rendered with `han-compose`. Primary ranking uses strict `yi-bai/ids` `lv1` exact match (`Exact (lv1)`), averaged per glyph across styles. Secondary columns report the `Pure` / `Embedded` and `Attested` / `Synthetic` exact-match breakdowns, stroke-lookalike normalized exact match (`Normalized`, mapping CJK Strokes block / box-drawing / ASCII / Bopomofo equivalents inside `#(...)` and flattening same-axis IDC nesting), normalized `#(...)` edit similarity (`Chain sim`), and the rate of syntactically valid `#(...)` outputs (`Valid #()`).

To verify the subset, install the training dependencies and use Yi Bai’s [pinned snapshot](../docs/zitools.md#rebuild-the-rule-table) (copyright 2021, [MIT](../LICENSES/yi-bai-ids-MIT.txt)).

```sh
python3 -m scripts.build_zitools_references ids_lv1.txt --out rebuilt.tsv
cmp rebuilt.tsv benchmark/zitools-lv1.tsv
```

## Run notes

- **han2ids v0.7 and v0.13-zitools** · [v0.7 weights](https://github.com/mkpoli/han2ids/releases/tag/v0.7.0) and [v0.13 weights](https://github.com/mkpoli/han2ids/releases/tag/v0.13.0-zitools). Single padded view, unified readings, no adapters. The models share training font families with this set. Character overlap across all training stages is uncertain. The [v0.13 trainer](../scripts/train_zitools.py) assigns all 887 benchmark characters to the test split and builds its token vocabulary from lv1, including held-out labels.
- **han2ids v0.14-zitools and v0.14 (reranked)** · The [recorded runs](entries/han2ids-v014-zitools.run.json) used the [v0.14 soup weights](https://github.com/mkpoli/han2ids/releases/tag/v0.14.0-zitools), a single padded view, the zi.tools prefix, unified readings and no adapters. The reranked entry applies the [BabelStone reranker](../docs/zitools.md#babelstone-reranking) to the same beams. The [trainer](../scripts/train_zitools.py) holds out the test characters and their unified spellings, and builds its token vocabulary from lv1, including held-out labels. Training font overlap and uncertainty about earlier training apply as for v0.13-zitools. Use the [v0.13 reranking commands](#han2ids-v013-reranked) with `--checkpoint models/han2ids-v0.14-zitools-soup.pt`, `--batch-size 64` and `--threads 4`.
- **han2ids v0.15-zitools and v0.15 (reranked)** · Uses `models/han2ids-v0.15-zitools-soup.pt` with the same inference and reranking pipeline as v0.14-zitools (`--no-tta --dialect zitools --decode beam5-batched --batch-size 64 --threads 4`). Training adds `han-compose` synthetic shards and Ming movable-type scan degradation; holdout rules and training font overlap match v0.14-zitools.
- **han2ids v0.7 (two views)** · The [recorded runs](entries/han2ids-v07-pooled.run.json) with [v0.7 weights](https://github.com/mkpoli/han2ids/releases/tag/v0.7.0) average token probabilities across the original view and an ink crop with an 8% margin when available. The search keeps up to five active beams and sums the probabilities of completed beams with equivalent same-axis trees after unification. Each group retains one spelling, so fewer than five candidates can remain and an exact spelling can disappear. Use the v0.7 command below with `--decode beam5-pooled` in place of `--no-tta --decode beam5-batched` and a new output directory.
- **han2ids v0.5 and PP-OCRv6** · Original [candidate runs](results/candidates/runs/) with [settings and exposure notes](RESULTS.md#ranked-candidates). The [v0.5 checkpoint](https://github.com/mkpoli/han2ids/releases/tag/v0.5.0) uses five beams on one view for the style competition. The [archived greedy run](results/styles/runs/styles-han-v05/run.json) has a separate score. [PP-OCRv6](results/styles/runs/styles-glyphstudio/) uses the GlyphStudio 0.1.0 ensemble. Its training overlap is unknown.
- **IDScribe v1.0.0** · Kushim-Jiang's [archived distribution and evaluation details](RESULTS.md), checkpoint `compactStruct_best.pt`, shipped grammar beam 8, first five outputs. The clean submission uses the matching rows of the larger clean run. The styles submission uses the paired style run. Training overlap is unknown.
- **ids-ocr v1.1-1221 and v1.1-1222** · [`Kushim-Jiang/ids-ocr`](https://huggingface.co/Kushim-Jiang/ids-ocr) tags `v1.1-1221` (clean) and `v1.1-1222` (in-domain Hanzihai 20k fit), single-view grammar-constrained beam 5 via `Kushim-Jiang/ocr` (`tools.eval_vs.predict`, `len_alpha=0.0`, no TTA). Extension J and public code charts are in the v1.1 training inventory; overlap with the competition characters is unverified.

To reproduce the v0.7 and v0.13 runs with the [project dependencies](../README.md), place both checkpoints in `models/` and run

```sh
python3 -m benchmark.infer --system han2ids --dataset challenge --output run-v07 \
  --checkpoint models/han2ids-v0.7.pt --device cuda --no-tta --decode beam5-batched --batch-size 16
python3 -m benchmark.infer --system han2ids --dataset challenge --output run-v013 \
  --checkpoint models/han2ids-v0.13-zitools.pt --device cuda --no-tta --dialect zitools --decode beam5-batched --batch-size 16
python3 -m benchmark.leaderboard score run-v07/predictions.jsonl
python3 -m benchmark.leaderboard score run-v013/predictions.jsonl
```

To reproduce the other two style submissions, use the extracted IDScribe v1.0.0 distribution and v0.5 checkpoint.

```sh
python3 -m benchmark.infer --system han2ids --dataset challenge-styles --output styles-v05 \
  --checkpoint models/han2ids-v0.5.pt --device cuda --no-tta --decode beam5-batched --batch-size 16
python3 -m benchmark.infer --system idscribe --dataset challenge-styles --output styles-idscribe \
  --app "$IDSCRIBE_ROOT" --device cuda --batch-size 16
```

| Styles checkpoint | SHA-256 |
| --- | --- |
| han2ids-v0.5.pt | `d5eba57784977a8e09384da6bba79dec1328bd44ea7a271af25dada39a90688d` |
| compactStruct_best.pt | `4b79065909b713b6cff0045fac83e38eab66ca99465fb8acc523bc62129c7904` |

For v0.7 and v0.13 on styles, use `--dataset challenge-styles`, fresh output directories and `score --track styles`. The published files retain IDs, status, ranks and texts. The scorer reports the SHA-256 of the submitted bytes, so extra inference metadata changes the digest.

### han2ids v0.6

The [archived runs](entries/han2ids-v06.run.json) used the [released checkpoint](https://github.com/mkpoli/han2ids/releases/tag/v0.6.0), a single padded view and five beams with unified component forms. The [trainer](../scripts/train_v6.py) assigns all 887 competition characters to the test split. Font families overlap with training, and earlier training exposure is uncertain.

The [clean submission](entries/han2ids-v06.jsonl) selects the 477 competition images from the [original 8,730 predictions](results/v06/clean.jsonl.gz) by sample ID. The [styles submission](entries/styles/han2ids-v06.jsonl) covers the [full 1,346-image run](results/v06/styles.jsonl.gz). The original logs lack output digests, so the recorded archive hashes identify the recovered files but cannot authenticate the original inference.

Run `python3 -m pytest tests/test_benchmark_leaderboard.py -k v06` to check the archived files, sample selection, candidate order and scores. The [release results](../docs/v0.6-results.json) match [family-v2](component-families-v2.json) top-five recall. The leaderboard counts literal matches in the first five candidates.

| Track | BabelStone exact | BabelStone top 5 | Family-v2 top 5 |
| --- | ---: | ---: | ---: |
| Clean renders | 81.84% | 87.50% | 88.02% |
| Other styles | 91.98% | 96.29% | 96.36% |

For a fresh run, use the [v0.6 runner](https://github.com/mkpoli/han2ids/blob/v0.6.0/benchmark/infer.py) with the prepared images. The archived reader used a different default checkpoint path, so pass the weights explicitly. Batch composition can affect decoding.

```sh
for dataset in challenge challenge-styles; do
  python3 -m benchmark.infer --system han2ids --dataset "$dataset" --output "$dataset-v06" \
    --checkpoint models/han2ids-v0.6.pt --device cuda --cuda-memory-fraction 0.25 \
    --threads 4 --no-tta --decode beam5-batched --batch-size 16
done
```

### han2ids v0.13 (reranked)

The [v0.13-zitools checkpoint](https://github.com/mkpoli/han2ids/releases/tag/v0.13.0-zitools) read each image in a single padded view with the zi.tools prefix and no adapters. The [BabelStone reranker](../docs/zitools.md#babelstone-reranking) can promote one of the five unified readings. The same font overlap and uncertainty about earlier training apply as for v0.13-zitools.

The rule builder learned 105 rules from 87,723 training pairs in [yi-bai/ids and BabelStone IDS](../docs/zitools.md#rebuild-the-rule-table). BabelStone also supplies the reference labels. Both tracks contain only test characters, and the builder excludes validation and test characters and any training pairs sharing their unified spellings.

Validation text informed the thresholds. A [public replay](../docs/zitools.md#babelstone-reranking) showed the gains before submission. The [frozen implementation](https://github.com/mkpoli/han2ids/tree/283f1d838ec58f3f0404964a2d0693f3f67ced92) ran from pixels without further tuning.

Use the [recorded revision and settings](entries/han2ids-v013-babelstone.run.json) with the checkpoint in `models/` and fresh output paths. The compaction step uses `jq`.

```sh
for track in clean styles; do
  python3 -m benchmark.leaderboard prepare --track "$track" "input-$track"
  python3 -m benchmark.infer --system han2ids --dataset "input-$track" --output "beam-$track" \
    --checkpoint models/han2ids-v0.13-zitools.pt --device cuda --cuda-memory-fraction 0.15 \
    --batch-size 16 --threads 2 --decode beam5-batched --no-tta --dialect zitools
  python3 -m benchmark.rerank "beam-$track/predictions.jsonl" --out "ordered-$track.jsonl"
  jq -c '{sample_id,status,candidates:[.candidates[]|{rank,text}]}' "ordered-$track.jsonl" > "submit-$track.jsonl"
  python3 -m benchmark.leaderboard score --track "$track" "submit-$track.jsonl"
done
```

To audit the archived [clean](results/v013-babelstone/clean.jsonl.gz) and [styles](results/v013-babelstone/styles.jsonl.gz) beams without a GPU, run `python3 -m pytest tests/test_rerank.py -k v013_fresh_run` with the training and test dependencies. The test checks the SHA-256 digests of the decompressed output, reranked file and submission. Floating-point confidence scores can vary across devices.

### OpenGlyph-Omni

The [OpenGlyph release](https://huggingface.co/OpenGlyph/OpenGlyph-Omni/tree/9b8e067f0e7185a5f6eeba51321f5e94b72f98bc) (2026-12-10) includes a single-glyph Long20k speller. Both [CUDA runs](entries/openglyph-omni.run.json) used its 208 px crop at float32 precision and beam width 1. The [model card](https://huggingface.co/OpenGlyph/OpenGlyph-Omni/blob/9b8e067f0e7185a5f6eeba51321f5e94b72f98bc/README.md) lists BabelStone among its sources, so training overlap is uncertain.

The adapter composites transparency onto white and applies the release's automatic preprocessing. It passes the nonwhite bounding box to `decode_roi` and takes the text inside a completed `<ids>` wrapper before character conversion. Each image receives at most one answer, so exact match and top-five recall coincide.

Use a trusted local copy of that release with its [dependencies](https://huggingface.co/OpenGlyph/OpenGlyph-Omni/blob/9b8e067f0e7185a5f6eeba51321f5e94b72f98bc/requirements.txt). The adapter imports Python code from `$OMNI_ROOT`. Run both preparation commands above first.

```sh
python3 -m benchmark.infer --system openglyph-omni --app "$OMNI_ROOT" --device cuda \
  --dataset challenge --output omni-clean --cuda-memory-fraction 0.55
python3 -m benchmark.infer --system openglyph-omni --app "$OMNI_ROOT" --device cuda \
  --dataset challenge-styles --output omni-styles --cuda-memory-fraction 0.55
python3 -m benchmark.leaderboard score omni-clean/predictions.jsonl
python3 -m benchmark.leaderboard score --track styles omni-styles/predictions.jsonl
```

### Claude Opus 5.5

Evaluated zero-shot on the 477-image clean track via `claude -p --model claude-opus-5-5 --effort medium` with `--input-format stream-json --tools "" --strict-mcp-config --disable-slash-commands --setting-sources ""`. Each 224 px PNG was sent directly as a base64 image block without preprocessing, external lookup or dialect conversion, prompting for a single shallow Unicode IDS string (rank 1 only; exact match and top-five recall coincide). Training exposure to public CJK fonts and IDS tables is unknown.

### DeepSeek-V4.1-Flash-1214

Evaluated zero-shot on the 477-image clean track via `https://api.deepseek.com/chat/completions` (`model: "deepseek-flash"`, DeepSeek-V4.1-Flash badge `1214`, `reasoning_effort: "low"`, `temperature: 0`). Each 224 px PNG was sent directly as a base64 data URL with the same shallow-IDS prompt as Claude Opus 5.5 (rank 1 only; exact match and top-five recall coincide). On the 210-image stroke-chain track, evaluated with a held-out few-shot `yi-bai/ids` `lv1` stroke-chain syntax prompt (5 examples disjoint from the 105 test glyphs) and `max_tokens: 16384`; 104/210 images emitted an answer and 106/210 exhausted the 16,384-token reasoning budget (counted as misses). Training exposure to public CJK fonts and IDS tables is unknown.

## Unranked pipeline diagnostics

### CHISE hybrid with OvisOCR3

On the clean track, [Morioka's CHISE hybrid pipeline](https://gitlab.nijl.ac.jp/CHISE/ids-recognizer/-/tree/482d7a3e59b4404211be74a4671ca2080aa3351b) (2026-08-14) ran with [ATH-MaaS OvisOCR3](https://huggingface.co/ATH-MaaS/OvisOCR3/tree/17f255e2c8ae6d18d5d5edb0a474bd4ed39aef90) on CUDA. The [outputs](results/chise-ovisocr3/predictions.jsonl) contain 443 single characters and 34 failed predictions with no candidates. No output contained an IDS operator, so this pairing is outside the generation ranking.

| Images | Exact | Top 5 | Component F1 | Tree similarity |
| ---: | ---: | ---: | ---: | ---: |
| 477 | 0.00% | 0.00% | 1.87% | 1.40% |

The [CHISE adapter](PROTOCOL.md) used the hybrid prompts and fallback logic with local vLLM 0.22.1 in place of the HTTP transport. The image preceded the text in the chat template, with thinking disabled, temperature 0, seed 0, a 32,768-token context and up to 1,024 generated tokens per call. The upstream MLX Qwen3.6-27B configuration remains untested.

```sh
python3 -m benchmark.leaderboard score benchmark/results/chise-ovisocr3/predictions.jsonl
```
