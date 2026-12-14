# IDS OCR leaderboard

**IDS OCR v1** · 477 printed glyphs · 256 characters · BabelStone · public, unreviewed labels

<!-- standings -->

| Rank | Model · predictions | Exact | Top 5 | Component F1 | Tree similarity |
| ---: | :--- | ---: | ---: | ---: | ---: |
| 1 | [han2ids v0.7](entries/han2ids-v07.jsonl) | 86.33% | 92.38% | 92.40% | 93.82% |
| 2 | [han2ids v0.5](results/candidates/runs/candidates-han-v05/predictions.jsonl) | 84.11% | 90.82% | 91.15% | 92.94% |
| 3 | [han2ids v0.13-zitools](entries/han2ids-v013-zitools.jsonl) | 74.09% | 86.91% | 85.25% | 88.16% |
| 4 | [IDScribe v1.0.0 (Kushim-Jiang)](entries/idscribe-v1.jsonl) | 70.70% | 74.35% | 84.08% | 86.95% |
| 5 | [PP-OCRv6 Hanzi IDS (fang718)](results/candidates/runs/candidates-glyphstudio/predictions.jsonl) | 59.57% | 63.48% | 76.11% | 80.39% |

<!-- /standings -->

## Run the benchmark

Use Python 3.10 or newer. The preparation and scoring commands use the standard library. Download the [repository](https://github.com/mkpoli/han2ids) at the revision containing this guide and run these commands from the repository root.

```sh
python3 -m benchmark.leaderboard prepare challenge
python3 -m benchmark.leaderboard score benchmark/entries/idscribe-v1.jsonl
```

The first command verifies the input manifest and each PNG against SHA-256 hashes, then writes the images and `challenge/inputs.jsonl` to a new directory. The second reproduces the IDScribe row.

Give your recognizer only the pixels listed in `challenge/inputs.jsonl`. Copy the opaque sample ID to your output. Write one UTF-8 JSON object per line in `predictions.jsonl`, with one to five ranked IDS strings or an explicit failure. These are two possible outputs for the first image.

```json
{"sample_id":"01fd01ea1dce0a4d6ca8ededb120b58877c839deaa998ad8acaff40464960195","status":"ok","candidates":[{"rank":1,"text":"⿻山一"},{"rank":2,"text":"⿻凵一"}]}
```

```json
{"sample_id":"01fd01ea1dce0a4d6ca8ededb120b58877c839deaa998ad8acaff40464960195","status":"error","candidates":[]}
```

```sh
python3 -m benchmark.leaderboard score predictions.jsonl
```

## Submit a model

Open a pull request with the prediction file in [entries](entries/), a model name and path relative to `benchmark/` (such as `entries/reader-v1.jsonl`) in [models.json](entries/models.json), and a run note below. Include the model version, weights or release link, inference command, preprocessing, decoding, IDS conversion, external resources and any known training or tuning overlap. For a pipeline, identify each stage and the underlying weights.

Run `python3 -m benchmark.leaderboard build` and commit the regenerated `benchmark/LEADERBOARD.md` and `demo/static/leaderboard.json`. Maintainers reproduce scores from the submitted predictions with the frozen v1 scorer and review the run note before listing the entry. Submit data only, with permission to redistribute it.

## Ranking rules

- Generate predictions from the image alone. Sample IDs, hashes, reference labels and other entries' outputs may never supply answers. Runs trained or tuned on these evaluation images or their answer pairs belong outside the ranking.
- Every sample must appear once. Missing, extra or repeated IDs invalidate the submission. Ranks start at 1 and are consecutive. Repeated strings consume a slot. Failed reads score zero.
- Exact match compares the first prediction directly with the preferred reference string. Top 5 counts a hit anywhere in the submitted list. The scorer applies no dialect conversion. Report any conversion used by the reader.
- Each character contributes equally after averaging its available font images. Rank uses exact match rounded to two decimal percentage points. Ties share a rank. Component F1 and tree similarity use the first prediction and the [protocol's eligibility rules](PROTOCOL.md).
- This open benchmark measures agreement with a specific IDS convention on clean type. Label ambiguity, different decomposition depths and unknown training exposure limit comparisons. See the [font and label credits](../NOTICE.md), [sampling record](results/candidates/dataset/subset.json), [source and review notes](RESULTS.md#ranked-candidates) and [training overlap audit](../docs/leak.md).

## Run notes

- **han2ids v0.7 and v0.13-zitools** · [v0.7 weights](https://github.com/mkpoli/han2ids/releases/tag/v0.7.0) and [v0.13 weights](https://github.com/mkpoli/han2ids/releases/tag/v0.13.0-zitools). Single padded view, unified readings, no adapters. The models share training font families with this set. Character overlap across all training stages is uncertain. The zi.tools prefix targets a different convention from the BabelStone references.
- **han2ids v0.5 and PP-OCRv6** · Original [candidate runs](results/candidates/runs/) with [settings and exposure notes](RESULTS.md#ranked-candidates). PP-OCRv6 uses the GlyphStudio 0.1.0 ensemble. Its training overlap is unknown.
- **IDScribe v1.0.0** · Kushim-Jiang's [archived distribution and evaluation details](RESULTS.md), checkpoint `compactStruct_best.pt`, shipped grammar beam 8, first five outputs. These predictions are the matching rows of the clean run. Training overlap is unknown.

To reproduce the v0.7 and v0.13 runs with the [project dependencies](../README.md), place both checkpoints in `models/` and run

```sh
python3 -m benchmark.infer --system han2ids --dataset challenge --output run-v07 \
  --checkpoint models/han2ids-v0.7.pt --device cuda --no-tta --decode beam5-batched --batch-size 16
python3 -m benchmark.infer --system han2ids --dataset challenge --output run-v013 \
  --checkpoint models/han2ids-v0.13-zitools.pt --device cuda --no-tta --dialect zitools --decode beam5-batched --batch-size 16
python3 -m benchmark.leaderboard score run-v07/predictions.jsonl
python3 -m benchmark.leaderboard score run-v013/predictions.jsonl
```

The published files retain IDs, status, ranks and texts. The scorer reports the SHA-256 of the submitted bytes, so extra inference metadata changes the digest.
