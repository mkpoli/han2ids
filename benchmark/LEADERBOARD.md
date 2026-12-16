# IDS OCR leaderboard

**IDS OCR v1** · 1,823 glyph images · two tracks · BabelStone · public, unreviewed labels

[Clean renders](https://ids.mkpo.li/ocr/benchmark?track=clean) use the [ranked candidate sample](results/candidates/dataset/subset.json). [Other styles](https://ids.mkpo.li/ocr/benchmark?track=styles) pairs each character in [Shippori Mincho B1 ExtraBold and Noto Sans CJK JP](results/styles/dataset/fonts.json). The character sets differ, so each track has its own ranking.

<!-- standings -->

### Clean renders · 477 images · 256 characters

| Rank | Model · predictions | Exact | Same-axis structure | Top 5 | Component F1 | Tree similarity |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 1 | [han2ids v0.7](entries/han2ids-v07.jsonl) | 86.33% | 86.33% | 92.38% | 92.40% | 93.82% |
| 1 | [han2ids v0.7 (two views)](entries/han2ids-v07-pooled.jsonl) | 86.33% | 86.33% | 92.19% | 92.28% | 93.69% |
| 3 | [han2ids v0.5](results/candidates/runs/candidates-han-v05/predictions.jsonl) | 84.11% | 84.11% | 90.82% | 91.15% | 92.94% |
| 4 | [han2ids v0.13 (reranked)](entries/han2ids-v013-babelstone.jsonl) | 78.39% | 78.78% | 86.91% | 87.46% | 89.64% |
| 5 | [han2ids v0.13-zitools](entries/han2ids-v013-zitools.jsonl) | 74.09% | 74.48% | 86.91% | 85.25% | 88.16% |
| 6 | [IDScribe v1.0.0 (Kushim-Jiang)](entries/idscribe-v1.jsonl) | 70.70% | 71.48% | 74.35% | 84.08% | 86.95% |
| 7 | [OpenGlyph-Omni (Long20k)](entries/openglyph-omni.jsonl) | 69.01% | 69.01% | 69.01% | 82.06% | 86.39% |
| 8 | [PP-OCRv6 Hanzi IDS (fang718)](results/candidates/runs/candidates-glyphstudio/predictions.jsonl) | 59.57% | 60.35% | 63.48% | 76.11% | 80.39% |

### Other styles · 1,346 images · 673 characters

| Rank | Model · predictions | Exact | Same-axis structure | Top 5 | Component F1 | Tree similarity |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 1 | [han2ids v0.7 (two views)](entries/styles/han2ids-v07-pooled.jsonl) | 92.35% | 92.35% | 96.66% | 95.42% | 96.38% |
| 2 | [han2ids v0.5](entries/styles/han2ids-v05.jsonl) | 92.05% | 92.05% | 95.99% | 95.28% | 96.31% |
| 3 | [han2ids v0.7](entries/styles/han2ids-v07.jsonl) | 91.83% | 91.83% | 96.51% | 95.23% | 96.28% |
| 4 | [han2ids v0.13 (reranked)](entries/styles/han2ids-v013-babelstone.jsonl) | 87.37% | 87.37% | 91.08% | 92.87% | 94.44% |
| 5 | [IDScribe v1.0.0 (Kushim-Jiang)](entries/styles/idscribe-v1.jsonl) | 79.12% | 79.27% | 81.05% | 88.87% | 91.58% |
| 6 | [han2ids v0.13-zitools](entries/styles/han2ids-v013-zitools.jsonl) | 79.05% | 79.05% | 91.08% | 88.59% | 91.55% |
| 7 | [OpenGlyph-Omni (Long20k)](entries/styles/openglyph-omni.jsonl) | 72.07% | 72.07% | 72.07% | 84.58% | 88.59% |
| 8 | [PP-OCRv6 Hanzi IDS (fang718)](results/styles/runs/styles-glyphstudio/predictions.jsonl.gz) | 70.73% | 70.73% | 72.88% | 82.99% | 86.56% |

<!-- /standings -->

## Run the benchmark

Use Python 3.10 or newer. The preparation and scoring commands use the standard library. Download the [repository](https://github.com/mkpoli/han2ids) at the revision containing this guide and run these commands from the repository root.

```sh
python3 -m benchmark.leaderboard prepare challenge
python3 -m benchmark.leaderboard score benchmark/entries/idscribe-v1.jsonl
```

The first command verifies the input manifest and each PNG against SHA-256 hashes, then writes the images and `challenge/inputs.jsonl` to a new directory. The second reproduces the IDScribe row.

For matched styles, select the same track during preparation and scoring.

```sh
python3 -m benchmark.leaderboard prepare --track styles challenge-styles
python3 -m benchmark.leaderboard score --track styles benchmark/entries/styles/idscribe-v1.jsonl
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

Run `python3 -m benchmark.leaderboard build` and commit the regenerated `benchmark/LEADERBOARD.md` and `demo/static/leaderboard.json`. Maintainers reproduce scores from the submitted predictions with the frozen v1 scorer and review the run note before listing the entry. Submit data only, with permission to redistribute it.

## Ranking rules

- Generate predictions from the image alone. Sample IDs, hashes, reference labels and other entries' outputs may never supply answers. Runs trained or tuned on these evaluation images or their answer pairs belong outside the ranking.
- Every sample must appear once. Missing, extra or repeated IDs invalidate the submission. Ranks start at 1 and are consecutive. Repeated strings consume a slot. Failed reads score zero.
- Exact match compares the first prediction directly with the preferred reference string. Top 5 counts a hit anywhere in the submitted list. The scorer applies no dialect conversion. Report any conversion used by the reader.
- Same-axis structure compares the first prediction with the reference after flattening nested rows or columns. For example, `⿲木日月` and `⿰木⿰日月` agree structurally. Changing the component order, axis or any other operator still counts as a miss.
- Each character contributes equally after averaging its available font images. Rank uses exact match rounded to two decimal percentage points. Ties share a rank. Component F1 and tree similarity use the first prediction and the [protocol's eligibility rules](PROTOCOL.md).
- This open benchmark measures agreement with a specific IDS convention on clean type. Label ambiguity, different decomposition depths and unknown training exposure limit comparisons. See the [font and label credits](../NOTICE.md), [sampling record](results/candidates/dataset/subset.json), [source and review notes](RESULTS.md#ranked-candidates) and [training overlap audit](../docs/leak.md).

## Run notes

- **han2ids v0.7 and v0.13-zitools** · [v0.7 weights](https://github.com/mkpoli/han2ids/releases/tag/v0.7.0) and [v0.13 weights](https://github.com/mkpoli/han2ids/releases/tag/v0.13.0-zitools). Single padded view, unified readings, no adapters. The models share training font families with this set. Character overlap across all training stages is uncertain. The zi.tools prefix targets a different convention from the BabelStone references.
- **han2ids v0.7 (two views)** · The [recorded runs](entries/han2ids-v07-pooled.run.json) with [v0.7 weights](https://github.com/mkpoli/han2ids/releases/tag/v0.7.0) average token probabilities across the original view and an ink crop with an 8% margin when available. The search keeps up to five active beams and sums the probabilities of completed beams with equivalent same-axis trees after unification. Each group retains one spelling, so fewer than five candidates can remain and an exact spelling can disappear. Use the v0.7 command below with `--decode beam5-pooled` in place of `--no-tta --decode beam5-batched` and a new output directory.
- **han2ids v0.5 and PP-OCRv6** · Original [candidate runs](results/candidates/runs/) with [settings and exposure notes](RESULTS.md#ranked-candidates). The [v0.5 checkpoint](https://github.com/mkpoli/han2ids/releases/tag/v0.5.0) uses five beams on one view for the style competition. The [archived greedy run](results/styles/runs/styles-han-v05/run.json) has a separate score. [PP-OCRv6](results/styles/runs/styles-glyphstudio/) uses the GlyphStudio 0.1.0 ensemble. Its training overlap is unknown.
- **IDScribe v1.0.0** · Kushim-Jiang's [archived distribution and evaluation details](RESULTS.md), checkpoint `compactStruct_best.pt`, shipped grammar beam 8, first five outputs. The clean submission uses the matching rows of the larger clean run. The styles submission uses the paired style run. Training overlap is unknown.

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
