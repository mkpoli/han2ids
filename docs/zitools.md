# zi.tools (`yi-bai/ids`) Integration Guide

`han2ids-v0.14-zitools` is a single-model glyph-to-IDS checkpoint trained on `yi-bai/ids` (`lv1`) with native `#(...)` stroke chains, `⿻[...]` parameterized operators, noise/woodblock robustness for unpreprocessed inputs, and zero `{n}` or `&...;` entity tokens.

## Download (`v0.14.0-zitools`)

- **Browser / Node int8 ONNX (`40.5 MB` uncompressed, `29 MB` `.tar.gz`):** `han2ids-v0.14-zitools-onnx-int8.tar.gz` (`encoder-int8.onnx` 22.3 MB, `decoder-int8.onnx` 18.2 MB, `itos.json` 81 KB, `forms.json`, `manifest.json`)
- **PyTorch checkpoint (`151 MB`):** `han2ids-v0.14-zitools-soup.pt`

Release page: `https://github.com/mkpoli/han2ids/releases/tag/v0.14.0-zitools`

## Option A — Browser / Node ONNX (Zero GPU Server)

1. Host the 5 static files from `han2ids-v0.14-zitools-onnx-int8.tar.gz` (or fetch from CDN). The ONNX input/output contract is identical to `v0.13.0-zitools`, so existing hosts only need to swap the files.
2. Convert each glyph image to `1 × 3 × 224 × 224` float32 grayscale normalized to `[-1, 1]` (auto-inverting if border median `< 127`, padded on white). `v0.14` is trained to handle raw unpreprocessed scans (dark speckles, border intrusions, cut-offs, and low-resolution JPEG crops) directly; `demo/static/prepare.js` adds full paper flattening, contrast levels, despeckling, deskewing, and tight ink-box framing for hosts that want client-side clean-up.
3. Run `encoder-int8.onnx` once, then run grammar-constrained beam search (`k=5`) on `decoder-int8.onnx` with fixed input length `48`:

```js
const BOS = 1, EOS = 2, MAX_LEN = 48;
const ZITOOLS = itos.indexOf('<zitools>');
// Start decoder tokens with [BOS, ZITOOLS], padded with 0 (PAD) to length 48.
// Mask out control tokens (<pad>, <bos>, <unk>, <babel>, <zitools>) and enforce IDC arity.
```

A zero-dependency reference implementation is in `demo/static/{prepare.js,ids.js,inference-worker.js}` (with `normalizeDialect(text, 'zitools', forms)`).

## Option B — Python and CLI

```python
from PIL import Image
from han2ids.infer import Han2IDS

reader = Han2IDS("han2ids-v0.14-zitools-soup.pt")
with Image.open("glyph.png") as glyph:
    result = reader.read(glyph, dialect="zitools")
    candidates = reader.read_topk(glyph, k=5, dialect="zitools")
print(result.ids, result.confidence)
for candidate in candidates:
    print(candidate.ids, candidate.confidence)
```

```sh
han2ids glyph.png --checkpoint han2ids-v0.14-zitools-soup.pt --dialect zitools
```

## Unpreprocessed Benchmark (`v0.14` vs `v0.13`, greedy, minimal polarity + pad)

| Track | Images | `v0.13` raw | `v0.14-soup` raw | Delta |
| --- | ---: | ---: | ---: | ---: |
| `yibai-lv1-test` (general) | 500 | 87.00% | **88.00%** | +1.00 |
| `yibai-lv1-test` + dark specks | 538 | 79.93% | **83.83%** | +3.90 |
| `yibai-lv1-test` + combined noise | 538 | 72.86% | **78.81%** | +5.95 |
| `yibai-syntax-synth-500` (`#()`/`[]`) | 500 | 33.40% | **35.60%** | +2.20 |
| `evidence-crops-1000` | 1,000 | 39.50% | **40.30%** | +0.80 |
| `extj` (zero-shot) | 1,000 | 79.90% | **80.30%** | +0.40 |
| `ws2024` (zero-shot) | 300 | 76.33% | **77.33%** | +1.00 |
| `historical-source-disjoint` | 792 | **61.24%** | 61.11% | -0.13 |

## BabelStone reranking

For BabelStone output, the optional reranker selects the zi.tools decoder prefix and preserves raw spellings. It moves an existing alternative to first place only when it matches the preferred spelling after [form unification](../src/han2ids/forms.py). Otherwise the order stays unchanged.

```sh
han2ids glyph.png --checkpoint han2ids-v0.14-zitools-soup.pt --no-tta --top-k 5 --rerank-babelstone
```

```python
with Image.open("glyph.png") as glyph:
    readings = reader.read_topk(glyph, k=5, tta=False, babelstone_rerank=True)
print(readings[0].ids)
```

Use raw output and unmerged beams with at least two candidates. Original confidence values travel with each candidate, so sorting again by confidence would undo the promotion. The default reader and browser output stay unchanged.

### Replay on public predictions

| Track | Exact | Reranked exact | Top 5, both orders | Newly correct images | Lost correct images |
| --- | ---: | ---: | ---: | ---: | ---: |
| [v0.14 clean renders](../benchmark/entries/han2ids-v014-zitools.jsonl) | 76.82% | 80.86% | 87.43% | 30 | 0 |
| [v0.14 other styles](../benchmark/entries/styles/han2ids-v014-zitools.jsonl) | 79.42% | 87.89% | 91.23% | 114 | 0 |
| [v0.13 clean renders](../benchmark/entries/han2ids-v013-zitools.jsonl) | 74.09% | 78.39% | 86.91% | 30 | 0 |
| [v0.13 other styles](../benchmark/entries/styles/han2ids-v013-zitools.jsonl) | 79.05% | 87.37% | 91.08% | 112 | 0 |

These offline replays use the [published unified beams](../benchmark/LEADERBOARD.md#run-notes) and stay outside the [competition ranking](../benchmark/LEADERBOARD.md#ranking-rules). Percentages average by character, while the last two columns count images. Agreement with these unreviewed labels measures a particular spelling convention.

Supply raw or unified beams before zi.tools conversion collapses alternative spellings. From the repository root with the package installed, choose fresh output paths for each replay. The command prints the SHA-256 digests of the original predictions, rule table and output.

```sh
python -m benchmark.rerank benchmark/entries/han2ids-v014-zitools.jsonl --out clean-reranked.jsonl
python -m benchmark.leaderboard score clean-reranked.jsonl
python -m benchmark.rerank benchmark/entries/styles/han2ids-v014-zitools.jsonl --out styles-reranked.jsonl
python -m benchmark.leaderboard score --track styles styles-reranked.jsonl
```

### Rebuild the rule table

The [builder](../scripts/build_babelstone_reranker.py) compares children at the same position under identical operators, requiring the other siblings to match. It excludes substitutions to unencoded placeholders. A substitution needs at least three supporting training characters and 75% of votes, including unchanged spellings.

A match on a whole subtree takes precedence over matches inside it.

The [training split](../scripts/train_v9.py) excludes Extension J, validation and test characters. The builder also discards training pairs sharing a unified spelling with a held-out source, target or [label override](../data/label-overrides.tsv). The 87,723 remaining pairs yield [105 rules](../src/han2ids/babelstone-rerank.tsv).

On 4,831 validation pairs, the preferred spelling alone matched 4,350 targets, up from 4,046. This text comparison informed the thresholds. The OCR reranker additionally requires the model to have emitted that spelling.

With the training dependencies installed, supply the pinned lv1 file and compare the result with the packaged table.

```sh
python scripts/build_babelstone_reranker.py ids_lv1.txt --out rebuilt.tsv
cmp rebuilt.tsv src/han2ids/babelstone-rerank.tsv
```

- Yi Bai, [yi-bai/ids](https://github.com/yi-bai/ids), `ids_lv1.txt`, [MIT license](../LICENSES/yi-bai-ids-MIT.txt), copyright 2021. LF-normalized SHA-256 `51f78d7d84f52fd73e5bc155c2239b737c58ce627d446894a809f1a36547ae18`.
- Andrew West, [BabelStone IDS](https://www.babelstone.co.uk/CJK/IDS.TXT), [2025-06-27 snapshot](../data/IDS.TXT). The builder takes the first usable sequence for each character.
