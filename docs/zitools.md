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
// Mask out control tokens (<pad>, <bos>, <unk>, <zitools>, etc.) and enforce IDC arity.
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

## Source data

- Yi Bai, [yi-bai/ids](https://github.com/yi-bai/ids), `ids_lv1.txt`, [MIT license](../LICENSES/yi-bai-ids-MIT.txt), copyright 2021. LF-normalized SHA-256 `51f78d7d84f52fd73e5bc155c2239b737c58ce627d446894a809f1a36547ae18`.
