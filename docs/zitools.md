# zi.tools (`yi-bai/ids`) Integration Guide

`han2ids-v0.13-zitools` is a single-model glyph-to-IDS checkpoint trained on `yi-bai/ids` (`lv1`) with native `#(...)` stroke chains, `⿻[...]` parameterized operators, and zero `{n}` or `&...;` entity tokens.

## Download (`v0.13.0-zitools`)

- **Browser / Node int8 ONNX (`40.5 MB`):** `han2ids-v0.13-zitools-onnx-int8.tar.gz` (`encoder-int8.onnx` 22.3 MB, `decoder-int8.onnx` 18.2 MB, `itos.json` 79 KB, `forms.json`, `manifest.json`)
- **PyTorch checkpoint (`135 MB`):** `han2ids-v0.13-zitools.pt`

Release page: `https://github.com/mkpoli/han2ids/releases/tag/v0.13.0-zitools`

## Option A — Browser / Node ONNX (Zero GPU Server)

1. Host the 5 static files from `han2ids-v0.13-zitools-onnx-int8.tar.gz` (or fetch from CDN).
2. Preprocess each glyph image to `1 × 3 × 224 × 224` float32 grayscale normalized to `[-1, 1]` (auto-inverting if border median `< 127`, padded on white).
3. Run `encoder-int8.onnx` once, then run grammar-constrained beam search (`k=5`) on `decoder-int8.onnx` with fixed input length `48`:

```js
const BOS = 1, EOS = 2, MAX_LEN = 48;
const ZITOOLS = itos.indexOf('<zitools>');
// Start decoder tokens with [BOS, ZITOOLS], padded with 0 (PAD) to length 48.
// Mask out control tokens (<pad>, <bos>, <unk>, <babel>, <zitools>) and enforce IDC arity.
```

A zero-dependency reference implementation is in `demo/static/{prepare.js,ids.js,inference-worker.js}` (with `normalizeDialect(text, 'zitools', forms)`).

## Option B — Python / Server PyTorch

```python
from han2ids import Han2IDS

reader = Han2IDS("han2ids-v0.13-zitools.pt")
res = reader.read("glyph.png", dialect="zitools")
print(res.ids, f"{res.confidence:.3f}")

# Top-5 candidates:
for cand in reader.read_topk("glyph.png", k=5, dialect="zitools"):
    print(cand.ids, f"{cand.confidence:.3f}")
```

CLI:

```bash
han2ids read glyph.png --checkpoint han2ids-v0.13-zitools.pt --dialect zitools
```
