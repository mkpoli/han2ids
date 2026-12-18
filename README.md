# han2ids

[IDS OCR leaderboard](benchmark/LEADERBOARD.md) · [Run the benchmark](benchmark/LEADERBOARD.md#run-the-benchmark) · [Submit a model](benchmark/LEADERBOARD.md#submit-a-model)

Read an ideographic description sequence (IDS) from a glyph image. One image in,
one sequence out: `⿰𠤕⿱龴疋`.

The base model (`han2ids-v0.7.pt`) targets clean printed Mincho and Song glyphs across Unicode CJK blocks (including Extension J and IRG working sets). Optional lightweight LoRA adapters (`--adapter-dir`, 6 MB total with a frozen-encoder `DomainRouter`) extend coverage to Sans, Kai, Fangsong, Bold, and historical manuscript/stele crops with near-zero overhead on clean printed inputs.

![han2ids v0.3 capability gallery](docs/gallery-v0.3-cover.png)

Status: `han2ids-v0.7` paired with cached-encoder batched beam search and optional routed LoRA adapters (`print-style`, `historical`). Across held-out benchmarks (`component-families-v2.json`), routed `v0.7 + LoRA` reaches 80.90% (81.00% base) on Extension J (vs 71.10% IDScribe), 77.67% (78.33% base) on IRG WS2024 (vs 66.33% IDScribe), 94.84% macro family-v2 (94.76% exact, 97.56% top-5, 96.91% component F1) across six unseen printed styles (DFKai-SB, FangSong, KaiTi, Noto Sans, Shippori ExtraBold, SimHei), 46.57% on held-out historical manuscript and stone-stele crops (555 images, 156 unseen characters), and 66.44% on unseen historical sources (792 images). See the [benchmark results](benchmark/RESULTS.md), [protocol](benchmark/PROTOCOL.md) and [leak audit](docs/leak.md).

The browser demo is at <https://ids.mkpo.li/ocr/>, beside the [IDS Workshop](https://ids.mkpo.li/)
([ids-input](https://github.com/mkpoli/ids-input)), where a reading can be opened and edited.

## Install

```sh
uv sync
mkdir -p models
curl -L -o models/han2ids-v0.7.pt \
  https://github.com/mkpoli/han2ids/releases/download/v0.7.0/han2ids-v0.7.pt
curl -L -o models/adapters-v0.7.tar.gz \
  https://github.com/mkpoli/han2ids/releases/download/v0.7.0/adapters-v0.7.tar.gz
tar -xzf models/adapters-v0.7.tar.gz -C models
```

The base checkpoint is 135 MB and the routed adapter bundle is 6 MB. They are not committed.

## Use

```sh
uv run han2ids samples/疑.png
```

The default checkpoint is `models/han2ids-v0.7.pt`. Point at another with `--checkpoint`, or set
`HAN2IDS_MODEL`. Pass `--adapter-dir models/adapters-v0.7` to enable automatic domain routing across
Mincho/Song (frozen base), non-Mincho printed styles (`print-style` LoRA), and historical crops
(`historical` LoRA). Each line gives the reading of the printed form, the unified reading and the
confidence; see `docs/font-variants.md`. `--json` adds the chosen preprocessing variant;
`--top-k 3` returns ranked beam alternatives; see `docs/multiple-ids.md`. `--no-tta` uses the em-box render only.

```console
$ uv run han2ids samples/疑.png samples/字.png
samples/疑.png	⿰𠤕⿱龴疋	⿰𠤕⿱龴疋	0.956
samples/字.png	⿱宀子	⿱宀子	0.940
```

`--variants` also names the registered form the image draws: a variation sequence with its IVD
collection and identifier, a compatibility ideograph or a regional design. It answers `matched`,
`ambiguous` or `none`, and needs `uv sync --extra variants` with the fonts and Unicode files listed
in `docs/variant-match.md`. `--char` gives the character when the reading names none.
`docs/pair-comparison.md` trains a head that tells apart forms a stroke apart; the match does not
use it yet.

```console
$ uv run han2ids --variants samples/葛.png
samples/葛.png	⿱艹曷	⿱艹曷	0.948	ambiguous	U+845B U+E0100 (Adobe-Japan1 CID+1481); U+845B U+E0102 (Hanyo-Denshi JA1975, Moji_Joho MJ022335); U+845B U+E0107 (Hanyo-Denshi KS352870, Moji_Joho MJ022337)
```

## Architecture

`han2ids` is an encoder–decoder model (`GlyphIDS`, 35.3M parameters) that maps a single 224×224 grayscale glyph image to an ideographic description sequence (IDS).

<p align="center"><img src="demo/static/figures/architecture.svg" width="760" alt="GlyphIDS architecture: a ViT-Small encoder and a four-layer Transformer decoder with grammar-masked beam search"></p>

<p align="center"><em>Figure 1. GlyphIDS architecture. Dashed parts are optional.</em></p>

- **Vision encoder (`src/han2ids/model.py`)**: A `timm` `vit_small_patch16_224.augreg_in21k_ft_in1k` backbone (21.7M parameters, 12 Transformer blocks). It splits the 224×224 grayscale image (replicated to 3 channels, normalized to `[-1, 1]`) into a 14×14 grid of 16×16 patches, yielding 197 memory tokens (1 CLS + 196 spatial patches) at `d_model = 384`.
- **Autoregressive Transformer decoder (`src/han2ids/model.py`)**: Four pre-norm `TransformerDecoderLayer` blocks (6 heads, `d_model = 384`, FFN width 1536, GELU, max length 48; 13.6M parameters). Token embeddings are tied to the output vocabulary projection.
- **Tokenizer and vocabulary (`src/han2ids/tokenizer.py`)**: Character- and component-level vocabulary (~10.8k tokens in the current export) covering special tokens (`<pad>`, `<bos>`, `<eos>`, `<unk>`), dialect control prefixes (`<babel>`, `<zitools>`), Ideographic Description Characters (including parameterized operators such as `⿻[1:]`), Unicode Han characters with optional variation selectors, and `#(…)` stroke chains for unencoded components.
- **Domain routing and LoRA adapters (`src/han2ids/router.py`, `src/han2ids/lora.py`)**: An optional `DomainRouter` (a 2-layer MLP on `[CLS, mean(spatial)]`, ~100K parameters) classifies frozen encoder features into `print-mincho`, `print-style`, or `historical`. When confidence reaches the routing threshold (0.65) for a non-Mincho domain, a rank-16 LoRA adapter activates on encoder attention/MLP and decoder FFN layers; otherwise adapters stay off so clean Mincho/Song inputs run the exact frozen base weights.
- **Grammar-constrained decoding (`src/han2ids/grammar.py`)**: The encoder runs once per view and its memory is cached across decoding steps. At every step, a budget-aware mask tracks open operand slots: step 0 permits only IDC operators, subsequent steps mask tokens whose arity would exceed the remaining length budget, and `<eos>` is allowed only when all slots are filled. Beam search supports multi-view probability averaging, same-axis tree pooling, and optional BabelStone candidate reranking (`src/han2ids/rerank.py`).
- **Browser ONNX pipeline (`scripts/export_onnx.py`, `demo/static/`)**: For client-side inference, the model splits into dynamically quantized int8 `encoder-int8.onnx` (~22 MB) and `decoder-int8.onnx` (~18 MB) running inside a Web Worker on ONNX Runtime Web (WASM + SIMD) with 4-beam grammar-constrained decoding. An optional opset-17 in-graph clean-up module (`src/han2ids/onnx_cleanup.py`) can be folded into `encoder.onnx` for polarity normalization, local paper flattening, contrast stretching, and despeckling.

## Demo

```sh
uv run --extra onnx python scripts/export_onnx.py
uv run python demo/prepare.py
uv run python demo/server.py
```

The page at <http://127.0.0.1:8402> runs the int8 ONNX model in a Web Worker; the first read loads
40.2 MB of models. It cleans and frames each cut, then reads it once without the CLI's four-cut beam search, and it is not the
canonical PyTorch checkpoint. See `demo/README.md` for the page and deployment.

## Browser export

```sh
uv run --extra onnx python scripts/export_onnx.py
```

The script writes a split encoder/decoder, an int8 copy, the vocabulary and a manifest to
`build/onnx/`. The int8 pair totals 40.2 MB; both files are under [Cloudflare Pages' 25 MiB
per-file limit](https://developers.cloudflare.com/pages/platform/limits/). Pass `--checkpoint` to export another model. The int8 copy
of `han2ids-v0.14-zitools-soup.pt` scores within 0.4 points of fp32 on 900 benchmark images; see `docs/v0.14-options.md`. The demo page runs it in a Web Worker with ONNX Runtime Web; the int8
export is not the canonical PyTorch checkpoint.

## Preprocessing

The model reads a 224×224 grayscale image in an em box. A cropped glyph has no em box, so the CLI
tries four placements: the image as given, and the ink fitted at 3%, 8% and 15% margins. It keeps the
reading of the image as given unless that is invalid or a fitted placement scores more than 0.08
above it. v0.5 trained on ink-fitted renders with margins of 6 to 30 px.

## Fonts and data

- [Noto Serif CJK JP](https://github.com/notofonts/noto-cjk), SIL OFL 1.1.
- [IPAmj Mincho](https://moji.or.jp/mojikiban/font/), IPA Font License v1.0. `scripts/fetch_fonts.py`
  downloads Ver.006.01 and checks its MD5.
- [Jigmo](https://kamichikoichi.github.io/jigmo/), CC0 1.0.
- BabelStone IDS labels, public domain, in `data/babelstone-ids.tsv.gz`.

Of the 97,680 Han records, Jigmo covers all 97,680 and IPAmj covers 52,518, adding none. The labels
contain 10,398 distinct characters; Jigmo covers all and IPAmj covers 8,379. IPAmj is useful as a
second Mincho style, not as extra coverage.

The v0.5 checkpoint is attached to the [v0.5.0 release](https://github.com/mkpoli/han2ids/releases/tag/v0.5.0);
the repository does not carry the 135 MB file. [Hugging Face](https://huggingface.co/mkpoli/han2ids-v0.5)
mirrors it with the ONNX exports.

## Training

The encoder starts from timm's [`vit_small_patch16_224.augreg_in21k_ft_in1k`](https://huggingface.co/timm/vit_small_patch16_224.augreg_in21k_ft_in1k) ([Steiner et al. 2021](https://arxiv.org/abs/2106.10270)), a ViT-Small pretrained on ImageNet-21k and fine-tuned on ImageNet-1k. v0.3 trained the decoder from scratch; every later release continues an earlier checkpoint with the whole model unfrozen.

### Method

- **Objective:** next-token cross-entropy with teacher forcing and label smoothing 0.05.
- **Optimizer:** AdamW with weight decay 0.05, gradient clipping at 1.0 and bfloat16 autocast. The encoder has a lower learning rate than the decoder.
- **Schedule:** linear warm-up over the first 1/15 of the steps (at least 150), then cosine decay to 5% of the peak rate.
- **Split:** a SHA-256 hash of the character assigns 90% to training, 5% to validation and 5% to test. Extension J and HNG sources 15, 25 and 26 stay out of training.

| | `v0.13-zitools` | `v0.14-zitools` |
| --- | ---: | ---: |
| Starting checkpoint | v0.12 | v0.13 |
| Epochs | 2 | 2 |
| Batch size | 64 | 48 |
| Optimizer steps | 10,722 | 13,978 |
| Encoder / decoder learning rate | 1e-5 / 6e-5 | 1.5e-5 / 4e-5 |
| Renders with simulated scan damage | 25% | 50%; 25% for stroke chains and parameterized operators |
| Distillation from the starting checkpoint | none | KL on clean views, weight 0.5, temperature 1.5 |
| Released weights | epoch 2 | average of epochs 1 and 2 |

### Training set

Images per epoch, repeats included. Labels are [yi-bai/ids](https://github.com/yi-bai/ids) `lv1`.

<p align="center"><img src="demo/static/figures/training-set.svg" width="640" alt="Training images per epoch by source for v0.13 and v0.14"></p>

<p align="center"><em>Figure 2. Training images per epoch by source.</em></p>

| Source | v0.13 | v0.14 |
| --- | ---: | ---: |
| Font renders: Noto Serif CJK, IPAmj Mincho, Jigmo and 16 style faces | 223,227 | 217,977 |
| Randomly composed glyphs of two or three components | 45,000 | 45,000 |
| Handwriting drawn from [MakeMeAHanzi](https://github.com/skishore/makemeahanzi) strokes (Arphic Public License) | 25,695 | 25,695 |
| Historical glyphs from the [HNG basic dataset](https://github.com/chise/hng-basic-data) (CC BY-SA 4.0) | 21,818 | 21,818 |
| Composed glyphs with `#(…)` stroke chains or `[…]` operators | 17,465 | 25,000 |
| Real-world crops | 9,930 | 0 |
| **Total** | **343,135** | **335,490** |

### Version history

<p align="center"><img src="demo/static/figures/lineage.svg" width="960" alt="Checkpoint lineage from the ImageNet ViT-Small through v0.14-zitools, with epochs and label set per release"></p>

<p align="center"><em>Figure 3. Checkpoint lineage. Each release continues the one before it.</em></p>

| Version | Continues | Epochs | Change | Script |
| --- | --- | ---: | --- | --- |
| v0.3 | ImageNet encoder | 4 | Decoder trained from scratch on Noto, IPAmj and Jigmo | `train_fonts_v3.py` |
| v0.4 | v0.3 | 6 | Per-font label corrections | `train_fonts_v4.py` |
| v0.5 | v0.4 | 3 | Ink-fitted renders and composed glyphs | `train_v5.py` |
| v0.7 | v0.5 | 3 | Regional serif fonts, ternary and enclosing layouts | `train_v7.py` |
| v0.8 | v0.7 | 2 | Nested compositions; averaged 50/50 with v0.7 | `train_v8.py` |
| v0.8-superset | v0.8 | 2 | yi-bai/ids labels alongside BabelStone, selected by a prefix token | `train_v8_superset.py` |
| v0.10 | v0.8-superset | 2 | Style fonts, handwriting, historical glyphs and scan damage | `train_v9.py` |
| v0.11-zitools | v0.10 | 2 | yi-bai/ids labels only; vocabulary extended for stroke chains and parameterized operators | `train_zitools.py` |
| v0.12-zitools | v0.11 | 2 | Composed glyphs with special syntax, regional forms | `train_zitools.py` |
| v0.13-zitools | v0.12 | 2 | Randomly composed glyphs, more real-world crops | `train_zitools.py` |
| v0.14-zitools | v0.13 | 2 | Heavier scan damage, distillation, averaged epochs | `train_zitools.py` |

v0.6 and v0.9 are side branches that no later release continues. The LoRA adapters train on the frozen v0.7 base at rank 16 with AdamW at 5e-4: 8 epochs for `print-style` and 10 for `historical`. Earlier measurements are in [`docs/training.md`](docs/training.md).

## Licence

Code MIT. Fonts and labels keep their own terms; see `NOTICE.md` and `LICENSES/`.
