# Models

Checkpoints are not committed; keep them in this folder. Each is a `GlyphIDS` state dict with `itos` and `args` (`encoder`, `max_len`), for the ViT-S/16 encoder and 4-layer decoder in `src/han2ids/model.py`.

| File | Use |
| --- | --- |
| `han2ids-v0.14-zitools-soup.pt` | Current release, yi-bai/ids labels. The browser export is built from it. |
| `han2ids-v0.7.pt` | The CLI default (`HAN2IDS_MODEL` or `--checkpoint` selects another), BabelStone labels. |
| `adapters-v0.7/` | `router.pt`, `adapter-print-style.pt` and `adapter-historical.pt` (6 MB) for the v0.7 base. |

The adapters were trained on the frozen v0.7 weights. On v0.14-zitools they lower exact match on crop, historical and handwriting tracks and leave printed styles level; see [`docs/v0.14-options.md`](../docs/v0.14-options.md).

Publish a checkpoint separately when it is ready; the repository only carries the loader.
