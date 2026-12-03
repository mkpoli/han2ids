# Models

`han2ids-v0.5.pt` is the default base checkpoint (135 MB), optionally paired with `adapters-v0.5/` (`router.pt` + `adapter-print-style.pt` + `adapter-historical.pt`, 6 MB total) for multi-style and historical routing. Earlier and experimental checkpoints (`v0.1`–`v0.6`) are kept locally for comparison. They are not committed; keep them in this folder.

It is a `GlyphIDS` state dict with `itos` and `args` (`encoder`, `max_len`). The architecture is the
ViT-S/16 encoder and 4-layer decoder in `src/han2ids/model.py`.

Publish the checkpoint separately when it is ready; the repository only carries the loader.
