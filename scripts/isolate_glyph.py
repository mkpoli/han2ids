"""Isolate the central glyph in a book crop.

Removes column rules, red marks, and fragments of the glyphs above and below, then centres
the remaining ink on a white square. Needs SciPy: uv run --with scipy python scripts/isolate_glyph.py SRC DST
(SRC holds inputs.jsonl and images/).
"""
from __future__ import annotations
import hashlib, json, sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as ndi


def otsu(a: np.ndarray) -> int:
    hist = np.bincount(a.ravel(), minlength=256).astype(float)
    w = np.cumsum(hist); m = np.cumsum(hist * np.arange(256)); tot, mt = w[-1], m[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        var = (mt * w - m * tot) ** 2 / (w * (tot - w))
    return int(np.nanargmax(var))


def isolate(im: Image.Image, edge: float = 0.28, side: float = 0.16) -> Image.Image:
    rgb = np.asarray(im.convert("RGB")).astype(int)
    g = np.asarray(im.convert("L"))
    h, w = g.shape
    ink = g <= otsu(g)
    # Red annotation marks and rules: strongly red pixels are not black ink.
    r, gr, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    ink &= ~((r - np.maximum(gr, b) > 40) & (r > 110))
    # Column rules: near-full-height ink columns in the side strips.
    sw = max(2, int(round(side * w)))
    colfrac = ink.mean(axis=0)
    for x in [*range(sw), *range(w - sw, w)]:
        if colfrac[x] >= 0.42:
            ink[:, max(0, x - 1): x + 2] = False
    lab, n = ndi.label(ink, structure=np.ones((3, 3)))
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        ys, xs = sl
        cw, ch = xs.stop - xs.start, ys.stop - ys.start
        in_side = xs.stop <= sw or xs.start >= w - sw
        if in_side and (cw <= max(2, 0.07 * w) or ch >= 0.5 * h):
            ink[lab == i] = False
    # Fragments above and below: cut at the innermost blank row band inside each edge zone.
    rows = ink.sum(axis=1) <= 1
    ez = int(round(edge * h))
    top = max((y for y in range(1, ez) if rows[y] and rows[y - 1] and ink[:y].any()), default=None)
    bot = min((y for y in range(h - ez, h - 1) if rows[y] and rows[y + 1] and ink[y + 1:].any()), default=None)
    if top is not None: ink[:top] = False
    if bot is not None: ink[bot:] = False
    # No blank band: drop components that sit wholly in the outer strip and touch the edge.
    lab, n = ndi.label(ink, structure=np.ones((3, 3)))
    oz = int(round(0.20 * h))
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        ys, xs = sl
        if (ys.start == 0 and ys.stop <= oz) or (ys.stop == h and ys.start >= h - oz):
            ink[lab == i] = False
    if not ink.any():
        return im.convert("L")
    keep = ndi.binary_dilation(ink, iterations=1)
    out = np.where(keep, g, 255).astype(np.uint8)
    ys, xs = np.where(ink)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    box = out[y0:y1, x0:x1]
    s = int(round(max(box.shape) * 1.24))
    canvas = np.full((s, s), 255, np.uint8)
    oy, ox = (s - box.shape[0]) // 2, (s - box.shape[1]) // 2
    canvas[oy:oy + box.shape[0], ox:ox + box.shape[1]] = box
    return Image.fromarray(canvas)


def main(src: Path, dst: Path) -> None:
    (dst / "images").mkdir(parents=True, exist_ok=True)
    rows = []
    for line in (src / "inputs.jsonl").read_text().splitlines():
        r = json.loads(line)
        out = isolate(Image.open(src / r["image"]))
        p = dst / r["image"]; out.save(p)
        rows.append({"sample_id": r["sample_id"], "image": r["image"], "image_sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
    (dst / "inputs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(len(rows), "images ->", dst.name)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
