"""Isolate the central glyph in a book crop.

Removes column rules and the next column past them, red marks, and fragments of the glyphs above
and below, keeps only the strokes the glyph owns, then centres the remaining ink on a white square.
Needs SciPy: uv run --with scipy python scripts/isolate_glyph.py SRC DST (SRC holds inputs.jsonl and
images/).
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


def owned(ink: np.ndarray, full: np.ndarray) -> np.ndarray:
    """Ink that belongs to the glyph in the box left after the cuts.

    Follows glyph-atlas's dictionary-crop ownership rule. Each stroke is measured whole, before the
    cuts, so the tail of a neighbouring glyph still runs out of the box. A stroke belongs when most
    of it lies inside the box and it does not run far beyond it. A small piece set apart from the
    other strokes must also reach the box's centre.
    """
    # The box comes from the main strokes, so a fragment at the edge cannot widen it.
    lab0, n0 = ndi.label(ink, structure=np.ones((3, 3)))
    sizes = np.bincount(lab0.ravel(), minlength=n0 + 1)
    big = np.flatnonzero(sizes >= 0.06 * sizes[1:].sum())
    main = np.isin(lab0, big[big > 0])
    if main.any():
        # Dots and short strokes close to the main strokes are part of the glyph.
        ys, xs = np.where(main)
        near = max(2.0, 0.14 * max(np.ptp(ys) + 1, np.ptp(xs) + 1))
        while True:
            dist = ndi.distance_transform_edt(~main)
            add = [i for i in range(1, n0 + 1) if not main[lab0 == i].any() and dist[lab0 == i].min() <= near]
            if not add:
                break
            main |= np.isin(lab0, add)
    ys, xs = np.where(main if main.any() else ink)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    size = max(y1 - y0, x1 - x0)
    pad = max(1, round(0.06 * size))
    y0, x0 = max(0, y0 - pad), max(0, x0 - pad)
    y1, x1 = min(ink.shape[0], y1 + pad), min(ink.shape[1], x1 + pad)
    bh, bw = y1 - y0, x1 - x0
    reach = max(2, round(0.17 * size))
    cy, cx = max(1, round(0.075 * bh)), max(1, round(0.075 * bw))
    box = np.zeros_like(ink)
    box[y0:y1, x0:x1] = True
    central = np.zeros_like(ink)
    central[y0 + cy:y1 - cy, x0 + cx:x1 - cx] = True
    lab, n = ndi.label(full, structure=np.ones((3, 3)))
    area = np.bincount(lab.ravel(), minlength=n + 1)
    inside = np.bincount(lab[box], minlength=n + 1)
    mid = np.bincount(lab[central], minlength=n + 1)
    total = int(area[1:][inside[1:] > 0].sum())
    keep = np.zeros(n + 1, bool)
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        if not inside[i]:
            continue
        sy, sx = sl
        extent = max(y0 - sy.start, x0 - sx.start, sy.stop - y1, sx.stop - x1)
        keep[i] = inside[i] >= 0.65 * area[i] and extent <= reach
    # A small piece apart from the kept strokes must reach the centre.
    body = keep[lab]
    for i in np.flatnonzero(keep):
        if area[i] >= 0.03 * total or mid[i] >= 0.18 * area[i]:
            continue
        others = body & (lab != i)
        if not others.any():
            continue
        if ndi.distance_transform_edt(~others)[lab == i].min() > max(2.0, 0.05 * size):
            keep[i] = False
    return keep[lab]


def run_width(row: np.ndarray, x: int) -> int:
    """Length of the horizontal run of ink through column x."""
    if not row[x]:
        return 0
    a = x
    while a > 0 and row[a - 1]:
        a -= 1
    b = x
    while b + 1 < len(row) and row[b + 1]:
        b += 1
    return b - a + 1


def spurs(ink: np.ndarray, zone: int) -> np.ndarray:
    """Remove stroke ends that enter from the top or bottom edge of the crop.

    A glyph in these crops does not reach the edge; ink that does belongs to the glyph above or below.
    Follow each such stroke inward while it stays a single run, and cut it at its narrowest row, where
    it meets the glyph, or wholly if it ends on its own.
    """
    ink = ink.copy()
    h = ink.shape[0]
    for rows in (range(h), range(h - 1, -1, -1)):
        rows = list(rows)[:zone]
        if not ink[rows[0]].any():
            continue
        lab, _ = ndi.label(ink[rows[0]])
        for k in range(1, lab.max() + 1):
            cols = np.flatnonzero(lab == k)
            l, r = cols.min(), cols.max()
            w0 = r - l + 1
            path = [(rows[0], l, r)]
            ended = False
            for y in rows[1:]:
                run, n = ndi.label(ink[y])
                hit = np.unique(run[max(0, l - 1):r + 2])
                hit = hit[hit > 0]
                if len(hit) == 0:
                    ended = True
                    break
                if len(hit) > 1:
                    break
                c = np.flatnonzero(run == hit[0])
                if c.max() - c.min() + 1 > max(1.6 * w0, w0 + 3):
                    break
                l, r = c.min(), c.max()
                path.append((y, l, r))
            else:
                continue  # still a thin run at the zone's end: a long stroke, leave it
            if ended:
                cut = len(path)
            else:
                widths = [b - a + 1 for _, a, b in path]
                cut = len(widths) - int(np.argmin(widths[::-1]))  # through the last row of the neck
                if widths[cut - 1] > max(1, 0.4 * np.median(widths)):
                    continue  # no clear neck: a glyph's own stroke can reach the edge of a tight crop
            for y, a, b in path[:cut]:
                ink[y, a:b + 1] = False
    return ink


def isolate(im: Image.Image, edge: float = 0.28, side: float = 0.16) -> Image.Image:
    rgb = np.asarray(im.convert("RGB")).astype(int)
    g = np.asarray(im.convert("L"))
    h, w = g.shape
    ink = g <= otsu(g)
    dark = ink.copy()
    # Red annotation marks and rules: strongly red pixels are not black ink.
    r, gr, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    ink &= ~((r - np.maximum(gr, b) > 40) & (r > 110))
    # Frame rules: a line across the whole crop near the top or bottom. The longest stroke of a glyph
    # stays well inside the column. Everything past the rule is margin.
    hz = int(round(0.3 * h))
    hrules = []
    for y in [*range(hz), *range(h - hz, h)]:
        win = ink[max(0, y - 1): y + 2].any(axis=0)
        longest = run = 0
        for v in win:
            run = run + 1 if v else 0
            longest = max(longest, run)
        if longest >= 0.82 * w:
            hrules.append(y)
    top_rules = [y for y in hrules if y < h / 2]
    bottom_rules = [y for y in hrules if y >= h / 2]
    if top_rules:
        ink[:max(top_rules) + 2] = False
    if bottom_rules:
        ink[max(0, min(bottom_rules) - 1):] = False
    # Column rules: near-full-height ink columns in the side strips.
    sw = max(2, int(round(side * w)))
    colfrac = ink.mean(axis=0)
    # A rule can lean or break, so also look at three columns together in the outer quarter of each side.
    # It runs the crop's full height, which a stroke of the glyph does not.
    # It is also thinner than a stroke of the glyph.
    band = max(1, round(0.12 * h))
    thin = max(3, 0.045 * w)
    rules = []
    for x in range(w):
        win = ink[:, max(0, x - 1): x + 2].any(axis=1)
        side_rule = (x < sw or x >= w - sw) and colfrac[x] >= 0.42
        full = abs(x - w / 2) > 0.24 * w and win.mean() >= 0.85 and win[:band].any() and win[-band:].any()
        if full:
            longest = run = 0
            for v in win:
                run = run + 1 if v else 0
                longest = max(longest, run)
            full = longest >= 0.45 * h
        if full:
            widths = [run_width(ink[y], x) for y in np.flatnonzero(ink[:, x])]
            full = bool(widths) and float(np.median(widths)) <= thin
        if side_rule or full:
            rules.append(x)
    for x in rules:
        ink[:, max(0, x - 1): x + 2] = False
    # Ink beyond a rule belongs to the next column.
    left = [x for x in rules if x < w / 2]
    right = [x for x in rules if x >= w / 2]
    if left:
        ink[:, :max(left)] = False
    if right:
        ink[:, min(right):] = False
    lab, n = ndi.label(ink, structure=np.ones((3, 3)))
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        ys, xs = sl
        cw, ch = xs.stop - xs.start, ys.stop - ys.start
        in_side = xs.stop <= sw or xs.start >= w - sw
        if in_side and (cw <= max(2, 0.07 * w) or ch >= 0.5 * h):
            ink[lab == i] = False
    full = ink.copy()
    ez = int(round(edge * h))
    oz = int(round(0.20 * h))
    # A second pass finds the blank band that a dropped edge piece was hiding.
    for _ in range(2):
        # Fragments above and below: cut at the innermost blank row band inside each edge zone.
        rows = ink.sum(axis=1) <= 1
        top = max((y for y in range(1, ez) if rows[y] and rows[y - 1] and ink[:y].any()), default=None)
        bot = min((y for y in range(h - ez, h - 1) if rows[y] and rows[y + 1] and ink[y + 1:].any()), default=None)
        if top is not None: ink[:top + 1] = False
        if bot is not None: ink[bot:] = False
        # No blank band: drop components that sit wholly in the outer strip and touch the edge.
        lab, n = ndi.label(ink, structure=np.ones((3, 3)))
        for i, sl in enumerate(ndi.find_objects(lab), 1):
            ys, xs = sl
            if (ys.start == 0 and ys.stop <= oz) or (ys.stop == h and ys.start >= h - oz):
                ink[lab == i] = False
    if ink.any():
        mine = spurs(ink, ez)
        mine &= owned(mine, full) if mine.any() else mine
        # Glyphs that touch a neighbour share its strokes. Keep them when the rule would take most of the glyph.
        if mine.sum() >= 0.6 * ink.sum():
            ink = mine
    if not ink.any():
        return im.convert("L")
    # Grow by a pixel for soft edges, but never back into ink that was removed.
    keep = ndi.binary_dilation(ink, iterations=1) & ~(dark & ~ink)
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
