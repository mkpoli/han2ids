"""Isolate the central glyph in a book crop.

Removes column rules and the next column past them, red marks, and fragments of the glyphs above
and below, keeps only the strokes the glyph owns, then centres the remaining ink on a white square.
When the crops of the glyphs above and below are given, each stroke is measured across all three
and kept only if most of it lies in this glyph's cell.
Needs SciPy: uv run --with scipy python scripts/isolate_glyph.py SRC DST (SRC holds inputs.jsonl and
images/; optional context/<sample_id>-above.png and -below.png hold the neighbouring crops).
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


def offset(ours: np.ndarray, theirs: np.ndarray, above: bool) -> tuple[int, int] | None:
    """Where a neighbouring crop from the same column sits in this crop's frame, as (dy, dx).

    Crops of one column are cut from the same page, so their overlap matches pixel for pixel.
    """
    h, w = ours.shape
    th, tw = theirs.shape
    a, b = ours.astype(int), theirs.astype(int)
    best = None
    for dy in (range(-th + 8, -th // 3) if above else range(h // 3, h - 8)):
        for dx in range(-4, 5):
            y0, y1, x0, x1 = max(0, dy), min(h, dy + th), max(0, dx), min(w, dx + tw)
            if x1 - x0 < w // 2:
                continue
            pa, pb = a[y0:y1, x0:x1], b[y0 - dy:y1 - dy, x0 - dx:x1 - dx]
            m = (pa < 128) | (pb < 128)
            if m.sum() < 15:
                continue
            e = float(np.abs(pa - pb)[m].mean())
            if best is None or e < best[0]:
                best = (e, dy, dx)
    return (best[1], best[2]) if best and best[0] <= 2 else None


def cell_owned(ink: np.ndarray, g: np.ndarray, cut: np.ndarray, threshold: int,
               above: np.ndarray | None, below: np.ndarray | None) -> tuple[np.ndarray, int, int]:
    """Ink of this glyph, judged with the neighbouring crops above and below.

    The crops of a column split it into cells that meet halfway through the overlap of two crops,
    but a glyph can run past its cell. So each glyph is judged by its core, the middle of its cell,
    and each stroke, measured whole across the stitched column, by the cores it reaches. A stroke
    that reaches only this core is kept whole and one that reaches only a neighbour's is dropped. A
    stroke that joins both, or holds a real share of this cell's ink, is cut at its narrowest row
    between them. A piece that reaches no core
    goes with the nearer glyph. Returns the ink and the cell's top and bottom rows.
    """
    h, w = ink.shape
    parts = []
    top, bot = 0, h
    for img, is_above in ((above, True), (below, False)):
        if img is None:
            continue
        at = offset(g, img, is_above)
        if at is None:
            continue
        dy, dx = at
        if is_above:
            top = (dy + img.shape[0]) // 2
        else:
            bot = h - (h - dy + 1) // 2
        parts.append((img, dy, dx))
    if not parts:
        return ink, 0, h
    y0 = min([0] + [dy for _, dy, _ in parts])
    y1 = max([h] + [dy + img.shape[0] for img, dy, _ in parts])
    col = np.zeros((y1 - y0, w), bool)
    for img, dy, dx in parts:
        theirs = img <= threshold
        xs0, xs1 = max(0, dx), min(w, dx + img.shape[1])
        col[dy - y0:dy - y0 + img.shape[0], xs0:xs1] = theirs[:, xs0 - dx:xs1 - dx]
    col &= ~cut
    col[-y0:-y0 + h] = ink
    # Rows in the stitched column: this core, and the cores of the glyphs above and below.
    t, b = top - y0, bot - y0
    margin, deep = round(0.25 * (bot - top)), round(0.3 * (bot - top))
    core_t = t + margin if top else t
    core_b = b - margin if bot != h else b
    rows = np.arange(len(col))[:, None]
    ours = (rows >= core_t) & (rows < core_b)
    up = (rows < t - deep) if top else np.zeros_like(ours)
    down = (rows >= b + deep) if bot != h else np.zeros_like(ours)
    lab, n = ndi.label(col, structure=np.ones((3, 3)))
    reach = [np.bincount(lab[np.broadcast_to(m, col.shape)], minlength=n + 1) for m in (ours, up, down)]
    # A stroke with a real share of this cell's ink is part of this glyph even when it starts below
    # the core: the foot of a glyph can be joined to the head of the next one.
    in_cell = np.bincount(lab[t:b].ravel(), minlength=n + 1)
    in_cell[0] = 0
    # A sparse glyph has little ink, so the share also has a floor: 3% of the cell's area.
    share = max(0.06 * in_cell.sum(), 0.03 * (bot - top) ** 2)
    out = np.zeros_like(col)
    other = np.zeros_like(col)
    loose = []
    # Rows with no ink in the middle of the column, so that rules at the sides do not fill them.
    mid = col[:, int(0.15 * w):int(0.85 * w)].sum(axis=1) <= 1
    for i in range(1, n + 1):
        mine, above_core, below_core = (r[i] > 0 for r in reach)
        if not mine and in_cell[i] >= share:
            # ...unless a blank band sets it apart from this core.
            ys = np.flatnonzero((lab == i).any(axis=1))
            gap = range(ys.max() + 1, core_t) if above_core else range(core_b, ys.min())
            mine = not any(mid[r] for r in gap)
        piece = lab == i
        if not (above_core or below_core):
            if mine:
                out |= piece
            else:
                loose.append(i)
            continue
        if not mine:
            other |= piece
            continue
        # Joined to a neighbour: cut at the narrowest row near the boundary. Searching the whole margin
        # would find the thin head of this glyph's own foot.
        keep = piece.copy()
        count = piece.sum(axis=1)
        near = max(2, round(0.1 * (bot - top)))
        if above_core:
            span = [r for r in range(max(0, t - deep), min(core_t, t + near + 1)) if count[r]]
            if span:
                neck = min(span, key=lambda r: (count[r], abs(r - t)))
                keep[:neck + 1] = False
        if below_core:
            span = [r for r in range(max(core_b, b - near), min(len(col), b + deep)) if count[r]]
            if span:
                neck = min(span, key=lambda r: (count[r], abs(r - b)))
                keep[neck:] = False
        out |= keep
        other |= piece & ~keep
    if loose and out.any():
        # Glyphs are usually set apart by a blank band of rows. Take the band nearest each boundary.
        def band(edge: int) -> float | None:
            runs, start = [], None
            for y in range(max(0, edge - deep), min(len(col), edge + deep + 1)):
                if mid[y] and start is None:
                    start = y
                if not mid[y] and start is not None:
                    runs.append((start, y - 1))
                    start = None
            if start is not None:
                runs.append((start, min(len(col), edge + deep + 1) - 1))
            return min(((a + b2) / 2 for a, b2 in runs), key=lambda c: abs(c - edge), default=None)
        split = {"top": band(t) if top else None, "bot": band(b) if bot != h else None}
        # A band can be a gap within one glyph, such as the one above the 口 of 言. When the pieces
        # between it and the boundary hold a real share of ink, they go with the cell they lie in.
        by_cell = {"top": False, "bot": False}
        for side, s in split.items():
            if s is None:
                continue
            e = t if side == "top" else b
            rows = slice(min(e, int(s)), max(e, int(s) + 1))
            if np.isin(lab[rows], loose).sum() >= share:
                split[side], by_cell[side] = None, True
        d_ours = ndi.distance_transform_edt(~out)
        d_theirs = ndi.distance_transform_edt(~other) if other.any() else np.full(col.shape, np.inf)
        for i in loose:
            piece = lab == i
            cy = np.flatnonzero(piece.any(axis=1)).mean()
            side = "top" if abs(cy - t) < abs(cy - b) else "bot"
            do, dt = d_ours[piece].min(), d_theirs[piece].min()
            # A dot is placed by its nearest ink. A stroke's tip can come close to the other glyph,
            # so a long piece is judged by its body.
            mo, mt = np.median(d_ours[piece]), np.median(d_theirs[piece])
            ys, xs = np.flatnonzero(piece.any(axis=1)), np.flatnonzero(piece.any(axis=0))
            long = max(np.ptp(ys), np.ptp(xs)) + 1 >= 0.25 * (bot - top)
            in_cell = cy >= t if side == "top" else cy < b
            if mo * 2 <= mt or mt * 2 <= mo:
                mine = mo < mt
            elif not long and (do * 2 <= dt or dt * 2 <= do):
                # Twice as close to one glyph: that settles it, even across a band inside a glyph.
                mine = do < dt
            elif by_cell[side]:
                mine = in_cell
            elif split[side] is not None:
                mine = cy > split[side] if side == "top" else cy < split[side]
            elif long:
                # It stays with the cell it lies in unless its body is clearly nearer the other glyph.
                mine = mt * 1.5 > mo if in_cell else mo * 1.5 <= mt
            else:
                # No blank band: a piece goes with the nearer glyph. Past the boundary it must touch
                # this one or be clearly nearer to it.
                beyond = cy < t if side == "top" else cy >= b
                mine = do <= 4 or do * 1.5 <= dt if beyond else do <= dt
            if mine:
                out |= piece
    return out[-y0:-y0 + h], top, bot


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
        if not rows or not ink[rows[0]].any():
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


def isolate(im: Image.Image, edge: float = 0.28, side: float = 0.16,
            above: Image.Image | None = None, below: Image.Image | None = None) -> Image.Image:
    rgb = np.asarray(im.convert("RGB")).astype(int)
    g = np.asarray(im.convert("L"))
    h, w = g.shape
    threshold = otsu(g)
    ink = g <= threshold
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
        longest = run = 0
        for v in win:
            run = run + 1 if v else 0
            longest = max(longest, run)
        # A stroke of the glyph near the side can fill half the strip's rows, but not in one run.
        side_rule = (x < sw or x >= w - sw) and colfrac[x] >= 0.42 and longest >= 0.45 * h
        full = abs(x - w / 2) > 0.24 * w and win.mean() >= 0.85 and win[:band].any() and win[-band:].any()
        if full:
            full = longest >= 0.45 * h
        if full:
            widths = [run_width(ink[y], x) for y in np.flatnonzero(ink[:, x])]
            full = bool(widths) and float(np.median(widths)) <= thin
        if side_rule or full:
            rules.append(x)
    cut = np.zeros(w, bool)
    for x in rules:
        cut[max(0, x - 1): x + 2] = True
    # Ink beyond a rule belongs to the next column.
    left = [x for x in rules if x < w / 2]
    right = [x for x in rules if x >= w / 2]
    if left:
        cut[:max(left)] = True
    if right:
        cut[min(right):] = True
    ink[:, cut] = False
    lab, n = ndi.label(ink, structure=np.ones((3, 3)))
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        ys, xs = sl
        cw, ch = xs.stop - xs.start, ys.stop - ys.start
        in_side = xs.stop <= sw or xs.start >= w - sw
        if in_side and (cw <= max(2, 0.07 * w) or ch >= 0.5 * h):
            ink[lab == i] = False
    if above is not None or below is not None:
        near = [None if im2 is None else np.asarray(im2.convert("L")) for im2 in (above, below)]
        ink, top, bot = cell_owned(ink, g, cut, threshold, near[0], near[1])
    else:
        top, bot = 0, h
    # Without a neighbour on a side, that side is the end of the column and needs the edge cuts.
    open_top, open_bot = top == 0, bot == h
    context = not (open_top and open_bot)
    full = ink.copy()
    ez = int(round(edge * h))
    oz = int(round(0.20 * h))
    # A second pass finds the blank band that a dropped edge piece was hiding.
    for _ in range(2):
        # Fragments above and below: cut at the innermost blank row band inside each edge zone.
        rows = ink.sum(axis=1) <= 1
        tcut = max((y for y in range(1, ez) if rows[y] and rows[y - 1] and ink[:y].any()), default=None)
        bcut = min((y for y in range(h - ez, h - 1) if rows[y] and rows[y + 1] and ink[y + 1:].any()), default=None)
        if tcut is not None and open_top: ink[:tcut + 1] = False
        if bcut is not None and open_bot: ink[bcut:] = False
        # No blank band: drop components that sit wholly in the outer strip and touch the edge.
        lab, n = ndi.label(ink, structure=np.ones((3, 3)))
        for i, sl in enumerate(ndi.find_objects(lab), 1):
            ys, xs = sl
            if (open_top and ys.start == 0 and ys.stop <= oz) or (open_bot and ys.stop == h and ys.start >= h - oz):
                ink[lab == i] = False
    if ink.any():
        mine = ink.copy() if context else spurs(ink, ez)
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
        near = [src / "context" / f"{r['sample_id']}-{k}.png" for k in ("above", "below")]
        out = isolate(Image.open(src / r["image"]), above=Image.open(near[0]) if near[0].exists() else None,
                      below=Image.open(near[1]) if near[1].exists() else None)
        p = dst / r["image"]; out.save(p)
        rows.append({"sample_id": r["sample_id"], "image": r["image"], "image_sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
    (dst / "inputs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(len(rows), "images ->", dst.name)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
