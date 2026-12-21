"""Synthetic IDS sampling, han-compose batch rendering, and ink-targeted stroke breakage.

Provides three complementary building blocks for IDS OCR generalization:
1. ``sample_complicated_ids`` and ``sample_weird_ids``: procedural IDS generators
   producing deeply nested (depth 2-4, 5-12+ tokens) and unusual/adversarial
   combinations (non-canonical radical slots, rare enclosures, repeat grids)
   while respecting held-out unified IDS sets and vocabulary filters.
2. ``HanComposeRenderer``: batch-renders IDS expressions via ``han-compose``
   (``scripts/compose_ids.py draw-json``) across its six styles so structure-
   conditioned component variants (``走`` in ``⿺0``, ``虍`` in ``⿸0``, ``L/R/T/B``
   radicals) and stroke-weight balancing match real typography.
3. ``break_strokes`` and ``render_broken_medians``: ink-targeted partial stroke
   breakage/occlusion (transverse slits, chips, dry-ink fades, local erosion)
   for both rendered glyphs and real scanned crops, plus vector stroke-segment
   dropout on MakeMeAHanzi polyline medians.
"""
from __future__ import annotations

import io
import json
import math
import os
import random
import shutil
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from han2ids.forms import unify
from han2ids.grammar import valid_ids

SIZE = 224

ALL_IDCS = "⿰⿱⿲⿳⿴⿵⿶⿷⿸⿹⿺⿻"

HAN_COMPOSE_STYLES: tuple[str, ...] = (
    "sans",
    "serif",
    "woodblock",
    "fangsong",
    "regular",
    "pen-writing",
)

# Open outer frames for surround/overlay operators.
SURROUND_FRAMES: dict[str, tuple[str, ...]] = {
    "⿴": ("囗",),
    "⿵": ("冂", "門", "鬥", "冋", "冃", "風", "几"),
    "⿶": ("凵", "山"),
    "⿷": ("匚", "匸"),
    "⿸": ("厂", "广", "尸", "戶", "疒", "虍", "麻", "辰"),
    "⿹": ("勹", "气", "司", "句", "刁", "习"),
    "⿺": ("辶", "廴", "走", "毛"),
    "⿻": ("十", "丰", "井", "中", "串", "木", "車", "束", "夾"),
}

# Positional radicals used for non-canonical ("weird") slot inversions.
LEFT_RADICALS = tuple("亻氵木口土火日金女心手讠钅石目禾米糸王虫足車馬言鳥魚")
TOP_RADICALS = tuple("艹竹宀穴雨⺮爫亠冖广厂尸")


@dataclass(frozen=True)
class SyntheticSample:
    """A single generated synthetic training sample."""

    image: np.ndarray  # uint8 (SIZE, SIZE) grayscale, dark ink on light paper
    ids: str
    category: str
    depth: int = 1


def crop_tight(arr: np.ndarray, *, threshold: int = 245) -> Image.Image | None:
    """Crop a grayscale glyph array tightly to its dark ink bounding box."""
    mask = arr < threshold
    if not mask.any():
        return None
    ys, xs = np.nonzero(mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    return Image.fromarray(arr[y0:y1, x0:x1], mode="L")


def _tree_depth(node: Any) -> int:
    if isinstance(node, str):
        return 0
    return 1 + max(_tree_depth(child) for child in node[1:])


def _build_deep_skeleton(rng: random.Random, target_depth: int, cur_depth: int = 0) -> Any:
    """Recursively generate a nested IDS skeleton of depth 2..4."""
    if cur_depth >= target_depth:
        return "leaf"

    if cur_depth == 0:
        op = rng.choices(
            ("⿰", "⿱", "⿲", "⿳", "⿸", "⿵", "⿺", "⿴", "⿷", "⿹", "⿶"),
            weights=(26, 26, 8, 8, 8, 8, 6, 3, 3, 2, 2),
            k=1,
        )[0]
    elif cur_depth == 1:
        op = rng.choices(
            ("⿰", "⿱", "⿲", "⿳", "⿸", "⿵", "⿺"),
            weights=(34, 34, 6, 6, 8, 7, 5),
            k=1,
        )[0]
    else:
        op = rng.choice(("⿰", "⿱"))

    if op in ("⿲", "⿳"):
        expand_idx = set(rng.sample((0, 1, 2), k=rng.choice((1, 1, 2))))
        children = [
            _build_deep_skeleton(rng, target_depth, cur_depth + 1) if i in expand_idx else "leaf"
            for i in range(3)
        ]
        return (op, *children)

    if op in SURROUND_FRAMES:
        inner = _build_deep_skeleton(rng, target_depth, cur_depth + 1)
        return (op, f"frame:{op}", inner)

    expand_both = (cur_depth < target_depth - 1 and rng.random() < 0.55) or (
        cur_depth == target_depth - 1 and rng.random() < 0.45
    )
    if expand_both:
        left = _build_deep_skeleton(rng, target_depth, cur_depth + 1)
        right = _build_deep_skeleton(rng, target_depth, cur_depth + 1)
    elif rng.random() < 0.5:
        left = _build_deep_skeleton(rng, target_depth, cur_depth + 1)
        right = "leaf"
    else:
        left = "leaf"
        right = _build_deep_skeleton(rng, target_depth, cur_depth + 1)
    return (op, left, right)


def _fill_skeleton_ids(
    node: Any,
    leaves: Sequence[str],
    rare_leaves: Sequence[str],
    rng: random.Random,
    *,
    weird: bool = False,
    fixed_leaf: str | None = None,
) -> str:
    """Materialize a skeleton tree into an IDS string."""
    if isinstance(node, str):
        if node == "repeat" and fixed_leaf is not None:
            return fixed_leaf
        if node.startswith("frame:"):
            op = node.split(":", 1)[1]
            return rng.choice(SURROUND_FRAMES[op])
        if node == "left_rad":
            return rng.choice(LEFT_RADICALS)
        if node == "top_rad":
            return rng.choice(TOP_RADICALS)
        pool = rare_leaves if (rare_leaves and rng.random() < (0.70 if weird else 0.45)) else leaves
        return rng.choice(pool)
    return node[0] + "".join(
        _fill_skeleton_ids(c, leaves, rare_leaves, rng, weird=weird, fixed_leaf=fixed_leaf)
        for c in node[1:]
    )


def sample_complicated_ids(
    leaves: Sequence[str],
    rng: random.Random,
    *,
    count: int = 16,
    rare_leaves: Sequence[str] = (),
    min_depth: int = 2,
    max_depth: int = 4,
    held_out: set[str] | None = None,
    fits_vocab: Callable[[str], bool] | None = None,
) -> list[tuple[str, str, int]]:
    """Sample ``count`` valid deep (depth 2-4) IDS strings as ``(ids, category, depth)``."""
    blocked = held_out or set()
    seen: set[str] = set()
    out: list[tuple[str, str, int]] = []
    for _ in range(count * 12):
        if len(out) >= count:
            break
        target_depth = rng.choices(
            list(range(min_depth, max_depth + 1)),
            weights=[50, 35, 15][: max_depth - min_depth + 1],
            k=1,
        )[0]
        skel = _build_deep_skeleton(rng, target_depth)
        expr = _fill_skeleton_ids(skel, leaves, rare_leaves, rng, weird=False)
        if expr in seen or not valid_ids(expr) or unify(expr) in blocked:
            continue
        if fits_vocab is not None and not fits_vocab(expr):
            continue
        seen.add(expr)
        out.append((expr, "complicated", _tree_depth(skel)))
    return out


def sample_weird_ids(
    leaves: Sequence[str],
    rng: random.Random,
    *,
    count: int = 16,
    rare_leaves: Sequence[str] = (),
    held_out: set[str] | None = None,
    fits_vocab: Callable[[str], bool] | None = None,
) -> list[tuple[str, str, int]]:
    """Sample ``count`` unusual/adversarial IDS strings as ``(ids, category, depth)``."""
    blocked = held_out or set()
    seen: set[str] = set()
    out: list[tuple[str, str, int]] = []
    pool = rare_leaves or leaves
    for _ in range(count * 12):
        if len(out) >= count:
            break
        kind = rng.choice(("inverted_rad", "rare_surround", "repeat_grid", "extreme_rare"))
        fixed_leaf: str | None = None
        if kind == "inverted_rad":
            skel: Any = rng.choice((
                ("⿰", "leaf", "left_rad"),
                ("⿱", "leaf", "top_rad"),
                ("⿰", "top_rad", "left_rad"),
                ("⿱", "left_rad", "leaf"),
                ("⿰", ("⿱", "leaf", "left_rad"), "top_rad"),
            ))
        elif kind == "rare_surround":
            op = rng.choice(("⿴", "⿶", "⿷", "⿹", "⿻", "⿵", "⿺"))
            inner: Any = "leaf" if rng.random() < 0.45 else (rng.choice(("⿰", "⿱")), "leaf", "leaf")
            skel = (op, f"frame:{op}", inner)
        elif kind == "repeat_grid":
            fixed_leaf = rng.choice(pool)
            skel = rng.choice((
                ("⿰", "repeat", "repeat"),
                ("⿱", "repeat", "repeat"),
                ("⿲", "repeat", "repeat", "repeat"),
                ("⿳", "repeat", "repeat", "repeat"),
                ("⿱", "repeat", ("⿰", "repeat", "repeat")),
                ("⿰", ("⿱", "repeat", "repeat"), ("⿱", "repeat", "repeat")),
            ))
        else:
            op = rng.choice(("⿰", "⿱", "⿲", "⿳"))
            skel = (op, "leaf", "leaf", "leaf") if op in ("⿲", "⿳") else (op, "leaf", "leaf")

        expr = _fill_skeleton_ids(skel, leaves, rare_leaves, rng, weird=True, fixed_leaf=fixed_leaf)
        if expr in seen or not valid_ids(expr) or unify(expr) in blocked:
            continue
        if fits_vocab is not None and not fits_vocab(expr):
            continue
        seen.add(expr)
        out.append((expr, f"weird:{kind}", _tree_depth(skel)))
    return out


def rasterize_svg(svg_text: str, *, size: int = SIZE, padding: int = 12) -> np.ndarray | None:
    """Rasterize an SVG string to a padded ``size x size`` uint8 grayscale array."""
    if not svg_text or "<svg" not in svg_text:
        return None
    magick = shutil.which("magick")
    rsvg = shutil.which("rsvg-convert")
    if rsvg:
        proc = subprocess.run(
            [rsvg, "-w", str(size), "-h", str(size), "-b", "white"],
            input=svg_text.encode("utf-8"),
            capture_output=True,
            check=False,
        )
    elif magick:
        proc = subprocess.run(
            [magick, "-background", "white", "svg:-", "-flatten", "-resize", f"{size}x{size}", "png:-"],
            input=svg_text.encode("utf-8"),
            capture_output=True,
            check=False,
        )
    else:
        raise RuntimeError("SVG rasterization requires `rsvg-convert` or ImageMagick `magick` on PATH")

    if proc.returncode != 0 or not proc.stdout:
        return None

    with Image.open(io.BytesIO(proc.stdout)) as im:
        arr = np.asarray(im.convert("L"), dtype=np.uint8)
    tight = crop_tight(arr)
    if tight is None:
        return None
    inner = max(1, size - 2 * padding)
    scale = inner / max(tight.size)
    nw = max(1, min(inner, round(tight.width * scale)))
    nh = max(1, min(inner, round(tight.height * scale)))
    fitted = tight.resize((nw, nh), Image.Resampling.LANCZOS)
    canvas = Image.new("L", (size, size), 255)
    canvas.paste(fitted, ((size - nw) // 2, (size - nh) // 2))
    return np.asarray(canvas, dtype=np.uint8)


def find_han_compose_dir(explicit: Path | None = None) -> Path | None:
    """Locate a local han-compose checkout (explicit arg, HAN_COMPOSE_DIR, or sibling dir)."""
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(explicit)
    env_dir = os.environ.get("HAN_COMPOSE_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    here = Path(__file__).resolve()
    for parent in here.parents:
        cand = parent / "han-compose"
        if cand not in candidates:
            candidates.append(cand)
    for cand in candidates:
        if (cand / "scripts" / "compose_ids.py").is_file():
            return cand
    return None


class HanComposeRenderer:
    """Batch-render IDS expressions via han-compose's ``draw-json`` CLI."""

    def __init__(
        self,
        han_compose_dir: Path | None = None,
        *,
        python_executable: Path | None = None,
    ):
        root = find_han_compose_dir(han_compose_dir)
        if root is None:
            raise FileNotFoundError("Could not locate a local han-compose checkout")
        self.root = root.resolve()
        self.script = self.root / "scripts" / "compose_ids.py"
        if python_executable is not None:
            self.python = python_executable
        else:
            venv_py = self.root / ".venv" / "bin" / "python"
            self.python = venv_py if venv_py.is_file() else Path(shutil.which("python3") or "python3")

    def compose_svgs(
        self,
        sequences: Sequence[str],
        *,
        style: str = "serif",
    ) -> list[str | None]:
        """Return an SVG string (or None) for each IDS expression in one batch process."""
        if not sequences:
            return []
        if style not in HAN_COMPOSE_STYLES:
            raise ValueError(f"unknown han-compose style: {style!r}")
        payload = [{"sequence": seq, "exclude": []} for seq in sequences]
        proc = subprocess.run(
            [str(self.python), str(self.script), "draw-json", "--style", style],
            cwd=str(self.root),
            input=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"han-compose draw-json failed ({proc.returncode}): {err}")
        result = json.loads(proc.stdout.decode("utf-8"))
        if not isinstance(result, list) or len(result) != len(sequences):
            raise RuntimeError("han-compose draw-json returned unexpected payload shape")
        return result

    def compose_batch(
        self,
        sequences: Sequence[str],
        *,
        style: str = "serif",
        size: int = SIZE,
        padding: int = 12,
    ) -> list[np.ndarray | None]:
        """Batch-render IDS sequences into padded grayscale arrays."""
        svgs = self.compose_svgs(sequences, style=style)
        return [
            rasterize_svg(svg, size=size, padding=padding) if svg else None
            for svg in svgs
        ]


def _estimate_paper_tone(arr: np.ndarray) -> float:
    """Estimate the local light paper background intensity (works on aged/noisy crops)."""
    border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
    return float(max(np.percentile(border, 80), np.percentile(arr, 90)))


def break_strokes(
    image: Image.Image | np.ndarray,
    rng: random.Random,
    *,
    severity: str = "medium",
    max_ink_loss: float = 0.25,
) -> np.ndarray:
    """Apply ink-targeted partial stroke breakage and occlusion.

    Samples anchor points directly on dark ink pixels so cuts reliably break
    actual strokes instead of landing in empty whitespace, and fills breaks with
    the image's estimated paper tone so the augmentation matches both clean
    renders and aged/scanned woodblock crops.
    """
    arr = np.asarray(image.convert("L") if isinstance(image, Image.Image) else image, dtype=np.uint8).copy()
    h, w = arr.shape
    bg = _estimate_paper_tone(arr)
    ink_min = float(arr.min())
    contrast = bg - ink_min
    if contrast < 30.0:
        return arr

    ink_thresh = bg - max(30.0, 0.38 * contrast)
    ink_mask = arr < ink_thresh
    orig_ink = int(ink_mask.sum())
    if orig_ink < 30:
        return arr

    ys, xs = np.nonzero(ink_mask)
    np_rng = np.random.default_rng(rng.randrange(1 << 30))

    if severity == "mild":
        n_ops = rng.randint(1, 3)
    elif severity == "heavy":
        n_ops = rng.randint(4, 8)
    else:
        n_ops = rng.randint(2, 5)

    out = arr.astype(np.float32)

    for _ in range(n_ops):
        cur_ink = int((out < ink_thresh).sum())
        if cur_ink <= orig_ink * (1.0 - max_ink_loss):
            break

        idx = rng.randrange(len(xs))
        cx, cy = int(xs[idx]), int(ys[idx])
        mode = rng.choices(("slit", "chip", "fade", "local_erode"), weights=(42, 26, 20, 12), k=1)[0]

        ny0, ny1 = max(0, cy - 20), min(h, cy + 21)
        nx0, nx1 = max(0, cx - 20), min(w, cx + 21)
        local_bg = float(np.percentile(arr[ny0:ny1, nx0:nx1], 92))
        fill_val = min(255.0, max(bg * 0.90, local_bg))

        candidate = out.copy()

        if mode == "slit":
            angle = rng.uniform(0.0, math.pi)
            half_len = rng.uniform(4.0, 10.0) if severity != "heavy" else rng.uniform(6.0, 13.0)
            width = rng.randint(2, 5) if severity != "heavy" else rng.randint(3, 6)
            dx = math.cos(angle) * half_len
            dy = math.sin(angle) * half_len
            mask_img = Image.new("L", (w, h), 0)
            ImageDraw.Draw(mask_img).line(
                [(cx - dx, cy - dy), (cx + dx, cy + dy)],
                fill=255,
                width=width,
            )
            mask_img = mask_img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 0.9)))
            alpha = np.asarray(mask_img, dtype=np.float32) / 255.0
            strength = rng.uniform(0.80, 1.0)
            target = fill_val + np_rng.normal(0.0, 3.0, size=(h, w)).astype(np.float32)
            candidate = np.maximum(out, out * (1.0 - alpha * strength) + target * (alpha * strength))

        elif mode == "chip":
            mask_img = Image.new("L", (w, h), 0)
            draw = ImageDraw.Draw(mask_img)
            for _ in range(rng.randint(2, 4)):
                ox = cx + rng.randint(-5, 5)
                oy = cy + rng.randint(-5, 5)
                rx = rng.randint(2, 5)
                ry = rng.randint(2, 5)
                draw.ellipse((ox - rx, oy - ry, ox + rx, oy + ry), fill=255)
            mask_img = mask_img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.2, 0.7)))
            alpha = np.asarray(mask_img, dtype=np.float32) / 255.0
            strength = rng.uniform(0.75, 1.0)
            candidate = np.maximum(out, out * (1.0 - alpha * strength) + fill_val * (alpha * strength))

        elif mode == "fade":
            rx = rng.randint(6, 16)
            ry = rng.randint(6, 16)
            mask_img = Image.new("L", (w, h), 0)
            ImageDraw.Draw(mask_img).ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill=255)
            mask_img = mask_img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(1.5, 3.5)))
            alpha = np.asarray(mask_img, dtype=np.float32) / 255.0
            strength = rng.uniform(0.45, 0.80)
            candidate = np.maximum(out, out * (1.0 - alpha * strength) + fill_val * (alpha * strength))

        else:  # local_erode
            rad = rng.randint(10, 22)
            ey0, ey1 = max(0, cy - rad), min(h, cy + rad)
            ex0, ex1 = max(0, cx - rad), min(w, cx + rad)
            patch = Image.fromarray(np.clip(out[ey0:ey1, ex0:ex1], 0, 255).astype(np.uint8), mode="L")
            eroded = np.asarray(patch.filter(ImageFilter.MaxFilter(3)), dtype=np.float32)
            candidate[ey0:ey1, ex0:ex1] = np.maximum(out[ey0:ey1, ex0:ex1], eroded)

        if int((candidate < ink_thresh).sum()) >= orig_ink * (1.0 - max_ink_loss):
            out = candidate

    return np.clip(out, 0, 255).astype(np.uint8)


def _resample_polyline(pts: list[tuple[float, float]], step: float = 3.0) -> list[tuple[float, float]]:
    """Densify a stroke polyline so partial arc-length segments can be dropped cleanly."""
    if len(pts) < 2:
        return pts
    dense = [pts[0]]
    for p0, p1 in zip(pts[:-1], pts[1:]):
        dist = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        n = max(1, int(math.ceil(dist / step)))
        for k in range(1, n + 1):
            t = k / n
            dense.append((p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t))
    return dense


def _drop_stroke_segment(
    pts: list[tuple[float, float]],
    rng: random.Random,
) -> list[list[tuple[float, float]]]:
    """Break a single stroke by punching a middle gap or trimming an endpoint."""
    dense = _resample_polyline(pts, step=3.0)
    n = len(dense)
    if n < 6:
        return [dense]

    if rng.random() < 0.70:
        frac = rng.uniform(0.20, 0.50)
        gap_len = max(2, int(round(n * frac)))
        start = rng.randint(1, max(1, n - gap_len - 2))
        end = min(n - 1, start + gap_len)
        pieces = []
        if start >= 2:
            pieces.append(dense[:start])
        if n - end >= 2:
            pieces.append(dense[end:])
        return pieces or [dense]

    trim = max(2, int(round(n * rng.uniform(0.20, 0.40))))
    if rng.random() < 0.5:
        return [dense[trim:]] if n - trim >= 2 else [dense]
    return [dense[: n - trim]] if n - trim >= 2 else [dense]


def render_broken_medians(
    medians: Sequence[Sequence[Sequence[float]]],
    rng: random.Random,
    *,
    break_prob: float = 0.85,
) -> np.ndarray:
    """Render MakeMeAHanzi stroke medians with partial stroke-segment dropout."""
    bg_val = rng.randint(240, 255)
    canvas = Image.new("L", (256, 256), bg_val)
    draw = ImageDraw.Draw(canvas)
    base_w = rng.randint(6, 16)
    jitter = rng.uniform(0.8, 2.8)
    scale_x = rng.uniform(170.0, 226.0)
    scale_y = min(232.0, max(155.0, scale_x * rng.uniform(0.88, 1.12)))
    ox = (256.0 - scale_x) / 2.0 + rng.uniform(-12.0, 12.0)
    oy = (256.0 - scale_y) / 2.0 + rng.uniform(-12.0, 12.0)

    valid_indices = [i for i, st in enumerate(medians) if len(st) >= 2]
    broken_set: set[int] = set()
    if valid_indices and rng.random() < break_prob:
        max_broken = max(1, min(3, int(len(valid_indices) * 0.35)))
        n_broken = rng.randint(1, max_broken)
        broken_set = set(rng.sample(valid_indices, k=n_broken))

    for s_idx, stroke in enumerate(medians):
        if len(stroke) < 2:
            continue
        pts = [
            (
                (x / 1024.0) * scale_x + ox + rng.uniform(-jitter, jitter),
                ((900.0 - y) / 1024.0) * scale_y + oy + rng.uniform(-jitter, jitter),
            )
            for x, y in stroke
        ]
        segments = _drop_stroke_segment(pts, rng) if s_idx in broken_set else [pts]
        ink = rng.randint(0, 45)
        for seg in segments:
            if len(seg) < 2:
                continue
            for i in range(len(seg) - 1):
                w = max(3, base_w + rng.randint(-1, 1))
                draw.line([seg[i], seg[i + 1]], fill=ink, width=w, joint="curve")
                r = w / 2.0
                draw.ellipse([seg[i][0] - r, seg[i][1] - r, seg[i][0] + r, seg[i][1] + r], fill=ink)
            r = base_w / 2.0
            draw.ellipse([seg[-1][0] - r, seg[-1][1] - r, seg[-1][0] + r, seg[-1][1] + r], fill=ink)

    canvas = canvas.rotate(rng.uniform(-6.0, 6.0), resample=Image.Resampling.BILINEAR, fillcolor=bg_val)
    if rng.random() < 0.6:
        canvas = canvas.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 0.8)))
    return np.asarray(canvas.resize((SIZE, SIZE), Image.Resampling.LANCZOS), dtype=np.uint8)
