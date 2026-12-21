"""Synthetic scan degradations modeled on historical Ming movable-type (明朝活字) prints.

Four regimes captured from real NDL / Glyph Atlas movable-type scans:
- ``microfilm``: low-resolution optical defocus, slight ink bloom, compressed mid-gray dynamic range.
- ``1bit_shatter``: under-inked thin Ming horizontals broken into stippled islands by 1-bit thresholding.
- ``1bit_clump``: over-inked letterpress bleed fused into chunky 1-bit pixel clusters.
- ``letterpress``: anisotropic thin-horizontal fade, uneven ink pressure, and aged-paper tone.
"""
from __future__ import annotations

import random
from collections.abc import Callable

import numpy as np
from PIL import Image, ImageFilter

from han2ids.augmentation import SIZE, _grayscale

DegradeFn = Callable[[Image.Image, random.Random], Image.Image]


def _prepare_canvas(image: Image.Image, size: int = SIZE) -> Image.Image:
    gray = _grayscale(image)
    if gray.size != (size, size):
        gray = gray.resize((size, size), Image.Resampling.BILINEAR)
    return gray


def _smooth_field(
    np_rng: np.random.Generator, size: int, grid: int, lo: float, hi: float
) -> np.ndarray:
    """Generate a smooth 2D random field in [lo, hi] via bicubic upsampling."""
    coarse = np_rng.uniform(lo, hi, (grid, grid)).astype(np.float32)
    span = max(1e-6, hi - lo)
    u8 = np.clip((coarse - lo) / span * 255.0, 0.0, 255.0).astype(np.uint8)
    up = np.asarray(
        Image.fromarray(u8, mode="L").resize((size, size), Image.Resampling.BICUBIC),
        dtype=np.float32,
    )
    return lo + (up / 255.0) * span


def _anisotropic_h_thin(arr: np.ndarray, strength: float, *, kernel: int = 5) -> np.ndarray:
    """Fade thin horizontal strokes while preserving tall vertical stems.

    Applies a 1D vertical local maximum so narrow horizontal bars lighten while
    thick vertical strokes remain dark, then blends by ``strength``.
    """
    h = arr.shape[0]
    pad = kernel // 2
    padded = np.pad(arr, ((pad, pad), (0, 0)), mode="edge")
    vmax = np.maximum.reduce([padded[i : i + h, :] for i in range(kernel)])
    return arr * (1.0 - strength) + vmax * strength


def _jitter_geom(img: Image.Image, rng: random.Random, max_rot: float = 2.5) -> Image.Image:
    size = img.width
    if rng.random() < 0.7:
        img = img.rotate(
            rng.uniform(-max_rot, max_rot),
            resample=Image.Resampling.BILINEAR,
            fillcolor=255,
        )
    sx = rng.uniform(0.90, 1.06)
    sy = rng.uniform(0.90, 1.08)
    nw = max(24, round(size * sx))
    nh = max(24, round(size * sy))
    scaled = img.resize((nw, nh), Image.Resampling.BILINEAR)
    canvas = Image.new("L", (size, size), 255)
    shift = max(2, round(size * 0.03))
    ox = (size - nw) // 2 + rng.randint(-shift, shift)
    oy = (size - nh) // 2 + rng.randint(-shift, shift)
    canvas.paste(scaled, (ox, oy))
    return canvas


def degrade_microfilm_gray(image: Image.Image, rng: random.Random) -> Image.Image:
    """Low-res microfilm grayscale: optical defocus, ink bloom, compressed mid-gray range."""
    img = _prepare_canvas(image)
    size = img.width
    np_rng = np.random.default_rng(rng.randrange(1 << 30))
    img = _jitter_geom(img, rng, max_rot=2.2)

    if rng.random() < 0.75:
        img = img.filter(ImageFilter.MinFilter(5))

    img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(1.8, 3.2)))
    low = rng.randint(28, 40)
    img = img.resize((low, low), Image.Resampling.BILINEAR).resize(
        (size, size), Image.Resampling.BICUBIC
    )
    img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(1.0, 2.0)))

    arr = np.asarray(img, dtype=np.float32) / 255.0
    ink_mod = _smooth_field(np_rng, size, 4, 0.85, 1.15)
    arr = 1.0 - np.clip((1.0 - arr) * ink_mod, 0.0, 1.0)

    ink_lvl = rng.uniform(52.0, 82.0)
    bg_lvl = rng.uniform(156.0, 184.0)
    out = ink_lvl + arr * (bg_lvl - ink_lvl)

    mottle = _smooth_field(np_rng, size, 6, -8.0, 8.0)
    grain = np_rng.normal(0.0, rng.uniform(2.5, 4.5), (size, size)).astype(np.float32)
    out = np.clip(out + mottle + grain, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(out, mode="L")


def degrade_1bit_shattered(image: Image.Image, rng: random.Random) -> Image.Image:
    """Under-inked 1-bit CCITT scan: starved Ming horizontals shattered into dot islands."""
    img = _prepare_canvas(image)
    size = img.width
    np_rng = np.random.default_rng(rng.randrange(1 << 30))
    img = _jitter_geom(img, rng, max_rot=2.0)

    raw_arr = np.asarray(img, dtype=np.float32)
    has_ink = float(raw_arr.min()) < 245.0

    arr = _anisotropic_h_thin(raw_arr, strength=rng.uniform(0.45, 0.72))
    pressure = _smooth_field(np_rng, size, 5, 0.50, 1.15)
    ink = (255.0 - arr) * pressure
    fiber = np_rng.normal(0.0, rng.uniform(22.0, 36.0), (size, size)).astype(np.float32)
    arr = np.clip(255.0 - ink + fiber, 0.0, 255.0).astype(np.uint8)

    low = rng.randint(38, 52)
    small = Image.fromarray(arr, mode="L").resize((low, low), Image.Resampling.BILINEAR)
    s_arr = np.asarray(small, dtype=np.float32)
    thresh = rng.uniform(120.0, 152.0)
    b_arr = np.where(s_arr < thresh, 0, 255).astype(np.uint8)

    # Ink-retention safeguard: never erase thin horizontal-only glyphs (e.g. 一) to blank white.
    if has_ink and int(b_arr.min()) == 255:
        fallback = np.asarray(
            img.resize((low, low), Image.Resampling.BILINEAR), dtype=np.float32
        )
        fb_min = float(fallback.min())
        fb_thresh = min(245.0, fb_min + max(18.0, (255.0 - fb_min) * 0.45))
        b_arr = np.where(fallback <= fb_thresh, 0, 255).astype(np.uint8)

    return Image.fromarray(b_arr, mode="L").resize((size, size), Image.Resampling.NEAREST)


def degrade_1bit_clumped(image: Image.Image, rng: random.Random) -> Image.Image:
    """Over-inked 1-bit CCITT scan: bled strokes fused into chunky low-res 1-bit clusters."""
    img = _prepare_canvas(image)
    size = img.width
    np_rng = np.random.default_rng(rng.randrange(1 << 30))
    img = _jitter_geom(img, rng, max_rot=2.0)

    img = img.filter(ImageFilter.MinFilter(3))
    img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(1.0, 1.8)))
    arr = np.asarray(img, dtype=np.float32)

    mottle = _smooth_field(np_rng, size, 5, -18.0, 18.0)
    noise = np_rng.normal(0.0, rng.uniform(12.0, 20.0), (size, size)).astype(np.float32)
    arr = np.clip(arr + mottle + noise, 0.0, 255.0).astype(np.uint8)

    low = rng.randint(36, 48)
    small = Image.fromarray(arr, mode="L").resize((low, low), Image.Resampling.BILINEAR)
    s_arr = np.asarray(small, dtype=np.float32)
    thresh = rng.uniform(160.0, 188.0)
    b_arr = np.where(s_arr < thresh, 0, 255).astype(np.uint8)
    return Image.fromarray(b_arr, mode="L").resize((size, size), Image.Resampling.NEAREST)


def degrade_letterpress_faint_h(image: Image.Image, rng: random.Random) -> Image.Image:
    """Aged-paper letterpress scan: worn thin horizontals, uneven pressure, soft focus."""
    img = _prepare_canvas(image)
    size = img.width
    np_rng = np.random.default_rng(rng.randrange(1 << 30))
    img = _jitter_geom(img, rng, max_rot=2.0)

    arr = np.asarray(img, dtype=np.float32)
    arr = _anisotropic_h_thin(arr, strength=rng.uniform(0.42, 0.72))
    pressure = _smooth_field(np_rng, size, 3, 0.55, 1.15)
    ink = np.clip((255.0 - arr) * pressure, 0.0, 255.0)
    arr = 255.0 - ink

    low = rng.randint(42, 60)
    im = Image.fromarray(np.clip(arr, 0.0, 255.0).astype(np.uint8), mode="L")
    im = im.resize((low, low), Image.Resampling.BILINEAR).resize(
        (size, size), Image.Resampling.BICUBIC
    )
    im = im.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.5, 1.1)))

    a = np.asarray(im, dtype=np.float32) / 255.0
    ink_lvl = rng.uniform(55.0, 82.0)
    bg_lvl = rng.uniform(176.0, 204.0)
    out = ink_lvl + a * (bg_lvl - ink_lvl)

    mottle = _smooth_field(np_rng, size, 5, -9.0, 9.0)
    grain = np_rng.normal(0.0, rng.uniform(2.5, 5.0), (size, size)).astype(np.float32)
    out = np.clip(out + mottle + grain, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(out, mode="L")


MOVABLE_REGIMES: dict[str, DegradeFn] = {
    "microfilm": degrade_microfilm_gray,
    "1bit_shatter": degrade_1bit_shattered,
    "1bit_clump": degrade_1bit_clumped,
    "letterpress": degrade_letterpress_faint_h,
}

_REGIME_NAMES = tuple(MOVABLE_REGIMES.keys())


def degrade_ming_movable(
    image: Image.Image,
    rng: random.Random,
    *,
    regime: str | None = None,
) -> Image.Image:
    """Apply a Ming movable-type scan degradation regime (or sample one uniformly)."""
    if regime is None:
        regime = rng.choice(_REGIME_NAMES)
    if regime not in MOVABLE_REGIMES:
        raise ValueError(f"Unknown Ming movable-type regime: {regime!r} (expected one of {_REGIME_NAMES})")
    return MOVABLE_REGIMES[regime](image, rng)
