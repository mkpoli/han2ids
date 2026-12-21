"""Unit tests for Ming movable-type scan degradation presets."""
from __future__ import annotations

import random

import numpy as np
import pytest
from PIL import Image, ImageDraw

from han2ids.movable_degrade import (
    MOVABLE_REGIMES,
    _anisotropic_h_thin,
    degrade_1bit_clumped,
    degrade_1bit_shattered,
    degrade_letterpress_faint_h,
    degrade_microfilm_gray,
    degrade_ming_movable,
)


def _sample_ming_glyph(size: tuple[int, int] = (224, 224), mode: str = "L") -> Image.Image:
    """Draw a synthetic Ming-like cross with a thick vertical stem and thin horizontal bar."""
    img = Image.new(mode, size, "white")
    draw = ImageDraw.Draw(img)
    w, h = size
    # Thick vertical stem
    draw.rectangle((w // 2 - 8, h // 6, w // 2 + 8, 5 * h // 6), fill="black")
    # Thin horizontal bar
    draw.rectangle((w // 6, h // 2 - 2, 5 * w // 6, h // 2 + 2), fill="black")
    return img


@pytest.mark.parametrize("regime", list(MOVABLE_REGIMES))
def test_regime_reproducibility_and_isolation(regime: str):
    glyph = _sample_ming_glyph()
    r1, r2 = random.Random(42), random.Random(42)
    for _ in range(3):
        random.random()
        out1 = degrade_ming_movable(glyph, r1, regime=regime)
        out2 = degrade_ming_movable(glyph, r2, regime=regime)
        assert out1.tobytes() == out2.tobytes()


@pytest.mark.parametrize("regime", list(MOVABLE_REGIMES))
@pytest.mark.parametrize("mode", ["L", "RGB", "RGBA"])
def test_output_shape_mode_and_immutability(regime: str, mode: str):
    glyph = _sample_ming_glyph((128, 128), mode=mode)
    before = glyph.tobytes()
    out = degrade_ming_movable(glyph, random.Random(7), regime=regime)
    assert out.mode == "L"
    assert out.size == (224, 224)
    assert glyph.tobytes() == before


@pytest.mark.parametrize("fn", [degrade_1bit_shattered, degrade_1bit_clumped])
def test_1bit_regimes_produce_strictly_binary_pixels(fn):
    glyph = _sample_ming_glyph()
    out = fn(glyph, random.Random(13))
    unique = set(np.unique(np.asarray(out)))
    assert unique.issubset({0, 255})
    assert 0 in unique and 255 in unique


def test_microfilm_compresses_dynamic_range():
    glyph = _sample_ming_glyph()
    out = degrade_microfilm_gray(glyph, random.Random(5))
    arr = np.asarray(out)
    assert arr.min() >= 30
    assert arr.max() <= 215


def test_letterpress_preserves_ink_and_aged_paper_tone():
    glyph = _sample_ming_glyph()
    out = degrade_letterpress_faint_h(glyph, random.Random(9))
    arr = np.asarray(out)
    assert arr.min() < 120
    assert arr.max() <= 225


def test_anisotropic_horizontal_thinning_spares_vertical_stem():
    arr = np.full((64, 64), 255.0, dtype=np.float32)
    # 2px thin horizontal bar on left half
    arr[30:32, 4:24] = 0.0
    # 12px thick vertical stem on right half
    arr[10:54, 40:52] = 0.0
    thinned = _anisotropic_h_thin(arr, strength=0.6, kernel=5)
    # Thin horizontal bar lightens significantly
    assert thinned[30:32, 8:20].mean() > 140.0
    # Interior of thick vertical stem stays dark
    assert thinned[20:44, 42:50].mean() < 10.0


def test_random_dispatch_covers_all_regimes_and_rejects_unknown():
    glyph = _sample_ming_glyph()
    outputs = {degrade_ming_movable(glyph, random.Random(s)).tobytes() for s in range(16)}
    assert len(outputs) == 16
    with pytest.raises(ValueError, match="Unknown Ming movable-type regime"):
        degrade_ming_movable(glyph, random.Random(0), regime="invalid")
