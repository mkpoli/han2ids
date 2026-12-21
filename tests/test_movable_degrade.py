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


def test_1bit_shatter_retains_ink_on_thin_horizontal_glyph():
    """Thin horizontal-only glyphs (e.g. 一) must never be erased to blank white."""
    for thickness in (2, 3, 4):
        img = Image.new("L", (224, 224), 255)
        ImageDraw.Draw(img).rectangle((35, 110, 189, 109 + thickness), fill=0)
        for seed in range(30):
            out = degrade_1bit_shattered(img, random.Random(seed))
            arr = np.asarray(out)
            assert set(np.unique(arr)).issubset({0, 255})
            assert int(arr.min()) == 0, f"erased {thickness}px bar on seed={seed}"


@pytest.mark.parametrize("regime", list(MOVABLE_REGIMES))
def test_transparent_rgba_background_matches_white(regime: str):
    rgba = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
    ImageDraw.Draw(rgba).rectangle((52, 24, 76, 104), fill=(0, 0, 0, 255))
    white = Image.new("L", (128, 128), 255)
    ImageDraw.Draw(white).rectangle((52, 24, 76, 104), fill=0)
    assert (
        degrade_ming_movable(rgba, random.Random(11), regime=regime).tobytes()
        == degrade_ming_movable(white, random.Random(11), regime=regime).tobytes()
    )


def test_random_dispatch_covers_all_regimes_and_rejects_unknown(monkeypatch):
    glyph = _sample_ming_glyph()
    seen: list[str] = []
    wrapped = {}
    for name, fn in MOVABLE_REGIMES.items():
        def _make(n: str, f):
            def _wrapped(im, r):
                seen.append(n)
                return f(im, r)
            return _wrapped
        wrapped[name] = _make(name, fn)
    monkeypatch.setattr("han2ids.movable_degrade.MOVABLE_REGIMES", wrapped)
    for seed in range(40):
        degrade_ming_movable(glyph, random.Random(seed))
    assert set(seen) == set(wrapped)
    with pytest.raises(ValueError, match="Unknown Ming movable-type regime"):
        degrade_ming_movable(glyph, random.Random(0), regime="invalid")


def test_train_v9_degrade_scan_dispatch_and_mild_bypass(monkeypatch):
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "train_v9_movable_test",
        Path(__file__).resolve().parents[1] / "scripts/train_v9.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    calls = 0
    orig = mod.degrade_ming_movable

    def _spy(im, r):
        nonlocal calls
        calls += 1
        return orig(im, r)

    monkeypatch.setattr(mod, "degrade_ming_movable", _spy)
    glyph = _sample_ming_glyph()
    for seed in range(40):
        mod.degrade_scan(glyph, random.Random(seed), mild=True)
    assert calls == 0
    for seed in range(80):
        mod.degrade_scan(glyph, random.Random(seed), mild=False)
    assert 8 <= calls <= 36
