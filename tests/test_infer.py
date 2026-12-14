"""Tests for image preprocessing polarity detection in han2ids.infer."""
import numpy as np
from PIL import Image

from han2ids.infer import _gray


def test_gray_keeps_heavy_black_glyph_on_white_background():
    # >70% black ink in center, white border (simulates Black/UltraBold/POP fonts)
    arr = np.full((64, 64), 255, dtype=np.uint8)
    arr[4:60, 4:60] = 0
    assert arr.mean() < 127
    out = np.asarray(_gray(Image.fromarray(arr, mode="L")))
    assert out[0, 0] == 255 and out[32, 32] == 0


def test_gray_inverts_white_glyph_on_black_background():
    arr = np.zeros((64, 64), dtype=np.uint8)
    arr[16:48, 16:48] = 255
    out = np.asarray(_gray(Image.fromarray(arr, mode="L")))
    assert out[0, 0] == 255 and out[32, 32] == 0
