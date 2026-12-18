import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("scipy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from isolate_glyph import isolate  # noqa: E402


def test_rules_and_neighbour_fragments_are_removed() -> None:
    a = np.full((100, 80), 230, np.uint8)
    a[:, 4:6] = 20          # column rule
    a[0:8, 30:50] = 20      # tail of the glyph above
    a[94:100, 25:55] = 20   # head of the glyph below
    a[30:70, 25:55] = 20    # the glyph
    out = np.asarray(isolate(Image.fromarray(a)))
    assert out.shape[0] == out.shape[1]
    ys, xs = np.where(out < 128)
    assert (ys.max() - ys.min() + 1, xs.max() - xs.min() + 1) == (40, 30)
    assert out[0].min() == 255 and out[:, 0].min() == 255
