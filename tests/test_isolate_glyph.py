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


def glyph_box(out: np.ndarray) -> tuple[int, int]:
    ys, xs = np.where(out < 128)
    return ys.max() - ys.min() + 1, xs.max() - xs.min() + 1


def test_stroke_entering_from_the_edge_is_cut_at_its_neck() -> None:
    a = np.full((100, 80), 230, np.uint8)
    a[24:70, 25:55] = 20     # the glyph
    a[0:18, 36:40] = 20      # tail of the glyph above, running down
    a[18:24, 37:38] = 20     # thin neck where it meets the glyph
    out = np.asarray(isolate(Image.fromarray(a)))
    assert glyph_box(out) == (46, 30)


def test_ink_beyond_a_full_height_rule_is_removed() -> None:
    a = np.full((100, 80), 230, np.uint8)
    a[:, 64:66] = 20          # rule well inside the crop
    a[45:55, 70:78] = 20      # glyph of the next column, past the rule
    a[30:70, 20:50] = 20      # the glyph
    out = np.asarray(isolate(Image.fromarray(a)))
    assert glyph_box(out) == (40, 30)


def test_long_thin_stroke_of_the_glyph_is_not_a_rule() -> None:
    a = np.full((100, 80), 230, np.uint8)
    a[30:70, 15:40] = 20      # left part
    a[12:90, 52:55] = 20      # long vertical stroke, as in 刂
    out = np.asarray(isolate(Image.fromarray(a)))
    assert glyph_box(out) == (78, 40)


def test_nearby_dot_stays_and_distant_speck_goes() -> None:
    a = np.full((100, 80), 230, np.uint8)
    a[35:75, 20:50] = 20      # the glyph
    a[29:33, 33:37] = 20      # its dot, just above
    a[18:21, 66:72] = 20      # speck from a neighbour, far off at the corner
    out = np.asarray(isolate(Image.fromarray(a)))
    assert glyph_box(out) == (46, 30)


def test_frame_rule_across_the_crop_is_removed():
    a = np.full((100, 80), 230, np.uint8)
    a[20:80, 20:60] = 20     # the glyph
    a[90:92, :] = 20         # frame rule along the bottom of the block
    out = np.asarray(isolate(Image.fromarray(a)))
    assert glyph_box(out) == (60, 40)


def test_long_stroke_of_the_glyph_is_not_a_frame_rule():
    a = np.full((100, 80), 230, np.uint8)
    a[30:80, 36:40] = 20     # vertical stroke
    a[80:82, 14:66] = 20     # long bottom stroke, as in 上
    out = np.asarray(isolate(Image.fromarray(a)))
    assert glyph_box(out) == (52, 52)


def column_crops(page: np.ndarray) -> tuple[Image.Image, Image.Image, Image.Image]:
    """Three crops of one column: cells of 60 rows at 10, 70 and 130, each with a 10-row margin."""
    return tuple(Image.fromarray(page[y:y + 80]) for y in (0, 60, 120))


def test_glyph_above_joined_by_its_tail_is_cut_at_the_cell_boundary():
    page = np.full((200, 80), 230, np.uint8)
    page[20:58, 20:60] = 20      # glyph above
    page[58:77, 38:41] = 20      # its tail, running down into this glyph
    page[76:122, 22:58] = 20     # this glyph
    page[136:180, 20:60] = 20    # glyph below
    above, ours, below = column_crops(page)
    out = np.asarray(isolate(ours, above=above, below=below))
    assert glyph_box(out) == (51, 36)   # the tail is cut through row 70, where the cells meet


def test_first_stroke_of_the_glyph_below_goes_with_it():
    page = np.full((200, 80), 230, np.uint8)
    page[20:60, 20:60] = 20      # glyph above
    page[76:119, 14:58] = 20     # this glyph
    page[119:134, 14:18] = 20    # its long left stroke, running past the boundary at row 130
    page[131:134, 34:56] = 20    # first stroke of the glyph below, beside it
    page[137:180, 20:60] = 20    # rest of the glyph below
    above, ours, below = column_crops(page)
    out = np.asarray(isolate(ours, above=above, below=below))
    assert glyph_box(out) == (58, 44)


def test_long_stroke_whose_tip_nears_the_glyph_below_stays():
    page = np.full((200, 80), 230, np.uint8)
    page[20:60, 20:60] = 20      # glyph above
    page[76:110, 20:60] = 20     # this glyph
    page[76:128, 20:24] = 20     # its long left stroke
    for k in range(14):          # a falling stroke below its core, ending beside the next glyph
        page[116 + k, 50 - k:54 - k] = 20
    page[131:134, 26:36] = 20    # first stroke of the glyph below, beside the tip
    page[131:140, 26:30] = 20    # joined to the rest of it
    page[134:178, 20:60] = 20
    above, ours, below = column_crops(page)
    out = np.asarray(isolate(ours, above=above, below=below))
    assert glyph_box(out) == (54, 40)


def test_stroke_near_the_side_is_not_a_rule():
    a = np.full((80, 72), 230, np.uint8)
    a[22:64, 30:34] = 20     # left stroke
    a[56:58, 30:62] = 20     # bottom stroke
    a[22:36, 58:62] = 20     # right stroke, broken in the middle
    a[42:64, 58:62] = 20
    a[:, 70:72] = 20         # column rule
    out = np.asarray(isolate(Image.fromarray(a)))
    assert glyph_box(out) == (42, 32)


def test_empty_edge_zone_keeps_the_glyph() -> None:
    a = np.full((100, 80), 230, np.uint8)
    a[0:18, 36:40] = 20     # tail of the glyph above, running down
    a[24:70, 25:55] = 20    # the glyph
    out = np.asarray(isolate(Image.fromarray(a), edge=0))
    assert glyph_box(out) == (46, 30)
