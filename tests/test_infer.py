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


def test_batch_topk_uses_optional_views_and_preserves_merged_order(monkeypatch):
    import torch
    from han2ids import infer

    reader = infer.Han2IDS.__new__(infer.Han2IDS)
    reader.device = "cpu"
    reader.model = torch.nn.Identity()
    reader.prefix_tokens = {"<zitools>": 4}
    reader.itos = []
    reader.loaded_adapters = {"regular"}
    reader.route_tensors = lambda batch: ["regular"] * len(batch)
    calls = []

    def beam(_model, views, _itos, k, prefix_token, merge, merge_normalize):
        calls.append((len(views), len(views[0]), prefix_token, merge))
        return [[("⿰日月", 0.55 if merge else 0.3), ("⿰木日", 0.4)] for _ in views[0]]

    monkeypatch.setattr(infer, "generate_beam_batch", beam)
    blank = Image.new("L", (32, 32), 255)
    ink = blank.copy()
    ink.paste(0, (8, 8, 24, 24))
    assert reader.read_batch_topk([]) == ([], [])
    raw, routes = reader.read_batch_topk([ink, blank])
    assert routes == ["regular", "regular"]
    assert raw[0][0].ids == "⿰木日"
    assert calls == [(1, 2, 4, False)]
    merged, _ = reader.read_batch_topk([ink, blank, ink], tta=True, merge=True)
    assert [row[0].variant for row in merged] == ["tta-ens:regular", "em:regular", "tta-ens:regular"]
    assert merged[0][0].ids == "⿰日月"
    assert calls[1:] == [(2, 2, 4, True), (1, 1, 4, True)]
    single = reader.read_topk(ink, merge=True)
    assert single[0].variant == "tta-ens"
    assert single[0].ids == merged[0][0].ids
