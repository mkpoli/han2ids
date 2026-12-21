"""Unit tests for wiring han2ids.synthetic into scripts/train_zitools.py."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from han2ids.forms import unify
from han2ids.synthetic import SIZE
from han2ids.tokenizer import Vocabulary
from train_zitools import ZiToolsDataset, load_synthetic_shards


def _sample_glyph() -> np.ndarray:
    img = Image.new("L", (SIZE, SIZE), 255)
    draw = ImageDraw.Draw(img)
    for y in (50, 110, 170):
        draw.line((30, y, SIZE - 30, y), fill=0, width=10)
    for x in (60, 112, 164):
        draw.line((x, 30, x, SIZE - 30), fill=0, width=10)
    return np.asarray(img, dtype=np.uint8)


class _DummyRenderer:
    def render(self, face, ch, **kwargs):
        return _sample_glyph()

    def has_char(self, face, ch):
        return True


def test_load_synthetic_shards_filters_held_out_and_vocab(tmp_path):
    arr = np.stack([_sample_glyph(), _sample_glyph(), _sample_glyph()], axis=0)
    np.save(tmp_path / "serif.npy", arr)
    rows = [
        {"index": 0, "ids": "⿰木口", "style": "serif"},
        {"index": 1, "ids": "⿰火土", "style": "serif"},  # held out
        {"index": 2, "ids": "⿰龍口", "style": "serif"},  # out of vocab
    ]
    with (tmp_path / "serif.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    vocab_chars = set("⿰木口火土")
    loaded = load_synthetic_shards(
        tmp_path,
        held_out={unify("⿰火土")},
        fits_vocab_fn=lambda s: all(c in vocab_chars for c in s),
    )
    assert len(loaded) == 1
    assert loaded[0][1] == 0
    assert loaded[0][2] == "⿰木口"


def test_zitools_dataset_uses_shards_and_broken_medians(tmp_path):
    arr = np.stack([_sample_glyph()], axis=0)
    npy = tmp_path / "serif.npy"
    np.save(npy, arr)

    vocab = Vocabulary(["<pad>", "<bos>", "<eos>", "<unk>", "<zitools>", "⿰", "木", "口"])
    medians = [
        [[180, 620], [500, 620], [840, 620]],
        [[510, 860], [510, 480], [510, 90]],
        [[500, 600], [340, 390], [160, 210]],
    ]
    ds = ZiToolsDataset(
        font_items=[("木", "noto", "⿰木口")],
        crop_items=[],
        hw_items=[(medians, "⿰木口")],
        synth_recipes=[],
        vocab=vocab,
        renderer=_DummyRenderer(),
        compose_faces=["noto"],
        shard_items=[(npy, 0, "⿰木口")],
        corrupt_prob=0.0,
        hw_break_prob=1.0,
        seed=7,
    )

    assert len(ds) == 3
    x_shard, y_shard = ds[2]
    assert tuple(x_shard.shape) == (3, SIZE, SIZE)
    assert y_shard.numel() >= 4

    x_brk_hw, _ = ds[1]
    assert tuple(x_brk_hw.shape) == (3, SIZE, SIZE)
