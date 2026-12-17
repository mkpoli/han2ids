"""Tests for the unpreprocessed ONNX evaluation harness."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "eval_unpreprocessed.py"
SPEC = importlib.util.spec_from_file_location("eval_unpreprocessed", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MOD)


def _sample_glyph() -> Image.Image:
    im = Image.new("L", (224, 224), 255)
    draw = ImageDraw.Draw(im)
    draw.rectangle((64, 48, 160, 176), outline=0, width=10)
    draw.line((64, 112, 160, 112), fill=0, width=10)
    return im


def test_prepare_zitools_raw_range_and_polarity() -> None:
    glyph = _sample_glyph()
    tensor = MOD.prepare_zitools_raw(glyph)
    assert tensor.shape == (1, 3, 224, 224)
    assert tensor.dtype == np.float32
    assert np.isclose(tensor.max(), 1.0)
    assert np.isclose(tensor.min(), -1.0)

    # Dark-background (inverted) input must be auto-inverted to match dark-on-light.
    inv = Image.fromarray(255 - np.asarray(glyph), mode="L")
    inv_tensor = MOD.prepare_zitools_raw(inv)
    assert np.allclose(tensor, inv_tensor)


def test_degradations_are_deterministic_and_effective() -> None:
    glyph = _sample_glyph()
    clean_arr = np.asarray(MOD.apply_degradation(glyph, "clean", 42))
    for kind in MOD.DEGRADATION_KINDS:
        a = np.asarray(MOD.apply_degradation(glyph, kind, 123))
        b = np.asarray(MOD.apply_degradation(glyph, kind, 123))
        assert a.shape == (224, 224)
        assert a.dtype == np.uint8
        assert np.array_equal(a, b)

    # Dark specks must add dark pixels outside the clean glyph ink.
    specks = np.asarray(MOD.apply_degradation(glyph, "specks", 7))
    added_dark = ((clean_arr > 240) & (specks < 120)).sum()
    assert added_dark > 50

    # Edge intrusion must add dark pixels near the outer 12 px border.
    edge = np.asarray(MOD.apply_degradation(glyph, "edge_intrusion", 7))
    border_mask = np.zeros((224, 224), dtype=bool)
    border_mask[:12, :] = True
    border_mask[-12:, :] = True
    border_mask[:, :12] = True
    border_mask[:, -12:] = True
    assert ((clean_arr > 240) & (edge < 120) & border_mask).sum() > 20


def test_decode_from_logits_respects_grammar() -> None:
    itos = ["<pad>", "<bos>", "<eos>", "<unk>", "<zitools>", "⿰", "日", "月"]
    # Step 0: prefer invalid leaf "日", grammar must force operator "⿰"
    # Step 1: prefer "日"
    # Step 2: prefer "月"
    # Step 3: grammar forces EOS
    scripted = [
        np.array([0, 0, 0, 0, 0, 1.0, 9.0, 0.0], dtype=np.float32),
        np.array([0, 0, 0, 0, 0, 0.0, 5.0, 1.0], dtype=np.float32),
        np.array([0, 0, 0, 0, 0, 0.0, 1.0, 5.0], dtype=np.float32),
        np.array([0, 0, 0, 0, 0, 0.0, 9.0, 9.0], dtype=np.float32),
    ]
    calls = {"i": 0}

    def logits_fn(_seq: list[int]) -> np.ndarray:
        out = scripted[min(calls["i"], len(scripted) - 1)]
        calls["i"] += 1
        return out

    greedy = MOD.decode_from_logits(logits_fn, itos, prefix_token=4, max_len=10, beam=1)
    assert greedy[0][0] == "⿰日月"

    calls["i"] = 0
    beamed = MOD.decode_from_logits(logits_fn, itos, prefix_token=4, max_len=10, beam=2)
    assert beamed[0][0] == "⿰日月"


def test_load_track_seeded_shuffle_is_deterministic(tmp_path) -> None:
    (tmp_path / "inputs.jsonl").write_text(
        "\n".join(f'{{"sample_id": "s{i}", "image": "img{i}.png"}}' for i in range(12)) + "\n",
        encoding="utf-8",
    )
    (tmp_path / "references.jsonl").write_text(
        "\n".join(f'{{"sample_id": "s{i}", "ids": "⿰日月"}}' for i in range(12)) + "\n",
        encoding="utf-8",
    )
    unshuffled = [r["sample_id"] for _, r in MOD.load_track(tmp_path, limit=6, seed=None)]
    shuf_a = [r["sample_id"] for _, r in MOD.load_track(tmp_path, limit=6, seed=42)]
    shuf_b = [r["sample_id"] for _, r in MOD.load_track(tmp_path, limit=6, seed=42)]
    assert unshuffled == [f"s{i}" for i in range(6)]
    assert shuf_a == shuf_b
    assert shuf_a != unshuffled

