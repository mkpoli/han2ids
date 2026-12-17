"""Tests for v0.14 retrain-prep helpers (auto synth recipes and local font mirror)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_build_auto_synth_recipes_filters_to_train_special_and_respects_held_out() -> None:
    train_zi = _load("train_zitools_prep", "scripts/train_zitools.py")
    train_v9 = _load("train_v9_prep", "scripts/train_v9.py")

    # Find two train-split Han characters and one test-split Han character
    train_chars = [chr(cp) for cp in range(0x4E00, 0x4F00) if train_v9.char_split(chr(cp)) == "train"][:2]
    test_char = next(chr(cp) for cp in range(0x4E00, 0x4F00) if train_v9.char_split(chr(cp)) == "test")

    yibai_map = {
        train_chars[0]: "⿱隹#(-丨㇅-丨𠃌)",
        train_chars[1]: "⿰日月",  # non-special, must be ignored
        test_char: "⿻[1,2]一丨",  # test split, must be excluded
    }
    held_out = {f"⿰土{yibai_map[train_chars[0]]}"}
    recipes = train_zi.build_auto_synth_recipes(
        yibai_map,
        count=10,
        held_out=held_out,
        fits_vocab_fn=lambda _s: True,
        seed=42,
    )
    assert len(recipes) == 10
    for op, a, b, full in recipes:
        assert op in ("⿰", "⿱")
        assert train_chars[0] in (a, b)
        assert test_char not in (a, b)
        assert "#(" in full
        assert full not in held_out
