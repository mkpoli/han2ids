"""Tests for v0.14 robust scan degradations and clean-view KL distillation."""
from __future__ import annotations

import importlib.util
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _clean_glyph() -> Image.Image:
    im = Image.new("L", (224, 224), 255)
    draw = ImageDraw.Draw(im)
    draw.rectangle((64, 48, 160, 176), outline=0, width=10)
    return im


def test_degrade_scan_adds_dark_specks_and_border_intrusions() -> None:
    train_v9 = _load("train_v9_test", "scripts/train_v9.py")
    base = _clean_glyph()
    base_arr = np.asarray(base)
    border = np.zeros((224, 224), dtype=bool)
    border[:12, :] = True
    border[-12:, :] = True
    border[:, :12] = True
    border[:, -12:] = True

    saw_specks = False
    saw_border = False
    for seed in range(25):
        out = np.asarray(train_v9.degrade_scan(base.copy(), random.Random(seed), mild=False))
        assert out.shape == (224, 224)
        assert out.dtype == np.uint8
        if ((base_arr > 240) & (out < 120)).sum() > 80:
            saw_specks = True
        if ((base_arr > 240) & (out < 120) & border).sum() > 30:
            saw_border = True
    assert saw_specks
    assert saw_border


def test_fixed_noisy_degrade_is_deterministic_and_noisy() -> None:
    train_v9 = _load("train_v9_test2", "scripts/train_v9.py")
    base = np.asarray(_clean_glyph())
    a = train_v9.fixed_noisy_degrade(base, 42)
    b = train_v9.fixed_noisy_degrade(base, 42)
    assert a.shape == (224, 224)
    assert a.dtype == np.uint8
    assert np.array_equal(a, b)
    assert ((base > 240) & (a < 120)).sum() > 80


def test_distillation_kl_loss_ignores_pad_and_vanishes_on_match() -> None:
    train_zi = _load("train_zitools_test", "scripts/train_zitools.py")
    logits = torch.randn(2, 5, 16)
    targets = torch.tensor([[5, 6, 2, 0, 0], [7, 2, 0, 0, 0]], dtype=torch.long)

    same = train_zi.distillation_kl_loss(logits, logits.clone(), targets, temp=1.5)
    assert torch.isclose(same, torch.tensor(0.0), atol=1e-5)

    # Perturbing only PAD positions must not affect the loss.
    perturbed_pad = logits.clone()
    perturbed_pad[0, 3:, :] += 10.0
    perturbed_pad[1, 2:, :] -= 10.0
    pad_only = train_zi.distillation_kl_loss(perturbed_pad, logits, targets, temp=1.5)
    assert torch.isclose(pad_only, torch.tensor(0.0), atol=1e-5)

    # Perturbing an active token's distribution yields a positive finite loss.
    perturbed_active = logits.clone()
    perturbed_active[0, 0, 0] += 2.0
    active = train_zi.distillation_kl_loss(perturbed_active, logits, targets, temp=1.5)
    assert torch.isfinite(active) and active.item() > 0.0


def test_render_handwriting_medians_includes_gray_canvas_drawings() -> None:
    train_v9 = _load("train_v9_hw_test", "scripts/train_v9.py")
    medians = [[[200, 700], [820, 700]], [[512, 820], [512, 120]]]
    saw_gray_canvas = False
    saw_dark_ink = False
    for seed in range(30):
        out = np.asarray(train_v9.render_handwriting_medians(medians, random.Random(seed)))
        assert out.shape == (224, 224)
        assert out.dtype == np.uint8
        lo = int(out.min())
        hi = int(out.max())
        assert hi >= 230
        if 65 <= lo <= 155 and hi == 255:
            saw_gray_canvas = True
        if lo <= 55:
            saw_dark_ink = True
    assert saw_gray_canvas
    assert saw_dark_ink
