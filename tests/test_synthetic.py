"""Tests for synthetic IDS sampling, han-compose rendering, and stroke breakage."""
from __future__ import annotations

import json
import random
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from han2ids.forms import unify
from han2ids.grammar import valid_ids
from han2ids.synthetic import (
    SIZE,
    HanComposeRenderer,
    rasterize_svg,
    render_broken_medians,
    sample_complicated_ids,
    sample_weird_ids,
)
from han2ids.tokenizer import split as tok_split


def test_sample_complicated_and_weird_ids():
    leaves = list("木口土火日金水竹女心手石目禾米糸王虫足車馬言鳥魚龍龜齊")
    held = {unify("⿰木木")}
    comp = sample_complicated_ids(
        leaves, random.Random(11), count=25, rare_leaves=leaves[-8:], held_out=held
    )
    assert len(comp) == 25
    assert any(d >= 3 for _, _, d in comp)
    assert any(len(tok_split(expr)) >= 5 for expr, _, _ in comp)
    assert all(valid_ids(expr) and unify(expr) not in held for expr, _, _ in comp)

    weird = sample_weird_ids(
        leaves, random.Random(12), count=25, rare_leaves=leaves[-8:], held_out=held
    )
    assert len(weird) == 25
    assert len({cat for _, cat, _ in weird}) >= 3
    assert all(valid_ids(expr) and unify(expr) not in held for expr, _, _ in weird)


def test_rasterize_svg_requires_tool_or_renders():
    from han2ids.synthetic import find_svg_rasterizer

    assert rasterize_svg("") is None
    try:
        find_svg_rasterizer()
    except RuntimeError:
        pytest.skip("rsvg-convert and magick are not installed")
    svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><rect x="20" y="20" width="60" height="60" fill="#000"/></svg>'
    arr = rasterize_svg(svg, size=SIZE, padding=12)
    assert arr is not None
    assert arr.shape == (SIZE, SIZE)
    assert arr.dtype == np.uint8
    assert (arr < 128).sum() > 500


def test_compose_batch_fails_fast_without_rasterizer(monkeypatch, tmp_path):
    import han2ids.synthetic as syn

    fake_root = tmp_path / "han-compose"
    (fake_root / "scripts").mkdir(parents=True)
    (fake_root / "scripts" / "compose_ids.py").write_text("# stub\n", encoding="utf-8")

    called = {"run": False}

    def _never_run(*args, **kwargs):
        called["run"] = True
        raise AssertionError("han-compose should not be invoked when no rasterizer exists")

    monkeypatch.setattr(syn, "find_svg_rasterizer", lambda: (_ for _ in ()).throw(RuntimeError("no rasterizer")))
    monkeypatch.setattr(subprocess, "run", _never_run)
    renderer = HanComposeRenderer(fake_root)
    with pytest.raises(RuntimeError, match="no rasterizer"):
        renderer.compose_batch(["⿰木口"], style="serif")
    assert not called["run"]


def test_han_compose_renderer_mock(monkeypatch, tmp_path):
    import han2ids.synthetic as syn

    svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><rect x="20" y="20" width="60" height="60" fill="#000"/></svg>'
    fake_root = tmp_path / "han-compose"
    (fake_root / "scripts").mkdir(parents=True)
    (fake_root / "scripts" / "compose_ids.py").write_text("# stub\n", encoding="utf-8")

    class _FakeProc:
        returncode = 0
        stdout = b""
        stderr = b""

    def _fake_run(cmd, **kwargs):
        assert "draw-json" in cmd
        assert "--style" in cmd
        assert Path(cmd[1]).is_absolute()
        p = _FakeProc()
        p.stdout = json.dumps([svg, None]).encode("utf-8")
        return p

    monkeypatch.setattr(syn, "find_svg_rasterizer", lambda: ("magick", "/usr/bin/magick"))
    monkeypatch.setattr(subprocess, "run", _fake_run)
    monkeypatch.setattr(
        syn,
        "rasterize_svg",
        lambda text, size=SIZE, padding=12: np.full((size, size), 128, dtype=np.uint8) if text else None,
    )
    renderer = HanComposeRenderer(fake_root)
    imgs = renderer.compose_batch(["⿺走⿲青⿱衣竹谷", "⿸虍⿰片里"], style="serif")
    assert len(imgs) == 2
    assert imgs[0] is not None and imgs[0].shape == (SIZE, SIZE)
    assert imgs[1] is None

    with pytest.raises(ValueError):
        renderer.compose_svgs(["⿰木口"], style="not-a-style")


def test_render_broken_medians_breaks_polylines():
    medians = [
        [[150, 750], [500, 750], [850, 750]],
        [[500, 820], [500, 450], [500, 120]],
        [[200, 480], [500, 480], [800, 480]],
        [[200, 200], [500, 200], [800, 200]],
    ]
    intact = render_broken_medians(medians, random.Random(5), break_prob=0.0)
    broken = render_broken_medians(medians, random.Random(5), break_prob=1.0)
    assert intact.shape == (SIZE, SIZE)
    assert broken.shape == (SIZE, SIZE)
    assert (broken < 180).sum() < (intact < 180).sum()


def test_han_compose_session_streams_multiple_sequences(monkeypatch, tmp_path):
    import io
    import han2ids.synthetic as syn

    svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><rect x="10" y="10" width="80" height="80" fill="#000"/></svg>'
    fake_root = tmp_path / "han-compose"
    (fake_root / "scripts").mkdir(parents=True)
    (fake_root / "scripts" / "compose_ids.py").write_text("# stub\n", encoding="utf-8")

    class _FakePopen:
        def __init__(self, cmd, **kwargs):
            assert "draw-stream" in cmd
            self.stdin = io.StringIO()
            self.stdout = io.StringIO(
                json.dumps({"sequence": "⿰木口", "svg": svg}) + "\n"
                + json.dumps({"sequence": "BAD", "svg": None}) + "\n"
            )
            self.stderr = io.StringIO("")
            self.waited = False

        def wait(self, timeout=None):
            self.waited = True
            return 0

        def kill(self):
            pass

    monkeypatch.setattr(syn, "find_svg_rasterizer", lambda: ("magick", "/usr/bin/magick"))
    monkeypatch.setattr(subprocess, "Popen", _FakePopen)
    monkeypatch.setattr(
        syn,
        "rasterize_svg",
        lambda text, size=SIZE, padding=12: np.full((size, size), 128, dtype=np.uint8) if text else None,
    )

    renderer = HanComposeRenderer(fake_root)
    with renderer.open_session(style="serif") as session:
        a = session.compose_one("⿰木口")
        b = session.compose_one("BAD")
    assert a is not None and a.shape == (SIZE, SIZE)
    assert b is None
