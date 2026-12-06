"""Render the demo's glyph sheets from IPAmj Mincho.

The font is the one `scripts/fetch_fonts.py` caches; pass `--font` for another Mincho or Song face.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "demo" / "static" / "samples"
CELL = 180
MARGIN = 30
GUTTER = 28
POINT = 152

SHEETS = {
    "sheet-grid.png": ["明曼", "川二"],
    "sheet-row.png": ["疑明謝鬱"],
    "glyph-chuan.png": ["川"],
    "glyph-ge.png": ["葛"],
    "glyph-yu.png": ["鬱"],
}


def scan_degrade(image: Image.Image) -> Image.Image:
    """Simulate a low-resolution book/woodblock scan crop."""
    w, h = image.size
    low = image.resize((52, 52), Image.Resampling.BILINEAR).resize((w, h), Image.Resampling.BILINEAR)
    blurred = low.filter(ImageFilter.GaussianBlur(radius=0.8))
    arr = np.asarray(blurred, dtype=np.float32) * 0.78 + 28.0
    noise = np.random.default_rng(2026).normal(0.0, 6.0, arr.shape).astype(np.float32)
    out = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="L")


def rubbing_invert(image: Image.Image) -> Image.Image:
    """White glyph on dark charcoal ground (dark-mode screenshot / stone rubbing)."""
    inv = ImageOps.invert(image)
    arr = np.asarray(inv, dtype=np.float32) * 0.88 + 24.0
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="L")


def sheet(rows: list[str], font: ImageFont.FreeTypeFont) -> Image.Image:
    columns = max(len(row) for row in rows)
    width = 2 * MARGIN + columns * CELL + (columns - 1) * GUTTER
    height = 2 * MARGIN + len(rows) * CELL + (len(rows) - 1) * GUTTER
    canvas = Image.new("L", (width, height), 255)
    draw = ImageDraw.Draw(canvas)
    for row, text in enumerate(rows):
        for column, char in enumerate(text):
            left = MARGIN + column * (CELL + GUTTER)
            top = MARGIN + row * (CELL + GUTTER)
            box = draw.textbbox((0, 0), char, font=font)
            x = left + (CELL - (box[2] - box[0])) // 2 - box[0]
            y = top + (CELL - (box[3] - box[1])) // 2 - box[1]
            draw.text((x, y), char, font=font, fill=0)
    return canvas


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="make-samples", description=__doc__)
    parser.add_argument("--font", type=Path, default=ROOT / "cache" / "fonts" / "ipamj" / "ipamjm.ttf")
    parser.add_argument("--sans-font", type=Path, default=Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"))
    parser.add_argument("--kai-font", type=Path, default=Path("/mnt/c/Windows/Fonts/simkai.ttf"))
    parser.add_argument("--extb-font", type=Path, default=ROOT / "cache" / "fonts" / "jigmo" / "Jigmo2.ttf")
    parser.add_argument("--out", type=Path, default=TARGET)
    args = parser.parse_args(argv)

    if not args.font.exists():
        parser.error(f"Font not found: {args.font}")
    font = ImageFont.truetype(str(args.font), POINT)
    args.out.mkdir(parents=True, exist_ok=True)

    for name, rows in SHEETS.items():
        picture = sheet(rows, font)
        picture.save(args.out / name, optimize=True)
        print(f"{args.out / name}\t{picture.width} × {picture.height}")

    zhao_scan = scan_degrade(sheet(["照"], font))
    zhao_scan.save(args.out / "glyph-zhao-scan.png", optimize=True)
    print(f"{args.out / 'glyph-zhao-scan.png'}\t{zhao_scan.width} × {zhao_scan.height}")

    rubbing = rubbing_invert(sheet(["龍"], font))
    rubbing.save(args.out / "glyph-inverted.png", optimize=True)
    print(f"{args.out / 'glyph-inverted.png'}\t{rubbing.width} × {rubbing.height}")

    if args.sans_font.exists():
        sans = sheet(["漢"], ImageFont.truetype(str(args.sans_font), POINT))
        sans.save(args.out / "glyph-sans.png", optimize=True)
        print(f"{args.out / 'glyph-sans.png'}\t{sans.width} × {sans.height}")

    if args.kai_font.exists():
        kai = sheet(["道"], ImageFont.truetype(str(args.kai_font), POINT))
        kai.save(args.out / "glyph-kai.png", optimize=True)
        print(f"{args.out / 'glyph-kai.png'}\t{kai.width} × {kai.height}")

    if args.extb_font.exists():
        extb = sheet(["𪚥"], ImageFont.truetype(str(args.extb_font), POINT))
        extb.save(args.out / "glyph-extb.png", optimize=True)
        print(f"{args.out / 'glyph-extb.png'}\t{extb.width} × {extb.height}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
