"""Generate a visual contact-sheet gallery for han2ids.synthetic samples via han-compose."""
from __future__ import annotations

import argparse
import html
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from han2ids.synthetic import (
    HAN_COMPOSE_STYLES,
    SIZE,
    HanComposeRenderer,
    break_strokes,
    render_broken_medians,
    sample_complicated_ids,
    sample_weird_ids,
)
from han2ids.tokenizer import split as tok_split

COMMON_LEAVES = list(
    "木口土火日金水竹女心手石目禾米糸王虫足車馬言鳥魚月田白山川立力刀又寸工己巾干广門雨青音頁食首香骨高鬼"
)
RARE_LEAVES = list(
    "龍龜齊齒鹿麥麻黃黑鼠鼻鼎鼓黽龠龥鬱鬯鬲鬥魚鳥鹵鹿麥麻黃黍黑黹"
    "艮巽兌乾坤坎離震戊戌辰巳卯酉亥壬癸甲乙丙丁庚辛己"
    "爿片牙牛犬瓜瓦甘生用疋疒癶矛矢缶网羊羽老而耒耳聿肉臣自至臼舌舛舟艮色虍血行衣西見角谷豆豕豸貝赤走身辛辰邑酉釆里長門阜隶隹雨非面革韋韭音風飛首香"
)

SAMPLE_MEDIANS: list[tuple[str, list[list[list[float]]]]] = [
    ("木", [[[180, 620], [500, 620], [840, 620]], [[510, 860], [510, 480], [510, 90]], [[500, 600], [340, 390], [160, 210]], [[520, 590], [690, 390], [870, 220]]]),
    ("田", [[[200, 760], [200, 480], [200, 180]], [[200, 760], [520, 760], [820, 760], [820, 480], [820, 180]], [[210, 480], [520, 480], [810, 480]], [[510, 750], [510, 480], [510, 190]], [[210, 190], [520, 190], [810, 190]]]),
    ("王", [[[220, 780], [510, 780], [800, 780]], [[260, 500], [510, 500], [760, 500]], [[510, 770], [510, 480], [510, 180]], [[160, 180], [510, 180], [860, 180]]]),
    ("日", [[[260, 800], [260, 480], [260, 160]], [[260, 800], [520, 800], [760, 800], [760, 480], [760, 160]], [[270, 490], [520, 490], [750, 490]], [[270, 170], [520, 170], [750, 170]]]),
]


def _make_grid(tiles: list[tuple[np.ndarray, str]], cols: int = 4, cell: int = 180) -> Image.Image:
    rows = max(1, (len(tiles) + cols - 1) // cols)
    label_h = 26
    pad = 8
    w = cols * (cell + pad) + pad
    h = rows * (cell + label_h + pad) + pad
    sheet = Image.new("RGB", (w, h), (245, 245, 247))
    draw = ImageDraw.Draw(sheet)
    for idx, (arr, caption) in enumerate(tiles):
        r, c = divmod(idx, cols)
        x = pad + c * (cell + pad)
        y = pad + r * (cell + label_h + pad)
        im = Image.fromarray(arr, mode="L").resize((cell, cell), Image.Resampling.LANCZOS).convert("RGB")
        sheet.paste(im, (x, y))
        draw.rectangle((x, y, x + cell - 1, y + cell - 1), outline=(200, 200, 210))
        draw.text((x + 4, y + cell + 5), caption[:24], fill=(30, 30, 35))
    return sheet


def _load_crop(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        g = im.convert("L")
        if g.size != (SIZE, SIZE):
            g = ImageOps.pad(g, (SIZE, SIZE), method=Image.Resampling.LANCZOS, color=255)
        return np.asarray(g, dtype=np.uint8)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--out",
        type=Path,
        default=Path.home() / ".local/share/show/pages/han2ids-synthetic-preview",
    )
    p.add_argument(
        "--repo-root",
        type=Path,
        default=Path.home() / "projects/Philology/han2ids",
    )
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--style", choices=HAN_COMPOSE_STYLES, default="serif")
    p.add_argument("--han-compose-dir", type=Path, default=None)
    args = p.parse_args()

    out = args.out
    img_dir = out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    hc = HanComposeRenderer(args.han_compose_dir)

    comp_specs = [
        ("⿺走⿲青⿱衣竹谷", "complicated", 3),
        ("⿸虍⿰片里", "complicated", 2),
    ] + sample_complicated_ids(
        COMMON_LEAVES + RARE_LEAVES,
        rng,
        count=10,
        rare_leaves=RARE_LEAVES,
        min_depth=2,
        max_depth=3,
    )
    weird_specs = sample_weird_ids(
        COMMON_LEAVES + RARE_LEAVES,
        rng,
        count=12,
        rare_leaves=RARE_LEAVES,
    )

    all_seqs = [s[0] for s in comp_specs] + [s[0] for s in weird_specs]
    rendered = hc.compose_batch(all_seqs, style=args.style)
    comp_samples = [
        (arr, expr, cat, depth)
        for (expr, cat, depth), arr in zip(comp_specs, rendered[: len(comp_specs)])
        if arr is not None
    ]
    weird_samples = [
        (arr, expr, cat, depth)
        for (expr, cat, depth), arr in zip(weird_specs, rendered[len(comp_specs) :])
        if arr is not None
    ]

    sections: list[tuple[str, str, list[tuple[str, str, str]]]] = []

    comp_tiles: list[tuple[np.ndarray, str]] = []
    comp_items: list[tuple[str, str, str]] = []
    for i, (arr, expr, _cat, depth) in enumerate(comp_samples):
        fname = f"complicated-{i:02d}.png"
        Image.fromarray(arr, mode="L").save(img_dir / fname)
        n_tok = len(tok_split(expr))
        comp_tiles.append((arr, f"d={depth} t={n_tok}"))
        comp_items.append((fname, expr, f"depth {depth} · {n_tok} tokens"))
    _make_grid(comp_tiles, cols=4).save(out / "sheet-complicated.png")
    sections.append((
        "Complicated structures (depth 2–3)",
        "Recursive nested IDS trees rendered with han-compose.",
        comp_items,
    ))

    weird_tiles: list[tuple[np.ndarray, str]] = []
    weird_items: list[tuple[str, str, str]] = []
    for i, (arr, expr, cat, _depth) in enumerate(weird_samples):
        fname = f"weird-{i:02d}.png"
        Image.fromarray(arr, mode="L").save(img_dir / fname)
        sub = cat.split(":", 1)[-1]
        weird_tiles.append((arr, sub))
        weird_items.append((fname, expr, sub))
    _make_grid(weird_tiles, cols=4).save(out / "sheet-weird.png")
    sections.append((
        "Weird combinations",
        "Non-canonical radical slots, rare enclosures, repeat grids, and extreme rare pairings.",
        weird_items,
    ))

    broken_tiles: list[tuple[np.ndarray, str]] = []
    broken_items: list[tuple[str, str, str]] = []
    for i, (arr, expr, _cat, _depth) in enumerate(comp_samples[:6]):
        sev = ("mild", "medium", "heavy")[i % 3]
        brk = break_strokes(arr, rng, severity=sev)
        f_orig = f"broken-synth-{i:02d}-orig.png"
        f_brk = f"broken-synth-{i:02d}-brk.png"
        Image.fromarray(arr, mode="L").save(img_dir / f_orig)
        Image.fromarray(brk, mode="L").save(img_dir / f_brk)
        broken_tiles.append((arr, f"orig #{i}"))
        broken_tiles.append((brk, f"broken ({sev})"))
        broken_items.append((f_orig, expr, "original"))
        broken_items.append((f_brk, expr, f"broken ({sev})"))
    _make_grid(broken_tiles, cols=4).save(out / "sheet-broken-synth.png")
    sections.append((
        "Ink-targeted broken strokes (han-compose glyphs)",
        "Before/after pairs with rotated slits, chips, dry-ink fades, and local erosion anchored on ink.",
        broken_items,
    ))

    crop_paths: list[tuple[str, Path]] = []
    for tag, rel in (
        ("gongkui", "build/gongkui-bench/isolated/images"),
        ("yongle", "build/yongle-bench/isolated/images"),
    ):
        d = args.repo_root / rel
        if d.is_dir():
            cands = sorted(d.glob("*.png"))
            rich = [p_img for p_img in cands[:40] if (_load_crop(p_img) < 180).sum() > 2500]
            for p_img in (rich or cands)[:3]:
                crop_paths.append((tag, p_img))

    if crop_paths:
        crop_tiles: list[tuple[np.ndarray, str]] = []
        crop_items: list[tuple[str, str, str]] = []
        for i, (tag, p_img) in enumerate(crop_paths):
            orig = _load_crop(p_img)
            sev = ("mild", "medium", "heavy")[i % 3]
            brk = break_strokes(orig, rng, severity=sev)
            f_orig = f"crop-{i:02d}-orig.png"
            f_brk = f"crop-{i:02d}-brk.png"
            Image.fromarray(orig, mode="L").save(img_dir / f_orig)
            Image.fromarray(brk, mode="L").save(img_dir / f_brk)
            crop_tiles.append((orig, f"{tag} orig"))
            crop_tiles.append((brk, f"{tag} {sev}"))
            crop_items.append((f_orig, f"{tag}/{p_img.name}", "original crop"))
            crop_items.append((f_brk, f"{tag}/{p_img.name}", f"broken ({sev})"))
        _make_grid(crop_tiles, cols=4).save(out / "sheet-broken-crops.png")
        sections.append((
            "Ink-targeted broken strokes (real woodblock & manuscript crops)",
            "Paper-tone-aware stroke breaks applied directly to real scanned crops.",
            crop_items,
        ))

    hw_tiles: list[tuple[np.ndarray, str]] = []
    hw_items: list[tuple[str, str, str]] = []
    for i, (ch, meds) in enumerate(SAMPLE_MEDIANS):
        seed_i = args.seed + 500 + i
        intact = render_broken_medians(meds, random.Random(seed_i), break_prob=0.0)
        broken = render_broken_medians(meds, random.Random(seed_i), break_prob=1.0)
        f_orig = f"hw-{i:02d}-orig.png"
        f_brk = f"hw-{i:02d}-brk.png"
        Image.fromarray(intact, mode="L").save(img_dir / f_orig)
        Image.fromarray(broken, mode="L").save(img_dir / f_brk)
        hw_tiles.append((intact, f"{ch} intact"))
        hw_tiles.append((broken, f"{ch} broken"))
        hw_items.append((f_orig, ch, "intact strokes"))
        hw_items.append((f_brk, ch, "partial stroke dropout"))
    _make_grid(hw_tiles, cols=4).save(out / "sheet-broken-hw.png")
    sections.append((
        "Vector stroke-level partial dropout",
        "Mid-stroke gaps and trimmed endpoints on polyline medians.",
        hw_items,
    ))

    section_blocks = []
    for title, desc, items in sections:
        cards = []
        for fname, label, meta in items:
            esc_lbl = html.escape(label)
            esc_meta = html.escape(meta)
            cards.append(
                f'<figure class="card">'
                f'<img src="images/{fname}" alt="{esc_lbl}" loading="lazy" onclick="openBox(this.src, this.dataset.cap)" data-cap="{esc_lbl} — {esc_meta}">'
                f'<figcaption><div class="ids">{esc_lbl}</div><div class="meta">{esc_meta} · <a href="images/{fname}" target="_blank">raw</a></div></figcaption>'
                f"</figure>"
            )
        section_blocks.append(
            f"<section><h2>{html.escape(title)}</h2><p class='desc'>{html.escape(desc)}</p>"
            f"<div class='grid'>{''.join(cards)}</div></section>"
        )

    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>han2ids Synthetic Data Preview</title>
<style>
  :root {{ color-scheme: light dark; --bg: #fafafa; --card: #fff; --fg: #18181b; --muted: #666; --bd: #e4e4e7; }}
  @media (prefers-color-scheme: dark) {{
    :root {{ --bg: #111113; --card: #1c1c20; --fg: #f4f4f5; --muted: #a1a1aa; --bd: #2e2e36; }}
  }}
  body {{ font-family: system-ui, -apple-system, "Noto Serif CJK JP", sans-serif; background: var(--bg); color: var(--fg); max-width: 1280px; margin: 0 auto; padding: 24px; }}
  h1 {{ margin: 0 0 8px; font-size: 1.5rem; }}
  h2 {{ margin: 32px 0 6px; font-size: 1.15rem; }}
  .desc {{ margin: 0 0 14px; color: var(--muted); font-size: 0.92rem; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(175px, 1fr)); gap: 12px; }}
  .card {{ margin: 0; background: var(--card); border: 1px solid var(--bd); border-radius: 8px; overflow: hidden; }}
  .card img {{ width: 100%; aspect-ratio: 1; object-fit: contain; background: #fff; cursor: zoom-in; display: block; }}
  figcaption {{ padding: 8px 10px; }}
  .ids {{ font-size: 1rem; word-break: break-all; line-height: 1.3; }}
  .meta {{ font-size: 0.78rem; color: var(--muted); margin-top: 4px; }}
  .meta a {{ color: inherit; }}
  #lightbox {{ display: none; position: fixed; inset: 0; background: rgba(0,0,0,0.82); align-items: center; justify-content: center; flex-direction: column; z-index: 99; padding: 24px; }}
  #lightbox.open {{ display: flex; }}
  #lightbox img {{ max-width: 90vw; max-height: 80vh; background: #fff; border-radius: 8px; }}
  #lightbox p {{ color: #fff; margin-top: 12px; font-size: 1.05rem; }}
</style>
</head>
<body>
  <h1>han2ids Synthetic Data Preview</h1>
  <p class="desc">Renderer: han-compose ({html.escape(args.style)}) · Seed: {args.seed}</p>
  {''.join(section_blocks)}
  <div id="lightbox" onclick="this.classList.remove('open')">
    <img id="lb-img" src="" alt="">
    <p id="lb-cap"></p>
  </div>
  <script>
    function openBox(src, cap) {{
      document.getElementById('lb-img').src = src;
      document.getElementById('lb-cap').textContent = cap;
      document.getElementById('lightbox').classList.add('open');
    }}
  </script>
</body>
</html>
"""
    (out / "index.html").write_text(page, encoding="utf-8")
    print(f"Wrote gallery to {out}")


if __name__ == "__main__":
    main()
