"""Build the stroke-chain IDS OCR benchmark dataset (pure + embedded, attested + synthetic).

Outputs under benchmark/results/stroke-chain/dataset/:
  - inputs.jsonl      (opaque sample_id, relative image path, image_sha256)
  - references.jsonl  (sample_id, glyph_id, ids, split, origin, style, char, font)
  - images.tar.gz     (224x224 grayscale PNGs, white background, 12px margin)
  - meta.json         (counts, hashes, provenance — no local home paths)

Usage:
  .venv/bin/python scripts/build_stroke_chain_bench.py \
    --yibai-lv1 ~/projects/Philology/han-compose/cache/src-yibai/ids_lv1.txt \
    --han-compose ~/projects/Philology/han-compose/js \
    --sans-export ~/projects/Philology/exports/f7/sans-bdfd736 \
    --serif-export ~/projects/Philology/exports/f7/serif-bdfd736 \
    --out benchmark/results/stroke-chain/dataset \
    --contact-sheet /tmp/stroke-chain-contact.png
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import tarfile
import tempfile

from PIL import Image, ImageDraw, ImageFont, ImageOps

SIZE = 224
MARGIN = 12
NOTO_SERIF = Path("/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc")
NOTO_SANS = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
NOTO_SC_INDEX = 2  # SC face in Noto CJK TTC

# Attested pure multi-stroke chains from yi-bai/ids lv1 (deduplicated by chain;
# excludes single-stroke Latin codes like #(H), #(D), #(N), #(SH), etc.).
PURE_ATTESTED_CHARS = [
    "了", "人", "冂", "冖", "几", "凵", "凸", "凹",
    "匚", "厂", "又", "口", "尸", "己", "巳", "弓",
    "阝", "㔾", "㠯", "𠂆", "𠘨", "⺆", "〇", "コ",
]

# Diverse attested embedded stroke-chain characters covered by Noto Serif & Sans SC.
EMBEDDED_ATTESTED_CHARS = [
    "之", "乌", "乐", "亞", "兜", "凫", "卍", "卐",
    "卬", "壺", "岛", "島", "枭", "梟", "毋", "母",
    "氏", "烏", "爲", "皮", "睂", "臼", "虍", "袅",
    "辶", "雋", "馬", "黽", "鼎", "龜", "㐃", "𠂔",
    "𦣝",
]

# Novel unencoded pure stroke chains (none appear as primary pure chains in ids_lv1.txt).
# First item #(一-𠃍㇉) is the canonical lv1 form of the motivating example (巳 with 乚→㇉).
PURE_SYNTHETIC_CHAINS = [
    "#(一-𠃍㇉)",
    "#(-丨𠃍-一乚)",
    "#(-丨𠃍-一㇉)",
    "#(一-丨一)",
    "#(丨-一丨)",
    "#(一-丨-一)",
    "#(-丨𠃌-一)",
    "#(-丿𠃌-一)",
    "#(-丿㇉)",
    "#(-一㇉)",
    "#(-丨㇈)",
    "#(-丨一-丨𠃍-一z)",
    "#(一-𠃍-一-𠃍)",
    "#(𠃍-一丨-一乚)",
    "#(𠃍-一丨-一㇉)",
    "#(一-𠃍-丨-一)",
    "#(-丿㇅-丨)",
    "#(丿-一㇉)",
    "#(丿-一乚)",
    "#(㇇-一乚)",
    "#(一-𠃍-丨)",
]

# Novel unencoded embedded stroke chains (none appear in ids_lv1.txt).
EMBEDDED_SYNTHETIC_IDS = [
    "⿰亻#(一-𠃍㇉)",
    "⿰木#(一-𠃍㇉)",
    "⿰氵#(-丨𠃍-一㇉)",
    "⿰口#(𠃍-一丨-一乚)",
    "⿰土#(-丨㇅-丨𠃌)",
    "⿰女#(-丨㇅-丨𠃌)",
    "⿰火#(丨-一丨)",
    "⿰石#(一-丨一)",
    "⿰讠#(一-𠃍㇉)",
    "⿰金#(-丿㇉)",
    "⿰月#(丿-一乚)",
    "⿰日#(一-𠃍-丨)",
    "⿱艹#(一-𠃍㇉)",
    "⿱宀#(-丨𠃍-一乚)",
    "⿱竹#(-丨𠃍-一㇉)",
    "⿱雨#(-丨㇅-丨𠃌)",
    "⿱山#(一-丨-一)",
    "⿱穴#(丿-一㇉)",
    "⿱#(一-𠃍㇉)心",
    "⿱#(一-𠃍㇉)口",
    "⿱#(丨-一丨)土",
    "⿱#(一-丨一)水",
    "⿱隹#(一-𠃍㇉)",
    "⿸广#(一-𠃍㇉)",
    "⿸疒#(丨-一丨)",
    "⿸尸#(一-丨一)",
    "⿺辶#(一-𠃍㇉)",
    "⿺辶#(丨-一丨)",
    "⿵冂#(一-𠃍㇉)",
    "⿴囗#(一-𠃍㇉)",
    "⿴囗#(丨-一丨)",
    "⿹勹#(一-𠃍㇉)",
    "⿷匚#(一-𠃍㇉)",
    "⿲亻#(一-𠃍㇉)刂",
    "⿳艹#(一-𠃍㇉)心",
    "⿳宀#(丨-一丨)口",
    "⿻#(一-丨一)丨",
]

_TRAILING_VARIANT = re.compile(r"\([A-Za-z0-9., ]+\)$")
_SELF_REF = re.compile(r"^\{[^}]+\}")


def load_yibai_lv1_map(path: Path) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        ch = parts[0].strip()
        if len(ch) != 1:
            continue
        expr = _TRAILING_VARIANT.sub("", parts[1].split(";")[0].strip())
        expr = _SELF_REF.sub("", expr)
        if expr:
            mapping[ch] = expr
    return mapping


def normalize_canvas(canvas: Image.Image) -> bytes:
    """Center visible ink into a 224x224 grayscale PNG with 12px margin."""
    gray = canvas.convert("L")
    inv = ImageOps.invert(gray)
    bbox = inv.getbbox()
    if bbox is None:
        raise ValueError("Rendered glyph has no visible ink")
    crop = gray.crop(bbox)
    w, h = crop.size
    inner = SIZE - 2 * MARGIN
    scale = min(inner / w, inner / h)
    nw = max(1, round(w * scale))
    nh = max(1, round(h * scale))
    resized = crop.resize((nw, nh), Image.Resampling.LANCZOS)
    out = Image.new("L", (SIZE, SIZE), 255)
    ox = (SIZE - nw) // 2
    oy = (SIZE - nh) // 2
    out.paste(resized, (ox, oy))
    buf = io.BytesIO()
    out.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def render_font_char(ch: str, font_path: Path, index: int) -> bytes:
    font = ImageFont.truetype(str(font_path), size=256, index=index)
    canvas = Image.new("L", (512, 512), 255)
    draw = ImageDraw.Draw(canvas)
    draw.text((256, 256), ch, font=font, fill=0, anchor="mm")
    return normalize_canvas(canvas)


def render_han_compose_batch(
    han_compose_js: Path,
    export_dir: Path,
    font_style: str,
    sequences: list[str],
) -> dict[str, str]:
    """Return {sequence: svg_string} for all sequences that compose cleanly with no missing parts."""
    script = r"""
import { existsSync, readFileSync } from 'node:fs'
import { join, resolve } from 'node:path'

const [hanComposeJs, exportDir, fontStyle, listPath] = process.argv.slice(2)
const { fromUrl, compose } = await import(join(resolve(hanComposeJs), 'src/loader.js'))
const DATA = join(resolve(hanComposeJs), 'data')
const root = resolve(exportDir)

async function fetchFile(url) {
  const text = decodeURIComponent(String(url))
  const name = text.startsWith(`${root}/`)
    ? text.slice(root.length + 1)
    : text.slice(text.indexOf('/data/') + '/data/'.length)
  const file = text.startsWith(`${root}/`) ? join(root, name) : join(DATA, name)
  if (!existsSync(file)) return new Response('{}', { status: 404 })
  return new Response(readFileSync(file), {
    headers: { 'content-type': name.includes('/') ? 'application/octet-stream' : 'application/json' },
  })
}

const source = fromUrl(`${root}/`, { fetch: fetchFile })
await source.ready()
const sequences = JSON.parse(readFileSync(listPath, 'utf8'))
const out = {}
for (const seq of sequences) {
  try {
    const drawn = await compose(source, seq, { fontStyle })
    if (drawn?.d && drawn.d.length > 20 && (!drawn.missing || drawn.missing.length === 0)) {
      const size = 1000
      const parts = [
        `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${size} ${size}" width="${size}" height="${size}">`,
        `<rect width="${size}" height="${size}" fill="#fff"/>`,
      ]
      if (drawn.cut) {
        parts.push(`<mask id="cut"><rect width="${size}" height="${size}" fill="#fff"/><path d="${drawn.cut}" fill="#000"/></mask>`)
      }
      parts.push(`<path d="${drawn.d}" fill="#000"${drawn.cut ? ' mask="url(#cut)"' : ''}/>`)
      parts.push('</svg>')
      out[seq] = parts.join('')
    }
  } catch {}
}
process.stdout.write(JSON.stringify(out))
"""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        js_file = tmp_dir / "render.mjs"
        list_file = tmp_dir / "seqs.json"
        js_file.write_text(script, encoding="utf-8")
        list_file.write_text(json.dumps(sequences, ensure_ascii=False), encoding="utf-8")
        proc = subprocess.run(
            ["bun", str(js_file), str(han_compose_js), str(export_dir), font_style, str(list_file)],
            check=True,
            capture_output=True,
            text=True,
        )
        return json.loads(proc.stdout)


def rasterize_svg(svg_text: str) -> bytes:
    proc = subprocess.run(
        ["magick", "-background", "white", "-density", "144", "svg:-", "-resize", "320x320", "png:-"],
        input=svg_text.encode("utf-8"),
        check=True,
        capture_output=True,
    )
    with Image.open(io.BytesIO(proc.stdout)) as img:
        return normalize_canvas(img)


def make_contact_sheet(entries: list[tuple[str, bytes]], out_path: Path, cols: int = 10) -> None:
    cell = 112
    label_h = 18
    rows = (len(entries) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cell, rows * (cell + label_h)), (245, 245, 245))
    draw = ImageDraw.Draw(sheet)
    for idx, (label, png_bytes) in enumerate(entries):
        r, c = divmod(idx, cols)
        x, y = c * cell, r * (cell + label_h)
        with Image.open(io.BytesIO(png_bytes)) as img:
            thumb = img.convert("RGB").resize((cell - 4, cell - 4), Image.Resampling.LANCZOS)
        sheet.paste(thumb, (x + 2, y + 2))
        draw.rectangle([x + 1, y + 1, x + cell - 2, y + cell - 2], outline=(210, 210, 210))
        draw.text((x + 4, y + cell + 2), label[:16], fill=(30, 30, 30))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--yibai-lv1", type=Path, required=True)
    parser.add_argument("--han-compose", type=Path, required=True)
    parser.add_argument("--sans-export", type=Path, required=True)
    parser.add_argument("--serif-export", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--contact-sheet", type=Path, default=None)
    args = parser.parse_args()

    lv1 = load_yibai_lv1_map(args.yibai_lv1)
    lv1_values = set(lv1.values())

    # 1. Filter pure synthetic candidates so none appear in ids_lv1.txt
    pure_synth_candidates = []
    seen = set()
    for s in PURE_SYNTHETIC_CHAINS:
        if s not in lv1_values and s not in seen:
            seen.add(s)
            pure_synth_candidates.append(s)

    emb_synth_candidates = []
    seen_e = set()
    for s in EMBEDDED_SYNTHETIC_IDS:
        if s not in lv1_values and s not in seen_e:
            seen_e.add(s)
            emb_synth_candidates.append(s)

    all_synth = pure_synth_candidates + emb_synth_candidates
    sans_svgs = render_han_compose_batch(args.han_compose, args.sans_export, "sans", all_synth)
    serif_svgs = render_han_compose_batch(args.han_compose, args.serif_export, "serif", all_synth)

    pure_synth = [s for s in pure_synth_candidates if s in sans_svgs and s in serif_svgs][:26]
    emb_synth = [s for s in emb_synth_candidates if s in sans_svgs and s in serif_svgs][:30]
    emb_attested = EMBEDDED_ATTESTED_CHARS[:30]

    print(
        f"Selected glyphs: pure_attested={len(PURE_ATTESTED_CHARS)}, "
        f"pure_synthetic={len(pure_synth)}, embedded_attested={len(emb_attested)}, "
        f"embedded_synthetic={len(emb_synth)}"
    )

    records: list[tuple[dict, dict, bytes]] = []
    contact_entries: list[tuple[str, bytes]] = []

    def add_item(glyph_id: str, ids: str, split: str, origin: str, style: str, char: str | None, font: str, png_bytes: bytes) -> None:
        key = f"stroke-chain-v1|{split}|{origin}|{glyph_id}|{style}|{ids}".encode("utf-8")
        sample_id = hashlib.sha256(key).hexdigest()
        img_rel = f"images/{sample_id}.png"
        img_sha = hashlib.sha256(png_bytes).hexdigest()
        inp = {"sample_id": sample_id, "image": img_rel, "image_sha256": img_sha}
        ref = {
            "sample_id": sample_id,
            "glyph_id": glyph_id,
            "ids": ids,
            "split": split,
            "origin": origin,
            "style": style,
            "char": char,
            "font": font,
        }
        records.append((inp, ref, png_bytes))
        contact_entries.append((f"{split[0]}{origin[0]}-{style[0]}:{glyph_id}", png_bytes))

    # Pure attested (Noto Serif SC + Noto Sans SC)
    for ch in PURE_ATTESTED_CHARS:
        ids = lv1[ch]
        for style, fpath, fname in (
            ("serif", NOTO_SERIF, "NotoSerifCJK-Regular-SC"),
            ("sans", NOTO_SANS, "NotoSansCJK-Regular-SC"),
        ):
            add_item(f"U+{ord(ch):04X}", ids, "pure", "attested", style, ch, fname, render_font_char(ch, fpath, NOTO_SC_INDEX))

    # Pure synthetic (han-compose serif + sans)
    for idx, seq in enumerate(pure_synth, 1):
        gid = f"pure-synth-{idx:02d}"
        for style, svgs, fname in (
            ("serif", serif_svgs, "han-compose-serif"),
            ("sans", sans_svgs, "han-compose-sans"),
        ):
            add_item(gid, seq, "pure", "synthetic", style, None, fname, rasterize_svg(svgs[seq]))

    # Embedded attested (Noto Serif SC + Noto Sans SC)
    for ch in emb_attested:
        ids = lv1[ch]
        for style, fpath, fname in (
            ("serif", NOTO_SERIF, "NotoSerifCJK-Regular-SC"),
            ("sans", NOTO_SANS, "NotoSansCJK-Regular-SC"),
        ):
            add_item(f"U+{ord(ch):04X}", ids, "embedded", "attested", style, ch, fname, render_font_char(ch, fpath, NOTO_SC_INDEX))

    # Embedded synthetic (han-compose serif + sans)
    for idx, seq in enumerate(emb_synth, 1):
        gid = f"emb-synth-{idx:02d}"
        for style, svgs, fname in (
            ("serif", serif_svgs, "han-compose-serif"),
            ("sans", sans_svgs, "han-compose-sans"),
        ):
            add_item(gid, seq, "embedded", "synthetic", style, None, fname, rasterize_svg(svgs[seq]))

    # Sort deterministically by sample_id
    records.sort(key=lambda item: item[0]["sample_id"])

    args.out.mkdir(parents=True, exist_ok=True)
    inputs_bytes = "".join(json.dumps(inp, ensure_ascii=False) + "\n" for inp, _, _ in records).encode("utf-8")
    refs_bytes = "".join(json.dumps(ref, ensure_ascii=False) + "\n" for _, ref, _ in records).encode("utf-8")
    (args.out / "inputs.jsonl").write_bytes(inputs_bytes)
    (args.out / "references.jsonl").write_bytes(refs_bytes)

    tar_path = args.out / "images.tar.gz"
    with tarfile.open(tar_path, "w:gz", compresslevel=9) as tar:
        for inp, _, png_bytes in records:
            info = tarfile.TarInfo(name=inp["image"])
            info.size = len(png_bytes)
            info.mtime = 0
            info.mode = 0o644
            tar.addfile(info, io.BytesIO(png_bytes))

    counts = Counter((ref["split"], ref["origin"]) for _, ref, _ in records)
    glyph_counts = Counter(
        (ref["split"], ref["origin"])
        for _, ref, _ in {ref["glyph_id"]: (inp, ref, b) for inp, ref, b in records}.values()
    )
    meta = {
        "benchmark": "ids-ocr-stroke-chain-v1",
        "images": len(records),
        "glyphs": len({ref["glyph_id"] for _, ref, _ in records}),
        "image_size": SIZE,
        "margin": MARGIN,
        "splits": {
            f"{split}_{origin}": {"images": counts[(split, origin)], "glyphs": glyph_counts[(split, origin)]}
            for split in ("pure", "embedded")
            for origin in ("attested", "synthetic")
        },
        "inputs_sha256": hashlib.sha256(inputs_bytes).hexdigest(),
        "references_sha256": hashlib.sha256(refs_bytes).hexdigest(),
        "images_tar_gz_sha256": hashlib.sha256(tar_path.read_bytes()).hexdigest(),
    }
    (args.out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2))

    if args.contact_sheet:
        make_contact_sheet(contact_entries, args.contact_sheet)
        print(f"Wrote contact sheet: {args.contact_sheet}")


if __name__ == "__main__":
    main()
