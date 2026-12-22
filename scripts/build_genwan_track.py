"""Build the GenWan Serif ink-spread benchmark track.

Renders 1,000 held-out characters in the five weights of 源雲明體 (GenWan Serif) 2.100 TW,
https://github.com/ButTaiwan/genwan-font (SIL OFL 1.1). The font redraws Source Han Serif with
outlines that imitate ink spreading on letterpress paper.

    uv run python scripts/build_genwan_track.py FONT_DIR YIBAI_IDS_LV1 OUT

FONT_DIR holds GenWanMin2TW-{EL,L,R,M,SB}.otf from GenWanMin2TW-otf.zip. OUT receives
inputs.jsonl, references.jsonl, meta.json and images/, the layout `benchmark.infer` reads.
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from benchmark.render import Face, render
from scripts.train_v9 import char_split, load_yibai_lv1

YIBAI_SHA256 = "51f78d7d84f52fd73e5bc155c2239b737c58ce627d446894a809f1a36547ae18"

WEIGHTS = ["EL", "L", "R", "M", "SB"]
N_CHARS = 1000
SEED = 20261219
BABELSTONE_GZ = ROOT / "data/babelstone-ids.tsv.gz"
BLOCKS = [
    ("URO", 0x4E00, 0x9FFF), ("Ext-A", 0x3400, 0x4DBF), ("Ext-B", 0x20000, 0x2A6DF),
    ("Ext-C", 0x2A700, 0x2B73F), ("Ext-D", 0x2B740, 0x2B81F), ("Ext-E", 0x2B820, 0x2CEAF),
    ("Ext-F", 0x2CEB0, 0x2EBEF), ("Ext-I", 0x2EBF0, 0x2EE5F), ("Ext-G", 0x30000, 0x3134F),
    ("Ext-H", 0x31350, 0x323AF), ("Ext-J", 0x323B0, 0x3347F),
]


def unicode_block(ch: str) -> str:
    return next((name for name, lo, hi in BLOCKS if lo <= ord(ch) <= hi), "Other")


def load_babelstone(path: Path) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.rstrip("\n").split("\t")
            seqs: list[str] = []
            for item in parts[1:]:
                for tok in re.sub(r"\([^)]*\)", "", item).strip().split():
                    if tok not in seqs:
                        seqs.append(tok)
            if seqs:
                out[parts[0]] = seqs
    return out


def main(font_dir: Path, yibai: Path, out: Path) -> None:
    if hashlib.sha256(yibai.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != YIBAI_SHA256:
        sys.exit(f"{yibai} is not the pinned yi-bai lv1 snapshot")
    (out / "images").mkdir(parents=True, exist_ok=False)
    faces = {w: Face.load(f"genwan-{w}", font_dir / f"GenWanMin2TW-{w}.otf", 0) for w in WEIGHTS}
    babel = load_babelstone(BABELSTONE_GZ)
    zitools = load_yibai_lv1(yibai)
    covered = set.intersection(*(f.cmap for f in faces.values()))
    eligible = sorted(
        ch for ch in map(chr, covered)
        if unicode_block(ch) != "Other" and char_split(ch) == "test" and (babel.get(ch) or zitools.get(ch))
    )
    chars = sorted(random.Random(SEED).sample(eligible, N_CHARS))

    inputs, refs = [], []
    for w in WEIGHTS:
        for ch in chars:
            buf = io.BytesIO()
            render(faces[w], ch).save(buf, format="PNG", optimize=True)
            sid = f"gw-{w}-{ord(ch):05X}"
            (out / f"images/{sid}.png").write_bytes(buf.getvalue())
            inputs.append({"sample_id": sid, "image": f"images/{sid}.png",
                           "image_sha256": hashlib.sha256(buf.getvalue()).hexdigest()})
            refs.append({"sample_id": sid, "label": ch, "kind": "single_char", "char": ch, "weight": w,
                         "unicode_block": unicode_block(ch), "han2ids_split": "test",
                         "babelstone_ids": babel.get(ch, []), "zitools_ids": zitools.get(ch)})

    for name, rows in (("inputs.jsonl", inputs), ("references.jsonl", refs)):
        (out / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    meta = {"name": "genwan-ink", "font": {w: f.metadata() | {"path": f.path.name} for w, f in faces.items()},
            "eligible_chars": len(eligible), "chars": len(chars), "total": len(inputs),
            "render": {"size": 224, "padding": 12, "em": 256}}
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{len(inputs)} images, {len(chars)} of {len(eligible)} eligible characters")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*map(Path, sys.argv[1:]))
