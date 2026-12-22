#!/usr/bin/env python3
"""Compile demo/static/data/yi-bai-ids.tsv.gz from ids-input's zi-tools-rows.tsv.gz.

Includes every usable yi-bai/ids level-1 and level-2 description (with trailing
region/source tags stripped) plus clean level-0 fallbacks for characters absent
from levels 1–2, preserving parameterized operators and #(...) stroke chains.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT.parent / "ids-input" / "data" / "zi-tools-rows.tsv.gz"
DEFAULT_OUT = ROOT / "demo" / "static" / "data" / "yi-bai-ids.tsv.gz"

IDC = set("⿰⿱⿲⿳⿴⿵⿶⿷⿸⿹⿺⿻⿼⿽⿾⿿〾㇯")
REGION_TAG = re.compile(r"\([^()]*\)$")
MODIFIER = re.compile(r"[⿴⿵⿶⿷⿼⿻㇯]\[[0-9:,._xabcdlr|-]+\]")
STROKE_CHAIN = re.compile(r"#\([^()]+\)")
UNREAD = re.compile(r"[A-Za-z0-9.#(){}]")


def extract_clean(cell: str, char: str) -> list[str]:
    out: list[str] = []
    for raw in cell.split(";"):
        text = REGION_TAG.sub("", raw).strip()
        if not text or text == char or text[0] not in IDC:
            continue
        stripped = STROKE_CHAIN.sub("", MODIFIER.sub("", text))
        if UNREAD.search(stripped):
            continue
        if text not in out:
            out.append(text)
    return out


def build(source: Path, out: Path) -> tuple[int, str]:
    by_level: dict[str, dict[str, list[str]]] = {"0": {}, "1": {}, "2": {}}
    header = "# yi-bai/ids compiled from ids-input/data/zi-tools-rows.tsv.gz; MIT, Copyright (c) 2021 Yi Bai."
    with gzip.open(source, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            level, char = parts[0], parts[1]
            if level not in by_level or len(char) != 1:
                continue
            dest = by_level[level].setdefault(char, [])
            for cell in parts[2:]:
                for seq in extract_clean(cell, char):
                    if seq not in dest:
                        dest.append(seq)

    merged: dict[str, list[str]] = {}
    # Prefer level 1, then level 2, then clean level 0 for any character missing from 1–2.
    for level in ("1", "2"):
        for char, seqs in by_level[level].items():
            dest = merged.setdefault(char, [])
            for seq in seqs:
                if seq not in dest:
                    dest.append(seq)
    for char, seqs in by_level["0"].items():
        if char not in merged and seqs:
            merged[char] = list(seqs)

    lines = [header]
    for char, seqs in merged.items():
        lines.append(f"{char}\t{' '.join(seqs)}")
    payload = ("\n".join(lines) + "\n").encode("utf-8")
    out.parent.mkdir(parents=True, exist_ok=True)
    compressed = gzip.compress(payload, compresslevel=9, mtime=0)
    out.write_bytes(compressed)
    return len(merged), hashlib.sha256(compressed).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    count, digest = build(args.source, args.out)
    print(f"Wrote {count} characters to {args.out} ({args.out.stat().st_size:,} bytes, sha256={digest})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
