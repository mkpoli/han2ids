"""Pre-render han-compose complicated & weird synthetic IDS shards for training.

Writes one ``<style>.npy`` (uint8 ``(N, 224, 224)``) and ``<style>.jsonl`` manifest per
style into ``--out-dir``, ready to pass to ``scripts/train_zitools.py --synthetic-shards``.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from han2ids.forms import unify
from han2ids.synthetic import (
    HAN_COMPOSE_STYLES,
    SIZE,
    HanComposeRenderer,
    sample_complicated_ids,
    sample_weird_ids,
)
from han2ids.tokenizer import split as tok_split
from train_v9 import char_split, han, load_yibai_lv1


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--yibai", type=Path, required=True, help="path to yi-bai/ids lv1 TSV")
    p.add_argument("--out-dir", type=Path, required=True, help="output directory for .npy + .jsonl shards")
    p.add_argument(
        "--styles",
        type=str,
        default="serif,sans,woodblock,regular",
        help="comma-separated han-compose styles",
    )
    p.add_argument("--complicated-per-style", type=int, default=2000)
    p.add_argument("--weird-per-style", type=int, default=1500)
    p.add_argument("--chunk-size", type=int, default=200)
    p.add_argument("--han-compose-dir", type=Path, default=None)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()

    styles = [s.strip() for s in args.styles.split(",") if s.strip()]
    for s in styles:
        if s not in HAN_COMPOSE_STYLES:
            raise ValueError(f"unknown style {s!r}; expected one of {HAN_COMPOSE_STYLES}")

    yibai_map = load_yibai_lv1(args.yibai)
    held_out = {unify(lbl) for ch, lbl in yibai_map.items() if char_split(ch) == "test"}

    # Build leaf frequency counts from train labels so rare leaves are oversampled.
    freq: dict[str, int] = {}
    for ch, lbl in yibai_map.items():
        if char_split(ch) != "train":
            continue
        for t in tok_split(lbl):
            if len(t) == 1 and han(t):
                freq[t] = freq.get(t, 0) + 1
    leaves = sorted(freq.keys())
    rare_leaves = [c for c, n in freq.items() if n <= 6] or leaves

    renderer = HanComposeRenderer(args.han_compose_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for s_idx, style in enumerate(styles):
        rng = random.Random(args.seed + s_idx * 9973)
        specs = sample_complicated_ids(
            leaves,
            rng,
            count=args.complicated_per_style,
            rare_leaves=rare_leaves,
            min_depth=2,
            max_depth=4,
            held_out=held_out,
        ) + sample_weird_ids(
            leaves,
            rng,
            count=args.weird_per_style,
            rare_leaves=rare_leaves,
            held_out=held_out,
        )
        images: list[np.ndarray] = []
        records: list[dict] = []
        for start in range(0, len(specs), args.chunk_size):
            chunk = specs[start : start + args.chunk_size]
            rendered = renderer.compose_batch([c[0] for c in chunk], style=style, size=SIZE)
            for (expr, cat, depth), arr in zip(chunk, rendered):
                if arr is None:
                    continue
                records.append({
                    "index": len(images),
                    "ids": expr,
                    "style": style,
                    "category": cat,
                    "depth": depth,
                })
                images.append(arr)
        out_npy = args.out_dir / f"{style}.npy"
        out_jsonl = args.out_dir / f"{style}.jsonl"
        stack = np.stack(images, axis=0) if images else np.zeros((0, SIZE, SIZE), dtype=np.uint8)
        np.save(out_npy, stack)
        with out_jsonl.open("w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[{style}] wrote {len(images)}/{len(specs)} glyphs to {out_npy}", flush=True)


if __name__ == "__main__":
    main()
