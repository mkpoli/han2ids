"""Pre-render han-compose complicated & weird synthetic IDS shards for training.

Writes one ``<style>.npy`` (uint8 ``(N, 224, 224)``) and ``<style>.jsonl`` manifest per
style into ``--out-dir``, ready to pass to ``scripts/train_zitools.py --synthetic-shards``.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import random
import sys
import time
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
    find_svg_rasterizer,
    sample_complicated_ids,
    sample_weird_ids,
)
from han2ids.tokenizer import split as tok_split
from train_v9 import char_split, han, load_yibai_lv1


def _render_style_shard(
    *,
    style: str,
    specs: list[tuple[str, str, int]],
    renderer: HanComposeRenderer,
    out_dir: Path,
    chunk_size: int,
) -> tuple[str, int, int, float]:
    t0 = time.monotonic()
    images: list[np.ndarray] = []
    records: list[dict] = []
    n_chunks = max(1, (len(specs) + chunk_size - 1) // chunk_size)
    with renderer.open_session(style=style, size=SIZE) as session:
        for c_idx, start in enumerate(range(0, len(specs), chunk_size), start=1):
            chunk = specs[start : start + chunk_size]
            ct0 = time.monotonic()
            ok = 0
            for expr, cat, depth in chunk:
                arr = session.compose_one(expr)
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
                ok += 1
            dt = time.monotonic() - ct0
            print(
                f"[{style}] chunk {c_idx}/{n_chunks}: {ok}/{len(chunk)} rendered in {dt:.1f}s "
                f"({dt / max(1, len(chunk)):.2f}s/glyph)",
                flush=True,
            )
    out_npy = out_dir / f"{style}.npy"
    out_jsonl = out_dir / f"{style}.jsonl"
    stack = np.stack(images, axis=0) if images else np.zeros((0, SIZE, SIZE), dtype=np.uint8)
    np.save(out_npy, stack)
    with out_jsonl.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    elapsed = time.monotonic() - t0
    print(f"[{style}] wrote {len(images)}/{len(specs)} glyphs to {out_npy} ({elapsed:.1f}s)", flush=True)
    return style, len(images), len(specs), elapsed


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
    p.add_argument("--chunk-size", type=int, default=100)
    p.add_argument("--workers", type=int, default=1, help="parallel style workers (1..4)")
    p.add_argument("--han-compose-dir", type=Path, default=None)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()

    styles = [s.strip() for s in args.styles.split(",") if s.strip()]
    if len(set(styles)) != len(styles):
        raise ValueError(f"duplicate styles in --styles: {styles!r}")
    for s in styles:
        if s not in HAN_COMPOSE_STYLES:
            raise ValueError(f"unknown style {s!r}; expected one of {HAN_COMPOSE_STYLES}")

    # Fail fast before spending time sampling or invoking han-compose.
    tool, exe = find_svg_rasterizer()
    print(f"Using SVG rasterizer: {tool} ({exe})", flush=True)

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

    style_specs: list[tuple[str, list[tuple[str, str, int]]]] = []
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
        style_specs.append((style, specs))

    max_workers = max(1, min(args.workers, len(style_specs)))
    if max_workers == 1:
        for style, specs in style_specs:
            _render_style_shard(
                style=style,
                specs=specs,
                renderer=renderer,
                out_dir=args.out_dir,
                chunk_size=args.chunk_size,
            )
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [
                pool.submit(
                    _render_style_shard,
                    style=style,
                    specs=specs,
                    renderer=renderer,
                    out_dir=args.out_dir,
                    chunk_size=args.chunk_size,
                )
                for style, specs in style_specs
            ]
            for fut in as_completed(futs):
                fut.result()


if __name__ == "__main__":
    main()
