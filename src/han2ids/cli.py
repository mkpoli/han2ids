"""Command line entry point."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from PIL import Image

from .dialects import DIALECTS
from .infer import Han2IDS


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="han2ids", description="Read an IDS from a Mincho glyph image.")
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--checkpoint", type=Path,
                        default=Path(os.environ.get("HAN2IDS_MODEL", "models/han2ids-v0.7.pt")))
    parser.add_argument("--adapter-dir", type=Path, default=None,
                        help="directory containing router.pt and adapter-*.pt for multi-style/historical routing")
    parser.add_argument("--router-threshold", type=float, default=0.65,
                        help="minimum router confidence to switch from the frozen base to a domain adapter")
    parser.add_argument("--dialect", choices=DIALECTS, default="raw",
                        help="output IDS dialect (raw, unified, unicode, zitools, chise, babelstone)")
    parser.add_argument("--json", action="store_true", help="one JSON object per image")
    parser.add_argument("--no-tta", action="store_true", help="use only the em-box reading")
    parser.add_argument("--top-k", type=int, default=1, help="beam alternatives, at most this many")
    parser.add_argument("--rerank-babelstone", action="store_true",
                        help="prefer BabelStone spellings in a raw zi.tools beam (requires --top-k >= 2)")
    parser.add_argument("--variants", action="store_true",
                        help="also name the registered form the image draws; see docs/variant-match.md")
    parser.add_argument("--char", help="with --variants, match the forms of this character instead of the reading's")
    args = parser.parse_args(argv)
    if args.rerank_babelstone and (args.top_k < 2 or args.dialect != "raw"):
        parser.error("--rerank-babelstone requires --top-k >= 2 and --dialect raw")
    if args.char and not args.variants:
        parser.error("--char needs --variants")
    if args.variants and args.top_k > 1:
        parser.error("--variants names the form of one reading; drop --top-k")

    router_path = None
    adapters_map = None
    if args.adapter_dir is not None:
        ad = args.adapter_dir
        if (ad / "router.pt").exists():
            router_path = ad / "router.pt"
        adapters_map = {
            name: ad / f"adapter-{name}.pt"
            for name in ("print-style", "historical")
            if (ad / f"adapter-{name}.pt").exists()
        }
    reader = Han2IDS(args.checkpoint, router=router_path, adapters=adapters_map, router_threshold=args.router_threshold)
    if args.rerank_babelstone and "<zitools>" not in reader.prefix_tokens:
        parser.error("--rerank-babelstone requires a checkpoint with a <zitools> prefix")
    matcher = None
    if args.variants:
        from .variants import VariantMatcher
        matcher = VariantMatcher(reader)
    for image in args.images:
        if args.top_k > 1:
            with Image.open(image) as opened:
                readings = reader.read_topk(opened, k=args.top_k, tta=not args.no_tta, dialect=args.dialect,
                                            babelstone_rerank=args.rerank_babelstone)
            if args.json:
                record = {"image": str(image), "dialect": args.dialect, "readings": [
                    {"ids": item.as_dialect(args.dialect), "unified": item.unified,
                     "confidence": round(item.confidence, 4), "variant": item.variant, "valid": item.valid}
                    for item in readings]}
                if args.rerank_babelstone:
                    record.update(rerank="babelstone", prefix="<zitools>")
                print(json.dumps(record, ensure_ascii=False))
            else:
                for index, item in enumerate(readings):
                    print(f"{image}\t{index + 1}\t{item.as_dialect(args.dialect)}\t{item.unified}\t{item.confidence:.3f}")
            continue
        with Image.open(image) as opened:
            reading = reader.read(opened, tta=not args.no_tta, dialect=args.dialect)
            match = None
            if matcher:
                match = matcher.match(opened, args.char) if args.char else matcher.match_reading(opened, reading.ids)
        out_ids = reading.as_dialect(args.dialect)
        if args.json:
            record = {
                "image": str(image), "dialect": args.dialect, "ids": out_ids, "unified": reading.unified,
                "confidence": round(reading.confidence, 4), "variant": reading.variant, "valid": reading.valid,
            }
            if match:
                record["variants"] = match.record()
            print(json.dumps(record, ensure_ascii=False))
        else:
            print(f"{image}\t{out_ids}\t{reading.unified}\t{reading.confidence:.3f}" + (f"\t{match.line()}" if match else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
