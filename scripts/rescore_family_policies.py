"""Rescore published benchmark bundles under two component-family policies.

Prints, per run, the image-macro family match under each policy and the
samples whose verdict differs between them.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark.score import aggregate, index_rows, load_policy, score_sample  # noqa: E402

TRACKS = ("clean", "legacy", "reviewed", "styles", "candidates")


def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        path = path.with_name(path.name + ".gz")
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def rescore(results: Path, base_rules, new_rules) -> list[dict]:
    rows = []
    for track in TRACKS:
        bundle = results / track
        refs = index_rows(read_rows(bundle / "dataset" / "references.jsonl"), "references")
        for run in sorted((bundle / "runs").iterdir()):
            preds = index_rows(read_rows(run / "predictions.jsonl"), f"predictions {run.name}")
            keys = sorted(refs)
            base = [score_sample(refs[k], preds[k], base_rules) for k in keys]
            new = [score_sample(refs[k], preds[k], new_rules) for k in keys]
            flipped = sorted({refs[k]["char"] for k, a, b in zip(keys, base, new) if a["scores"] != b["scores"]})
            rows.append({
                "track": track,
                "run": run.name,
                "images": len(keys),
                "base": aggregate(base)["scores"]["family_match"]["image_macro"],
                "new": aggregate(new)["scores"]["family_match"]["image_macro"],
                "changed_samples": sum(a["scores"] != b["scores"] for a, b in zip(base, new)),
                "changed_chars": flipped,
            })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=ROOT / "benchmark" / "component-families-v2.json")
    parser.add_argument("--new", type=Path, default=ROOT / "benchmark" / "component-families-v3.json")
    parser.add_argument("--results", type=Path, default=ROOT / "benchmark" / "results")
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()

    rows = rescore(args.results, load_policy(args.base)[0], load_policy(args.new)[0])
    print(f"| Track | Run | Images | {args.base.stem} | {args.new.stem} | Changed samples | Characters |")
    print("| :--- | :--- | ---: | ---: | ---: | ---: | :--- |")
    for row in rows:
        print(f"| {row['track']} | `{row['run']}` | {row['images']:,} | {row['base']:.2%} | {row['new']:.2%} "
              f"| {row['changed_samples']} | {' '.join(row['changed_chars'])} |")
    if args.json_out:
        args.json_out.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
