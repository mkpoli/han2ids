"""Reorder a zi.tools JSONL beam for BabelStone evaluation without new inference."""
from __future__ import annotations

import argparse
import json
from operator import itemgetter
from pathlib import Path

from han2ids.rerank import RULE_TABLE, rerank_babelstone

from .review import _rows, digest
from .score import candidates_for


def rerank(data: bytes) -> bytes:
    rows, _ = _rows(data, "predictions")
    for row in rows:
        texts = candidates_for(row)
        if len(texts) > 5 or any(not t.strip() or len(t) > 512 for t in texts):
            raise ValueError("expected up to five nonblank readings of at most 512 code points")
        ordered = rerank_babelstone(row["candidates"], text=itemgetter("text"))
        row["candidates"] = [dict(candidate, rank=i) for i, candidate in enumerate(ordered, 1)]
    return b"".join((json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
                    .encode("utf-8") for row in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    source = args.predictions.read_bytes()
    output = rerank(source)
    with args.out.open("xb") as stream:
        stream.write(output)
    print(json.dumps(dict(source_sha256=digest(source), rules_sha256=digest(RULE_TABLE.read_bytes()),
                          predictions_sha256=digest(output))))


if __name__ == "__main__":
    main()
