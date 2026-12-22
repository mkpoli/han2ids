"""Extract the public benchmark's zi.tools primary readings from the pinned lv1 file."""
import argparse
import hashlib
from pathlib import Path

from benchmark.leaderboard import TRACKS, manifest, parse_jsonl
from scripts.train_v9 import char_split, load_yibai_lv1

YIBAI_SHA256 = "51f78d7d84f52fd73e5bc155c2239b737c58ce627d446894a809f1a36547ae18"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lv1", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if hashlib.sha256(args.lv1.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != YIBAI_SHA256:
        parser.error("expected the yi-bai/ids lv1 snapshot documented in docs/zitools.md")
    labels = load_yibai_lv1(args.lv1)
    chars = {row["char"] for track in TRACKS
             for row in parse_jsonl(manifest(track, "references"), "references")}
    if any(char_split(char) != "test" for char in chars):
        parser.error("expected test characters only in the public tracks")
    lines = [f"{char}\t{labels[char]}\n" for char in sorted(chars)]
    args.out.write_bytes("".join(lines).encode("utf-8"))


if __name__ == "__main__":
    main()
