"""Build position-dependent spelling preferences from parallel training IDS."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from han2ids.forms import unify
from han2ids.labels import read, read_overrides
from han2ids.rerank import _preferred, _tree
from han2ids.tree import render

YIBAI_SHA256 = "51f78d7d84f52fd73e5bc155c2239b737c58ce627d446894a809f1a36547ae18"


def aligned(source, target):
    """Observe children only below identical parent operators."""
    if not isinstance(source, tuple) or not isinstance(target, tuple) or source[0] != target[0]:
        return
    children = list(zip(source[1], target[1]))
    for slot, (left, right) in enumerate(children):
        # A changed sibling may have absorbed part of this operand.
        if all(a == b for i, (a, b) in enumerate(children) if i != slot):
            yield (source[0], slot, render(left)), render(right)
        yield from aligned(left, right)


def learn(pairs):
    counts = defaultdict(Counter)
    for source, target in pairs:
        # Repeated subtrees in one character supply only one vote per mapping.
        for key, value in set(aligned(source, target)):
            counts[key][value] += 1
    rules = {}
    for key, votes in sorted(counts.items()):
        best, support = votes.most_common(1)[0]
        total = sum(votes.values())
        if best != key[2] and "{" not in best and support >= 3 and 4 * support >= 3 * total:
            rules[key] = (best, support, total)
    return rules


def partition(sources, targets, split, *, overrides=None):
    """Exclude held-out spellings even when another character has the same IDS."""
    blocked = {unify(ids) for corpus in (sources, targets, overrides or {})
               for char, ids in corpus.items() if split(char) != "train"}
    train, validation = [], []
    for char, source in sources.items():
        group = split(char)
        if group == "test" or char not in targets:
            continue
        target = targets[char]
        if group == "train" and (unify(source) in blocked or unify(target) in blocked):
            continue
        left, right = _tree(source), _tree(target)
        if left and right:
            (train if group == "train" else validation).append((left, right))
    return train, validation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lv1", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "src/han2ids/babelstone-rerank.tsv")
    args = parser.parse_args()
    if hashlib.sha256(args.lv1.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != YIBAI_SHA256:
        parser.error("expected the yi-bai/ids lv1 snapshot documented in docs/zitools.md")
    from scripts.train_v9 import char_split, load_yibai_lv1

    labels = {c: seqs[0].text for c, seqs in read(ROOT / "data/IDS.TXT").items()}
    overrides = {char: row[0] for char, row in read_overrides(ROOT / "data/label-overrides.tsv").items()}
    train, validation = partition(load_yibai_lv1(args.lv1), labels, char_split, overrides=overrides)
    rules = learn(train)
    lines = ["# operator\tzero-based slot\tzi.tools\tBabelStone\tsupport\tvotes"]
    for key, value in rules.items():
        lines.append("\t".join(map(str, (*key, *value))))
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    lookup = {key: value[0] for key, value in rules.items()}
    before = sum(left == right for left, right in validation)
    after = sum(_preferred(left, lookup) == render(right) for left, right in validation)
    print(f"{len(train)} training pairs, {len(rules)} rules, validation {before} -> {after}/{len(validation)}")


if __name__ == "__main__":
    main()
