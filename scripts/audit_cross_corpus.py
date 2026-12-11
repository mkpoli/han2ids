#!/usr/bin/env python3
"""Measure inter-corpus IDS agreement ceilings under benchmark.ids_evaluator.

Compares CHISE-UCS, BabelStone, and yi-bai/ids (lv1, lv2) under strict raw exact,
structural match, and component-family policies v1, v2, and v3, and reports top
remaining single-leaf positional substitutions not covered by v3.
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark.ids_evaluator import evaluate, parse_ids
from benchmark.score import load_policy


def find_sibling(*parts: str) -> Path:
    for base in (ROOT, ROOT.parent, ROOT.parent.parent):
        cand = base.joinpath(*parts)
        if cand.exists():
            return cand
    return ROOT.joinpath(*parts)


def load_chise(chise_dir: Path) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for p in sorted(glob.glob(str(chise_dir / "IDS-UCS-*.txt"))):
        with open(p, encoding="utf-8") as f:
            for line in f:
                if not line or line.startswith(";"):
                    continue
                ps = line.rstrip("\n").split("\t")
                if len(ps) >= 3 and len(ps[1]) == 1:
                    seqs = [s for s in ps[2:] if s and not s.startswith("@")]
                    if seqs:
                        out[ps[1]] = seqs
    return out


def load_babelstone(path: Path) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            ps = line.split("\t")
            if len(ps) >= 2 and len(ps[0]) == 1:
                seqs = [
                    re.sub(r"\([^)]*\)$", "", tok)
                    for tok in ps[1].split(" ")
                    if tok and not tok.startswith("*")
                ]
                if seqs:
                    out[ps[0]] = seqs
    return out


def load_yibai(path: Path) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            ps = line.rstrip("\n").split("\t")
            if ps and len(ps[0]) == 1:
                seqs = [
                    re.sub(r"\([^)]*\)$", "", it).strip()
                    for col in ps[1:]
                    for it in col.split(";")
                ]
                seqs = [s for s in seqs if s]
                if seqs:
                    out[ps[0]] = seqs
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    pol_v1, _ = load_policy(ROOT / "benchmark" / "component-families-v1.json")
    pol_v2, _ = load_policy(ROOT / "benchmark" / "component-families-v2.json")
    pol_v3, _ = load_policy(ROOT / "benchmark" / "component-families-v3.json")

    chise = load_chise(find_sibling("han2ids", "cache", "chise-ids"))
    babel = load_babelstone(ROOT / "data" / "babelstone-ids.tsv.gz")
    yb1 = load_yibai(find_sibling("han-compose", "cache", "src-yibai", "ids_lv1.txt"))
    yb2 = load_yibai(find_sibling("han-compose", "cache", "src-yibai", "ids_lv2.txt"))

    pairs = [
        ("BabelStone", babel, "CHISE-UCS", chise),
        ("BabelStone", babel, "yibai-lv1", yb1),
        ("CHISE-UCS", chise, "yibai-lv1", yb1),
        ("yibai-lv1", yb1, "yibai-lv2", yb2),
    ]

    results = []
    remaining_subs: Counter[tuple[str, str, str, int]] = Counter()

    for n1, d1, n2, d2 in pairs:
        shared = [c for c in d1 if c in d2]
        parseable = raw_ex = struct_m = fam1_m = fam2_m = fam3_m = 0
        ref_struct = ref_fam2 = ref_fam3 = 0
        for c in shared:
            s1, seqs2 = d1[c][0], d2[c]
            r3 = evaluate(s1, [seqs2[0]], family_rules=pol_v3)
            if r3.prediction_status != "valid" or r3.reference_statuses[0] != "valid":
                continue
            parseable += 1
            if r3.raw_exact:
                raw_ex += 1
            if r3.structural_match:
                struct_m += 1
            if r3.family_match:
                fam3_m += 1
            if evaluate(s1, [seqs2[0]], family_rules=pol_v1).family_match:
                fam1_m += 1
            if evaluate(s1, [seqs2[0]], family_rules=pol_v2).family_match:
                fam2_m += 1
            rm3 = evaluate(s1, seqs2, family_rules=pol_v3)
            if rm3.structural_match:
                ref_struct += 1
            if rm3.family_match:
                ref_fam3 += 1
            if evaluate(s1, seqs2, family_rules=pol_v2).family_match:
                ref_fam2 += 1
            if not rm3.family_match and n1 != "yibai-lv1":
                t1, t2 = parse_ids(s1).tree, parse_ids(seqs2[0]).tree
                if (
                    t1
                    and t2
                    and hasattr(t1, "operator")
                    and hasattr(t2, "operator")
                    and t1.operator == t2.operator
                    and len(t1.children) == len(t2.children)
                ):
                    diffs = [
                        (idx, c1, c2)
                        for idx, (c1, c2) in enumerate(zip(t1.children, t2.children))
                        if c1 != c2
                    ]
                    if len(diffs) == 1:
                        idx, c1, c2 = diffs[0]
                        if hasattr(c1, "component") and hasattr(c2, "component"):
                            a, b = sorted((c1.component, c2.component))
                            op_norm = (
                                "H"
                                if t1.operator in ("⿰", "⿲")
                                else ("V" if t1.operator in ("⿱", "⿳") else t1.operator)
                            )
                            remaining_subs[(a, b, op_norm, idx)] += 1

        row = {
            "pair": f"{n1} vs {n2}",
            "shared": len(shared),
            "parseable": parseable,
            "raw_exact": round(100 * raw_ex / parseable, 2),
            "structural_match": round(100 * struct_m / parseable, 2),
            "family_v1": round(100 * fam1_m / parseable, 2),
            "family_v2": round(100 * fam2_m / parseable, 2),
            "family_v3": round(100 * fam3_m / parseable, 2),
            "ref_set_structural": round(100 * ref_struct / parseable, 2),
            "ref_set_family_v2": round(100 * ref_fam2 / parseable, 2),
            "ref_set_family_v3": round(100 * ref_fam3 / parseable, 2),
        }
        results.append(row)
        print(
            f"{row['pair']} (parseable={parseable:,}/{len(shared):,}): "
            f"raw={row['raw_exact']:.2f}% struct={row['structural_match']:.2f}% "
            f"v1={row['family_v1']:.2f}% v2={row['family_v2']:.2f}% v3={row['family_v3']:.2f}% | "
            f"ref_set v2={row['ref_set_family_v2']:.2f}% -> v3={row['ref_set_family_v3']:.2f}%"
        )

    print("\nTop 15 remaining uncovered single-leaf substitutions (after v3):")
    for (a, b, op, idx), cnt in remaining_subs.most_common(15):
        print(f"  {a} <-> {b} @ ({op}, {idx}): {cnt}")

    if args.json_out:
        args.json_out.write_text(
            json.dumps(
                {
                    "pairs": results,
                    "top_remaining": [
                        {"a": a, "b": b, "op": op, "index": idx, "count": cnt}
                        for (a, b, op, idx), cnt in remaining_subs.most_common(25)
                    ],
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
