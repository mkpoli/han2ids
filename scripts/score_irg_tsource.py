"""Score han2ids prediction runs on the IRG N1330 T-source verification set."""
from __future__ import annotations

import argparse
import gzip
import itertools
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from benchmark.ids_evaluator import evaluate
from han2ids.forms import unify
from han2ids.tokenizer import split
from han2ids.tree import flatten, normalise, parse, render

FORM_EQ = {"⺼": "月", "肉": "月"}


def load_expansion_defs(babelstone_gz: Path, zitools_tsv: Path | None = None) -> dict[str, set[str]]:
    defs: dict[str, set[str]] = {}
    if zitools_tsv and zitools_tsv.exists():
        opener = gzip.open if zitools_tsv.suffix == ".gz" else open
        with opener(zitools_tsv, "rt", encoding="utf-8") as f:
            for line in f:
                if not line.strip() or line.startswith("#"):
                    continue
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 2 and parts[1] != parts[0]:
                    defs.setdefault(parts[0], set()).add(parts[1])
    if babelstone_gz.exists():
        with gzip.open(babelstone_gz, "rt", encoding="utf-8") as f:
            for line in f:
                if not line.strip() or line.startswith("#"):
                    continue
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 2:
                    for tok in parts[1].split():
                        seq = tok.split("(")[0]
                        if seq != parts[0]:
                            defs.setdefault(parts[0], set()).add(seq)
    return defs


def expand_trees(ids_text: str, defs: dict[str, set[str]], depth: int = 2) -> set[str]:
    res = {normalise(unify(ids_text))}
    try:
        tokens = split(ids_text)
        tree, end = parse(tokens)
        if end != len(tokens):
            return res
    except Exception:
        return res

    def rec(node, d: int):
        out = {node}
        if isinstance(node, tuple):
            op, ch = node
            child_opts = [list(rec(c, d))[:6] for c in ch]
            for comb in itertools.product(*child_opts):
                n = flatten((op, comb))
                out.add(n)
                if n[0] == "⿰" and len(n[1]) == 2 and all(isinstance(x, tuple) and x[0] == "⿱" and len(x[1]) == 2 for x in n[1]):
                    a, b = n[1][0][1]
                    c, d2 = n[1][1][1]
                    out.add(flatten(("⿱", (flatten(("⿰", (a, c))), flatten(("⿰", (b, d2)))))))
                if n[0] == "⿱" and len(n[1]) == 2 and all(isinstance(x, tuple) and x[0] == "⿰" and len(x[1]) == 2 for x in n[1]):
                    a, c = n[1][0][1]
                    b, d2 = n[1][1][1]
                    out.add(flatten(("⿰", (flatten(("⿱", (a, b))), flatten(("⿱", (c, d2)))))))
            return out
        out.add(FORM_EQ.get(node, unify(node)))
        if d > 0:
            for df in list(defs.get(node, ()))[:4]:
                try:
                    toks = split(df)
                    t2, e2 = parse(toks)
                    if e2 == len(toks):
                        out.update(rec(flatten(t2), d - 1))
                except Exception:
                    pass
        return out

    for t in rec(flatten(tree), depth):
        res.add(render(t))
    return res


def score_run(run_dir: Path, refs: dict[str, dict], ref_exp: dict[str, set[str]], defs: dict[str, set[str]]) -> dict:
    preds = [json.loads(line) for line in (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    n = len(preds)
    exact = norm_ok = equiv_ok = r5_exact = r5_equiv = 0
    f1s: list[float] = []
    sims: list[float] = []
    for p in preds:
        sid = p["sample_id"]
        ref_ids = refs[sid]["ids"]
        cands = [c["text"] for c in p.get("candidates", [])]
        top1 = cands[0] if cands else ""
        if top1 == ref_ids:
            exact += 1
        if normalise(unify(top1)) == normalise(unify(ref_ids)):
            norm_ok += 1
        if top1 == ref_ids or (expand_trees(top1, defs, 2) & ref_exp[sid]):
            equiv_ok += 1
        if any(c == ref_ids for c in cands[:5]):
            r5_exact += 1
        if any(c == ref_ids or (expand_trees(c, defs, 2) & ref_exp[sid]) for c in cands[:5]):
            r5_equiv += 1
        ev = evaluate(top1, [ref_ids], tree_edit=True)
        if ev.component_f1 is not None:
            f1s.append(ev.component_f1)
        if ev.tree_edit_similarity is not None:
            sims.append(ev.tree_edit_similarity)
    return {
        "run": run_dir.name,
        "n": n,
        "exact": exact,
        "exact_pct": round(100 * exact / n, 1),
        "norm": norm_ok,
        "norm_pct": round(100 * norm_ok / n, 1),
        "equiv": equiv_ok,
        "equiv_pct": round(100 * equiv_ok / n, 1),
        "r5_exact": r5_exact,
        "r5_exact_pct": round(100 * r5_exact / n, 1),
        "r5_equiv": r5_equiv,
        "r5_equiv_pct": round(100 * r5_equiv / n, 1),
        "component_f1": round(sum(f1s) / len(f1s), 4) if f1s else None,
        "tree_similarity": round(sum(sims) / len(sims), 4) if sims else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "benchmark/results/irg-tsource/dataset")
    parser.add_argument("--run", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--zitools-ids", type=Path, default=None)
    args = parser.parse_args()

    refs = {
        r["sample_id"]: r
        for r in map(json.loads, (args.dataset / "references.jsonl").read_text(encoding="utf-8").splitlines())
        if r
    }
    defs = load_expansion_defs(ROOT / "data/babelstone-ids.tsv.gz", args.zitools_ids)
    ref_exp = {sid: expand_trees(r["ids"], defs, 2) for sid, r in refs.items()}
    rows = [score_run(run_dir, refs, ref_exp, defs) for run_dir in args.run]
    args.output.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for r in rows:
        print(
            f"{r['run']:34s} exact={r['exact']:2d}/{r['n']} ({r['exact_pct']:4.1f}%)  "
            f"equiv={r['equiv']:2d}/{r['n']} ({r['equiv_pct']:4.1f}%)  "
            f"R@5={r['r5_exact']:2d}/{r['n']} ({r['r5_exact_pct']:4.1f}%)  "
            f"R@5-eq={r['r5_equiv']:2d}/{r['n']} ({r['r5_equiv_pct']:4.1f}%)  "
            f"F1={r['component_f1'] or 0:.3f}  tree={r['tree_similarity'] or 0:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
