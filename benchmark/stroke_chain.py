"""Scoring and normalization for the stroke-chain IDS OCR benchmark (ids-ocr-stroke-chain-v1)."""
from __future__ import annotations

from collections import defaultdict
import re

from .score import candidates_for

STROKE_CHAIN_BENCHMARK_ID = "ids-ocr-stroke-chain-v1"

_CHAIN_RE = re.compile(r"#\([^()]+\)")
_WHITESPACE_RE = re.compile(r"\s+")
_IDC_ARITY = {
    "\u2ff0": 2,  # ⿰
    "\u2ff1": 2,  # ⿱
    "\u2ff2": 3,  # ⿲
    "\u2ff3": 3,  # ⿳
    "\u2ff4": 2,  # ⿴
    "\u2ff5": 2,  # ⿵
    "\u2ff6": 2,  # ⿶
    "\u2ff7": 2,  # ⿷
    "\u2ff8": 2,  # ⿸
    "\u2ff9": 2,  # ⿹
    "\u2ffa": 2,  # ⿺
    "\u2ffb": 2,  # ⿻
    "\u2ffc": 2,  # ⿼
    "\u2ffd": 2,  # ⿽
    "\u2ffe": 1,  # ⿾
    "\u2fff": 1,  # ⿿
    "\u31ef": 2,  # ㇯
    "\u303e": 1,  # 〾
}

# Canonicalize Unicode CJK Strokes block equivalents and visual ASCII/box-drawing/Bopomofo
# lookalikes inside #(...) to yi-bai/ids lv1 stroke tokens.
STROKE_EQUIV_MAP = str.maketrans({
    "|": "丨",
    "｜": "丨",
    "㇑": "丨",
    "─": "一",
    "ー": "一",
    "㇐": "一",
    "㇓": "丿",
    "㇔": "丶",
    "㇏": "乀",
    "┐": "𠃍",
    "㇕": "𠃍",
    "└": "𠃊",
    "∟": "𠃊",
    "㇗": "𠃊",
    "㇖": "乛",
    "㇆": "𠃌",
    "㇟": "乚",
    "㇚": "亅",
    "ㄣ": "㇉",
    "㇞": "𠃑",
    "㇜": "𠃋",
})


def normalize_stroke_chain(chain: str) -> str:
    """Normalize stroke lookalikes and whitespace inside a single #(...) stroke chain."""
    if not (chain.startswith("#(") and chain.endswith(")")):
        return chain
    body = _WHITESPACE_RE.sub("", chain[2:-1]).translate(STROKE_EQUIV_MAP)
    return f"#({body})"


def extract_chains(text: str) -> list[str]:
    """Return all #(...) stroke-chain tokens found in text."""
    return _CHAIN_RE.findall(text)


def has_valid_chain(text: str) -> bool:
    """True when text contains at least one non-empty #(...) chain and no dangling #(."""
    if not text or "#(" not in text:
        return False
    stripped = _CHAIN_RE.sub("", text)
    if "#(" in stripped:
        return False
    return bool(_CHAIN_RE.search(text))


def _tokenize_with_chains(text: str) -> list[str]:
    tokens: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        if text.startswith("#(", i):
            end = text.find(")", i + 2)
            if end != -1:
                tokens.append(normalize_stroke_chain(text[i : end + 1]))
                i = end + 1
                continue
        ch = text[i]
        if ch in _IDC_ARITY and i + 1 < n and text[i + 1] == "[":
            end = text.find("]", i + 2)
            if end != -1:
                tokens.append(text[i : end + 1])
                i = end + 1
                continue
        tokens.append(ch)
        i += 1
    return tokens


def _parse_tree(tokens: list[str], pos: int = 0):
    if pos >= len(tokens):
        return None, pos
    tok = tokens[pos]
    op = tok[0]
    if op in _IDC_ARITY:
        arity = _IDC_ARITY[op]
        children = []
        cur = pos + 1
        for _ in range(arity):
            child, cur = _parse_tree(tokens, cur)
            if child is None:
                return None, cur
            children.append(child)
        return (tok, children), cur
    return (tok, None), pos + 1


def _flatten_axis(node):
    tok, children = node
    if children is None:
        return node
    flat_children = [_flatten_axis(c) for c in children]
    if tok in ("\u2ff0", "\u2ff2"):  # ⿰ / ⿲
        merged = []
        for c in flat_children:
            if c[1] is not None and c[0] == "H":
                merged.extend(c[1])
            else:
                merged.append(c)
        return ("H", merged)
    if tok in ("\u2ff1", "\u2ff3"):  # ⿱ / ⿳
        merged = []
        for c in flat_children:
            if c[1] is not None and c[0] == "V":
                merged.extend(c[1])
            else:
                merged.append(c)
        return ("V", merged)
    return (tok, flat_children)


def _serialize_tree(node) -> str:
    tok, children = node
    if children is None:
        return tok
    if tok in ("H", "V"):
        return f"{tok}(" + ",".join(_serialize_tree(c) for c in children) + ")"
    return tok + "".join(_serialize_tree(c) for c in children)


def normalize_ids_with_chains(text: str) -> str:
    """Normalize whitespace, stroke-chain lookalikes, and same-axis IDC nesting."""
    compact = _WHITESPACE_RE.sub("", text.strip())
    if not compact:
        return ""
    tokens = _tokenize_with_chains(compact)
    tree, end = _parse_tree(tokens, 0)
    if tree is not None and end == len(tokens):
        return _serialize_tree(_flatten_axis(tree))
    return "".join(tokens)


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def edit_similarity(a: str, b: str) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return 1.0 - levenshtein(a, b) / max(len(a), len(b))


def chain_similarity(pred: str, ref: str) -> float:
    """Normalized Levenshtein similarity over #(...) stroke chains extracted from pred and ref."""
    ref_chains = [normalize_stroke_chain(c) for c in extract_chains(ref)]
    pred_chains = [normalize_stroke_chain(c) for c in extract_chains(pred)]
    if not ref_chains:
        return edit_similarity(normalize_ids_with_chains(pred), normalize_ids_with_chains(ref))
    if not pred_chains:
        return 0.0
    return edit_similarity("".join(pred_chains), "".join(ref_chains))


def _aggregate_group(rows: list[tuple[str, dict[str, float]]]) -> dict:
    by_glyph: dict[str, list[dict[str, float]]] = defaultdict(list)
    for gid, metrics in rows:
        by_glyph[gid].append(metrics)
    metric_keys = (
        "exact",
        "top5",
        "normalized_exact",
        "normalized_top5",
        "chain_similarity",
        "edit_similarity",
        "chain_valid",
    )
    out = {"images": len(rows), "glyphs": len(by_glyph)}
    if not by_glyph:
        for k in metric_keys:
            out[k] = 0.0
        return out
    for k in metric_keys:
        glyph_means = [sum(m[k] for m in ms) / len(ms) for ms in by_glyph.values()]
        out[k] = round(100.0 * sum(glyph_means) / len(glyph_means), 2)
    return out


def score_stroke_chain(refs: list[dict], predictions: list[dict]) -> dict:
    """Score predictions against stroke-chain benchmark references (glyph-macro averaged)."""
    by_id: dict[str, list[str]] = {}
    for row in predictions:
        sid = row.get("sample_id")
        if sid in by_id:
            raise ValueError(f"Duplicate sample_id in predictions: {sid}")
        by_id[sid] = candidates_for(row)

    ref_ids = {ref["sample_id"] for ref in refs}
    if set(by_id) != ref_ids:
        missing = len(ref_ids - set(by_id))
        extra = len(set(by_id) - ref_ids)
        raise ValueError(f"Prediction IDs do not match stroke-chain dataset (missing={missing}, extra={extra})")

    overall_rows = []
    by_split: dict[str, list] = defaultdict(list)
    by_origin: dict[str, list] = defaultdict(list)
    by_cell: dict[str, list] = defaultdict(list)

    for ref in sorted(refs, key=lambda r: r["sample_id"]):
        beam = by_id[ref["sample_id"]]
        top1 = beam[0] if beam else ""
        target = ref["ids"]
        norm_target = normalize_ids_with_chains(target)
        norm_beam = [normalize_ids_with_chains(c) for c in beam[:5]]
        norm_top1 = norm_beam[0] if norm_beam else ""

        metrics = {
            "exact": 1.0 if top1 == target else 0.0,
            "top5": 1.0 if target in beam[:5] else 0.0,
            "normalized_exact": 1.0 if norm_top1 == norm_target else 0.0,
            "normalized_top5": 1.0 if norm_target in norm_beam else 0.0,
            "chain_similarity": chain_similarity(top1, target),
            "edit_similarity": edit_similarity(norm_top1, norm_target),
            "chain_valid": 1.0 if has_valid_chain(top1) else 0.0,
        }
        entry = (ref["glyph_id"], metrics)
        overall_rows.append(entry)
        by_split[ref["split"]].append(entry)
        by_origin[ref["origin"]].append(entry)
        by_cell[f"{ref['split']}_{ref['origin']}"].append(entry)

    overall = _aggregate_group(overall_rows)
    return {
        "benchmark": STROKE_CHAIN_BENCHMARK_ID,
        "images": overall["images"],
        "glyphs": overall["glyphs"],
        "overall": overall,
        "splits": {k: _aggregate_group(by_split[k]) for k in ("pure", "embedded")},
        "origins": {k: _aggregate_group(by_origin[k]) for k in ("attested", "synthetic")},
        "cells": {
            k: _aggregate_group(by_cell[k])
            for k in ("pure_attested", "pure_synthetic", "embedded_attested", "embedded_synthetic")
        },
    }
