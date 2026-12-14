"""Benchmark han2ids checkpoints on basic Hanzi using multi-level recursive decomposition."""
from __future__ import annotations

import argparse
import gzip
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from han2ids.dialects import convert_dialect
from han2ids.forms import unify
from han2ids.grammar import valid_ids
from han2ids.infer import Han2IDS
from han2ids.tokenizer import split
from han2ids.tree import ARITY, flatten, parse, render

# Curated seed of everyday multi-level basic Hanzi (depth >= 2) including 照.
SEED_BASIC_HANZI = (
    "照想意感解語識議題類願響鏡樹橋機樹器疑難離警護驚驗體"
    "明時晴暖暗暮暴曆朝期朗望條極樣構標模権横樹検業楽歌歓"
    "漢漢字詞詩説読論謝謹識譲護豊象豪貌貝財貨貧販責貯貴買"
    "貸費貿賀賃資賛賞質賢購贈赤赦走赴起超越趣足距路跳踏踊"
    "跡躍身車軌軍軒軟転軸軽載輝輩輪輸轄転辛辞弁農辺辻込迎"
    "近返迫迭述迷追退送逃逆透逐途通逝速造連逮週進逸遂遇遊"
    "運遍過道達違遠遣適遭遮遵遷選遺避還部郵郷都配酒酔酢酪"
    "酬酵酷酸醒醜醸采釈里重野量金針釣鈍鈴鉄銀銃銅銘銭鋭鋳"
    "鋼録錦錯鍋鍛鎮鎖鏡鐘長門閉開閑間関閣閥閲闇闘阻附降限"
    "陛院陣除陥陸険陽隅隊階随隔際障隠隣隷隻雄雅集雇雌雑離"
    "難雨雪雲零雷電需震霜霧露霊青静非面革靴韓音韻響頁頂頃"
    "項順須預頑頒頓領頭頻頼題額顔願類顧顕風飛食飢飯飲飼飽"
    "飾餅養餌餓館首香馬駄駅駆駐駒騎騒験驚骨髄高髪闘鬼魂魅"
    "魔魚鮮鯨鳥鳴鶏鶴鷹鹿麗麦麺麻黄黒黙点党鼓鼻歯齢龍亀"
)

_REGION_TAG = re.compile(r"(?:\[[^\]]*\]|\([^)]*\))$")


def load_babelstone_map(path: Path) -> dict[str, list[str]]:
    """Load char -> list of clean BabelStone IDS strings (supports both babelstone-ids.tsv.gz and IDS.TXT)."""
    table: dict[str, list[str]] = {}
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            if parts[0].startswith("U+") and len(parts) >= 3:
                ch, raw_seqs = parts[1].strip(), parts[2:]
            else:
                ch, raw_seqs = parts[0].strip(), parts[1:]
            if len(ch) != 1:
                continue
            seqs: list[str] = []
            for raw in raw_seqs:
                cleaned = _REGION_TAG.sub("", raw).strip()
                if not cleaned or cleaned == ch or "{" in cleaned or "？" in cleaned or "?" in cleaned:
                    continue
                if cleaned.startswith("^") and "$" in cleaned:
                    cleaned = cleaned[1 : cleaned.index("$")]
                cleaned = unify(cleaned)
                if cleaned and cleaned != ch and valid_ids(cleaned):
                    if cleaned not in seqs:
                        seqs.append(cleaned)
            if seqs:
                table[ch] = seqs
    return table


def _canonical_tree_str(ids: str) -> str:
    """Unify variants and flatten equal-axis nesting (e.g. ⿱/⿳, ⿰/⿲)."""
    text = unify(ids)
    try:
        tokens = split(text)
        node, end = parse(tokens)
        if end != len(tokens):
            return text
        return render(flatten(node))
    except (IndexError, RecursionError):
        return text


def _expand_node(node, ids_map: dict[str, list[str]], depth: int, seen: frozenset[str], limit: int) -> list:
    """Return canonical AST variants of `node` expanded up to `depth` recursive steps."""
    if not isinstance(node, tuple):
        out = [node]
        if depth > 0 and node not in seen and node in ids_map:
            next_seen = seen | {node}
            for seq in ids_map[node][:2]:
                try:
                    toks = split(seq)
                    child_node, end = parse(toks)
                    if end == len(toks):
                        for expanded in _expand_node(child_node, ids_map, depth - 1, next_seen, limit):
                            if expanded not in out:
                                out.append(expanded)
                            if len(out) >= limit:
                                break
                except (IndexError, RecursionError):
                    continue
                if len(out) >= limit:
                    break
        return out

    op, children = node
    child_options = [_expand_node(c, ids_map, depth, seen, max(4, limit // 2)) for c in children]
    combos = [()]
    for opts in child_options:
        next_combos = []
        for prefix in combos:
            for opt in opts:
                next_combos.append(prefix + (opt,))
                if len(next_combos) >= limit:
                    break
            if len(next_combos) >= limit:
                break
        combos = next_combos
    return [flatten((op, combo)) for combo in combos]


def recursive_forms(ch: str, ids_map: dict[str, list[str]], max_depth: int = 3, limit: int = 64) -> dict[str, int]:
    """Map every valid canonical recursive decomposition of `ch` -> minimum depth (1..max_depth)."""
    forms: dict[str, int] = {}
    if ch not in ids_map:
        return forms
    for d in range(1, max_depth + 1):
        for seq in ids_map[ch]:
            try:
                toks = split(seq)
                node, end = parse(toks)
                if end != len(toks):
                    continue
            except (IndexError, RecursionError):
                continue
            for expanded in _expand_node(node, ids_map, d - 1, frozenset({ch}), limit):
                rendered = render(flatten(expanded))
                if rendered not in forms:
                    forms[rendered] = d
    return forms


def atomic_leaves(ids: str, ids_map: dict[str, list[str]], max_depth: int = 6) -> list[str]:
    """Recursively expand an IDS to its canonical atomic leaf multiset."""
    def _walk(tok: str, depth: int, seen: frozenset[str]) -> list[str]:
        if tok in ARITY:
            return []
        if depth <= 0 or tok in seen or tok not in ids_map:
            return [tok]
        first = ids_map[tok][0]
        out: list[str] = []
        for sub in split(first):
            if sub in ARITY:
                continue
            out.extend(_walk(sub, depth - 1, seen | {tok}))
        return out

    leaves: list[str] = []
    for tok in split(unify(ids)):
        if tok in ARITY:
            continue
        leaves.extend(_walk(tok, max_depth, frozenset()))
    return leaves


def leaf_f1(pred_ids: str, target_char: str, ids_map: dict[str, list[str]]) -> float:
    p = Counter(atomic_leaves(pred_ids, ids_map))
    g = Counter(atomic_leaves(target_char, ids_map))
    if not p or not g:
        return 0.0
    overlap = sum((p & g).values())
    if overlap == 0:
        return 0.0
    prec = overlap / sum(p.values())
    rec = overlap / sum(g.values())
    return 2 * prec * rec / (prec + rec)


def match_recursive(pred_ids: str, target_char: str, ids_map: dict[str, list[str]]) -> tuple[bool, int | None, float]:
    """Check if `pred_ids` matches `target_char` at any recursive decomposition level.

    Returns (matched, matched_depth, atomic_leaf_f1).
    """
    if not pred_ids or not valid_ids(pred_ids):
        return False, None, 0.0
    norm_pred = _canonical_tree_str(convert_dialect(pred_ids, "babelstone"))
    forms = recursive_forms(target_char, ids_map, max_depth=3)
    f1 = leaf_f1(norm_pred, target_char, ids_map)
    if norm_pred in forms:
        return True, forms[norm_pred], f1
    # Also check fully expanded atomic tree equality for mixed-depth predictions.
    pred_atomic = _fully_expand_tree(norm_pred, ids_map)
    target_atomics = {_fully_expand_tree(seq, ids_map) for seq in ids_map.get(target_char, [])}
    if pred_atomic and pred_atomic in target_atomics:
        return True, 4, f1
    return False, None, f1


def _fully_expand_tree(ids: str, ids_map: dict[str, list[str]], max_depth: int = 5) -> str:
    def _exp(node, depth: int, seen: frozenset[str]):
        if not isinstance(node, tuple):
            if depth <= 0 or node in seen or node not in ids_map:
                return node
            try:
                toks = split(ids_map[node][0])
                sub, end = parse(toks)
                if end == len(toks):
                    return _exp(sub, depth - 1, seen | {node})
            except (IndexError, RecursionError):
                pass
            return node
        op, children = node
        return flatten((op, tuple(_exp(c, depth, seen) for c in children)))

    try:
        toks = split(unify(ids))
        node, end = parse(toks)
        if end != len(toks):
            return ""
        return render(_exp(node, max_depth, frozenset()))
    except (IndexError, RecursionError):
        return ""


def render_clean(ch: str, font_path: Path, size: int = 224) -> Image.Image | None:
    font = ImageFont.truetype(str(font_path), int(size * 0.82))
    img = Image.new("L", (size, size), 255)
    draw = ImageDraw.Draw(img)
    bbox = draw.textbbox((0, 0), ch, font=font)
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    if w <= 2 or h <= 2:
        return None
    x = (size - w) // 2 - bbox[0]
    y = (size - h) // 2 - bbox[1]
    draw.text((x, y), ch, fill=0, font=font)
    return img


def degrade_scan(img: Image.Image, rng: random.Random) -> Image.Image:
    """Simulate a low-res historical/book scan like Glyph Atlas crops (e.g. yhg009r)."""
    small = img.resize((44, 44), Image.Resampling.BILINEAR)
    blurred = small.filter(ImageFilter.GaussianBlur(radius=0.55))
    arr = np.asarray(blurred, dtype=np.float32) / 255.0
    # Warm yellowed paper (#ded8c6) and soft charcoal ink (#3b3830) + subtle paper grain
    noise = np.asarray([[rng.gauss(0, 0.03) for _ in range(44)] for _ in range(44)], dtype=np.float32)
    arr = np.clip(arr + noise, 0.0, 1.0)
    r = np.clip(59 + arr * (222 - 59), 0, 255).astype(np.uint8)
    g = np.clip(56 + arr * (216 - 56), 0, 255).astype(np.uint8)
    b = np.clip(48 + arr * (198 - 48), 0, 255).astype(np.uint8)
    rgb = np.stack([r, g, b], axis=-1)
    return Image.fromarray(rgb, mode="RGB")


def select_basic_hanzi(ids_map: dict[str, list[str]], count: int) -> list[str]:
    seen: set[str] = set()
    picked: list[str] = []
    for ch in SEED_BASIC_HANZI:
        if ch in seen or ch not in ids_map:
            continue
        forms = recursive_forms(ch, ids_map, max_depth=3)
        if any(d >= 2 for d in forms.values()):
            seen.add(ch)
            picked.append(ch)
        if len(picked) >= count:
            break
    return picked


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", nargs="+", type=Path, required=True)
    parser.add_argument("--ids-data", type=Path, default=ROOT / "data" / "babelstone-ids.tsv.gz")
    parser.add_argument("--font", type=Path, default=ROOT / "cache" / "fonts" / "ipamj" / "ipamjm.ttf")
    parser.add_argument("--count", type=int, default=120)
    parser.add_argument("--scan-crop", type=Path, default=None, help="Optional real scan crop (e.g. yhg009r.webp)")
    parser.add_argument("--scan-char", type=str, default="照")
    parser.add_argument("--tta", action="store_true", help="Enable 4-variant TTA (default: single em-box like browser)")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    ids_map = load_babelstone_map(args.ids_data)
    chars = select_basic_hanzi(ids_map, args.count)
    rng = random.Random(42)
    clean_imgs: list[tuple[str, Image.Image]] = []
    scan_imgs: list[tuple[str, Image.Image]] = []
    for ch in chars:
        img = render_clean(ch, args.font)
        if img is None:
            continue
        clean_imgs.append((ch, img))
        scan_imgs.append((ch, degrade_scan(img, rng)))

    real_crop = Image.open(args.scan_crop) if args.scan_crop and args.scan_crop.exists() else None
    results = []

    for ckpt in args.checkpoints:
        reader = Han2IDS(ckpt)
        row: dict = {"checkpoint": ckpt.name, "n": len(clean_imgs)}
        for split_name, dataset in (("clean", clean_imgs), ("degraded_scan", scan_imgs)):
            exact_d1 = 0
            rec_match = 0
            valid_n = 0
            f1_sum = 0.0
            misses: list[dict] = []
            for ch, img in dataset:
                reading = reader.read(img, tta=args.tta, dialect="babelstone")
                if reading.valid:
                    valid_n += 1
                matched, depth, f1 = match_recursive(reading.ids, ch, ids_map)
                f1_sum += f1
                if matched:
                    rec_match += 1
                    if depth == 1:
                        exact_d1 += 1
                elif len(misses) < 8:
                    misses.append({"char": ch, "pred": reading.ids, "gold": ids_map[ch][0], "conf": round(reading.confidence, 3)})
            n = max(1, len(dataset))
            row[split_name] = {
                "valid_pct": round(100 * valid_n / n, 1),
                "exact_d1_pct": round(100 * exact_d1 / n, 1),
                "recursive_pct": round(100 * rec_match / n, 1),
                "leaf_f1_pct": round(100 * f1_sum / n, 1),
                "sample_misses": misses,
            }
        if real_crop is not None:
            r = reader.read(real_crop, tta=args.tta, dialect="babelstone")
            matched, depth, f1 = match_recursive(r.ids, args.scan_char, ids_map)
            row["real_crop"] = {
                "char": args.scan_char,
                "pred": r.ids,
                "conf": round(r.confidence, 3),
                "matched": matched,
                "depth": depth,
                "leaf_f1": round(f1, 3),
            }
        results.append(row)
        print(
            f"{ckpt.name:28s} | clean rec={row['clean']['recursive_pct']:5.1f}% (d1={row['clean']['exact_d1_pct']:5.1f}%, f1={row['clean']['leaf_f1_pct']:5.1f}%)"
            f" | scan rec={row['degraded_scan']['recursive_pct']:5.1f}% (f1={row['degraded_scan']['leaf_f1_pct']:5.1f}%)"
            + (f" | {args.scan_char}={row['real_crop']['pred']} ({'OK d'+str(row['real_crop']['depth']) if row['real_crop']['matched'] else 'MISS'})" if real_crop else ""),
            flush=True,
        )

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
