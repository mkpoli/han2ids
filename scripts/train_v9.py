"""v0.9: scan-robust dual-dialect (<babel> + <zitools>) continuation of v0.8-superset.

Combines:
- Warm-start from han2ids-v0.8-superset.pt (shared dual-dialect vocabulary)
- Dual-dialect font renders (50% fitted / 50% em-box across Noto, IPAmj, Jigmo)
- Pre-rendered multi-style composed shards (fangsong, regular, woodblock)
- Real historical/woodblock crops (strictly SHA-256 train split only)
- Rich scan/woodblock/broken-stroke degradation baked into the base encoder+decoder
  (low-res downscale, blur, thin-stroke breakage, ink bleed, paper shading, grain,
  and random Otsu binarization so both raw and preprocessed browser inputs work).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from han2ids.dialects import convert_dialect
from han2ids.forms import unify
from han2ids.grammar import valid_ids
from han2ids.labels import base_labels
from han2ids.model import GlyphIDS
from han2ids.status import gold
from han2ids.tokenizer import BOS, EOS, PAD, UNK, Vocabulary, split as tok_split

SIZE = 224
BABEL_PREFIX = "<babel>"
ZITOOLS_PREFIX = "<zitools>"

CORE_FACES = {
    "noto": [("/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc", 0)],
    "ipamj": [("cache/fonts/ipamj/ipamjm.ttf", 0)],
    "jigmo": [
        ("cache/fonts/jigmo/Jigmo.ttf", 0),
        ("cache/fonts/jigmo/Jigmo2.ttf", 0),
        ("cache/fonts/jigmo/Jigmo3.ttf", 0),
    ],
}

_TRAILING_PARENS = re.compile(r"(?<!#)\([^()]*\)$")
_SELF_REF_PREFIX = re.compile(r"^\{[^{}]+\}")
_DANGLING_HASH = re.compile(r"#(?!\()")


def han(char: str) -> bool:
    cp = ord(char)
    # Exclude Extension J (U+323B0..U+3347F) so it stays strictly held out.
    return 0x3400 <= cp <= 0x9FFF or 0x20000 <= cp < 0x323B0


def char_split(char: str) -> str:
    n = int(hashlib.sha256(char.encode()).hexdigest()[:8], 16) % 1000
    return "test" if n < 50 else "val" if n < 100 else "train"


def to_tensor(array: np.ndarray) -> torch.Tensor:
    return (
        torch.from_numpy(array.copy())
        .float()
        .div_(255.0)
        .unsqueeze(0)
        .repeat(3, 1, 1)
        .sub_(0.5)
        .div_(0.5)
    )


def otsu_binarize(arr: np.ndarray) -> np.ndarray:
    hist = np.bincount(arr.ravel(), minlength=256).astype(np.float64)
    total = float(arr.size)
    sum_all = float(np.dot(np.arange(256, dtype=np.float64), hist))
    w_bg = 0.0
    sum_bg = 0.0
    best_var = -1.0
    thresh = 128
    for t in range(256):
        w_bg += hist[t]
        if w_bg == 0.0:
            continue
        w_fg = total - w_bg
        if w_fg == 0.0:
            break
        sum_bg += t * hist[t]
        m_bg = sum_bg / w_bg
        m_fg = (sum_all - sum_bg) / w_fg
        var = w_bg * w_fg * (m_bg - m_fg) ** 2
        if var > best_var:
            best_var = var
            thresh = t
    return np.where(arr > thresh, 255, 0).astype(np.uint8)


def degrade_scan(img: Image.Image, rng: random.Random, *, mild: bool = False) -> Image.Image:
    """Realistic historical/woodblock scan degradation (downscale, broken strokes, paper tone, grain)."""
    np_rng = np.random.default_rng(rng.randrange(1 << 30))

    # Geometric jitter (rotation + slight aspect squeeze)
    if rng.random() < (0.45 if mild else 0.55):
        angle = rng.uniform(-3.0, 3.0) if mild else rng.uniform(-4.5, 4.5)
        img = img.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=255)
    if not mild and rng.random() < 0.35:
        sx = rng.uniform(0.90, 1.12)
        sy = rng.uniform(0.90, 1.12)
        nw = max(16, round(SIZE * sx))
        nh = max(16, round(SIZE * sy))
        scaled = img.resize((nw, nh), Image.Resampling.BILINEAR)
        canvas = Image.new("L", (SIZE, SIZE), 255)
        ox = (SIZE - nw) // 2
        oy = (SIZE - nh) // 2
        canvas.paste(scaled, (ox, oy))
        img = canvas

    # Stroke morphology: ink bleed or thin-stroke erosion/breakage (mutually exclusive with heavy downscale)
    eroded = False
    if not mild:
        morph = rng.random()
        if morph < 0.22:
            img = img.filter(ImageFilter.MinFilter(3))  # bolder / ink bleed
        elif morph < 0.42:
            img = img.filter(ImageFilter.MaxFilter(3))  # thinner / broken strokes
            eroded = True

    # Low-resolution scan downscale + upsample (skip if already eroded to avoid erasing thin horizontals)
    if not eroded and rng.random() < (0.20 if mild else 0.42):
        low = rng.randint(48, 84) if mild else rng.randint(36, 72)
        resample = Image.Resampling.BILINEAR if rng.random() < 0.6 else Image.Resampling.LANCZOS
        img = img.resize((low, low), resample).resize((SIZE, SIZE), Image.Resampling.BILINEAR)

    # Optical blur
    if rng.random() < (0.25 if mild else 0.45):
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.4, 1.4)))

    arr = np.asarray(img, dtype=np.float32)

    # Local stroke dropout / wormhole / broken-ink specks (simulates broken thin strokes like 爫)
    if not mild and rng.random() < 0.25:
        n_specks = rng.randint(2, 7)
        for _ in range(n_specks):
            cy = rng.randint(16, SIZE - 16)
            cx = rng.randint(16, SIZE - 16)
            ry = rng.randint(2, 6)
            rx = rng.randint(2, 6)
            arr[max(0, cy - ry) : min(SIZE, cy + ry), max(0, cx - rx) : min(SIZE, cx + rx)] = np.maximum(
                arr[max(0, cy - ry) : min(SIZE, cy + ry), max(0, cx - rx) : min(SIZE, cx + rx)],
                rng.uniform(190.0, 245.0),
            )

    # Aged paper tone + contrast compression + uneven lighting gradient
    if rng.random() < (0.45 if mild else 0.65):
        alpha = rng.uniform(0.65, 1.05)
        beta = rng.uniform(-18.0, 32.0)
        arr = arr * alpha + beta
        if rng.random() < 0.5:
            gx = np.linspace(rng.uniform(-14, 14), rng.uniform(-14, 14), SIZE, dtype=np.float32)[None, :]
            gy = np.linspace(rng.uniform(-14, 14), rng.uniform(-14, 14), SIZE, dtype=np.float32)[:, None]
            arr = arr + gx + gy

    # Paper grain / scan sensor noise
    if rng.random() < (0.35 if mild else 0.55):
        sigma = rng.uniform(2.0, 7.0) if mild else rng.uniform(3.0, 12.0)
        arr = arr + np_rng.normal(0.0, sigma, arr.shape).astype(np.float32)

    out = np.clip(arr, 0, 255).astype(np.uint8)

    # Random Otsu binarization so the model is equally strong on Otsu-preprocessed browser crops
    if not mild and rng.random() < 0.15:
        out = otsu_binarize(out)

    return Image.fromarray(out, mode="L")


def fixed_scan_degrade(arr: np.ndarray, seed: int) -> np.ndarray:
    """Deterministic 44px blurred/aged-paper scan degradation for validation tracking."""
    img = Image.fromarray(arr, mode="L")
    img = img.resize((44, 44), Image.Resampling.BILINEAR).resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    img = img.filter(ImageFilter.GaussianBlur(radius=0.8))
    a = np.asarray(img, dtype=np.float32) * 0.78 + 26.0
    noise = np.random.default_rng(seed).normal(0.0, 6.5, a.shape).astype(np.float32)
    return np.clip(a + noise, 0, 255).astype(np.uint8)


def load_yibai_lv1(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        cols = line.split("\t")
        if len(cols) < 2:
            continue
        ch = cols[0].strip()
        if len(ch) != 1 or not han(ch):
            continue
        expr = cols[1].split(";")[0].strip()
        expr = _TRAILING_PARENS.sub("", expr)
        expr = _SELF_REF_PREFIX.sub("", expr)
        if not expr or _DANGLING_HASH.search(expr) or not valid_ids(expr):
            continue
        out[ch] = expr
    return out


class SharpRenderer:
    def __init__(self, fonts_root: Path):
        self.fonts: dict[str, list[tuple[ImageFont.FreeTypeFont, set[int]]]] = {}
        for name, files in CORE_FACES.items():
            entries = []
            for file, index in files:
                p = Path(file).expanduser()
                if not p.is_absolute():
                    p = fonts_root / file
                if not p.exists():
                    continue
                entries.append((
                    ImageFont.truetype(str(p), SIZE, index=index),
                    set(TTFont(str(p), fontNumber=index).getBestCmap()),
                ))
            if entries:
                self.fonts[name] = entries
        self.faces = list(self.fonts.keys())

    def has_char(self, face: str, char: str) -> bool:
        cp = ord(char[0])
        return any(cp in cm for _, cm in self.fonts.get(face, ()))

    def render(self, face: str, char: str, *, fitted: bool, padding: int = 12, shift: tuple[int, int] = (0, 0)) -> np.ndarray | None:
        cp = ord(char[0])
        for font, cm in self.fonts.get(face, ()):
            if cp not in cm:
                continue
            canvas = Image.new("L", (448, 448), 255)
            ImageDraw.Draw(canvas).text((224, 300), char, font=font, fill=0, anchor="ms")
            box = ImageOps.invert(canvas).getbbox()
            if not box:
                return None
            if not fitted:
                # Preserve em-box framing on a large canvas without clipping tall top bearings.
                em_box = (
                    min(112, box[0]),
                    min(121, box[1]),
                    max(336, box[2]),
                    max(345, box[3]),
                )
                part = canvas.crop(em_box)
                if part.size != (SIZE, SIZE):
                    part = ImageOps.pad(part, (SIZE, SIZE), method=Image.Resampling.LANCZOS, color=255)
                return np.asarray(part, dtype=np.uint8)
            part = canvas.crop(box)
            scale = (SIZE - 2 * padding) / max(part.size)
            part = part.resize((max(1, round(part.width * scale)), max(1, round(part.height * scale))), Image.Resampling.LANCZOS)
            out = Image.new("L", (SIZE, SIZE), 255)
            out.paste(part, ((SIZE - part.width) // 2 + shift[0], (SIZE - part.height) // 2 + shift[1]))
            return np.asarray(out, dtype=np.uint8)
        return None


class V9Dataset(Dataset):
    def __init__(
        self,
        font_items: list[tuple[str, str, str, str]],  # (prefix, char, face, ids)
        composed_shards: list[tuple[Path, list[tuple[int, str, str]]]],  # (path, [(row_idx, prefix, ids)])
        hist_items: list[tuple[Path, str, str]],  # (path, prefix, ids)
        vocab: Vocabulary,
        renderer: SharpRenderer,
        *,
        corrupt_prob: float = 0.45,
        hist_jitter_prob: float = 0.25,
        seed: int = 2029,
    ):
        self.font_items = font_items
        self.composed_shards = composed_shards
        self.hist_items = hist_items
        self.vocab = vocab
        self.renderer = renderer
        self.corrupt_prob = corrupt_prob
        self.hist_jitter_prob = hist_jitter_prob
        self.seed = seed
        self.epoch = 0
        self._mmaps = None

        self.index: list[tuple] = [("font", i) for i in range(len(font_items))]
        for s_idx, (_, rows) in enumerate(composed_shards):
            for r_idx, prefix, ids in rows:
                self.index.append(("comp", s_idx, r_idx, prefix, ids))
        for i in range(len(hist_items)):
            self.index.append(("hist", i))

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int):
        rng = random.Random(self.seed * 1_000_003 + self.epoch * 10_000_019 + idx)
        entry = self.index[idx]
        kind = entry[0]

        if kind == "font":
            prefix, char, face, ids = self.font_items[entry[1]]
            fitted = rng.random() < 0.50
            pad = rng.randint(6, 28)
            shift = (rng.randint(-4, 4), rng.randint(-4, 4))
            arr = self.renderer.render(face, char, fitted=fitted, padding=pad, shift=shift)
            img = Image.fromarray(arr, mode="L") if arr is not None else Image.new("L", (SIZE, SIZE), 255)
            if rng.random() < self.corrupt_prob:
                img = degrade_scan(img, rng, mild=False)
        elif kind == "comp":
            s_idx, r_idx, prefix, ids = entry[1], entry[2], entry[3], entry[4]
            if self._mmaps is None:
                self._mmaps = [np.load(p, mmap_mode="r") for p, _ in self.composed_shards]
            raw = Image.fromarray(np.asarray(self._mmaps[s_idx][r_idx], dtype=np.uint8), mode="L")
            pad = rng.randint(6, 24)
            inner = max(1, SIZE - 2 * pad)
            scaled = raw.resize((inner, inner), Image.Resampling.LANCZOS)
            img = Image.new("L", (SIZE, SIZE), 255)
            img.paste(scaled, (pad + rng.randint(-3, 3), pad + rng.randint(-3, 3)))
            if rng.random() < self.corrupt_prob:
                img = degrade_scan(img, rng, mild=False)
        else:
            path, prefix, ids = self.hist_items[entry[1]]
            with Image.open(path) as im:
                img = im.convert("L")
            if img.size != (SIZE, SIZE):
                img = ImageOps.pad(img, (SIZE, SIZE), method=Image.Resampling.BILINEAR, color=255)
            if rng.random() < self.hist_jitter_prob:
                img = degrade_scan(img, rng, mild=True)
            elif rng.random() < 0.15:
                img = Image.fromarray(otsu_binarize(np.asarray(img, dtype=np.uint8)), mode="L")

        toks = [BOS, self.vocab.stoi[prefix]] + [self.vocab.stoi.get(t, UNK) for t in tok_split(ids)] + [EOS]
        return to_tensor(np.asarray(img, dtype=np.uint8)), torch.tensor(toks, dtype=torch.long)


def collate(batch):
    width = max(len(ids) for _, ids in batch)
    x = torch.stack([item[0] for item in batch])
    y = torch.full((len(batch), width), PAD, dtype=torch.long)
    for i, (_, ids) in enumerate(batch):
        y[i, : len(ids)] = ids
    return x, y


@torch.no_grad()
def greedy_with_prefix(model: GlyphIDS, images: torch.Tensor, vocab: Vocabulary, prefix_tok: str, max_len: int = 44) -> list[str]:
    model.eval()
    batch, device = images.size(0), images.device
    pid = vocab.stoi[prefix_tok]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        mem = model.encode(images)
    toks = torch.tensor([[BOS, pid]] * batch, dtype=torch.long, device=device)
    done = torch.zeros(batch, dtype=torch.bool, device=device)
    for _ in range(max_len):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model.decode(mem, toks)[:, -1]
        nxt = logits.argmax(dim=-1)
        nxt = torch.where(done, torch.full_like(nxt, EOS), nxt)
        toks = torch.cat([toks, nxt[:, None]], dim=1)
        done = done | nxt.eq(EOS)
        if done.all():
            break
    return [vocab.decode(row[2:]) for row in toks.tolist()]


@torch.no_grad()
def eval_prefix(model: GlyphIDS, items: list[tuple[np.ndarray, str]], vocab: Vocabulary, prefix_tok: str, batch_size: int = 64) -> tuple[float, float]:
    exact = unified = 0
    for i in range(0, len(items), batch_size):
        chunk = items[i : i + batch_size]
        x = torch.stack([to_tensor(a) for a, _ in chunk]).cuda()
        preds = greedy_with_prefix(model, x, vocab, prefix_tok)
        for p, (_, truth) in zip(preds, chunk):
            exact += int(p == truth)
            unified += int(unify(p) == unify(truth))
    n = max(1, len(items))
    return exact / n, unified / n


@torch.no_grad()
def run_probes(model: GlyphIDS, probe_paths: list[Path], vocab: Vocabulary) -> dict[str, dict[str, str]]:
    results: dict[str, dict[str, str]] = {}
    for path in probe_paths:
        if not path.exists():
            continue
        with Image.open(path) as im:
            rgb = im.convert("RGBA")
            bg = Image.new("RGBA", rgb.size, (255, 255, 255, 255))
            gray = Image.alpha_composite(bg, rgb).convert("L")
            padded = ImageOps.pad(gray, (SIZE, SIZE), method=Image.Resampling.BILINEAR, color=255)
            raw_arr = np.asarray(padded, dtype=np.uint8)
        otsu_arr = otsu_binarize(raw_arr)
        x = torch.stack([to_tensor(raw_arr), to_tensor(otsu_arr)]).cuda()
        preds = greedy_with_prefix(model, x, vocab, BABEL_PREFIX)
        results[path.name] = {"raw": preds[0], "otsu": preds[1]}
    return results


def main() -> None:
    p = argparse.ArgumentParser(description="Train scan-robust dual-dialect han2ids v0.9.")
    p.add_argument("--init", type=Path, required=True, help="Starting checkpoint (han2ids-v0.8-superset.pt)")
    p.add_argument("--data-root", type=Path, default=ROOT / "data")
    p.add_argument("--fonts-root", type=Path, required=True)
    p.add_argument("--yibai-lv1", type=Path, required=True)
    p.add_argument("--composed-dir", type=Path, help="Composed shards directory (*.npy + *.jsonl)")
    p.add_argument("--historical-dir", type=Path, help="Historical crop dataset directory (train/ and val/)")
    p.add_argument("--exclude-hist-sources", default="15,25,26", help="Comma-separated historical sources held out from train and val")
    p.add_argument("--extra-held-out", type=Path, nargs="*", default=[], help="Extra references.jsonl files whose IDS/chars must be excluded from training")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--log", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--encoder-lr", type=float, default=1e-5)
    p.add_argument("--decoder-lr", type=float, default=5e-5)
    p.add_argument("--corrupt", type=float, default=0.45)
    p.add_argument("--hist-jitter", type=float, default=0.25)
    p.add_argument("--composed-repeat", type=int, default=3)
    p.add_argument("--hist-repeat", type=int, default=3)
    p.add_argument("--val-limit", type=int, default=600)
    p.add_argument("--cuda-memory-fraction", type=float, default=0.55)
    p.add_argument("--probe-images", type=Path, nargs="*", default=[])
    p.add_argument("--seed", type=int, default=2029)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    if torch.cuda.is_available() and args.cuda_memory_fraction:
        torch.cuda.set_per_process_memory_fraction(args.cuda_memory_fraction)

    payload = torch.load(args.init, map_location="cpu", weights_only=False)
    itos = list(payload["itos"])
    cargs = payload.get("args", {})
    vocab = Vocabulary(itos)
    assert BABEL_PREFIX in vocab.stoi and ZITOOLS_PREFIX in vocab.stoi, "Init checkpoint must be dual-dialect (v0.8-superset)"

    model = GlyphIDS(
        len(itos),
        cargs.get("encoder", "vit_small_patch16_224.augreg_in21k_ft_in1k"),
        max_len=cargs.get("max_len", 48),
    )
    model.load_state_dict(payload["model"])
    model = model.cuda()

    babel_map = base_labels(args.data_root / "IDS.TXT", args.data_root / "label-overrides.tsv")
    yibai_map = load_yibai_lv1(args.yibai_lv1)
    print(f"Loaded BabelStone={len(babel_map):,} | yi-bai lv1={len(yibai_map):,} | vocab={len(itos):,}", flush=True)

    renderer = SharpRenderer(args.fonts_root)
    held_out: set[str] = set()
    for ch, ids in babel_map.items():
        if han(ch) and char_split(ch) != "train":
            held_out.add(unify(ids))
            held_out.add(ch)
    for ch, ids in yibai_map.items():
        if han(ch) and char_split(ch) != "train":
            held_out.add(unify(ids))
            held_out.add(ch)
    for extra_path in args.extra_held_out:
        if extra_path.exists():
            for line in extra_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("char"):
                    held_out.add(row["char"])
                for r_ids in row.get("ids_list") or ([row["ids"]] if row.get("ids") else []):
                    held_out.add(unify(r_ids))

    max_ids_tokens = cargs.get("max_len", 48) - 3  # BOS + dialect prefix + EOS

    def fits_budget(expr: str) -> bool:
        toks = tok_split(expr)
        return len(toks) <= max_ids_tokens and all(t in vocab.stoi for t in toks)

    font_items: list[tuple[str, str, str, str]] = []
    val_babel_rows, val_zi_rows = [], []

    for ch, raw_ids in babel_map.items():
        if not han(ch):
            continue
        sp = char_split(ch)
        for face in renderer.faces:
            if not renderer.has_char(face, ch):
                continue
            lbl = gold(ch, face, raw_ids)
            if not fits_budget(lbl):
                continue
            if sp == "train" and unify(lbl) not in held_out:
                font_items.append((BABEL_PREFIX, ch, face, lbl))
            elif sp == "val":
                val_babel_rows.append((ch, face, lbl))

    for ch, expr in yibai_map.items():
        if not han(ch):
            continue
        if not fits_budget(expr):
            continue
        sp = char_split(ch)
        for face in renderer.faces:
            if not renderer.has_char(face, ch):
                continue
            if sp == "train" and unify(expr) not in held_out:
                font_items.append((ZITOOLS_PREFIX, ch, face, expr))
            elif sp == "val":
                val_zi_rows.append((ch, face, expr))

    # Load composed shards (both <babel> and dialect-converted <zitools> when strict conversion succeeds)
    composed_shards: list[tuple[Path, list[tuple[int, str, str]]]] = []
    composed_total = 0
    if args.composed_dir and args.composed_dir.exists():
        for jpath in sorted(args.composed_dir.glob("*.jsonl")):
            npath = jpath.with_suffix(".npy")
            if not npath.exists():
                continue
            rows = [json.loads(line)["ids"] for line in jpath.read_text(encoding="utf-8").splitlines() if line.strip()]
            valid_rows: list[tuple[int, str, str]] = []
            for r_idx, s in enumerate(rows):
                if valid_ids(s) and unify(s) not in held_out and fits_budget(s):
                    valid_rows.append((r_idx, BABEL_PREFIX, s))
                    try:
                        zt = convert_dialect(s, "zitools", strict=True)
                    except ValueError:
                        zt = ""
                    if zt and valid_ids(zt) and fits_budget(zt):
                        valid_rows.append((r_idx, ZITOOLS_PREFIX, zt))
            if valid_rows:
                for _ in range(args.composed_repeat):
                    composed_shards.append((npath, valid_rows))
                composed_total += len(valid_rows) * args.composed_repeat

    # Load real historical crops (train + val), strictly excluding held-out sources from BOTH splits
    excluded_sources = {s.strip() for s in args.exclude_hist_sources.split(",") if s.strip()}
    hist_items: list[tuple[Path, str, str]] = []
    val_hist: list[tuple[np.ndarray, str]] = []
    if args.historical_dir and args.historical_dir.exists():
        tdir = args.historical_dir / "train"
        if (tdir / "inputs.jsonl").exists():
            in_map = {r["sample_id"]: r["image"] for r in map(json.loads, (tdir / "inputs.jsonl").open(encoding="utf-8"))}
            for r in map(json.loads, (tdir / "references.jsonl").open(encoding="utf-8")):
                if str(r.get("font") or r.get("source") or "") in excluded_sources:
                    continue
                if char_split(r["char"]) != "train":
                    continue
                lbl = r["ids"]
                if not valid_ids(lbl) or unify(lbl) in held_out or not fits_budget(lbl):
                    continue
                path = tdir / in_map[r["sample_id"]]
                if path.exists():
                    zt_lbl = yibai_map.get(r["char"])
                    has_zt = bool(zt_lbl and valid_ids(zt_lbl) and unify(zt_lbl) not in held_out and fits_budget(zt_lbl))
                    for _ in range(args.hist_repeat):
                        hist_items.append((path, BABEL_PREFIX, lbl))
                    if has_zt:
                        hist_items.append((path, ZITOOLS_PREFIX, zt_lbl))
        vdir = args.historical_dir / "val"
        if (vdir / "inputs.jsonl").exists():
            in_map = {r["sample_id"]: r["image"] for r in map(json.loads, (vdir / "inputs.jsonl").open(encoding="utf-8"))}
            for r in map(json.loads, (vdir / "references.jsonl").open(encoding="utf-8")):
                if str(r.get("font") or r.get("source") or "") in excluded_sources:
                    continue
                lbl = r.get("ids", "")
                if not valid_ids(lbl) or not fits_budget(lbl):
                    continue
                path = vdir / in_map[r["sample_id"]]
                if path.exists():
                    with Image.open(path) as im:
                        g = im.convert("L")
                        if g.size != (SIZE, SIZE):
                            g = ImageOps.pad(g, (SIZE, SIZE), method=Image.Resampling.BILINEAR, color=255)
                        val_hist.append((np.asarray(g, dtype=np.uint8), lbl))

    rng.shuffle(val_babel_rows)
    rng.shuffle(val_zi_rows)
    val_babel_clean = [
        (arr, lbl)
        for ch, face, lbl in val_babel_rows[: args.val_limit]
        if (arr := renderer.render(face, ch, fitted=True, padding=12)) is not None
    ]
    val_babel_scan = [
        (fixed_scan_degrade(arr, args.seed + i), lbl) for i, (arr, lbl) in enumerate(val_babel_clean)
    ]
    val_zi_clean = [
        (arr, lbl)
        for ch, face, lbl in val_zi_rows[: args.val_limit]
        if (arr := renderer.render(face, ch, fitted=True, padding=12)) is not None
    ]

    ds = V9Dataset(
        font_items=font_items,
        composed_shards=composed_shards,
        hist_items=hist_items,
        vocab=vocab,
        renderer=renderer,
        corrupt_prob=args.corrupt,
        hist_jitter_prob=args.hist_jitter,
        seed=args.seed,
    )
    print(
        f"Train total={len(ds):,} (fonts={len(font_items):,}, composed={composed_total:,}, hist={len(hist_items):,}) "
        f"| val_babel={len(val_babel_clean)} val_hist={len(val_hist)} val_zi={len(val_zi_clean)}",
        flush=True,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.log.parent.mkdir(parents=True, exist_ok=True)

    def evaluate_all(epoch: int, loss_val: float | None, elapsed: float) -> float:
        b_ex, b_uni = eval_prefix(model, val_babel_clean, vocab, BABEL_PREFIX)
        s_ex, s_uni = eval_prefix(model, val_babel_scan, vocab, BABEL_PREFIX)
        h_ex, h_uni = eval_prefix(model, val_hist, vocab, BABEL_PREFIX) if val_hist else (0.0, 0.0)
        z_ex, z_uni = eval_prefix(model, val_zi_clean, vocab, ZITOOLS_PREFIX)
        score = (
            0.25 * b_uni + 0.30 * s_uni + 0.30 * h_uni + 0.15 * z_ex
            if val_hist
            else 0.35 * b_uni + 0.45 * s_uni + 0.20 * z_ex
        )
        probes = run_probes(model, args.probe_images, vocab)
        rec = {
            "epoch": epoch,
            "loss": round(loss_val, 4) if loss_val is not None else None,
            "elapsed_s": round(elapsed, 1),
            "babel_clean_ex": round(b_ex, 4),
            "babel_clean_uni": round(b_uni, 4),
            "babel_scan_ex": round(s_ex, 4),
            "babel_scan_uni": round(s_uni, 4),
            "hist_val_ex": round(h_ex, 4),
            "hist_val_uni": round(h_uni, 4),
            "zitools_ex": round(z_ex, 4),
            "zitools_uni": round(z_uni, 4),
            "score": round(score, 4),
            "probes": probes,
        }
        with args.log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        probe_str = " | ".join(f"{k}: raw={v['raw']} otsu={v['otsu']}" for k, v in probes.items())
        print(
            f"Epoch {epoch}/{args.epochs} ({elapsed:.0f}s) | loss={loss_val or 0:.4f} "
            f"| clean={b_uni*100:.1f}% scan={s_uni*100:.1f}% hist={h_uni*100:.1f}% zi={z_ex*100:.1f}% "
            f"| score={score*100:.2f}%" + (f" | {probe_str}" if probe_str else ""),
            flush=True,
        )
        return score

    # Baseline epoch 0 evaluation
    best_score = evaluate_all(0, None, 0.0)

    no_decay = lambda n, p: p.ndim < 2 or n.endswith(".bias") or "norm" in n.lower() or n in ("tok.weight", "pos.weight")
    enc_decay, enc_nodecay, dec_decay, dec_nodecay = [], [], [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_enc = name.startswith("encoder.")
        if no_decay(name, param):
            (enc_nodecay if is_enc else dec_nodecay).append(param)
        else:
            (enc_decay if is_enc else dec_decay).append(param)
    opt = AdamW(
        [
            {"params": enc_decay, "lr": args.encoder_lr, "weight_decay": 0.05},
            {"params": enc_nodecay, "lr": args.encoder_lr, "weight_decay": 0.0},
            {"params": dec_decay, "lr": args.decoder_lr, "weight_decay": 0.05},
            {"params": dec_nodecay, "lr": args.decoder_lr, "weight_decay": 0.0},
        ],
    )
    steps_per_epoch = len(ds) // args.batch_size
    total_steps = max(1, steps_per_epoch * args.epochs)
    warmup = max(150, total_steps // 15)
    sched = LambdaLR(
        opt,
        lambda s: min(1.0, (s + 1) / warmup)
        if s < warmup
        else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, total_steps - warmup))),
    )

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        ds.epoch = epoch
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=0, collate_fn=collate, drop_last=True)
        model.train()
        running = 0.0
        for step, (x, y) in enumerate(loader):
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x, y[:, :-1])
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)).float(),
                    y[:, 1:].reshape(-1),
                    ignore_index=PAD,
                    label_smoothing=0.05,
                )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            running += loss.item()
            if (step + 1) % 1000 == 0:
                print(
                    f"  epoch {epoch} step {step+1}/{len(loader)} loss={running/(step+1):.4f} ({time.time()-t0:.0f}s)",
                    flush=True,
                )

        avg_loss = running / max(1, len(loader))
        score = evaluate_all(epoch, avg_loss, time.time() - t0)
        ep_path = args.out.with_name(f"{args.out.stem}-epoch{epoch}{args.out.suffix}")
        ckpt = {"model": model.state_dict(), "itos": vocab.itos, "args": {**cargs, "dual_dialect": True, "version": "0.9"}}
        torch.save(ckpt, ep_path)
        if score > best_score:
            best_score = score
            torch.save(ckpt, args.out)
            print(f"  *NEW BEST* saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
