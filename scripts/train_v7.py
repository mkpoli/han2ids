"""v0.7: clean-gated continuation of v0.5 with multi-region clean serif faces and
enriched online structural composition (binary, ternary, and enclosure IDS).

Non-Mincho styles and historical manuscripts are handled by frozen-base LoRA adapters
(`scripts/train_adapters.py`), so this base model stays purely on clean printed
Mincho/Song glyphs and only saves checkpoints that strictly beat v0.5 on clean val.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont, ImageOps
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from han2ids.forms import unify
from han2ids.grammar import ARITY, generate, valid_ids
from han2ids.labels import base_labels
from han2ids.model import GlyphIDS
from han2ids.status import UNIFIED, gold
from han2ids.tokenizer import BOS, EOS, PAD, Vocabulary, split as tok_split

SIZE = 224
CORE_FACES = {
    "noto": [("/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc", 0)],
    "ipamj": [("cache/fonts/ipamj/ipamjm.ttf", 0)],
    "jigmo": [
        ("cache/fonts/jigmo/Jigmo.ttf", 0),
        ("cache/fonts/jigmo/Jigmo2.ttf", 0),
        ("cache/fonts/jigmo/Jigmo3.ttf", 0),
    ],
}
REGIONAL_SERIF_FACES = {
    "noto-sc": [("/mnt/c/Windows/Fonts/NotoSerifSC-VF.ttf", 0)],
    "noto-tc": [("/mnt/c/Windows/Fonts/NotoSerifTC-VF.ttf", 0)],
    "noto-hk": [("/mnt/c/Windows/Fonts/NotoSerifHK-VF.ttf", 0)],
    "mingliu": [("/mnt/c/Windows/Fonts/mingliu.ttc", 0)],
    "hiramin": [("~/.local/share/fonts/tadh-template/HiraMinProN-W3.otf", 0)],
}

SURROUND_TL = list("广厂疒尸户戶虍麻")
SURROUND_T = list("門门冂勹⺆")
SURROUND_BL = list("辶廴走毛鬼")


def han(char: str) -> bool:
    cp = ord(char)
    return 0x3400 <= cp <= 0x9FFF or 0x20000 <= cp <= 0x3347F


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


class SharpComposer:
    """224px LANCZOS renderer + online binary/ternary/enclosure composer."""

    def __init__(
        self,
        fonts_root: Path,
        face_specs: dict[str, list[tuple[str, int]]],
        leaves: list[str],
        rare: set[str],
        held_out: set[str],
    ):
        self.fonts_root = fonts_root
        self.leaves = leaves
        self.rare = rare
        self.held_out = held_out
        self.fonts: dict[str, list[tuple[ImageFont.FreeTypeFont, set[int]]]] = {}
        self.covered: dict[str, list[str]] = {}
        self.scarce: dict[str, list[str]] = {}
        for name, files in face_specs.items():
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
                cov = [leaf for leaf in leaves if any(ord(leaf[0]) in cmap for _, cmap in entries)]
                self.covered[name] = cov
                self.scarce[name] = [leaf for leaf in cov if leaf in rare]
        self.core_faces = [f for f in ("noto", "ipamj", "jigmo") if f in self.fonts]
        self.all_faces = list(self.fonts.keys())

    def has_char(self, face: str, char: str) -> bool:
        cp = ord(char[0])
        return any(cp in cmap for _, cmap in self.fonts.get(face, ()))

    def ink(self, face: str, text: str) -> Image.Image | None:
        cp = ord(text[0])
        for font, cmap in self.fonts.get(face, ()):
            if cp in cmap:
                canvas = Image.new("L", (448, 448), 255)
                ImageDraw.Draw(canvas).text((224, 300), text, font=font, fill=0, anchor="ms")
                box = ImageOps.invert(canvas).getbbox()
                return canvas.crop(box) if box else None
        return None

    def render_view(
        self,
        face: str,
        char: str,
        *,
        fitted: bool,
        padding: int = 12,
        shift: tuple[int, int] = (0, 0),
    ) -> np.ndarray | None:
        if not fitted:
            cp = ord(char[0])
            for font, cmap in self.fonts.get(face, ()):
                if cp in cmap:
                    canvas = Image.new("L", (SIZE, SIZE), 255)
                    ImageDraw.Draw(canvas).text((SIZE // 2, int(SIZE * 0.80)), char, font=font, fill=0, anchor="ms")
                    return np.asarray(canvas, dtype=np.uint8)
            return None
        part = self.ink(face, char)
        if part is None:
            return None
        scale = (SIZE - 2 * padding) / max(part.size)
        part = part.resize(
            (max(1, round(part.width * scale)), max(1, round(part.height * scale))),
            Image.Resampling.LANCZOS,
        )
        canvas = Image.new("L", (SIZE, SIZE), 255)
        canvas.paste(part, ((SIZE - part.width) // 2 + shift[0], (SIZE - part.height) // 2 + shift[1]))
        return np.asarray(canvas, dtype=np.uint8)

    def _pick_leaf(self, face: str, rng: random.Random) -> str:
        pool = self.scarce[face] if self.scarce[face] and rng.random() < 0.55 else self.covered[face]
        return rng.choice(pool)

    def sample_composed(self, rng: random.Random) -> tuple[np.ndarray, str] | None:
        for _ in range(20):
            face = rng.choice(self.all_faces)
            if not self.covered.get(face):
                continue
            r = rng.random()
            lo, hi = rng.randint(8, 18), rng.randint(206, 216)
            gap = rng.randint(0, 3)
            canvas = Image.new("L", (SIZE, SIZE), 255)

            if r < 0.65:
                # Binary ⿰AB / ⿱AB
                op = rng.choice("⿰⿱")
                a, b = self._pick_leaf(face, rng), self._pick_leaf(face, rng)
                label = op + a + b
                if unify(label) in self.held_out:
                    continue
                pa, pb = self.ink(face, a), self.ink(face, b)
                if pa is None or pb is None:
                    continue
                cut = round(lo + (hi - lo) * rng.uniform(0.36, 0.64))
                boxes = [(lo, lo, cut - gap, hi), (cut + gap, lo, hi, hi)] if op == "⿰" else [(lo, lo, hi, cut - gap), (lo, cut + gap, hi, hi)]
                for part, (x0, y0, x1, y1) in zip((pa, pb), boxes):
                    canvas.paste(part.resize((max(1, x1 - x0), max(1, y1 - y0)), Image.Resampling.LANCZOS), (x0, y0))
                return np.asarray(canvas, dtype=np.uint8), label

            if r < 0.80:
                # Ternary ⿲ABC / ⿳ABC
                op = rng.choice("⿲⿳")
                a, b, c = self._pick_leaf(face, rng), self._pick_leaf(face, rng), self._pick_leaf(face, rng)
                label = op + a + b + c
                if unify(label) in self.held_out:
                    continue
                parts = [self.ink(face, x) for x in (a, b, c)]
                if any(p is None for p in parts):
                    continue
                span = hi - lo
                c1 = lo + round(span * rng.uniform(0.28, 0.38))
                c2 = lo + round(span * rng.uniform(0.62, 0.72))
                if op == "⿲":
                    boxes = [(lo, lo, c1 - gap, hi), (c1 + gap, lo, c2 - gap, hi), (c2 + gap, lo, hi, hi)]
                else:
                    boxes = [(lo, lo, hi, c1 - gap), (lo, c1 + gap, hi, c2 - gap), (lo, c2 + gap, hi, hi)]
                for part, (x0, y0, x1, y1) in zip(parts, boxes):
                    canvas.paste(part.resize((max(1, x1 - x0), max(1, y1 - y0)), Image.Resampling.LANCZOS), (x0, y0))
                return np.asarray(canvas, dtype=np.uint8), label

            # Enclosures: ⿸, ⿵, ⿺
            enc_type = rng.choice(("⿸", "⿵", "⿺"))
            outers = SURROUND_TL if enc_type == "⿸" else SURROUND_T if enc_type == "⿵" else SURROUND_BL
            outers = [o for o in outers if o in self.covered[face]]
            if not outers:
                continue
            a = rng.choice(outers)
            b = self._pick_leaf(face, rng)
            label = enc_type + a + b
            if unify(label) in self.held_out:
                continue
            pa, pb = self.ink(face, a), self.ink(face, b)
            if pa is None or pb is None:
                continue
            outer_img = pa.resize((hi - lo, hi - lo), Image.Resampling.LANCZOS)
            canvas.paste(outer_img, (lo, lo))
            span = hi - lo
            if enc_type == "⿸":
                ix0, iy0, ix1, iy1 = lo + int(span * 0.28), lo + int(span * 0.28), hi - 2, hi - 2
            elif enc_type == "⿵":
                ix0, iy0, ix1, iy1 = lo + int(span * 0.20), lo + int(span * 0.26), hi - int(span * 0.20), hi - 2
            else:
                ix0, iy0, ix1, iy1 = lo + int(span * 0.30), lo + 2, hi - 2, hi - int(span * 0.26)
            inner_img = pb.resize((max(1, ix1 - ix0), max(1, iy1 - iy0)), Image.Resampling.LANCZOS)
            # Composite dark ink via min so outer strokes stay crisp
            base_arr = np.asarray(canvas, dtype=np.uint8).copy()
            in_arr = np.asarray(inner_img, dtype=np.uint8)
            base_arr[iy0:iy1, ix0:ix1] = np.minimum(base_arr[iy0:iy1, ix0:ix1], in_arr)
            return base_arr, label
        return None


class CleanV7Dataset(Dataset):
    def __init__(
        self,
        items: list[tuple[str, str, str]],
        vocab: Vocabulary,
        composer: SharpComposer,
        *,
        composed_share: float = 0.25,
        fitted_share: float = 0.50,
        seed: int = 2026,
    ):
        self.items = items
        self.vocab = vocab
        self.composer = composer
        self.composed_share = composed_share
        self.fitted_share = fitted_share
        self.seed = seed
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int):
        rng = random.Random(self.seed * 1_000_003 + self.epoch * 10_000_019 + index)
        drawn = self.composer.sample_composed(rng) if rng.random() < self.composed_share else None
        if drawn is not None:
            image, ids = drawn
        else:
            char, face, ids = self.items[index]
            fitted = rng.random() < self.fitted_share
            padding = rng.randint(6, 30)
            shift = (rng.randint(-4, 4), rng.randint(-4, 4))
            image = self.composer.render_view(face, char, fitted=fitted, padding=padding, shift=shift)
            if image is None:
                image = np.full((SIZE, SIZE), 255, dtype=np.uint8)
        tokens = self.vocab.encode(ids)
        return to_tensor(image), torch.tensor(tokens, dtype=torch.long)


def collate(batch):
    width = max(len(ids) for _, ids in batch)
    x = torch.stack([item[0] for item in batch])
    y = torch.full((len(batch), width), PAD, dtype=torch.long)
    for i, (_, ids) in enumerate(batch):
        y[i, : len(ids)] = ids
    return x, y


@torch.no_grad()
def evaluate_clean(model: GlyphIDS, val_imgs: list[tuple[np.ndarray, str]], vocab: Vocabulary, batch_size: int = 64):
    model.eval()
    exact = unified = valid = 0
    for i in range(0, len(val_imgs), batch_size):
        chunk = val_imgs[i : i + batch_size]
        x = torch.stack([to_tensor(arr) for arr, _ in chunk]).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            tokens, _ = generate(model, x, vocab.itos)
        for row, (_, truth) in zip(tokens, chunk):
            pred = vocab.decode(row.tolist())
            exact += int(pred == truth)
            unified += int(unify(pred) == unify(truth))
            valid += int(valid_ids(pred))
    n = max(1, len(val_imgs))
    return exact / n, unified / n, valid / n


def main() -> None:
    p = argparse.ArgumentParser(description="Clean-gated v0.7 base training on multi-region serifs + enriched composer.")
    p.add_argument("--init", type=Path, required=True, help="Starting checkpoint (han2ids-v0.5.pt)")
    p.add_argument("--data-root", type=Path, default=ROOT / "data")
    p.add_argument("--fonts-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--encoder-lr", type=float, default=8e-6)
    p.add_argument("--decoder-lr", type=float, default=4e-5)
    p.add_argument("--composed", type=float, default=0.25)
    p.add_argument("--fitted", type=float, default=0.50)
    p.add_argument("--regional-cap", type=int, default=6000, help="max train chars per extra regional serif face")
    p.add_argument("--val-limit", type=int, default=1500)
    p.add_argument("--cuda-memory-fraction", type=float, default=0.55)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    if torch.cuda.is_available() and args.cuda_memory_fraction:
        torch.cuda.set_per_process_memory_fraction(args.cuda_memory_fraction)

    payload = torch.load(args.init, map_location="cpu", weights_only=False)
    itos = list(payload["itos"])
    vocab = Vocabulary(itos)
    cargs = payload.get("args", {})
    model = GlyphIDS(
        len(itos),
        cargs.get("encoder", "vit_small_patch16_224.augreg_in21k_ft_in1k"),
        max_len=cargs.get("max_len", 48),
    ).cuda()
    model.load_state_dict(payload["model"])

    ids_map = base_labels(args.data_root / "IDS.TXT", args.data_root / "label-overrides.tsv")
    all_specs = {**CORE_FACES, **REGIONAL_SERIF_FACES}
    leaves = [tok for tok in itos[4:] if tok not in ARITY and len(tok) == 1]

    # Build train / val / held-out sets
    held_out = set()
    val_rows = []
    core_train = []
    seen: dict[str, int] = {}

    composer = SharpComposer(args.fonts_root, all_specs, leaves, set(), set())
    print(f"Loaded serif faces: core={composer.core_faces}, all={composer.all_faces}", flush=True)

    for ch, raw_ids in ids_map.items():
        if not han(ch):
            continue
        sp = char_split(ch)
        if sp != "train":
            held_out.add(unify(raw_ids))
            held_out.add(ch)
            if sp == "val":
                for face in composer.core_faces:
                    if composer.has_char(face, ch):
                        lbl = gold(ch, face, raw_ids)
                        if all(t in vocab.stoi for t in tok_split(lbl)):
                            val_rows.append((ch, face, lbl))
            continue
        for face in composer.core_faces:
            if not composer.has_char(face, ch):
                continue
            lbl = gold(ch, face, raw_ids)
            toks = tok_split(lbl)
            if not all(t in vocab.stoi for t in toks):
                continue
            core_train.append((ch, face, lbl))
            for t in toks:
                seen[t] = seen.get(t, 0) + 1

    # Strict unified-label held-out filter on all training rows
    core_train = [r for r in core_train if unify(r[2]) not in held_out]
    rare = {tok for tok in leaves if seen.get(tok, 0) < 6}
    composer.rare = rare
    composer.held_out = held_out
    composer.scarce = {f: [leaf for leaf in cov if leaf in rare] for f, cov in composer.covered.items()}

    # Add form_repeat=10 for printed-form tokens and rare_repeat=2 for ExtB+ / rare components
    items: list[tuple[str, str, str]] = []
    for ch, face, lbl in core_train:
        toks = tok_split(lbl)
        if any(t in UNIFIED or t in UNIFIED.values() for t in toks):
            items.extend([(ch, face, lbl)] * 10)
        elif ord(ch) >= 0x20000 or any(seen.get(t, 0) < 6 for t in toks if t not in ARITY):
            items.extend([(ch, face, lbl)] * 2)
        else:
            items.append((ch, face, lbl))

    # Add regional clean serif faces (SC/TC/HK/MingLiU/HiraMin) for clean train chars
    train_char_list = sorted({ch for ch, _, _ in core_train})
    for face in composer.all_faces:
        if face in composer.core_faces:
            continue
        cov = [ch for ch in train_char_list if composer.has_char(face, ch)]
        rng.shuffle(cov)
        added = 0
        for ch in cov[: args.regional_cap]:
            lbl = ids_map[ch]
            if unify(lbl) in held_out:
                continue
            if all(t in vocab.stoi for t in tok_split(lbl)):
                items.append((ch, face, lbl))
                added += 1
        print(f"  regional face {face:10s}: +{added:,} rows", flush=True)

    # Pre-render held-out clean validation set (fitted 12px, exact match to Clean benchmark)
    rng.shuffle(val_rows)
    val_imgs: list[tuple[np.ndarray, str]] = []
    for ch, face, lbl in val_rows[: args.val_limit]:
        arr = composer.render_view(face, ch, fitted=True, padding=12)
        if arr is not None:
            val_imgs.append((arr, lbl))
    print(f"Train items: {len(items):,} | Val clean items: {len(val_imgs):,} | Rare leaves: {len(rare):,}", flush=True)

    e0_ex, e0_uni, e0_val = evaluate_clean(model, val_imgs, vocab)
    print(f"Epoch 0 (v0.5): val_exact={e0_ex*100:.2f}% | val_unified={e0_uni*100:.2f}% | valid={e0_val*100:.2f}%", flush=True)
    best = e0_uni

    ds = CleanV7Dataset(items, vocab, composer, composed_share=args.composed, fitted_share=args.fitted, seed=args.seed)
    enc_params = [param for name, param in model.named_parameters() if name.startswith("encoder.")]
    dec_params = [param for name, param in model.named_parameters() if not name.startswith("encoder.")]
    opt = AdamW(
        [{"params": enc_params, "lr": args.encoder_lr}, {"params": dec_params, "lr": args.decoder_lr}],
        weight_decay=0.05,
    )
    steps_per_epoch = len(items) // args.batch_size
    total_steps = max(1, steps_per_epoch * args.epochs)
    warmup = max(50, total_steps // 15)
    sched = LambdaLR(
        opt,
        lambda s: min(1.0, (s + 1) / warmup)
        if s < warmup
        else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, total_steps - warmup))),
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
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
                print(f"  epoch {epoch} step {step+1}/{len(loader)} loss={running/(step+1):.4f} ({time.time()-t0:.0f}s)", flush=True)
        ex, uni, val_ok = evaluate_clean(model, val_imgs, vocab)
        dt = time.time() - t0
        mark = ""
        if uni > best:
            best = uni
            torch.save({"model": model.state_dict(), "itos": vocab.itos, "args": payload["args"]}, args.out)
            mark = " *NEW BEST (SAVED)*"
        print(
            f"Epoch {epoch}/{args.epochs} ({dt:.0f}s) | loss={running/max(1, len(loader)):.4f} "
            f"| val_exact={ex*100:.2f}% | val_unified={uni*100:.2f}% | valid={val_ok*100:.2f}%{mark}",
            flush=True,
        )
    print(f"Done. Clean-gated best val_unified={best*100:.2f}% (baseline v0.5={e0_uni*100:.2f}%)", flush=True)


if __name__ == "__main__":
    main()
