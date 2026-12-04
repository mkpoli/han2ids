"""v0.8: clean-gated continuation of v0.7 with recursive depth-1/2/3 skeleton-sampled
online composition and position-conditioned component slots.

Non-Mincho styles, handwriting, and historical manuscripts remain in frozen-base LoRA
adapters (`scripts/train_adapters.py`). Zero-shot benchmarks (Ext J, WS2024) can be
passed via `--extra-held-out` so no benchmark IDS is ever synthesized during training.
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
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps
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
from han2ids.tokenizer import PAD, Vocabulary, split as tok_split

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

# Recursive skeletons: ("op", child1, child2[, child3]) where leaf slots name a position pool.
DEPTH2_SKELETONS = [
    ("⿰", "left", ("⿱", "top", "bottom")),
    ("⿰", ("⿱", "top", "bottom"), "right"),
    ("⿱", "top", ("⿰", "left", "right")),
    ("⿱", ("⿰", "left", "right"), "bottom"),
    ("⿰", "left", ("⿰", "left", "right")),
    ("⿱", "top", ("⿱", "top", "bottom")),
    ("⿸", "enc_tl", ("⿰", "left", "right")),
    ("⿸", "enc_tl", ("⿱", "top", "bottom")),
    ("⿺", "enc_bl", ("⿰", "left", "right")),
    ("⿺", "enc_bl", ("⿱", "top", "bottom")),
    ("⿵", "enc_t", ("⿱", "top", "bottom")),
]

DEPTH3_SKELETONS = [
    ("⿰", "left", ("⿱", "top", ("⿰", "left", "right"))),
    ("⿱", "top", ("⿰", "left", ("⿱", "top", "bottom"))),
    ("⿰", "left", ("⿱", ("⿰", "left", "right"), "bottom")),
    ("⿸", "enc_tl", ("⿰", "left", ("⿱", "top", "bottom"))),
]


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


def extract_slot_pools(train_labels: list[str], leaves_set: set[str]) -> dict[str, list[str]]:
    """Extract position-conditioned leaf pools (left/right/top/bottom) from training IDS."""
    pools: dict[str, set[str]] = {"left": set(), "right": set(), "top": set(), "bottom": set()}
    for ids in train_labels:
        toks = tok_split(ids)
        if len(toks) == 3 and toks[0] == "⿰":
            if toks[1] in leaves_set:
                pools["left"].add(toks[1])
            if toks[2] in leaves_set:
                pools["right"].add(toks[2])
        elif len(toks) == 3 and toks[0] == "⿱":
            if toks[1] in leaves_set:
                pools["top"].add(toks[1])
            if toks[2] in leaves_set:
                pools["bottom"].add(toks[2])
    return {k: sorted(v) for k, v in pools.items()}


class NestedComposer:
    """224px LANCZOS renderer + recursive depth-1/2/3 skeleton-sampled composer."""

    def __init__(
        self,
        fonts_root: Path,
        face_specs: dict[str, list[tuple[str, int]]],
        leaves: list[str],
        rare: set[str],
        slot_pools: dict[str, list[str]],
        held_out: set[str],
    ):
        self.fonts_root = fonts_root
        self.leaves = leaves
        self.rare = rare
        self.held_out = held_out
        self.fonts: dict[str, list[tuple[ImageFont.FreeTypeFont, set[int]]]] = {}
        self.covered: dict[str, list[str]] = {}
        self.scarce: dict[str, list[str]] = {}
        self.face_slots: dict[str, dict[str, list[str]]] = {}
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
                cov_set = set(cov)
                self.covered[name] = cov
                self.scarce[name] = [leaf for leaf in cov if leaf in rare]
                self.face_slots[name] = {
                    slot: [c for c in chars if c in cov_set]
                    for slot, chars in slot_pools.items()
                }
                self.face_slots[name]["enc_tl"] = [c for c in SURROUND_TL if c in cov_set]
                self.face_slots[name]["enc_t"] = [c for c in SURROUND_T if c in cov_set]
                self.face_slots[name]["enc_bl"] = [c for c in SURROUND_BL if c in cov_set]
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

    def _pick_slot(self, face: str, slot: str, rng: random.Random) -> str | None:
        if slot.startswith("enc_"):
            pool = self.face_slots[face].get(slot, [])
            return rng.choice(pool) if pool else None
        # 55% position-conditioned slot pool, 45% rare/all leaves for open-vocab generalization
        if rng.random() < 0.55 and self.face_slots[face].get(slot):
            return rng.choice(self.face_slots[face][slot])
        pool = self.scarce[face] if self.scarce[face] and rng.random() < 0.55 else self.covered[face]
        return rng.choice(pool) if pool else None

    def _render_tree(
        self,
        face: str,
        node,
        box: tuple[int, int, int, int],
        canvas_arr: np.ndarray,
        rng: random.Random,
        depth: int,
    ) -> str | None:
        x0, y0, x1, y1 = box
        bw, bh = x1 - x0, y1 - y0
        if bw < 16 or bh < 16:
            return None
        if isinstance(node, str):
            leaf = self._pick_slot(face, node, rng)
            if leaf is None:
                return None
            part = self.ink(face, leaf)
            if part is None:
                return None
            resized = part.resize((bw, bh), Image.Resampling.LANCZOS)
            # Stroke-weight compensation when heavily shrunk in nested slots
            if depth >= 2 and min(bw, bh) < 95 and rng.random() < 0.55:
                resized = resized.filter(ImageFilter.MinFilter(3))
            arr = np.asarray(resized, dtype=np.uint8)
            canvas_arr[y0:y1, x0:x1] = np.minimum(canvas_arr[y0:y1, x0:x1], arr)
            return leaf

        op = node[0]
        children = node[1:]
        gap = rng.randint(0, 2)
        if op == "⿰":
            cut = x0 + round(bw * rng.uniform(0.36, 0.58))
            boxes = [(x0, y0, cut - gap, y1), (cut + gap, y0, x1, y1)]
        elif op == "⿱":
            cut = y0 + round(bh * rng.uniform(0.36, 0.58))
            boxes = [(x0, y0, x1, cut - gap), (x0, cut + gap, x1, y1)]
        elif op == "⿲":
            c1 = x0 + round(bw * rng.uniform(0.28, 0.36))
            c2 = x0 + round(bw * rng.uniform(0.64, 0.72))
            boxes = [(x0, y0, c1 - gap, y1), (c1 + gap, y0, c2 - gap, y1), (c2 + gap, y0, x1, y1)]
        elif op == "⿳":
            c1 = y0 + round(bh * rng.uniform(0.28, 0.36))
            c2 = y0 + round(bh * rng.uniform(0.64, 0.72))
            boxes = [(x0, y0, x1, c1 - gap), (x0, c1 + gap, x1, c2 - gap), (x0, c2 + gap, x1, y1)]
        elif op == "⿸":
            boxes = [box, (x0 + int(bw * 0.28), y0 + int(bh * 0.28), x1 - 2, y1 - 2)]
        elif op == "⿵":
            boxes = [box, (x0 + int(bw * 0.20), y0 + int(bh * 0.26), x1 - int(bw * 0.20), y1 - 2)]
        elif op == "⿺":
            boxes = [box, (x0 + int(bw * 0.30), y0 + 2, x1 - 2, y1 - int(bh * 0.26))]
        else:
            return None

        parts_ids = [op]
        for child, cbox in zip(children, boxes):
            cid = self._render_tree(face, child, cbox, canvas_arr, rng, depth + 1)
            if cid is None:
                return None
            parts_ids.append(cid)
        return "".join(parts_ids)

    def sample_composed(self, rng: random.Random) -> tuple[np.ndarray, str] | None:
        for _ in range(15):
            face = rng.choice(self.all_faces)
            if not self.covered.get(face):
                continue
            r = rng.random()
            if r < 0.50:
                # Depth 1 (50%): binary, ternary, or enclosure
                d1 = rng.random()
                if d1 < 0.65:
                    skel = (rng.choice(("⿰", "⿱")), "left" if d1 < 0.33 else "top", "right" if d1 < 0.33 else "bottom")
                    if skel[0] == "⿰":
                        skel = ("⿰", "left", "right")
                    else:
                        skel = ("⿱", "top", "bottom")
                elif d1 < 0.80:
                    op = rng.choice(("⿲", "⿳"))
                    skel = (op, "left", "left", "right") if op == "⿲" else (op, "top", "top", "bottom")
                else:
                    enc = rng.choice((("⿸", "enc_tl", "right"), ("⿵", "enc_t", "bottom"), ("⿺", "enc_bl", "right")))
                    skel = enc
            elif r < 0.90:
                # Depth 2 (40%)
                skel = rng.choice(DEPTH2_SKELETONS)
            else:
                # Depth 3 (10%)
                skel = rng.choice(DEPTH3_SKELETONS)

            lo, hi = rng.randint(8, 18), rng.randint(206, 216)
            canvas_arr = np.full((SIZE, SIZE), 255, dtype=np.uint8)
            label = self._render_tree(face, skel, (lo, lo, hi, hi), canvas_arr, rng, depth=0)
            if label is None or unify(label) in self.held_out or not valid_ids(label):
                continue
            return canvas_arr, label
        return None


class CleanV8Dataset(Dataset):
    def __init__(
        self,
        items: list[tuple[str, str, str]],
        vocab: Vocabulary,
        composer: NestedComposer,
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
    p = argparse.ArgumentParser(description="Clean-gated v0.8 base training with depth-1/2/3 skeleton composer.")
    p.add_argument("--init", type=Path, required=True, help="Starting checkpoint (han2ids-v0.7.pt)")
    p.add_argument("--data-root", type=Path, default=ROOT / "data")
    p.add_argument("--fonts-root", type=Path, required=True)
    p.add_argument("--extra-held-out", type=Path, nargs="*", default=[], help="Extra reference JSONLs excluded from composer")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--encoder-lr", type=float, default=5e-6)
    p.add_argument("--decoder-lr", type=float, default=2.5e-5)
    p.add_argument("--composed", type=float, default=0.25)
    p.add_argument("--fitted", type=float, default=0.50)
    p.add_argument("--regional-cap", type=int, default=6000)
    p.add_argument("--val-limit", type=int, default=1500)
    p.add_argument("--cuda-memory-fraction", type=float, default=0.55)
    p.add_argument("--seed", type=int, default=2027)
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

    held_out = set()
    for extra_path in args.extra_held_out:
        if extra_path.exists():
            for line in extra_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("ids"):
                    held_out.add(unify(row["ids"]))
                if row.get("char"):
                    held_out.add(row["char"])
    print(f"Extra held-out exclusions loaded: {len(held_out):,}", flush=True)

    val_rows = []
    core_train = []
    seen: dict[str, int] = {}

    tmp_composer = NestedComposer(args.fonts_root, all_specs, leaves, set(), {}, set())
    for ch, raw_ids in ids_map.items():
        if not han(ch):
            continue
        sp = char_split(ch)
        if sp != "train":
            held_out.add(unify(raw_ids))
            held_out.add(ch)
            if sp == "val":
                for face in tmp_composer.core_faces:
                    if tmp_composer.has_char(face, ch):
                        lbl = gold(ch, face, raw_ids)
                        if all(t in vocab.stoi for t in tok_split(lbl)):
                            val_rows.append((ch, face, lbl))
            continue
        for face in tmp_composer.core_faces:
            if not tmp_composer.has_char(face, ch):
                continue
            lbl = gold(ch, face, raw_ids)
            toks = tok_split(lbl)
            if not all(t in vocab.stoi for t in toks):
                continue
            core_train.append((ch, face, lbl))
            for t in toks:
                seen[t] = seen.get(t, 0) + 1

    core_train = [r for r in core_train if unify(r[2]) not in held_out]
    rare = {tok for tok in leaves if seen.get(tok, 0) < 6}
    slot_pools = extract_slot_pools([r[2] for r in core_train], set(leaves))
    composer = NestedComposer(args.fonts_root, all_specs, leaves, rare, slot_pools, held_out)
    print(
        f"Slot pools: left={len(slot_pools['left'])}, right={len(slot_pools['right'])}, "
        f"top={len(slot_pools['top'])}, bottom={len(slot_pools['bottom'])}",
        flush=True,
    )

    items: list[tuple[str, str, str]] = []
    for ch, face, lbl in core_train:
        toks = tok_split(lbl)
        if any(t in UNIFIED or t in UNIFIED.values() for t in toks):
            items.extend([(ch, face, lbl)] * 10)
        elif ord(ch) >= 0x20000 or any(seen.get(t, 0) < 6 for t in toks if t not in ARITY):
            items.extend([(ch, face, lbl)] * 2)
        else:
            items.append((ch, face, lbl))

    train_char_list = sorted({ch for ch, _, _ in core_train})
    for face in composer.all_faces:
        if face in composer.core_faces:
            continue
        cov = [ch for ch in train_char_list if composer.has_char(face, ch)]
        rng.shuffle(cov)
        for ch in cov[: args.regional_cap]:
            lbl = ids_map[ch]
            if unify(lbl) not in held_out and all(t in vocab.stoi for t in tok_split(lbl)):
                items.append((ch, face, lbl))

    rng.shuffle(val_rows)
    val_imgs: list[tuple[np.ndarray, str]] = []
    for ch, face, lbl in val_rows[: args.val_limit]:
        arr = composer.render_view(face, ch, fitted=True, padding=12)
        if arr is not None:
            val_imgs.append((arr, lbl))
    print(f"Train items: {len(items):,} | Val clean items: {len(val_imgs):,} | Held-out set: {len(held_out):,}", flush=True)

    e0_ex, e0_uni, e0_val = evaluate_clean(model, val_imgs, vocab)
    print(f"Epoch 0 (v0.7): val_exact={e0_ex*100:.2f}% | val_unified={e0_uni*100:.2f}% | valid={e0_val*100:.2f}%", flush=True)
    best = e0_uni

    ds = CleanV8Dataset(items, vocab, composer, composed_share=args.composed, fitted_share=args.fitted, seed=args.seed)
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
    print(f"Done. Clean-gated best val_unified={best*100:.2f}% (baseline v0.7={e0_uni*100:.2f}%)", flush=True)


if __name__ == "__main__":
    main()
