"""v0.8 superset: dual-dialect (<babel> + <zitools>) continuation with native yi-bai/ids
lv1 stroke chains #(...) and parameterized operators [...] in a single shared vocabulary.

Prefixing the decoder with <babel> preserves BabelStone/Unicode readings (Ext J, WS2024),
while prefixing with <zitools> emits native yi-bai/ids lv1 sequences directly.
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
from collections import Counter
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
from han2ids.grammar import ARITY, operator_arity, valid_ids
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


def load_yibai_lv1(path: Path) -> dict[str, str]:
    """Parse primary yi-bai/ids lv1 decompositions, stripping variant-tag suffixes."""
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
        # Primary variant is the first semicolon-delimited expression in column 1.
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


def extend_vocab(model: GlyphIDS, itos: list[str], extra_tokens: list[str], cargs: dict) -> tuple[GlyphIDS, list[str]]:
    stoi = {t: i for i, t in enumerate(itos)}
    added = [t for t in extra_tokens if t not in stoi]
    if not added:
        return model, itos
    base_idx = []
    for tok in added:
        if tok in (BABEL_PREFIX, ZITOOLS_PREFIX):
            base_idx.append(BOS)
        elif operator_arity(tok) is not None and tok[0] in stoi:
            base_idx.append(stoi[tok[0]])
        else:
            base_idx.append(UNK)
    grown = GlyphIDS(
        len(itos) + len(added),
        cargs.get("encoder", "vit_small_patch16_224.augreg_in21k_ft_in1k"),
        max_len=cargs.get("max_len", 48),
    )
    state = model.state_dict()
    weight = torch.cat([state["tok.weight"], state["tok.weight"][base_idx]])
    state["tok.weight"] = state["head.weight"] = weight
    state["head.bias"] = torch.cat([state["head.bias"], state["head.bias"][base_idx]])
    grown.load_state_dict(state)
    return grown, itos + added


class DualDialectDataset(Dataset):
    def __init__(self, items: list[tuple[str, str, str, str]], vocab: Vocabulary, renderer: SharpRenderer, seed: int = 2028):
        self.items = items  # (prefix, char, face, ids)
        self.vocab = vocab
        self.renderer = renderer
        self.seed = seed
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        rng = random.Random(self.seed * 1_000_003 + self.epoch * 10_000_019 + idx)
        prefix, char, face, ids = self.items[idx]
        fitted = rng.random() < 0.50
        pad = rng.randint(6, 28)
        shift = (rng.randint(-4, 4), rng.randint(-4, 4))
        arr = self.renderer.render(face, char, fitted=fitted, padding=pad, shift=shift)
        if arr is None:
            arr = np.full((SIZE, SIZE), 255, dtype=np.uint8)
        toks = [BOS, self.vocab.stoi[prefix]] + [self.vocab.stoi.get(t, UNK) for t in tok_split(ids)] + [EOS]
        return to_tensor(arr), torch.tensor(toks[:48], dtype=torch.long)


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
    out = []
    for row in toks.tolist():
        # Strip BOS and dialect prefix token
        out.append(vocab.decode(row[2:]))
    return out


@torch.no_grad()
def eval_prefix(model: GlyphIDS, items: list[tuple[np.ndarray, str]], vocab: Vocabulary, prefix_tok: str, batch_size: int = 64):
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


def main() -> None:
    p = argparse.ArgumentParser(description="Train dual-dialect (<babel> + <zitools>) superset v0.8 model.")
    p.add_argument("--init", type=Path, required=True, help="Starting checkpoint (han2ids-v0.8-soup.pt)")
    p.add_argument("--data-root", type=Path, default=ROOT / "data")
    p.add_argument("--fonts-root", type=Path, required=True)
    p.add_argument("--yibai-lv1", type=Path, required=True, help="Path to yi-bai/ids ids_lv1.txt")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--encoder-lr", type=float, default=5e-6)
    p.add_argument("--decoder-lr", type=float, default=5e-5)
    p.add_argument("--val-limit", type=int, default=800)
    p.add_argument("--cuda-memory-fraction", type=float, default=0.55)
    p.add_argument("--seed", type=int, default=2028)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    if torch.cuda.is_available() and args.cuda_memory_fraction:
        torch.cuda.set_per_process_memory_fraction(args.cuda_memory_fraction)

    payload = torch.load(args.init, map_location="cpu", weights_only=False)
    itos = list(payload["itos"])
    cargs = payload.get("args", {})
    base_model = GlyphIDS(
        len(itos),
        cargs.get("encoder", "vit_small_patch16_224.augreg_in21k_ft_in1k"),
        max_len=cargs.get("max_len", 48),
    )
    base_model.load_state_dict(payload["model"])

    babel_map = base_labels(args.data_root / "IDS.TXT", args.data_root / "label-overrides.tsv")
    yibai_map = load_yibai_lv1(args.yibai_lv1)
    print(f"Loaded BabelStone={len(babel_map):,} | yi-bai lv1={len(yibai_map):,}", flush=True)

    # Collect new tokens from yi-bai lv1 train split only (never peek at val/test)
    stoi_orig = set(itos)
    new_tok_counts = Counter()
    for ch, expr in yibai_map.items():
        if char_split(ch) != "train":
            continue
        for tok in tok_split(expr):
            if tok not in stoi_orig:
                new_tok_counts[tok] += 1
    extra_tokens = [BABEL_PREFIX, ZITOOLS_PREFIX] + sorted(t for t, c in new_tok_counts.items() if c >= 2)
    model, itos = extend_vocab(base_model, itos, extra_tokens, cargs)
    model = model.cuda()
    vocab = Vocabulary(itos)
    print(f"Extended vocab: {len(stoi_orig)} -> {len(itos)} (+{len(itos) - len(stoi_orig)} tokens)", flush=True)

    renderer = SharpRenderer(args.fonts_root)
    held_out = set()
    for ch, ids in babel_map.items():
        if han(ch) and char_split(ch) != "train":
            held_out.add(unify(ids))
            held_out.add(ch)
    for ch, ids in yibai_map.items():
        if han(ch) and char_split(ch) != "train":
            held_out.add(unify(ids))
            held_out.add(ch)

    train_items: list[tuple[str, str, str, str]] = []
    val_babel_rows, val_zi_rows = [], []

    for ch, raw_ids in babel_map.items():
        if not han(ch):
            continue
        sp = char_split(ch)
        for face in renderer.faces:
            if not renderer.has_char(face, ch):
                continue
            lbl = gold(ch, face, raw_ids)
            if not all(t in vocab.stoi for t in tok_split(lbl)):
                continue
            if sp == "train" and unify(lbl) not in held_out:
                train_items.append((BABEL_PREFIX, ch, face, lbl))
            elif sp == "val":
                val_babel_rows.append((ch, face, lbl))

    for ch, expr in yibai_map.items():
        if not han(ch):
            continue
        if not all(t in vocab.stoi for t in tok_split(expr)):
            continue
        sp = char_split(ch)
        for face in renderer.faces:
            if not renderer.has_char(face, ch):
                continue
            if sp == "train" and unify(expr) not in held_out:
                train_items.append((ZITOOLS_PREFIX, ch, face, expr))
            elif sp == "val":
                val_zi_rows.append((ch, face, expr))

    rng.shuffle(val_babel_rows)
    rng.shuffle(val_zi_rows)
    val_babel = [(arr, lbl) for ch, face, lbl in val_babel_rows[: args.val_limit] if (arr := renderer.render(face, ch, fitted=True, padding=12)) is not None]
    val_zi = [(arr, lbl) for ch, face, lbl in val_zi_rows[: args.val_limit] if (arr := renderer.render(face, ch, fitted=True, padding=12)) is not None]
    print(f"Dual train items: {len(train_items):,} | val_babel={len(val_babel)} | val_zitools={len(val_zi)}", flush=True)

    ds = DualDialectDataset(train_items, vocab, renderer, seed=args.seed)
    enc_params = [param for name, param in model.named_parameters() if name.startswith("encoder.")]
    dec_params = [param for name, param in model.named_parameters() if not name.startswith("encoder.")]
    opt = AdamW(
        [{"params": enc_params, "lr": args.encoder_lr}, {"params": dec_params, "lr": args.decoder_lr}],
        weight_decay=0.05,
    )
    steps_per_epoch = len(train_items) // args.batch_size
    total_steps = max(1, steps_per_epoch * args.epochs)
    warmup = max(100, total_steps // 15)
    sched = LambdaLR(
        opt,
        lambda s: min(1.0, (s + 1) / warmup)
        if s < warmup
        else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, total_steps - warmup))),
    )

    best_score = -1.0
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
            if (step + 1) % 1500 == 0:
                print(f"  epoch {epoch} step {step+1}/{len(loader)} loss={running/(step+1):.4f} ({time.time()-t0:.0f}s)", flush=True)
        b_ex, b_uni = eval_prefix(model, val_babel, vocab, BABEL_PREFIX)
        z_ex, z_uni = eval_prefix(model, val_zi, vocab, ZITOOLS_PREFIX)
        comb = 0.5 * b_uni + 0.5 * z_ex
        dt = time.time() - t0
        mark = ""
        if comb > best_score:
            best_score = comb
            torch.save(
                {"model": model.state_dict(), "itos": vocab.itos, "args": {**cargs, "dual_dialect": True}},
                args.out,
            )
            mark = " *BEST (SAVED)*"
        print(
            f"Epoch {epoch}/{args.epochs} ({dt:.0f}s) | loss={running/max(1, len(loader)):.4f} "
            f"| <babel> exact={b_ex*100:.2f}% uni={b_uni*100:.2f}% "
            f"| <zitools> exact={z_ex*100:.2f}% uni={z_uni*100:.2f}%{mark}",
            flush=True,
        )


if __name__ == "__main__":
    main()
