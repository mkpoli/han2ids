"""v0.6: continue v0.5 with expanded multi-style composed glyphs, real historical crops,
rare-component oversampling, and stroke/noise augmentation.

All character splits follow the deterministic SHA-256 character split (`test` < 50,
`val` < 100, `train` >= 100 mod 1000) so no validation or test character or unified
label enters training. Extra composed shards (`--extra-dir`) and real crop datasets
(`--historical-dir`) are loaded generically and filtered against the held-out set.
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
from han2ids.status import gold
from han2ids.tokenizer import BOS, EOS, PAD, Vocabulary, split as tok_split

SIZE = 224
FACES = {
    "noto": [("/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc", 0)],
    "ipamj": [("cache/fonts/ipamj/ipamjm.ttf", 0)],
    "jigmo": [
        ("cache/fonts/jigmo/Jigmo.ttf", 0),
        ("cache/fonts/jigmo/Jigmo2.ttf", 0),
        ("cache/fonts/jigmo/Jigmo3.ttf", 0),
    ],
}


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


def corrupt_image(img: Image.Image, rng: random.Random) -> Image.Image:
    """Mild typographic and scan-like augmentation (stroke weight, blur, rotation, noise)."""
    choice = rng.random()
    if choice < 0.25:
        img = img.filter(ImageFilter.MinFilter(3))  # bolder strokes
    elif choice < 0.45:
        img = img.filter(ImageFilter.MaxFilter(3))  # thinner strokes
    elif choice < 0.70:
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.4, 1.1)))
    if rng.random() < 0.5:
        angle = rng.uniform(-3.0, 3.0)
        img = img.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=255)
    arr = np.asarray(img, dtype=np.float32)
    if rng.random() < 0.4:
        # Slight contrast / paper tone shift
        alpha = rng.uniform(0.85, 1.05)
        beta = rng.uniform(-12.0, 8.0)
        arr = np.clip(arr * alpha + beta, 0, 255)
    if rng.random() < 0.35:
        noise = np.random.default_rng(rng.randrange(1 << 30)).normal(0.0, rng.uniform(2.0, 7.0), arr.shape)
        arr = np.clip(arr + noise, 0, 255)
    return Image.fromarray(arr.astype(np.uint8), mode="L")


class FontRenderer:
    def __init__(self, fonts_root: Path):
        self.fonts_root = fonts_root
        self.fonts = None

    def _load(self):
        self.fonts = {}
        for name, files in FACES.items():
            entries = []
            for file, index in files:
                path = file if file.startswith("/") else str(self.fonts_root / file)
                entries.append((
                    ImageFont.truetype(path, 180, index=index),
                    set(TTFont(path, fontNumber=index).getBestCmap()),
                ))
            self.fonts[name] = entries

    def render(self, face: str, char: str, padding: int = 12, shift: tuple[int, int] = (0, 0)) -> Image.Image | None:
        if self.fonts is None:
            self._load()
        for font, cmap in self.fonts[face]:
            if ord(char[0]) in cmap:
                canvas = Image.new("L", (256, 256), 255)
                ImageDraw.Draw(canvas).text((128, 196), char, font=font, fill=0, anchor="ms")
                arr = np.asarray(canvas)
                ys, xs = np.nonzero(arr < 250)
                if ys.size == 0:
                    return None
                part = canvas.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
                inner = max(1, SIZE - 2 * padding)
                scale = inner / max(part.size)
                part = part.resize(
                    (max(1, round(part.width * scale)), max(1, round(part.height * scale))),
                    Image.Resampling.BILINEAR,
                )
                out = Image.new("L", (SIZE, SIZE), 255)
                out.paste(part, ((SIZE - part.width) // 2 + shift[0], (SIZE - part.height) // 2 + shift[1]))
                return out
        return None


class ExpandedDataset(Dataset):
    """Combines font renders, pre-rendered composed shards, and real historical crops."""

    def __init__(
        self,
        font_items: list[tuple[str, str, str]],  # (char, face, ids)
        composed_shards: list[tuple[Path, list[str]]],  # (npy_path, [ids, ...])
        hist_items: list[tuple[Path, str]],  # (png_path, ids)
        vocab: Vocabulary,
        fonts_root: Path,
        corrupt_prob: float = 0.25,
        seed: int = 42,
    ):
        self.font_items = font_items
        self.composed_shards = composed_shards
        self.hist_items = hist_items
        self.vocab = vocab
        self.renderer = FontRenderer(fonts_root)
        self.corrupt_prob = corrupt_prob
        self.seed = seed
        self.epoch = 0
        self._mmaps = None

        # Flat index: ('font', i) | ('comp', shard_idx, row_idx) | ('hist', i)
        self.index: list[tuple] = [("font", i) for i in range(len(font_items))]
        for s_idx, (_, rows) in enumerate(composed_shards):
            for r_idx, ids in rows:
                self.index.append(("comp", s_idx, r_idx, ids))
        for i in range(len(hist_items)):
            self.index.append(("hist", i))

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int):
        rng = random.Random(self.seed * 1_000_003 + self.epoch * 10_000_019 + idx)
        entry = self.index[idx]
        kind = entry[0]

        if kind == "font":
            char, face, ids = self.font_items[entry[1]]
            pad = rng.randint(6, 26)
            shift = (rng.randint(-4, 4), rng.randint(-4, 4))
            img = self.renderer.render(face, char, padding=pad, shift=shift)
            if img is None:
                img = Image.new("L", (SIZE, SIZE), 255)
        elif kind == "comp":
            s_idx, r_idx, ids = entry[1], entry[2], entry[3]
            if self._mmaps is None:
                self._mmaps = [np.load(p, mmap_mode="r") for p, _ in self.composed_shards]
            arr = np.asarray(self._mmaps[s_idx][r_idx], dtype=np.uint8)
            raw_img = Image.fromarray(arr, mode="L")
            pad = rng.randint(6, 22)
            inner = max(1, SIZE - 2 * pad)
            scaled = raw_img.resize((inner, inner), Image.Resampling.LANCZOS)
            img = Image.new("L", (SIZE, SIZE), 255)
            img.paste(scaled, (pad + rng.randint(-3, 3), pad + rng.randint(-3, 3)))
        else:
            path, ids = self.hist_items[entry[1]]
            with Image.open(path) as im:
                img = im.convert("L")

        if self.corrupt_prob > 0 and rng.random() < self.corrupt_prob:
            img = corrupt_image(img, rng)

        tokens = [BOS] + [self.vocab.stoi[t] for t in tok_split(ids)] + [EOS]
        return to_tensor(np.asarray(img, dtype=np.uint8)), torch.tensor(tokens[:48], dtype=torch.long)


def collate(batch):
    width = max(len(ids) for _, ids in batch)
    x = torch.stack([item[0] for item in batch])
    y = torch.full((len(batch), width), PAD, dtype=torch.long)
    for i, (_, ids) in enumerate(batch):
        y[i, : len(ids)] = ids
    return x, y


@torch.no_grad()
def eval_dataset(model, images_list: list[np.ndarray], labels_list: list[str], vocab: Vocabulary, batch: int = 32):
    model.eval()
    exact = unified = valid = 0
    for start in range(0, len(images_list), batch):
        arr = np.stack(images_list[start : start + batch])
        x = (
            torch.from_numpy(arr.copy())
            .float()
            .div_(255.0)
            .unsqueeze(1)
            .repeat(1, 3, 1, 1)
            .sub_(0.5)
            .div_(0.5)
            .cuda()
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            tokens, _ = generate(model, x, vocab.itos)
        for pred_row, ref in zip(tokens, labels_list[start : start + batch]):
            text = vocab.decode(pred_row.tolist())
            exact += text == ref
            unified += unify(text) == unify(ref)
            valid += valid_ids(text)
    n = max(1, len(labels_list))
    return {"exact": round(exact / n, 4), "unified": round(unified / n, 4), "valid": round(valid / n, 4), "n": n}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fonts-root", type=Path, default=ROOT)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--init", type=Path, required=True)
    parser.add_argument("--extra-dir", type=Path, help="directory with *.npy + *.jsonl composed shards")
    parser.add_argument("--historical-dir", type=Path, help="directory with train/ and val/ crop datasets")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--encoder-lr", type=float, default=1.5e-5)
    parser.add_argument("--decoder-lr", type=float, default=6e-5)
    parser.add_argument("--corrupt", type=float, default=0.25)
    parser.add_argument("--composed-repeat", type=int, default=3, help="repeat factor for composed shards per epoch")
    parser.add_argument("--hist-repeat", type=int, default=1, help="repeat factor for historical crops per epoch")
    parser.add_argument("--rare-repeat", type=int, default=2, help="repeat factor for ExtB+ / rare-component train chars")
    parser.add_argument("--font-sample", type=int, default=0, help="if >0, sample this many font items per epoch")
    parser.add_argument("--val-limit", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    payload = torch.load(args.init, map_location="cpu", weights_only=False)
    itos = list(payload["itos"])
    vocab = Vocabulary(itos)
    model = GlyphIDS(len(itos), payload["args"]["encoder"], max_len=payload["args"].get("max_len", 48))
    model.load_state_dict(payload["model"])
    model.cuda()

    ids_map = base_labels(args.data_root / "IDS.TXT", args.data_root / "label-overrides.tsv")
    # Build cmaps once to know which faces cover which training chars
    face_cmaps = {}
    for name, files in FACES.items():
        cmap = set()
        for file, index in files:
            path = file if file.startswith("/") else str(args.fonts_root / file)
            cmap.update(TTFont(path, fontNumber=index).getBestCmap())
        face_cmaps[name] = cmap

    held_out = set()
    raw_train = []
    val_rows = []
    token_counts: dict[str, int] = {}

    for ch, raw_ids in ids_map.items():
        if not han(ch):
            continue
        sp = char_split(ch)
        if sp != "train":
            held_out.add(unify(raw_ids))
            if sp == "val":
                for face in ("noto", "ipamj", "jigmo"):
                    if ord(ch) in face_cmaps[face]:
                        lbl = gold(ch, face, raw_ids)
                        if all(t in vocab.stoi for t in tok_split(lbl)):
                            val_rows.append((ch, face, lbl))
            continue
        for face in ("noto", "ipamj", "jigmo"):
            if ord(ch) not in face_cmaps[face]:
                continue
            lbl = gold(ch, face, raw_ids)
            toks = tok_split(lbl)
            if not all(t in vocab.stoi for t in toks):
                continue
            raw_train.append((ch, face, lbl))
            for t in toks:
                token_counts[t] = token_counts.get(t, 0) + 1

    # Filter out any training font rows whose unified label collides with held-out val/test
    raw_train = [row for row in raw_train if unify(row[2]) not in held_out]
    # Apply rare-component / ExtB+ oversampling
    font_items = []
    for ch, face, lbl in raw_train:
        is_rare = ord(ch) >= 0x20000 or any(token_counts.get(t, 0) < 8 for t in tok_split(lbl) if t not in ARITY)
        reps = args.rare_repeat if is_rare else 1
        font_items.extend([(ch, face, lbl)] * reps)

    # Load composed shards (strictly filtered per-row against held_out and vocab)
    composed_shards: list[tuple[Path, list[tuple[int, str]]]] = []
    composed_count = 0
    if args.extra_dir and args.extra_dir.exists():
        for jpath in sorted(args.extra_dir.glob("*.jsonl")):
            npath = jpath.with_suffix(".npy")
            if not npath.exists():
                continue
            rows = [json.loads(line)["ids"] for line in jpath.read_text(encoding="utf-8").splitlines() if line.strip()]
            valid_rows = [
                (r_idx, s) for r_idx, s in enumerate(rows)
                if valid_ids(s) and unify(s) not in held_out and all(t in vocab.stoi for t in tok_split(s))
            ]
            if valid_rows:
                for _ in range(args.composed_repeat):
                    composed_shards.append((npath, valid_rows))
                composed_count += len(valid_rows)

    # Load real historical crops (train split only)
    hist_items: list[tuple[Path, str]] = []
    hist_val_imgs, hist_val_refs = [], []
    if args.historical_dir and args.historical_dir.exists():
        tdir = args.historical_dir / "train"
        if (tdir / "inputs.jsonl").exists():
            in_map = {r["sample_id"]: r["image"] for r in map(json.loads, (tdir / "inputs.jsonl").open(encoding="utf-8"))}
            for r in map(json.loads, (tdir / "references.jsonl").open(encoding="utf-8")):
                if char_split(r["char"]) != "train":
                    continue
                lbl = r["ids"]
                if not valid_ids(lbl) or unify(lbl) in held_out or not all(t in vocab.stoi for t in tok_split(lbl)):
                    continue
                p = tdir / in_map[r["sample_id"]]
                if p.exists():
                    for _ in range(args.hist_repeat):
                        hist_items.append((p, lbl))
        vdir = args.historical_dir / "val"
        if (vdir / "inputs.jsonl").exists():
            in_map = {r["sample_id"]: r["image"] for r in map(json.loads, (vdir / "inputs.jsonl").open(encoding="utf-8"))}
            for r in map(json.loads, (vdir / "references.jsonl").open(encoding="utf-8")):
                p = vdir / in_map[r["sample_id"]]
                if p.exists():
                    with Image.open(p) as im:
                        hist_val_imgs.append(np.asarray(im.convert("L"), dtype=np.uint8))
                    hist_val_refs.append(r["ids"])

    # Pre-render a fixed validation subset for fast per-epoch tracking
    rng.shuffle(val_rows)
    val_rows = val_rows[: args.val_limit]
    val_renderer = FontRenderer(args.fonts_root)
    val_imgs, val_refs = [], []
    for ch, face, lbl in val_rows:
        im = val_renderer.render(face, ch, padding=12)
        if im is not None:
            val_imgs.append(np.asarray(im, dtype=np.uint8))
            val_refs.append(lbl)

    if args.font_sample > 0 and len(font_items) > args.font_sample:
        rng.shuffle(font_items)
        font_items = font_items[: args.font_sample]

    dataset = ExpandedDataset(
        font_items=font_items,
        composed_shards=composed_shards,
        hist_items=hist_items,
        vocab=vocab,
        fonts_root=args.fonts_root,
        corrupt_prob=args.corrupt,
        seed=args.seed,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate,
        drop_last=True,
        num_workers=args.workers,
        persistent_workers=False,
        multiprocessing_context="spawn" if args.workers > 0 else None,
    )
    print(
        f"v0.6 train: font={len(font_items)} (raw={len(raw_train)}), "
        f"composed={composed_count}x{args.composed_repeat}, hist={len(hist_items)}, "
        f"total={len(dataset)} | val={len(val_imgs)}, hist_val={len(hist_val_imgs)}",
        flush=True,
    )

    enc_params = [p for n, p in model.named_parameters() if n.startswith("encoder.")]
    dec_params = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    optimizer = AdamW(
        [{"params": enc_params, "lr": args.encoder_lr}, {"params": dec_params, "lr": args.decoder_lr}],
        weight_decay=0.05,
    )
    total_steps = len(loader) * args.epochs
    warmup = max(1, total_steps // 20)
    scheduler = LambdaLR(
        optimizer,
        lambda s: (s / warmup) if s < warmup else 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, total_steps - warmup))),
    )

    args.log.parent.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    def report(epoch: int, loss: float | None = None, seconds: float | None = None) -> float:
        clean_res = eval_dataset(model, val_imgs, val_refs, vocab)
        hist_res = eval_dataset(model, hist_val_imgs, hist_val_refs, vocab) if hist_val_imgs else None
        rec = {"epoch": epoch, "loss": loss, "seconds": seconds, "val_clean": clean_res, "val_hist": hist_res}
        print(json.dumps(rec, ensure_ascii=False), flush=True)
        with args.log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return clean_res["unified"] + (0.25 * hist_res["unified"] if hist_res else 0.0)

    best = report(0)
    for epoch in range(1, args.epochs + 1):
        t0, running = time.time(), 0.0
        dataset.epoch = epoch
        model.train()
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
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running += loss.item()
            if step % 250 == 0:
                print(
                    f"epoch {epoch} step {step}/{len(loader)} loss={running/(step+1):.4f} elapsed={time.time()-t0:.0f}s",
                    flush=True,
                )
        score_val = report(epoch, round(running / max(1, len(loader)), 4), round(time.time() - t0, 1))
        state = {"model": model.state_dict(), "itos": vocab.itos, "args": payload["args"]}
        torch.save(state, args.out.with_name(f"{args.out.stem}-epoch{epoch}.pt"))
        if score_val > best:
            best = score_val
            torch.save(state, args.out)
            print(f"saved {args.out} score={best:.4f}", flush=True)


if __name__ == "__main__":
    main()
