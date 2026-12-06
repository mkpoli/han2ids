"""Train a lightweight DomainRouter and per-domain LoRA adapters on a frozen GlyphIDS base.

The frozen base checkpoint (e.g. han2ids-v0.5.pt) is never modified, so routing clean
printed Mincho/Song inputs to the base (adapter=None) guarantees 0.0 pp regression on
clean printed CJK, Extension J, and IRG working sets.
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
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from han2ids.forms import unify
from han2ids.grammar import generate
from han2ids.labels import base_labels
from han2ids.lora import adapter_parameters, attach_lora, save_adapter, set_adapter
from han2ids.model import GlyphIDS
from han2ids.router import DOMAINS, DomainRouter
from han2ids.status import gold
from han2ids.tokenizer import BOS, EOS, PAD, Vocabulary, split as tok_split

SIZE = 224
MINCHO_FACES = {
    "noto": [("/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc", 0)],
    "ipamj": [("cache/fonts/ipamj/ipamjm.ttf", 0)],
    "jigmo": [
        ("cache/fonts/jigmo/Jigmo.ttf", 0),
        ("cache/fonts/jigmo/Jigmo2.ttf", 0),
        ("cache/fonts/jigmo/Jigmo3.ttf", 0),
    ],
}

# Style fonts disjoint from the held-out benchmark faces
# (noto-sans, noto-sans-black, shippori-bold, dfkai-sb, kaiti, fangsong, simhei,
#  ud-kyokasho, soei-pop, maru-gothic, soei-ultrabold, soei-presence, gulim-hanja).
DEFAULT_STYLE_FACES = {
    "yahei": [("/mnt/c/Windows/Fonts/msyh.ttc", 0)],
    "yaheibold": [("/mnt/c/Windows/Fonts/msyhbd.ttc", 0)],
    "dengxian": [("/mnt/c/Windows/Fonts/Deng.ttf", 0)],
    "dengbold": [("/mnt/c/Windows/Fonts/Dengb.ttf", 0)],
    "hirakaku": [("~/.local/share/fonts/tadh-template/HiraKakuProN-W6.otf", 0)],
    "hggothice": [("/mnt/c/Windows/Fonts/HGRGE.TTC", 0)],
    "bizgothicb": [("/mnt/c/Windows/Fonts/BIZ-UDGothicB.ttc", 0)],
    "harmonybold": [("/mnt/c/Windows/Fonts/HarmonyOS_Sans_SC_Bold.ttf", 0)],
    "kyokasho": [("/mnt/c/Windows/Fonts/HGRKK.TTC", 0)],
    "gyosho": [("/mnt/c/Windows/Fonts/HGRGY.TTC", 0)],
    "seikaisho": [("/mnt/c/Windows/Fonts/HGRSKP.TTF", 0)],
    "minchob": [("/mnt/c/Windows/Fonts/HGRMB.TTC", 0)],
    "minchoe": [("/mnt/c/Windows/Fonts/HGRME.TTC", 0)],
}

# Variable fonts sampled at ultra-heavy weights (wght=800..900) so closed-counter
# display/Black fonts generalize without touching held-out benchmark faces.
HEAVY_VF_FACES = {
    "vf-sans-sc-900": ("/mnt/c/Windows/Fonts/NotoSansSC-VF.ttf", 900),
    "vf-sans-tc-850": ("/mnt/c/Windows/Fonts/NotoSansTC-VF.ttf", 850),
    "vf-serif-sc-900": ("/mnt/c/Windows/Fonts/NotoSerifSC-VF.ttf", 900),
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
    """Realistic print/book-scan, ultra-heavy stroke, and camera-crop degradations."""
    # Occasional low-resolution crop simulation (real dictionary/book scan crops)
    if rng.random() < 0.25:
        low = rng.randint(44, 112)
        img = img.resize((low, low), Image.Resampling.BILINEAR).resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    choice = rng.random()
    if choice < 0.08:
        img = img.filter(ImageFilter.MinFilter(7))  # extreme Black/POP stroke thickness
    elif choice < 0.20:
        img = img.filter(ImageFilter.MinFilter(5))  # ultra-heavy / closed-counter bold strokes
    elif choice < 0.34:
        img = img.filter(ImageFilter.MinFilter(3))
    elif choice < 0.46:
        img = img.filter(ImageFilter.MaxFilter(3))
    elif choice < 0.72:
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.4, 1.3)))
    if rng.random() < 0.5:
        img = img.rotate(rng.uniform(-4.0, 4.0), resample=Image.Resampling.BILINEAR, fillcolor=255)
    # Mild perspective quad warp (camera/book-page curvature)
    if rng.random() < 0.35:
        d = SIZE * 0.05
        quad = (
            rng.uniform(-d, d), rng.uniform(-d, d),
            rng.uniform(-d, d), SIZE + rng.uniform(-d, d),
            SIZE + rng.uniform(-d, d), SIZE + rng.uniform(-d, d),
            SIZE + rng.uniform(-d, d), rng.uniform(-d, d),
        )
        img = img.transform((SIZE, SIZE), Image.Transform.QUAD, quad, resample=Image.Resampling.BILINEAR, fillcolor=255)
    arr = np.asarray(img, dtype=np.float32)
    # Paper tone / contrast / low-contrast scan shift
    if rng.random() < 0.50:
        bg = rng.uniform(185.0, 255.0)
        ink = rng.uniform(0.0, 55.0)
        arr = ink + (arr / 255.0) * (bg - ink)
    # Occasional hard threshold / photocopy binarization
    if rng.random() < 0.20:
        thr = rng.uniform(110.0, 180.0)
        arr = np.where(arr < thr, rng.uniform(0.0, 35.0), rng.uniform(225.0, 255.0))
    if rng.random() < 0.45:
        noise = np.random.default_rng(rng.randrange(1 << 30)).normal(0.0, rng.uniform(3.0, 12.0), arr.shape)
        arr = np.clip(arr + noise, 0, 255)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="L")


class MultiFontRenderer:
    def __init__(self, fonts_root: Path, face_specs: dict[str, list[tuple]]):
        self.fonts_root = fonts_root
        self.face_specs = face_specs
        self.fonts: dict[str, list[tuple[ImageFont.FreeTypeFont, set[int]]]] = {}
        for name, files in face_specs.items():
            entries = []
            for spec in files:
                file, index = spec[0], spec[1]
                wght = spec[2] if len(spec) > 2 else None
                p = Path(file).expanduser()
                if not p.is_absolute():
                    p = self.fonts_root / file
                if not p.exists():
                    continue
                ft = ImageFont.truetype(str(p), 192, index=index)
                if wght is not None:
                    try:
                        ft.set_variation_by_axes([wght])
                    except Exception:
                        continue
                entries.append((
                    ft,
                    set(TTFont(str(p), fontNumber=index).getBestCmap()),
                ))
            if entries:
                self.fonts[name] = entries

    def available_faces(self) -> list[str]:
        return list(self.fonts.keys())

    def has_char(self, face: str, char: str) -> bool:
        cp = ord(char[0])
        return any(cp in cmap for _, cmap in self.fonts.get(face, ()))

    def render(
        self,
        face: str,
        char: str,
        *,
        padding: int = 12,
        shift: tuple[int, int] = (0, 0),
        em_box: bool = False,
    ) -> Image.Image | None:
        cp = ord(char[0])
        for font, cmap in self.fonts.get(face, ()):
            if cp not in cmap:
                continue
            canvas = Image.new("L", (256, 256), 255)
            ImageDraw.Draw(canvas).text((128, 200), char, font=font, fill=0, anchor="ms")
            if em_box:
                return canvas.resize((SIZE, SIZE), Image.Resampling.LANCZOS)
            arr = np.asarray(canvas)
            ys, xs = np.nonzero(arr < 250)
            if ys.size == 0:
                return None
            part = canvas.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
            inner = max(1, SIZE - 2 * padding)
            scale = inner / max(part.size)
            part = part.resize(
                (max(1, round(part.width * scale)), max(1, round(part.height * scale))),
                Image.Resampling.LANCZOS,
            )
            out = Image.new("L", (SIZE, SIZE), 255)
            out.paste(part, ((SIZE - part.width) // 2 + shift[0], (SIZE - part.height) // 2 + shift[1]))
            return out
        return None


def load_base(checkpoint: Path, device: torch.device):
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    itos = ckpt["itos"]
    vocab = Vocabulary(itos)
    cargs = ckpt.get("args", {})
    model = GlyphIDS(
        len(itos),
        cargs.get("encoder", "vit_small_patch16_224.augreg_in21k_ft_in1k"),
        d_model=cargs.get("d_model", 384),
        layers=cargs.get("layers", 4),
        heads=cargs.get("heads", 6),
        max_len=cargs.get("max_len", 48),
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return ckpt, vocab, model


def load_historical_split(
    hist_dir: Path,
    split: str,
    vocab: Vocabulary,
    held_out: set[str] | None = None,
    exclude_sources: set[str] | None = None,
) -> list[tuple[Path, str]]:
    sdir = hist_dir / split
    if not sdir.exists():
        return []
    inp_map = {
        json.loads(line)["sample_id"]: json.loads(line)
        for line in (sdir / "inputs.jsonl").read_text().splitlines()
        if line.strip()
    }
    items: list[tuple[Path, str]] = []
    for line in (sdir / "references.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        ref = json.loads(line)
        if exclude_sources and ref.get("font") in exclude_sources:
            continue
        ids = ref["ids"]
        if held_out and (ref["char"] in held_out or unify(ids) in held_out):
            continue
        if any(t not in vocab.stoi for t in tok_split(ids)):
            continue
        img_path = sdir / inp_map[ref["sample_id"]]["image"]
        if img_path.exists():
            items.append((img_path, ids))
    return items


def load_composed_shards(
    extra_dir: Path | None,
    vocab: Vocabulary,
    held_out: set[str],
) -> list[tuple[Path, list[tuple[int, str]]]]:
    if not extra_dir or not extra_dir.exists():
        return []
    shards: list[tuple[Path, list[tuple[int, str]]]] = []
    for npy in sorted(extra_dir.glob("*.npy")):
        meta = npy.with_suffix(".jsonl")
        if not meta.exists():
            continue
        kept: list[tuple[int, str]] = []
        for idx, line in enumerate(meta.read_text().splitlines()):
            if not line.strip():
                continue
            row = json.loads(line)
            ids = row["ids"]
            if unify(ids) in held_out:
                continue
            if any(t not in vocab.stoi for t in tok_split(ids)):
                continue
            kept.append((idx, ids))
        if kept:
            shards.append((npy, kept))
    return shards


def load_img_224(path: Path) -> Image.Image:
    im = Image.open(path).convert("L")
    if im.size != (SIZE, SIZE):
        im = im.resize((SIZE, SIZE), Image.Resampling.LANCZOS)
    return im


def render_handwriting_medians(medians: list, rng: random.Random) -> Image.Image:
    """Render stroke-median polylines with ballpoint, felt-tip, or thick brush strokes."""
    bg_val = rng.randint(235, 255)
    canvas = Image.new("L", (256, 256), bg_val)
    draw = ImageDraw.Draw(canvas)
    base_w = rng.randint(4, 16)
    vary = base_w >= 9
    jitter = rng.uniform(0.8, 3.0)
    scale = rng.uniform(195.0, 220.0)
    ox = (256.0 - scale) / 2.0 + rng.uniform(-6.0, 6.0)
    oy = (256.0 - scale) / 2.0 + rng.uniform(-6.0, 6.0)
    for stroke in medians:
        if len(stroke) < 2:
            continue
        pts = [
            (
                (x / 1024.0) * scale + ox + rng.uniform(-jitter, jitter),
                ((900.0 - y) / 1024.0) * scale + oy + rng.uniform(-jitter, jitter),
            )
            for x, y in stroke
        ]
        ink = rng.randint(0, 45)
        for i in range(len(pts) - 1):
            w = max(3, base_w + (rng.randint(-2, 2) if vary else 0))
            draw.line([pts[i], pts[i + 1]], fill=ink, width=w, joint="curve")
            r = w / 2.0
            draw.ellipse([pts[i][0] - r, pts[i][1] - r, pts[i][0] + r, pts[i][1] + r], fill=ink)
        r = base_w / 2.0
        draw.ellipse([pts[-1][0] - r, pts[-1][1] - r, pts[-1][0] + r, pts[-1][1] + r], fill=ink)
    canvas = canvas.rotate(rng.uniform(-4.5, 4.5), resample=Image.Resampling.BILINEAR, fillcolor=bg_val)
    if rng.random() < 0.7:
        canvas = canvas.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 0.8)))
    return canvas.resize((SIZE, SIZE), Image.Resampling.LANCZOS)


def load_handwriting_medians(
    graphics_path: Path | None,
    labels: dict[str, str],
    allowed_chars: set[str],
) -> list[tuple[list, str]]:
    if not graphics_path or not graphics_path.exists():
        return []
    out: list[tuple[list, str]] = []
    for line in graphics_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        ch = rec.get("character", "")
        if ch in allowed_chars and ch in labels and rec.get("medians"):
            out.append((rec["medians"], labels[ch]))
    return out


class AdapterDataset(Dataset):
    """Unified dataset of (font renders, composed shards, historical crops, handwriting medians)."""

    def __init__(
        self,
        font_items: list[tuple[str, str, str]],
        composed_shards: list[tuple[Path, list[tuple[int, str]]]],
        hist_items: list[tuple[Path, str]],
        renderer: MultiFontRenderer,
        vocab: Vocabulary,
        *,
        hw_items: list[tuple[list, str]] | None = None,
        corrupt_prob: float = 0.20,
        seed: int = 42,
    ):
        self.font_items = font_items
        self.composed_shards = composed_shards
        self.hist_items = hist_items
        self.hw_items = hw_items or []
        self.renderer = renderer
        self.vocab = vocab
        self.prefix_id: int | None = vocab.stoi.get("<babel>")
        self.corrupt_prob = corrupt_prob
        self.seed = seed
        self.epoch = 0
        self._mmaps = [np.load(npy, mmap_mode="r") for npy, _ in composed_shards]
        self.index: list[tuple] = []
        for i in range(len(font_items)):
            self.index.append(("font", i))
        for si, (_, rows) in enumerate(composed_shards):
            for ri in range(len(rows)):
                self.index.append(("comp", si, ri))
        for i in range(len(hist_items)):
            self.index.append(("hist", i))
        for i in range(len(self.hw_items)):
            self.index.append(("hw", i))

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        rng = random.Random((self.epoch + 1) * 1_000_003 + idx * 97 + self.seed)
        entry = self.index[idx]
        if entry[0] == "font":
            char, face, ids = self.font_items[entry[1]]
            em_box = rng.random() < 0.35
            pad = rng.randint(8, 22)
            shift = (rng.randint(-6, 6), rng.randint(-6, 6))
            img = self.renderer.render(face, char, padding=pad, shift=shift, em_box=em_box)
            if img is None:
                img = Image.new("L", (SIZE, SIZE), 255)
            elif rng.random() < self.corrupt_prob:
                img = corrupt_image(img, rng)
        elif entry[0] == "comp":
            si, ri = entry[1], entry[2]
            row_idx, ids = self.composed_shards[si][1][ri]
            img = Image.fromarray(np.asarray(self._mmaps[si][row_idx]), mode="L")
            if img.size != (SIZE, SIZE):
                img = img.resize((SIZE, SIZE), Image.Resampling.LANCZOS)
            if rng.random() < self.corrupt_prob:
                img = corrupt_image(img, rng)
        elif entry[0] == "hw":
            medians, ids = self.hw_items[entry[1]]
            img = render_handwriting_medians(medians, rng)
            if rng.random() < 0.25:
                img = corrupt_image(img, rng)
        else:
            path, ids = self.hist_items[entry[1]]
            img = load_img_224(path)
            if rng.random() < self.corrupt_prob:
                img = corrupt_image(img, rng)
        tokens = self.vocab.encode(ids)
        if self.prefix_id is not None:
            tokens = [tokens[0], self.prefix_id, *tokens[1:]][:48]
        return to_tensor(np.asarray(img, dtype=np.uint8)), torch.tensor(tokens, dtype=torch.long)


def collate(batch):
    imgs = torch.stack([b[0] for b in batch])
    max_t = max(b[1].numel() for b in batch)
    toks = torch.full((len(batch), max_t), PAD, dtype=torch.long)
    for i, (_, t) in enumerate(batch):
        toks[i, : t.numel()] = t
    return imgs, toks


@torch.no_grad()
def evaluate_images(
    model: GlyphIDS,
    vocab: Vocabulary,
    items: list[tuple[Image.Image, str]],
    device: torch.device,
    batch_size: int = 32,
) -> tuple[float, float]:
    model.eval()
    prefix_id = vocab.stoi.get("<babel>")
    exact = 0
    uni = 0
    for i in range(0, len(items), batch_size):
        chunk = items[i : i + batch_size]
        imgs = torch.stack([to_tensor(np.asarray(im, dtype=np.uint8)) for im, _ in chunk]).to(device)
        tokens, _ = generate(model, imgs, vocab.itos, prefix_token=prefix_id)
        preds = [vocab.decode(row.tolist()) for row in tokens]
        for pred, (_, truth) in zip(preds, chunk):
            if pred == truth:
                exact += 1
            if unify(pred) == unify(truth):
                uni += 1
    n = max(1, len(items))
    return exact / n, uni / n


def train_router_stage(
    model: GlyphIDS,
    mincho_renderer: MultiFontRenderer,
    style_renderer: MultiFontRenderer,
    train_chars: list[str],
    val_chars: list[str],
    composed_shards: list[tuple[Path, list[tuple[int, str]]]],
    hist_train: list[tuple[Path, str]],
    hist_val: list[tuple[Path, str]],
    out_path: Path,
    device: torch.device,
    hw_train: list[tuple[list, str]] | None = None,
    hw_val: list[tuple[list, str]] | None = None,
    seed: int = 42,
) -> None:
    print("\n=== Stage: DomainRouter ===")
    rng = random.Random(seed)
    set_adapter(model, None)
    model.eval()

    def build_samples(
        chars: list[str],
        hist_items: list[tuple[Path, str]],
        hw_items: list[tuple[list, str]],
        per_domain: int,
        is_val: bool,
    ):
        imgs_by_label: list[tuple[Image.Image, int]] = []
        # 0: print-mincho
        m_faces = mincho_renderer.available_faces()
        c_pool = list(chars)
        rng.shuffle(c_pool)
        count = 0
        for ch in c_pool:
            if count >= per_domain:
                break
            face = rng.choice(m_faces)
            im = mincho_renderer.render(face, ch, padding=rng.randint(10, 18), em_box=(rng.random() < 0.45))
            if im is not None:
                imgs_by_label.append((im, 0))
                count += 1
        # 1: print-style (includes composed shards + stroke handwriting so they route away from historical)
        s_faces = style_renderer.available_faces()
        count = 0
        if hw_items:
            hw_quota = min(len(hw_items), per_domain // 5)
            for medians, _ in rng.sample(hw_items, hw_quota):
                imgs_by_label.append((render_handwriting_medians(medians, rng), 1))
                count += 1
        # Include composed shards in train (or 25% of print-style)
        if not is_val and composed_shards:
            mmaps = [np.load(npy, mmap_mode="r") for npy, _ in composed_shards]
            comp_quota = per_domain // 3
            for _ in range(comp_quota):
                si = rng.randrange(len(composed_shards))
                row_idx, _ = rng.choice(composed_shards[si][1])
                im = Image.fromarray(np.asarray(mmaps[si][row_idx]), mode="L")
                if im.size != (SIZE, SIZE):
                    im = im.resize((SIZE, SIZE), Image.Resampling.LANCZOS)
                imgs_by_label.append((im, 1))
                count += 1
        rng.shuffle(c_pool)
        for ch in c_pool:
            if count >= per_domain:
                break
            # Include 25% degraded Mincho book-scan renders in print-style so noisy printed
            # book crops route to print-style rather than ancient brush historical.
            if rng.random() < 0.25:
                face = rng.choice(m_faces)
                im = mincho_renderer.render(face, ch, padding=rng.randint(8, 20), em_box=(rng.random() < 0.35))
                if im is not None:
                    im = corrupt_image(im, rng)
            else:
                face = rng.choice(s_faces)
                im = style_renderer.render(face, ch, padding=rng.randint(10, 18), em_box=(rng.random() < 0.35))
                if im is not None and rng.random() < 0.25:
                    im = corrupt_image(im, rng)
            if im is not None:
                imgs_by_label.append((im, 1))
                count += 1
        # 2: historical
        h_pool = list(hist_items)
        rng.shuffle(h_pool)
        for path, _ in h_pool[:per_domain]:
            imgs_by_label.append((load_img_224(path), 2))
        rng.shuffle(imgs_by_label)
        return imgs_by_label

    tr_samples = build_samples(train_chars, hist_train, hw_train or [], per_domain=2400, is_val=False)
    va_samples = build_samples(val_chars, hist_val, hw_val or [], per_domain=400, is_val=True)
    print(f"Router samples: train={len(tr_samples)}, val={len(va_samples)}")

    @torch.no_grad()
    def extract(samples: list[tuple[Image.Image, int]], batch_size: int = 64):
        feats, labels = [], []
        for i in range(0, len(samples), batch_size):
            chunk = samples[i : i + batch_size]
            x = torch.stack([to_tensor(np.asarray(im, dtype=np.uint8)) for im, _ in chunk]).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                mem = model.encode(x)
            feats.append(DomainRouter.pool(mem.float()).cpu())
            labels.extend(y for _, y in chunk)
        return torch.cat(feats, dim=0), torch.tensor(labels, dtype=torch.long)

    t0 = time.time()
    x_tr, y_tr = extract(tr_samples)
    x_va, y_va = extract(va_samples)
    print(f"Extracted frozen encoder features in {time.time() - t0:.1f}s")

    d_model = x_tr.shape[1] // 2
    router = DomainRouter(d_model=d_model, hidden=128, domains=DOMAINS).to(device)
    opt = AdamW(router.parameters(), lr=2e-3, weight_decay=1e-2)
    x_tr_d, y_tr_d = x_tr.to(device), y_tr.to(device)
    x_va_d, y_va_d = x_va.to(device), y_va.to(device)

    best_acc = -1.0
    best_state = None
    for epoch in range(1, 31):
        router.train()
        perm = torch.randperm(len(x_tr_d), device=device)
        for i in range(0, len(x_tr_d), 128):
            idx = perm[i : i + 128]
            logits = router.net(x_tr_d[idx])
            loss = F.cross_entropy(logits, y_tr_d[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        router.eval()
        with torch.no_grad():
            preds = router.net(x_va_d).argmax(dim=-1)
            acc = (preds == y_va_d).float().mean().item()
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.detach().cpu().clone() for k, v in router.state_dict().items()}
    router.load_state_dict(best_state)
    router.eval()
    with torch.no_grad():
        preds = router.net(x_va_d).argmax(dim=-1).cpu()
    cm = [[0] * 3 for _ in range(3)]
    for t, p in zip(y_va.tolist(), preds.tolist()):
        cm[t][p] += 1
    print(f"Router best val accuracy: {best_acc * 100:.2f}%")
    for i, name in enumerate(DOMAINS):
        print(f"  true={name:13s} -> {dict(zip(DOMAINS, cm[i]))}")
    router.save(out_path, meta={"val_acc": best_acc, "domains": list(DOMAINS)})
    print(f"Saved router to {out_path}")


def train_lora_stage(
    adapter_name: str,
    checkpoint: Path,
    train_ds: AdapterDataset,
    val_items: list[tuple[Image.Image, str]],
    out_path: Path,
    device: torch.device,
    *,
    rank: int = 16,
    alpha: float = 16.0,
    epochs: int = 10,
    batch_size: int = 32,
    lr: float = 5e-4,
) -> None:
    print(f"\n=== Stage: LoRA '{adapter_name}' (train={len(train_ds)}, val={len(val_items)}) ===")
    _, vocab, model = load_base(checkpoint, device)
    attached = attach_lora(model, adapter_name, rank=rank, alpha=alpha, scope="all")
    params = adapter_parameters(model, adapter_name)
    n_params = sum(p.numel() for p in params)
    print(f"Attached LoRA '{adapter_name}' to {len(attached)} layers ({n_params:,} trainable params)")

    base_exact, base_uni = evaluate_images(model, vocab, val_items, device)
    print(f"Epoch 0 (base): val_exact={base_exact * 100:.2f}% | val_unified={base_uni * 100:.2f}%")

    opt = AdamW(params, lr=lr, weight_decay=0.01)
    total_steps = max(1, epochs * math.ceil(len(train_ds) / batch_size))
    warmup = max(20, total_steps // 12)
    sched = LambdaLR(
        opt,
        lambda s: min(1.0, (s + 1) / warmup)
        if s < warmup
        else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, total_steps - warmup))),
    )

    best_uni = base_uni
    best_epoch = 0
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_ds.epoch = epoch
        loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, collate_fn=collate)
        model.train()
        total_loss = 0.0
        steps = 0
        for imgs, toks in loader:
            imgs, toks = imgs.to(device), toks.to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(imgs, toks[:, :-1])
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    toks[:, 1:].reshape(-1),
                    ignore_index=PAD,
                    label_smoothing=0.05,
                )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            total_loss += loss.item()
            steps += 1
        val_exact, val_uni = evaluate_images(model, vocab, val_items, device)
        dt = time.time() - t0
        mark = ""
        if val_uni > best_uni:
            best_uni = val_uni
            best_epoch = epoch
            save_adapter(
                model,
                adapter_name,
                out_path,
                meta={"epoch": epoch, "val_exact": val_exact, "val_unified": val_uni, "rank": rank, "alpha": alpha},
            )
            mark = " *BEST*"
        print(
            f"Epoch {epoch:2d}/{epochs} ({dt:4.1f}s) | loss={total_loss / max(1, steps):.4f} "
            f"| val_exact={val_exact * 100:.2f}% | val_unified={val_uni * 100:.2f}%{mark}"
        )
    print(f"Finished '{adapter_name}': best epoch={best_epoch}, best val_unified={best_uni * 100:.2f}% -> {out_path}")


def main() -> None:
    p = argparse.ArgumentParser(description="Train DomainRouter and per-domain LoRA adapters on frozen base.")
    p.add_argument("--base", type=Path, required=True, help="Frozen base checkpoint (e.g. han2ids-v0.5.pt)")
    p.add_argument("--data-root", type=Path, default=ROOT / "data", help="Directory containing IDS.TXT and label-overrides.tsv")
    p.add_argument("--fonts-root", type=Path, required=True, help="Directory containing cache/fonts/...")
    p.add_argument("--extra-dir", type=Path, default=None, help="Directory of composed .npy/.jsonl shards")
    p.add_argument("--historical-dir", type=Path, default=None, help="Directory of historical train/val splits")
    p.add_argument("--handwriting-graphics", type=Path, default=None, help="MakeMeAHanzi graphics.txt for stroke handwriting")
    p.add_argument("--exclude-hist-sources", default="15,25,26", help="Comma-separated historical sources held out")
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory for router.pt and adapter-*.pt")
    p.add_argument("--stage", choices=["all", "router", "historical", "print-style"], default="all")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--hist-epochs", type=int, default=12)
    p.add_argument("--style-epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--cuda-memory-fraction", type=float, default=None)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda" and args.cuda_memory_fraction:
        torch.cuda.set_per_process_memory_fraction(args.cuda_memory_fraction)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    _, vocab, model = load_base(args.base, device)

    ids_map = base_labels(args.data_root / "IDS.TXT", args.data_root / "label-overrides.tsv")
    labels = {c: ids for c, ids in ids_map.items() if han(c) and all(t in vocab.stoi for t in tok_split(ids))}
    train_chars = [c for c in labels if char_split(c) == "train"]
    val_chars = [c for c in labels if char_split(c) == "val"]
    test_chars = [c for c in labels if char_split(c) == "test"]
    held_out = {unify(labels[c]) for c in val_chars + test_chars} | set(val_chars) | set(test_chars)
    # Exclude train chars whose unified label collides with held-out val/test
    train_chars = [c for c in train_chars if unify(labels[c]) not in held_out]
    print(f"Labels: train={len(train_chars)}, val={len(val_chars)}, test={len(test_chars)}")

    all_style_specs = {
        **DEFAULT_STYLE_FACES,
        **{k: [(path, 0, wght)] for k, (path, wght) in HEAVY_VF_FACES.items()},
    }
    mincho_renderer = MultiFontRenderer(args.fonts_root, MINCHO_FACES)
    style_renderer = MultiFontRenderer(args.fonts_root, all_style_specs)
    print(f"Mincho faces: {mincho_renderer.available_faces()}")
    print(f"Style faces:  {style_renderer.available_faces()}")

    exclude_sources = {s.strip() for s in args.exclude_hist_sources.split(",") if s.strip()}
    composed_shards = load_composed_shards(args.extra_dir, vocab, held_out)
    hist_train = load_historical_split(args.historical_dir, "train", vocab, held_out=held_out, exclude_sources=exclude_sources) if args.historical_dir else []
    hist_val = load_historical_split(args.historical_dir, "val", vocab, exclude_sources=exclude_sources) if args.historical_dir else []
    hw_train = load_handwriting_medians(args.handwriting_graphics, labels, set(train_chars))
    hw_val = load_handwriting_medians(args.handwriting_graphics, labels, set(val_chars))
    print(f"Composed shards: {len(composed_shards)} ({sum(len(r) for _, r in composed_shards)} rows)")
    print(f"Historical: train={len(hist_train)}, val={len(hist_val)} (excluded sources={sorted(exclude_sources)})")
    print(f"Handwriting medians: train={len(hw_train)}, val={len(hw_val)}")

    if args.stage in ("all", "router"):
        train_router_stage(
            model,
            mincho_renderer,
            style_renderer,
            train_chars,
            val_chars,
            composed_shards,
            hist_train,
            hist_val,
            args.out_dir / "router.pt",
            device,
            hw_train=hw_train,
            hw_val=hw_val,
            seed=args.seed,
        )

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    rng = random.Random(args.seed)
    if args.stage in ("all", "historical") and hist_train:
        # 20% clean Mincho replay so historical adapter keeps strong IDS grammar
        replay_n = max(500, len(hist_train) // 5)
        replay_chars = rng.sample(train_chars, min(replay_n, len(train_chars)))
        m_faces = mincho_renderer.available_faces()
        replay_items = [(c, rng.choice(m_faces), labels[c]) for c in replay_chars]
        ds_hist = AdapterDataset(
            font_items=replay_items,
            composed_shards=[],
            hist_items=hist_train,
            renderer=mincho_renderer,
            vocab=vocab,
            corrupt_prob=0.25,
            seed=args.seed,
        )
        val_hist_imgs = [(load_img_224(p), ids) for p, ids in hist_val[:300]]
        train_lora_stage(
            "historical",
            args.base,
            ds_hist,
            val_hist_imgs,
            args.out_dir / "adapter-historical.pt",
            device,
            rank=args.rank,
            alpha=float(args.rank),
            epochs=args.hist_epochs,
            batch_size=args.batch_size,
            lr=args.lr,
        )

    if args.stage in ("all", "print-style"):
        s_faces = style_renderer.available_faces()
        # Sample up to 3,500 chars per style face so each epoch is ~25K-30K examples (fast, diverse)
        style_font_items: list[tuple[str, str, str]] = []
        for face in s_faces:
            covered = [c for c in train_chars if style_renderer.has_char(face, c)]
            rng.shuffle(covered)
            for c in covered[:3500]:
                style_font_items.append((c, face, labels[c]))
        # 20% Mincho replay (including degraded book scans via corrupt_prob=0.35)
        m_faces = mincho_renderer.available_faces()
        combined_renderer = MultiFontRenderer(args.fonts_root, {**MINCHO_FACES, **all_style_specs})
        for c in rng.sample(train_chars, min(6000, len(train_chars))):
            style_font_items.append((c, rng.choice(m_faces), labels[c]))

        ds_style = AdapterDataset(
            font_items=style_font_items,
            composed_shards=composed_shards,
            hist_items=[],
            renderer=combined_renderer,
            vocab=vocab,
            hw_items=hw_train,
            corrupt_prob=0.35,
            seed=args.seed + 1,
        )
        # Val set: val chars rendered across style faces + handwriting val
        val_style_imgs: list[tuple[Image.Image, str]] = []
        for face in s_faces:
            covered = [c for c in val_chars if style_renderer.has_char(face, c)]
            rng.shuffle(covered)
            for c in covered[:40]:
                im = style_renderer.render(face, c)
                if im is not None:
                    val_style_imgs.append((im, labels[c]))
        for medians, ids in hw_val[:120]:
            val_style_imgs.append((render_handwriting_medians(medians, rng), ids))
        train_lora_stage(
            "print-style",
            args.base,
            ds_style,
            val_style_imgs,
            args.out_dir / "adapter-print-style.pt",
            device,
            rank=args.rank,
            alpha=float(args.rank),
            epochs=args.style_epochs,
            batch_size=args.batch_size,
            lr=args.lr,
        )


if __name__ == "__main__":
    main()
