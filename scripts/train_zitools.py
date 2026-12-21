"""Train a zi.tools (yi-bai/ids lv1) specialized checkpoint warm-started from han2ids-v0.10.pt.

Key upgrades over the general dual-dialect checkpoint:
- Expands the vocabulary with every #(...) stroke chain and [...] parameterized operator
  present in yi-bai/ids lv1 (below Ext J), warm-starting all existing weights from v0.10.
- Trains 100% on pure yi-bai/ids lv1 targets under <zitools> across core fonts, 16 disjoint
  style faces, source-disjoint historical woodblocks, MakeMeAHanzi handwriting, and optional
  disjoint real-world crop manifests.
- 12x oversamples #(...) stroke-chain and [...] parameterized-operator training characters
  while keeping char_split == 'test' and Extension J (>= U+323B0) strictly held out.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from han2ids.forms import unify
from han2ids.grammar import valid_ids
from han2ids.model import GlyphIDS
from han2ids.onnx_cleanup import OnnxCleanup
from han2ids.synthetic import break_strokes, render_broken_medians
from han2ids.tokenizer import BOS, EOS, PAD, UNK, Vocabulary, split as tok_split

from train_v9 import (
    CORE_FACES,
    SIZE,
    STYLE_FACES,
    ZITOOLS_PREFIX,
    SharpRenderer,
    char_split,
    degrade_scan,
    fixed_noisy_degrade,
    fixed_scan_degrade,
    han,
    load_yibai_lv1,
    render_handwriting_medians,
    to_tensor,
)


def distillation_kl_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    temp: float = 1.5,
) -> torch.Tensor:
    """Token-level KL(teacher || student) over non-PAD target positions."""
    mask = targets.ne(PAD)
    if not mask.any():
        return student_logits.new_zeros(())
    s_logp = F.log_softmax(student_logits[mask].float() / temp, dim=-1)
    t_prob = F.softmax(teacher_logits[mask].float() / temp, dim=-1)
    return F.kl_div(s_logp, t_prob, reduction="batchmean") * (temp * temp)


def expand_vocab_from_yibai(base_itos: list[str], yibai_map: dict[str, str]) -> list[str]:
    """Keep all base tokens in place and append any missing #(...) or [...] tokens from lv1."""
    seen = set(base_itos)
    extra: list[str] = []
    for expr in yibai_map.values():
        for t in tok_split(expr):
            if t not in seen and (t.startswith("#(") or ("[" in t and "]" in t)):
                seen.add(t)
                extra.append(t)
    return list(base_itos) + sorted(extra)


def warm_start_expanded(model: GlyphIDS, base_sd: dict[str, torch.Tensor], old_n: int) -> None:
    """Load all matching weights from base_sd; copy first old_n rows for resized tok/head layers."""
    cur_sd = model.state_dict()
    new_sd: dict[str, torch.Tensor] = {}
    for k, v in cur_sd.items():
        if k not in base_sd:
            new_sd[k] = v
            continue
        bv = base_sd[k]
        if bv.shape == v.shape:
            new_sd[k] = bv
        elif bv.ndim == 2 and bv.shape[0] == old_n and bv.shape[1] == v.shape[1]:
            merged = v.clone()
            merged[:old_n] = bv
            # Initialize newly added syntax tokens from the mean of existing token vectors.
            mean_vec = bv[4:old_n].mean(dim=0, keepdim=True)
            merged[old_n:] = mean_vec + 0.02 * torch.randn_like(merged[old_n:])
            new_sd[k] = merged
        elif bv.ndim == 1 and bv.shape[0] == old_n:
            merged = v.clone()
            merged[:old_n] = bv
            merged[old_n:] = bv[4:old_n].mean()
            new_sd[k] = merged
        else:
            new_sd[k] = v
    model.load_state_dict(new_sd)


def _crop_tight(arr: np.ndarray) -> Image.Image | None:
    im = Image.fromarray(arr, mode="L")
    box = ImageOps.invert(im).getbbox()
    return im.crop(box) if box else None


def _compose_pair(op: str, a_img: Image.Image, b_img: Image.Image, rng: random.Random) -> np.ndarray:
    canvas = Image.new("L", (SIZE, SIZE), 255)
    lo, hi = rng.randint(8, 16), SIZE - rng.randint(8, 16)
    gap = rng.randint(2, 6)
    if op == "⿰":
        cut = rng.randint(int(SIZE * 0.36), int(SIZE * 0.56))
        boxes = [(lo, lo, cut - gap, hi), (cut + gap, lo, hi, hi)]
    elif op == "⿱":
        cut = rng.randint(int(SIZE * 0.34), int(SIZE * 0.56))
        boxes = [(lo, lo, hi, cut - gap), (lo, cut + gap, hi, hi)]
    elif op == "⿸":
        boxes = [(lo, lo, hi, hi), (int(SIZE * 0.30), int(SIZE * 0.28), hi - 4, hi - 4)]
    else:
        boxes = [(lo, lo, hi, hi), (int(SIZE * 0.30), lo + 4, hi - 4, int(SIZE * 0.74))]
    for part, (x0, y0, x1, y1) in zip((a_img, b_img), boxes):
        w, h = max(8, x1 - x0), max(8, y1 - y0)
        resized = part.resize((w, h), Image.Resampling.LANCZOS)
        region = canvas.crop((x0, y0, x0 + w, y0 + h))
        merged = Image.fromarray(np.minimum(np.asarray(region), np.asarray(resized)), mode="L")
        canvas.paste(merged, (x0, y0))
    return np.asarray(canvas, dtype=np.uint8)


def _compose_three(op: str, imgs: list[Image.Image], rng: random.Random) -> np.ndarray:
    canvas = Image.new("L", (SIZE, SIZE), 255)
    lo, hi = rng.randint(6, 14), SIZE - rng.randint(6, 14)
    gap = rng.randint(2, 5)
    span = hi - lo
    c1 = lo + int(span * rng.uniform(0.28, 0.37))
    c2 = lo + int(span * rng.uniform(0.63, 0.72))
    if op == "⿲":
        boxes = [(lo, lo, c1 - gap, hi), (c1 + gap, lo, c2 - gap, hi), (c2 + gap, lo, hi, hi)]
    else:  # ⿳
        boxes = [(lo, lo, hi, c1 - gap), (lo, c1 + gap, hi, c2 - gap), (lo, c2 + gap, hi, hi)]
    for part, (x0, y0, x1, y1) in zip(imgs, boxes):
        w, h = max(8, x1 - x0), max(8, y1 - y0)
        resized = part.resize((w, h), Image.Resampling.LANCZOS)
        region = canvas.crop((x0, y0, x0 + w, y0 + h))
        merged = Image.fromarray(np.minimum(np.asarray(region), np.asarray(resized)), mode="L")
        canvas.paste(merged, (x0, y0))
    return np.asarray(canvas, dtype=np.uint8)


REGIONAL_FACES = {
    "noto-jp": [("/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc", 0)],
    "noto-sc": [("/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc", 2)],
    "noto-tc": [("/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc", 3)],
    "noto-hk": [("/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc", 4)],
}


SYNTH_RADICALS = list("亻氵木口土艹火日月的金竹女心手讠钅石目禾米糸王虫足車馬言鳥魚門广厂宀穴尸戶皿山石田")


def build_auto_synth_recipes(
    yibai_map: dict[str, str],
    *,
    count: int,
    held_out: set[str],
    fits_vocab_fn,
    seed: int = 42,
) -> list[tuple[str, str, str, str]]:
    """Build train-only binary composition recipes pairing common radicals with #()/[...] bases."""
    bases = [
        (ch, lbl)
        for ch, lbl in yibai_map.items()
        if char_split(ch) == "train"
        and (("#(" in lbl) or ("[" in lbl))
        and fits_vocab_fn(lbl)
        and unify(lbl) not in held_out
    ]
    if not bases or count <= 0:
        return []
    rng = random.Random(seed)
    recipes: list[tuple[str, str, str, str]] = []
    seen: set[str] = set()
    ops = ("⿰", "⿰", "⿱", "⿱")
    for _ in range(count * 4):
        if len(recipes) >= count:
            break
        base_ch, base_lbl = rng.choice(bases)
        rad = rng.choice(SYNTH_RADICALS)
        op = rng.choice(ops)
        if rng.random() < 0.75:
            a, b, full = rad, base_ch, f"{op}{rad}{base_lbl}"
        else:
            a, b, full = base_ch, rad, f"{op}{base_lbl}{rad}"
        if full in seen or not fits_vocab_fn(full) or unify(full) in held_out:
            continue
        seen.add(full)
        recipes.append((op, a, b, full))
    return recipes


def load_synthetic_shards(
    path: Path,
    *,
    held_out: set[str],
    fits_vocab_fn,
) -> list[tuple[Path, int, str]]:
    """Load pre-rendered han-compose synthetic shards (images.npy + labels.jsonl).

    Accepts either a directory containing one or more ``*.jsonl`` manifests
    (each paired with ``<stem>.npy`` or ``images.npy``) or a single ``.jsonl`` file.
    """
    manifests = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
    items: list[tuple[Path, int, str]] = []
    for mf in manifests:
        if not mf.is_file():
            continue
        npy = mf.with_suffix(".npy")
        if not npy.is_file():
            npy = mf.parent / "images.npy"
        if not npy.is_file():
            continue
        for line in mf.open(encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            lbl = (r.get("ids") or "").strip()
            row_idx = r.get("index")
            if not isinstance(row_idx, int) or row_idx < 0:
                continue
            if not lbl or not valid_ids(lbl) or not fits_vocab_fn(lbl) or unify(lbl) in held_out:
                continue
            items.append((npy, row_idx, lbl))
    return items


class ZiToolsDataset(Dataset):
    def __init__(
        self,
        font_items: list[tuple[str, str, str]],
        crop_items: list[tuple[Path, str, bool]],  # (path, ids, is_hist)
        hw_items: list[tuple[list, str]],
        synth_recipes: list[tuple[str, str, str, str]],  # (op, a, b, ids)
        vocab: Vocabulary,
        renderer: SharpRenderer,
        compose_faces: list[str],
        *,
        shard_items: list[tuple[Path, int, str]] | None = None,
        general_compose: int = 0,
        compose_leaves: list[str] | None = None,
        held_out: set[str] | None = None,
        corrupt_prob: float = 0.25,
        special_corrupt_prob: float | None = None,
        break_prob: float = 0.0,
        hw_break_prob: float = 0.0,
        crop_jitter_prob: float = 0.60,
        return_clean: bool = False,
        seed: int = 42,
    ):
        self.font_items = font_items
        self.crop_items = crop_items
        self.hw_items = hw_items
        self.synth_recipes = synth_recipes
        self.shard_items = shard_items or []
        self.vocab = vocab
        self.renderer = renderer
        self.compose_faces = compose_faces
        self.general_compose = general_compose
        self.compose_leaves = compose_leaves or []
        self.held_out = held_out or set()
        self.corrupt_prob = corrupt_prob
        self.special_corrupt_prob = corrupt_prob if special_corrupt_prob is None else special_corrupt_prob
        self.break_prob = break_prob
        self.hw_break_prob = hw_break_prob
        self.crop_jitter_prob = crop_jitter_prob
        self.return_clean = return_clean
        self.seed = seed
        self.epoch = 0
        self._shard_arrays: dict[Path, np.ndarray] = {}
        self.n_font = len(font_items)
        self.n_crop = len(crop_items)
        self.n_hw = len(hw_items)
        self.n_synth = len(synth_recipes)
        self.n_shard = len(self.shard_items)

    def __len__(self) -> int:
        return self.n_font + self.n_crop + self.n_hw + self.n_synth + self.n_shard + self.general_compose

    def _encode(self, label: str) -> torch.Tensor:
        pid = self.vocab.stoi[ZITOOLS_PREFIX]
        ids = [BOS, pid] + [self.vocab.stoi.get(t, UNK) for t in tok_split(label)] + [EOS]
        return torch.tensor(ids[:48], dtype=torch.long)

    def _pack(self, noisy_arr: np.ndarray, clean_arr: np.ndarray, lbl: str):
        if self.return_clean:
            return to_tensor(noisy_arr), to_tensor(clean_arr), self._encode(lbl)
        return to_tensor(noisy_arr), self._encode(lbl)

    def __getitem__(self, idx: int):
        rng = random.Random(self.seed + self.epoch * 1_000_003 + idx)
        if idx < self.n_font:
            ch, face, lbl = self.font_items[idx]
            fitted = rng.random() < 0.5
            pad = rng.randint(6, 20) if fitted else 12
            shift = (rng.randint(-6, 6), rng.randint(-6, 6)) if fitted else (0, 0)
            arr = self.renderer.render(face, ch, fitted=fitted, padding=pad, shift=shift)
            if arr is None:
                arr = np.full((SIZE, SIZE), 255, dtype=np.uint8)
            clean_arr = arr
            p_corrupt = self.special_corrupt_prob if (("#(" in lbl) or ("[" in lbl)) else self.corrupt_prob
            if rng.random() < p_corrupt:
                img = degrade_scan(Image.fromarray(arr, mode="L"), rng, mild=False)
                arr = np.asarray(img, dtype=np.uint8)
            if self.break_prob > 0.0 and rng.random() < self.break_prob:
                sev = rng.choice(("mild", "medium", "heavy"))
                arr = break_strokes(arr, rng, severity=sev)
            return self._pack(arr, clean_arr, lbl)

        idx -= self.n_font
        if idx < self.n_crop:
            path, lbl, is_hist = self.crop_items[idx]
            try:
                with Image.open(path) as im:
                    if im.mode in ("LA", "RGBA", "PA"):
                        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
                        bg.alpha_composite(im.convert("RGBA"))
                        g = bg.convert("L")
                    else:
                        g = im.convert("L")
                    arr0 = np.asarray(g)
                    border = np.concatenate([arr0[0, :], arr0[-1, :], arr0[:, 0], arr0[:, -1]])
                    if float(np.median(border)) < 127.0:
                        g = ImageOps.invert(g)
                    if g.size != (SIZE, SIZE):
                        g = ImageOps.pad(g, (SIZE, SIZE), method=Image.Resampling.LANCZOS, color=255)
                    clean_arr = np.asarray(g, dtype=np.uint8)
                    if rng.random() < self.crop_jitter_prob:
                        g = degrade_scan(g, rng, mild=True)
                    arr = np.asarray(g, dtype=np.uint8)
                    if self.break_prob > 0.0 and rng.random() < self.break_prob:
                        sev = rng.choice(("mild", "medium"))
                        arr = break_strokes(arr, rng, severity=sev)
            except Exception:
                arr = np.full((SIZE, SIZE), 255, dtype=np.uint8)
                clean_arr = arr
            return self._pack(arr, clean_arr, lbl)

        idx -= self.n_crop
        if idx < self.n_hw:
            medians, lbl = self.hw_items[idx]
            if self.hw_break_prob > 0.0 and rng.random() < self.hw_break_prob:
                arr = render_broken_medians(medians, rng, break_prob=1.0)
                clean_arr = arr
                if rng.random() < 0.55:
                    arr = np.asarray(degrade_scan(Image.fromarray(arr, mode="L"), rng, mild=True), dtype=np.uint8)
                return self._pack(arr, clean_arr, lbl)
            img = render_handwriting_medians(medians, rng)
            clean_arr = np.asarray(img, dtype=np.uint8)
            if rng.random() < 0.55:
                img = degrade_scan(img, rng, mild=True)
            return self._pack(np.asarray(img, dtype=np.uint8), clean_arr, lbl)

        idx -= self.n_hw
        if idx < self.n_synth:
            op, a, b, lbl = self.synth_recipes[idx]
            cands = [f for f in self.compose_faces if self.renderer.has_char(f, a) and self.renderer.has_char(f, b)]
            arr = None
            if cands:
                face = rng.choice(cands)
                ra = self.renderer.render(face, a, fitted=True, padding=8)
                rb = self.renderer.render(face, b, fitted=True, padding=8)
                if ra is not None and rb is not None:
                    ca, cb = _crop_tight(ra), _crop_tight(rb)
                    if ca is not None and cb is not None:
                        arr = _compose_pair(op, ca, cb, rng)
            if arr is None:
                arr = np.full((SIZE, SIZE), 255, dtype=np.uint8)
                clean_arr = arr
            else:
                clean_arr = arr
                p_corrupt = self.special_corrupt_prob if (("#(" in lbl) or ("[" in lbl)) else self.corrupt_prob
                if rng.random() < p_corrupt:
                    arr = np.asarray(degrade_scan(Image.fromarray(arr, mode="L"), rng, mild=False), dtype=np.uint8)
            return self._pack(arr, clean_arr, lbl)

        idx -= self.n_synth
        if idx < self.n_shard:
            npy_path, row_idx, lbl = self.shard_items[idx]
            mmap = self._shard_arrays.get(npy_path)
            if mmap is None:
                mmap = np.load(npy_path, mmap_mode="r")
                self._shard_arrays[npy_path] = mmap
            arr = np.asarray(mmap[row_idx], dtype=np.uint8).copy()
            clean_arr = arr
            if rng.random() < self.corrupt_prob:
                arr = np.asarray(degrade_scan(Image.fromarray(arr, mode="L"), rng, mild=False), dtype=np.uint8)
            if self.break_prob > 0.0 and rng.random() < self.break_prob:
                sev = rng.choice(("mild", "medium", "heavy"))
                arr = break_strokes(arr, rng, severity=sev)
            return self._pack(arr, clean_arr, lbl)

        # General online binary/ternary structural composition (v0.7-style Ext J / WS2024 boost)
        for _ in range(8):
            face = rng.choice(self.compose_faces)
            if rng.random() < 0.18:
                op = rng.choice("⿲⿳")
                parts = [rng.choice(self.compose_leaves) for _ in range(3)]
                lbl = op + "".join(parts)
                if unify(lbl) in self.held_out:
                    continue
                imgs = []
                for ch in parts:
                    r = self.renderer.render(face, ch, fitted=True, padding=6)
                    c = _crop_tight(r) if r is not None else None
                    if c is None:
                        break
                    imgs.append(c)
                if len(imgs) == 3:
                    arr = _compose_three(op, imgs, rng)
                    clean_arr = arr
                    if rng.random() < self.corrupt_prob:
                        arr = np.asarray(degrade_scan(Image.fromarray(arr, mode="L"), rng, mild=True), dtype=np.uint8)
                    return self._pack(arr, clean_arr, lbl)
            else:
                op = rng.choice("⿰⿰⿱⿱")
                a, b = rng.choice(self.compose_leaves), rng.choice(self.compose_leaves)
                lbl = f"{op}{a}{b}"
                if unify(lbl) in self.held_out:
                    continue
                ra = self.renderer.render(face, a, fitted=True, padding=8)
                rb = self.renderer.render(face, b, fitted=True, padding=8)
                if ra is not None and rb is not None:
                    ca, cb = _crop_tight(ra), _crop_tight(rb)
                    if ca is not None and cb is not None:
                        arr = _compose_pair(op, ca, cb, rng)
                        clean_arr = arr
                        if rng.random() < self.corrupt_prob:
                            arr = np.asarray(degrade_scan(Image.fromarray(arr, mode="L"), rng, mild=True), dtype=np.uint8)
                        return self._pack(arr, clean_arr, lbl)
        # Fallback to first font item if sampling failed
        ch, face, lbl = self.font_items[idx % self.n_font]
        arr = self.renderer.render(face, ch, fitted=True, padding=12)
        if arr is None:
            arr = np.full((SIZE, SIZE), 255, dtype=np.uint8)
        return self._pack(arr, arr, lbl)


def collate(batch):
    if len(batch[0]) == 3:
        xs, xcs, ys = zip(*batch)
        max_t = max(y.numel() for y in ys)
        padded = torch.full((len(ys), max_t), PAD, dtype=torch.long)
        for i, y in enumerate(ys):
            padded[i, : y.numel()] = y
        return torch.stack(xs), torch.stack(xcs), padded
    xs, ys = zip(*batch)
    max_t = max(y.numel() for y in ys)
    padded = torch.full((len(ys), max_t), PAD, dtype=torch.long)
    for i, y in enumerate(ys):
        padded[i, : y.numel()] = y
    return torch.stack(xs), padded


@torch.no_grad()
def eval_zitools(model: GlyphIDS, items: list[tuple[np.ndarray, str]], vocab: Vocabulary, batch_size: int = 64) -> tuple[float, float]:
    if not items:
        return 0.0, 0.0
    model.eval()
    pid = vocab.stoi[ZITOOLS_PREFIX]
    ex = uni = 0
    for i in range(0, len(items), batch_size):
        chunk = items[i : i + batch_size]
        x = torch.stack([to_tensor(a) for a, _ in chunk]).cuda()
        mem = model.encode(x)
        seq = torch.tensor([[BOS, pid]] * len(chunk), dtype=torch.long, device="cuda")
        done = [False] * len(chunk)
        for _ in range(24):
            logits = model.decode(mem, seq)[:, -1]
            nxt = logits.argmax(dim=-1)
            seq = torch.cat([seq, nxt.unsqueeze(1)], dim=1)
            for j, t in enumerate(nxt.tolist()):
                if t == EOS:
                    done[j] = True
            if all(done):
                break
        for j, (_, gold_lbl) in enumerate(chunk):
            toks = []
            for t in seq[j, 2:].tolist():
                if t == EOS:
                    break
                toks.append(vocab.itos[t])
            pred = "".join(toks)
            if pred == gold_lbl:
                ex += 1
            if unify(pred) == unify(gold_lbl):
                uni += 1
    n = len(items)
    return ex / n, uni / n


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--yibai", type=Path, required=True)
    p.add_argument("--fonts-root", type=Path, default=Path("."))
    p.add_argument("--historical-dir", type=Path, default=None)
    p.add_argument("--exclude-historical-sources", type=str, default="15,25,26")
    p.add_argument("--makemeahanzi", type=Path, default=None)
    p.add_argument("--extra-crops-manifest", type=Path, default=None)
    p.add_argument("--synth-recipes", type=Path, default=None)
    p.add_argument("--synthetic-shards", type=Path, default=None, help="dir or .jsonl manifest of han-compose pre-rendered synthetic shards")
    p.add_argument("--regional-pairs", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--log", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--encoder-lr", type=float, default=2e-5)
    p.add_argument("--decoder-lr", type=float, default=1.2e-4)
    p.add_argument("--special-repeat", type=int, default=12)
    p.add_argument("--crop-repeat", type=int, default=8)
    p.add_argument("--hist-repeat", type=int, default=2)
    p.add_argument("--corrupt", type=float, default=0.25)
    p.add_argument("--special-corrupt", type=float, default=None, help="override corruption probability for #()/[] items")
    p.add_argument("--break-prob", type=float, default=0.0, help="probability of ink-targeted break_strokes on fonts, crops, and shards")
    p.add_argument("--hw-break-prob", type=float, default=0.0, help="probability of partial stroke-segment dropout on MakeMeAHanzi items")
    p.add_argument("--auto-synth-recipes", type=int, default=0, help="auto-generate N train-only #()/[] binary recipes when --synth-recipes is omitted")
    p.add_argument("--save-every", type=int, default=0, help="save resumable mid-epoch checkpoint every N steps")
    p.add_argument("--resume", type=Path, default=None, help="resume model/optimizer/scheduler state from a mid-epoch checkpoint")
    p.add_argument("--cleanup-prob", type=float, default=0.0, help="probability of applying OnnxCleanup to training inputs")
    p.add_argument("--kl-weight", type=float, default=0.0, help="clean-view KL distillation weight against frozen base teacher")
    p.add_argument("--kl-temp", type=float, default=1.5)
    p.add_argument("--general-compose", type=int, default=45000)
    p.add_argument("--val-limit", type=int, default=800)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--version", type=str, default="v0.11-zitools")
    args = p.parse_args()

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)

    base_ckpt = torch.load(args.base, map_location="cpu", weights_only=False)
    base_itos: list[str] = base_ckpt["itos"]
    cargs = dict(base_ckpt["args"])

    yibai_map = load_yibai_lv1(args.yibai)
    new_itos = expand_vocab_from_yibai(base_itos, yibai_map)
    vocab = Vocabulary(new_itos)
    print(f"Vocab expanded: {len(base_itos)} -> {len(new_itos)} (+{len(new_itos)-len(base_itos)} #(...)/[...] tokens)", flush=True)

    model = GlyphIDS(len(new_itos), cargs["encoder"], max_len=cargs.get("max_len", 48))
    warm_start_expanded(model, base_ckpt["model"], len(base_itos))
    model.cuda()

    def fits_vocab(expr: str) -> bool:
        toks = tok_split(expr)
        return len(toks) <= 44 and all(t in vocab.stoi for t in toks)

    # Collect held-out unified IDS from test split so nothing leaks
    held_out = {unify(lbl) for ch, lbl in yibai_map.items() if char_split(ch) == "test"}

    all_specs = {**CORE_FACES, **REGIONAL_FACES, **STYLE_FACES}
    renderer = SharpRenderer(args.fonts_root, all_specs)
    core_faces = [f for f in CORE_FACES if f in renderer.fonts]
    style_faces = [f for f in STYLE_FACES if f in renderer.fonts]
    compose_faces = core_faces
    print(f"Loaded faces: core={len(core_faces)} style={len(style_faces)}", flush=True)

    font_items: list[tuple[str, str, str]] = []
    val_clean_rows: list[tuple[str, str, str]] = []
    val_special_rows: list[tuple[str, str, str]] = []

    for ch, lbl in yibai_map.items():
        if not fits_vocab(lbl):
            continue
        sp = char_split(ch)
        is_special = ("#(" in lbl) or ("[" in lbl)
        if sp == "test":
            continue
        if sp == "val":
            for f in core_faces:
                if renderer.has_char(f, ch):
                    if is_special:
                        val_special_rows.append((ch, f, lbl))
                    else:
                        val_clean_rows.append((ch, f, lbl))
                    break
            continue
        if unify(lbl) in held_out:
            continue
        # Core faces
        avail_core = [f for f in core_faces if renderer.has_char(f, ch)]
        avail_style = [f for f in style_faces if renderer.has_char(f, ch)]
        if is_special:
            pool = avail_core + avail_style
            if pool:
                for _ in range(args.special_repeat):
                    font_items.append((ch, rng.choice(pool), lbl))
        else:
            for f in avail_core:
                font_items.append((ch, f, lbl))
            if avail_style:
                # Sample 2 random disjoint style faces per char
                for f in rng.sample(avail_style, min(2, len(avail_style))):
                    font_items.append((ch, f, lbl))

    # Historical woodblocks relabeled to yi-bai/ids lv1 (excluding 15,25,26 and test chars)
    excluded_sources = {s.strip() for s in args.exclude_historical_sources.split(",") if s.strip()}
    crop_items: list[tuple[Path, str, bool]] = []
    val_hist: list[tuple[np.ndarray, str]] = []
    if args.historical_dir and args.historical_dir.exists():
        tdir = args.historical_dir / "train"
        if (tdir / "inputs.jsonl").exists():
            in_map = {r["sample_id"]: r["image"] for r in map(json.loads, (tdir / "inputs.jsonl").open(encoding="utf-8"))}
            for r in map(json.loads, (tdir / "references.jsonl").open(encoding="utf-8")):
                if str(r.get("font") or r.get("source") or "") in excluded_sources:
                    continue
                ch = r.get("char", "")
                if not ch or char_split(ch) != "train":
                    continue
                lbl = yibai_map.get(ch)
                if not lbl or not fits_vocab(lbl) or unify(lbl) in held_out:
                    continue
                path = tdir / in_map[r["sample_id"]]
                if path.exists():
                    for _ in range(args.hist_repeat):
                        crop_items.append((path, lbl, True))
        vdir = args.historical_dir / "val"
        if (vdir / "inputs.jsonl").exists():
            in_map = {r["sample_id"]: r["image"] for r in map(json.loads, (vdir / "inputs.jsonl").open(encoding="utf-8"))}
            for r in map(json.loads, (vdir / "references.jsonl").open(encoding="utf-8")):
                if str(r.get("font") or r.get("source") or "") in excluded_sources:
                    continue
                lbl = yibai_map.get(r.get("char", ""))
                if not lbl or not fits_vocab(lbl):
                    continue
                path = vdir / in_map[r["sample_id"]]
                if path.exists():
                    with Image.open(path) as im:
                        g = im.convert("L")
                        if g.size != (SIZE, SIZE):
                            g = ImageOps.pad(g, (SIZE, SIZE), method=Image.Resampling.BILINEAR, color=255)
                        val_hist.append((np.asarray(g, dtype=np.uint8), lbl))

    # Optional disjoint real-world cropped images manifest
    extra_crop_count = 0
    if args.extra_crops_manifest and args.extra_crops_manifest.exists():
        for line in args.extra_crops_manifest.open(encoding="utf-8"):
            r = json.loads(line)
            lbl = (r.get("ids") or "").strip()
            path = Path(r["path"])
            if not lbl or not path.exists() or not valid_ids(lbl) or not fits_vocab(lbl) or unify(lbl) in held_out:
                continue
            extra_crop_count += 1
            for _ in range(args.crop_repeat):
                crop_items.append((path, lbl, False))

    # MakeMeAHanzi handwriting relabeled to yi-bai/ids lv1
    hw_items: list[tuple[list, str]] = []
    if args.makemeahanzi and args.makemeahanzi.exists():
        for line in args.makemeahanzi.open(encoding="utf-8"):
            r = json.loads(line)
            ch = r.get("character", "")
            med = r.get("medians")
            if not ch or not med or char_split(ch) != "train":
                continue
            lbl = yibai_map.get(ch)
            if not lbl or not fits_vocab(lbl) or unify(lbl) in held_out:
                continue
            for _ in range(3):
                hw_items.append((med, lbl))

    rng.shuffle(val_clean_rows)
    val_clean = [
        (arr, lbl)
        for ch, face, lbl in val_clean_rows[: args.val_limit]
        if (arr := renderer.render(face, ch, fitted=True, padding=12)) is not None
    ]
    val_scan = [(fixed_scan_degrade(arr, args.seed + i), lbl) for i, (arr, lbl) in enumerate(val_clean)]
    val_noisy = [(fixed_noisy_degrade(arr, args.seed + 10_000 + i), lbl) for i, (arr, lbl) in enumerate(val_clean)]
    val_special = [
        (arr, lbl)
        for ch, face, lbl in val_special_rows
        if (arr := renderer.render(face, ch, fitted=True, padding=12)) is not None
    ]

    # Optional regional rule-difference pairs (SC/TC/JP/HK)
    reg_count = 0
    if args.regional_pairs and args.regional_pairs.exists():
        for line in args.regional_pairs.open(encoding="utf-8"):
            r = json.loads(line)
            ch, face, lbl = r["char"], r["face"], r["ids"]
            if face in renderer.fonts and renderer.has_char(face, ch) and fits_vocab(lbl) and unify(lbl) not in held_out:
                for _ in range(3):
                    font_items.append((ch, face, lbl))
                reg_count += 1

    # Optional compositional synth recipes (#(), [...], unencoded binary compositions)
    synth_recipes: list[tuple[str, str, str, str]] = []
    if args.synth_recipes and args.synth_recipes.exists():
        for line in args.synth_recipes.open(encoding="utf-8"):
            r = json.loads(line)
            lbl = r["ids"]
            if fits_vocab(lbl) and unify(lbl) not in held_out:
                rep = 2 if r.get("kind") == "unenc" else 1
                for _ in range(rep):
                    synth_recipes.append((r["op"], r["a"], r["b"], lbl))
    elif args.auto_synth_recipes > 0:
        synth_recipes = build_auto_synth_recipes(
            yibai_map,
            count=args.auto_synth_recipes,
            held_out=held_out,
            fits_vocab_fn=fits_vocab,
            seed=args.seed,
        )

    shard_items: list[tuple[Path, int, str]] = []
    if args.synthetic_shards and args.synthetic_shards.exists():
        shard_items = load_synthetic_shards(
            args.synthetic_shards,
            held_out=held_out,
            fits_vocab_fn=fits_vocab,
        )

    # Leaf pool for general online composition (renderable in core_faces, in vocab, single Han char)
    compose_leaves = [
        t for t in vocab.itos[4:]
        if len(t) == 1 and han(t) and any(renderer.has_char(f, t) for f in core_faces)
    ]

    ds = ZiToolsDataset(
        font_items, crop_items, hw_items, synth_recipes, vocab, renderer, compose_faces,
        shard_items=shard_items,
        general_compose=args.general_compose,
        compose_leaves=compose_leaves,
        held_out=held_out,
        corrupt_prob=args.corrupt,
        special_corrupt_prob=args.special_corrupt,
        break_prob=args.break_prob,
        hw_break_prob=args.hw_break_prob,
        return_clean=args.kl_weight > 0.0,
        seed=args.seed,
    )
    teacher: GlyphIDS | None = None
    if args.kl_weight > 0.0:
        teacher = GlyphIDS(len(new_itos), cargs["encoder"], max_len=cargs.get("max_len", 48))
        warm_start_expanded(teacher, base_ckpt["model"], len(base_itos))
        teacher.cuda().eval()
        for param in teacher.parameters():
            param.requires_grad_(False)
    cleanup_mod = OnnxCleanup().cuda().eval() if args.cleanup_prob > 0.0 else None
    print(
        f"Train total={len(ds):,} (fonts+styles+12xSpecial+reg[{reg_count}]={len(font_items):,}, crops={len(crop_items):,} [extra={extra_crop_count}], hw={len(hw_items):,}, synth={len(synth_recipes):,}, gen_compose={args.general_compose:,} [leaves={len(compose_leaves)}], corrupt={args.corrupt}) "
        f"| val_clean={len(val_clean)} val_special={len(val_special)} val_hist={len(val_hist)}",
        flush=True,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.log.parent.mkdir(parents=True, exist_ok=True)

    def evaluate_all(epoch: int, loss_val: float | None, elapsed: float) -> float:
        c_ex, c_uni = eval_zitools(model, val_clean, vocab)
        s_ex, s_uni = eval_zitools(model, val_scan, vocab)
        n_ex, n_uni = eval_zitools(model, val_noisy, vocab)
        sp_ex, sp_uni = eval_zitools(model, val_special, vocab)
        h_ex, h_uni = eval_zitools(model, val_hist, vocab) if val_hist else (0.0, 0.0)
        score = 0.22 * c_ex + 0.18 * s_ex + 0.20 * n_ex + 0.20 * sp_ex + 0.20 * h_ex
        rec = {
            "epoch": epoch,
            "loss": round(loss_val, 4) if loss_val is not None else None,
            "elapsed_s": round(elapsed, 1),
            "zi_clean_ex": round(c_ex, 4),
            "zi_scan_ex": round(s_ex, 4),
            "zi_noisy_ex": round(n_ex, 4),
            "zi_special_ex": round(sp_ex, 4),
            "zi_hist_ex": round(h_ex, 4),
            "score": round(score, 4),
        }
        with args.log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(
            f"Epoch {epoch}/{args.epochs} ({elapsed:.0f}s) | loss={loss_val or 0:.4f} "
            f"| clean={c_ex*100:.1f}% scan={s_ex*100:.1f}% noisy={n_ex*100:.1f}% special(#/[])={sp_ex*100:.1f}% hist={h_ex*100:.1f}% "
            f"| score={score*100:.2f}%",
            flush=True,
        )
        return score

    best_score = evaluate_all(0, None, 0.0)

    no_decay = lambda n, p: p.ndim < 2 or n.endswith(".bias") or "norm" in n.lower() or n in ("tok.weight", "pos.weight")
    enc_d, enc_nd, dec_d, dec_nd = [], [], [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_enc = name.startswith("encoder.")
        if no_decay(name, param):
            (enc_nd if is_enc else dec_nd).append(param)
        else:
            (enc_d if is_enc else dec_d).append(param)
    opt = AdamW([
        {"params": enc_d, "lr": args.encoder_lr, "weight_decay": 0.05},
        {"params": enc_nd, "lr": args.encoder_lr, "weight_decay": 0.0},
        {"params": dec_d, "lr": args.decoder_lr, "weight_decay": 0.05},
        {"params": dec_nd, "lr": args.decoder_lr, "weight_decay": 0.0},
    ])
    steps_per_epoch = len(ds) // args.batch_size
    total_steps = max(1, steps_per_epoch * args.epochs)
    warmup = max(150, total_steps // 15)
    sched = LambdaLR(
        opt,
        lambda s: min(1.0, (s + 1) / warmup)
        if s < warmup
        else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, total_steps - warmup))),
    )

    start_epoch = 1
    resume_step = 0
    if args.resume and args.resume.exists():
        state = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        start_epoch = int(state.get("epoch", 1))
        resume_step = int(state.get("step", 0))
        best_score = float(state.get("best_score", best_score))
        print(f"Resumed from {args.resume} at epoch={start_epoch} step={resume_step} best_score={best_score:.4f}", flush=True)

    state_path = args.out.with_name(f"{args.out.stem}-state.pt")
    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        ds.epoch = epoch
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=0, collate_fn=collate, drop_last=True)
        model.train()
        running = 0.0
        for step, batch in enumerate(loader):
            if epoch == start_epoch and step < resume_step:
                continue
            if teacher is not None:
                x, x_clean, y = batch
                x_clean = x_clean.cuda(non_blocking=True)
            else:
                x, y = batch
                x_clean = None
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            if cleanup_mod is not None:
                with torch.no_grad():
                    apply_mask = (torch.rand(x.size(0), 1, 1, 1, device=x.device) < args.cleanup_prob)
                    x = torch.where(apply_mask, cleanup_mod(x), x)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x, y[:, :-1])
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)).float(),
                    y[:, 1:].reshape(-1),
                    ignore_index=PAD,
                    label_smoothing=0.05,
                )
                if teacher is not None and x_clean is not None:
                    with torch.no_grad():
                        t_logits = teacher(x_clean, y[:, :-1])
                    loss = loss + args.kl_weight * distillation_kl_loss(
                        logits, t_logits, y[:, 1:], temp=args.kl_temp
                    )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            running += loss.item()
            if (step + 1) % 1000 == 0:
                print(f"  epoch {epoch} step {step+1}/{len(loader)} loss={running/(step+1):.4f} ({time.time()-t0:.0f}s)", flush=True)
            if args.save_every > 0 and (step + 1) % args.save_every == 0:
                tmp_state = state_path.with_suffix(".pt.tmp")
                torch.save(
                    {
                        "model": model.state_dict(),
                        "opt": opt.state_dict(),
                        "sched": sched.state_dict(),
                        "epoch": epoch,
                        "step": step + 1,
                        "best_score": best_score,
                    },
                    tmp_state,
                )
                tmp_state.replace(state_path)
        resume_step = 0

        avg_loss = running / max(1, len(loader))
        score = evaluate_all(epoch, avg_loss, time.time() - t0)
        ep_path = args.out.with_name(f"{args.out.stem}-epoch{epoch}{args.out.suffix}")
        ckpt = {"model": model.state_dict(), "itos": vocab.itos, "args": {**cargs, "dual_dialect": False, "zitools_only": True, "version": args.version}}
        torch.save(ckpt, ep_path)
        if score > best_score:
            best_score = score
            torch.save(ckpt, args.out)
            print(f"  *NEW BEST* saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
