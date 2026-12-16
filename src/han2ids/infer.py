"""Load the checkpoint and read an IDS from an image."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from .dialects import convert_dialect
from .forms import unify
from .grammar import generate, generate_beam_batch, valid_ids
from .lora import load_adapter, set_adapter
from .model import GlyphIDS
from .rerank import rerank_babelstone
from .router import DomainRouter
from .tokenizer import Vocabulary

SIZE = 224


def _gray(image: Image.Image) -> Image.Image:
    if not image.width or not image.height:
        return Image.new("L", image.size)
    bands = image.getbands()
    if "A" in bands or "a" in bands or image.info.get("transparency") is not None:
        # Pillow converts premultiplied grayscale through straight alpha first.
        if image.mode == "La":
            image = image.convert("LA")
        rgba = image.convert("RGBA")
        alpha = rgba.getchannel("A")
        image = rgba.convert("L")
        if alpha.getextrema()[0] <= 127:
            # Only invert uniformly light artwork. A white card with dark ink
            # inside a transparent margin already has the correct polarity.
            visible = np.asarray(alpha) > 127
            if visible.any() and np.asarray(image)[visible].min() > 127:
                image = ImageOps.invert(image)
        image = Image.composite(image, Image.new("L", image.size, 255), alpha)
    else:
        image = image.convert("L")
    array = np.asarray(image)
    # Even a narrow white margin identifies the paper around heavy ink.
    border = np.concatenate([array[0], array[-1], array[:, 0], array[:, -1]])
    if np.median(border) < 127:
        # A one- or two-pixel dark frame may be the outline of a tight crop.
        height, width = array.shape
        inset = min(2, (min(height, width) - 1) // 2)
        inner = array[inset:height - inset, inset:width - inset]
        ring = np.concatenate([inner[0], inner[-1], inner[:, 0], inner[:, -1]])
        if array.mean() < 127 or np.median(ring) < 127:
            image = ImageOps.invert(image)
    return image


def _fit(glyph: Image.Image, margin: float) -> Image.Image:
    inner = max(1, int(round(SIZE * (1 - 2 * margin))))
    scale = min(inner / glyph.width, inner / glyph.height)
    glyph = glyph.resize((max(1, round(glyph.width * scale)), max(1, round(glyph.height * scale))),
                         Image.Resampling.LANCZOS)
    canvas = Image.new("L", (SIZE, SIZE), 255)
    canvas.paste(glyph, ((SIZE - glyph.width) // 2, (SIZE - glyph.height) // 2))
    return canvas


def variants(image: Image.Image) -> list[tuple[str, Image.Image]]:
    """The em-box reading and three tight-crop readings."""
    base = _gray(image)
    padded = ImageOps.pad(base, (SIZE, SIZE), color=255)
    out = [("em", padded)]
    # getbbox bounds the nonzero pixels, so the ink is the nonzero class.
    ink = base.point(lambda value: 255 if value < 220 else 0)
    box = ink.getbbox()
    if box:
        glyph = base.crop(box)
        for margin in (0.03, 0.08, 0.15):
            out.append((f"fit {margin:.2f}", _fit(glyph, margin)))
    return out


def tensor(image: Image.Image) -> torch.Tensor:
    x = torch.from_numpy(np.asarray(image, dtype=np.float32) / 255)
    return x.unsqueeze(0).repeat(3, 1, 1).sub_(0.5).div_(0.5)


@dataclass
class Reading:
    ids: str
    confidence: float
    variant: str
    valid: bool

    @property
    def unified(self) -> str:
        return unify(self.ids)

    def as_dialect(self, dialect: str, *, strict: bool = False) -> str:
        return convert_dialect(self.ids, dialect, strict=strict)


class Han2IDS:
    def __init__(
        self,
        checkpoint: str | Path = "models/han2ids-v0.7.pt",
        device: str | None = None,
        *,
        router: str | Path | None = None,
        adapters: dict[str, str | Path] | None = None,
        router_threshold: float = 0.65,
    ):
        path = Path(checkpoint)
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        payload = torch.load(path, map_location="cpu", weights_only=False)
        self.itos = payload["itos"]
        self.vocab = Vocabulary(self.itos)
        self.prefix_tokens: dict[str, int] = {
            tok: self.vocab.stoi[tok]
            for tok in ("<babel>", "<zitools>")
            if tok in self.vocab.stoi
        }
        self.model = GlyphIDS(len(self.itos), payload["args"]["encoder"],
                              max_len=payload["args"].get("max_len", 48))
        self.model.load_state_dict(payload["model"])
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device).eval()
        self.router: DomainRouter | None = None
        self.loaded_adapters: set[str] = set()
        self.router_threshold = float(router_threshold)
        if router is not None:
            self.router = DomainRouter.load(router, device=self.device)
        if adapters:
            for name, adapter_path in adapters.items():
                loaded = load_adapter(self.model, adapter_path, adapter_name=name)
                self.loaded_adapters.add(loaded)
            set_adapter(self.model, None)

    @torch.no_grad()
    def route_tensors(self, batch: torch.Tensor) -> list[str | None]:
        """Select adapter name (or None for frozen base) for each tensor in a batch."""
        if self.router is None or not self.loaded_adapters:
            return [None] * batch.size(0)
        set_adapter(self.model, None)
        memory = self.model.encode(batch)
        labels, confs = self.router.predict(memory)
        chosen: list[str | None] = []
        for label, conf in zip(labels, confs.tolist()):
            if label != "print-mincho" and label in self.loaded_adapters and conf >= self.router_threshold:
                chosen.append(label)
            else:
                chosen.append(None)
        return chosen

    def _prefix_for(self, dialect: str) -> int | None:
        if dialect == "zitools" and "<zitools>" in self.prefix_tokens:
            return self.prefix_tokens["<zitools>"]
        return self.prefix_tokens.get("<babel>")

    @staticmethod
    def _normalize_output(text: str, dialect: str) -> str:
        return text if dialect == "raw" else convert_dialect(text, dialect)

    @classmethod
    def _dedup_readings(cls, readings: list[Reading], k: int) -> list[Reading]:
        best_by_ids: dict[str, Reading] = {}
        for item in readings:
            prev = best_by_ids.get(item.ids)
            if prev is None or (item.valid, item.confidence) > (prev.valid, prev.confidence):
                best_by_ids[item.ids] = item
        return sorted(best_by_ids.values(), key=lambda r: (r.valid, r.confidence), reverse=True)[:k]

    @torch.no_grad()
    def read(self, image: Image.Image, tta: bool = True, dialect: str = "raw") -> Reading:
        choices = variants(image) if tta else variants(image)[:1]
        adapter = self.route_tensors(tensor(choices[0][1]).unsqueeze(0).to(self.device))[0]
        prefix = self._prefix_for(dialect)
        set_adapter(self.model, adapter)
        try:
            readings = []
            for name, picture in choices:
                tokens, confidence = generate(
                    self.model, tensor(picture).unsqueeze(0).to(self.device), self.itos, prefix_token=prefix
                )
                text = self._normalize_output(self.vocab.decode(tokens[0].tolist()), dialect)
                readings.append(Reading(text, float(confidence[0]), name, valid_ids(text)))
        finally:
            if self.loaded_adapters:
                set_adapter(self.model, None)
        best = 0
        if not readings[0].valid:
            valid = [i for i, item in enumerate(readings) if item.valid]
            best = max(valid, key=lambda i: readings[i].confidence) if valid else 0
        else:
            valid_alts = [i for i in range(1, len(readings)) if readings[i].valid]
            if valid_alts:
                best_alt = max(valid_alts, key=lambda i: readings[i].confidence)
                if readings[best_alt].confidence > readings[0].confidence + 0.08:
                    best = best_alt
        return readings[best]

    @torch.no_grad()
    def read_topk(
        self, image: Image.Image, k: int = 3, tta: bool = True, dialect: str = "raw", *,
        merge: bool = False, babelstone_rerank: bool = False,
    ) -> list[Reading]:
        """Read one image, optionally summing probabilities of equivalent same-axis trees."""
        readings, _ = self.read_batch_topk(
            [image], k=k, dialect=dialect, tta=tta, merge=merge, babelstone_rerank=babelstone_rerank,
        )
        # Single-image variant names describe preprocessing only.
        for item in readings[0]:
            item.variant = item.variant.partition(":")[0]
        return readings[0]

    @torch.no_grad()
    def read_batch_topk(
        self, images: list[Image.Image], k: int = 5, dialect: str = "raw", *,
        tta: bool = False, merge: bool = False, babelstone_rerank: bool = False,
    ) -> tuple[list[list[Reading]], list[str | None]]:
        """Read beams with optional view averaging or BabelStone candidate ordering.

        Reranking needs the zi.tools decoder prefix but raw output spellings.
        zi.tools output normalization would collapse the alternatives we compare.
        """
        if babelstone_rerank:
            if k < 2 or dialect != "raw" or merge:
                raise ValueError("BabelStone reranking requires k >= 2, raw readings and unmerged beams")
            if "<zitools>" not in self.prefix_tokens:
                raise ValueError("BabelStone reranking requires a checkpoint with a <zitools> prefix")
        if not images:
            return [], []
        em, fitted = [], {}
        for i, image in enumerate(images):
            choices = variants(image)
            em.append(tensor(choices[0][1]))
            if tta and len(choices) > 1:
                fitted[i] = tensor(choices[2 if len(choices) > 2 else 1][1])
        batch = torch.stack(em).to(self.device)
        chosen = self.route_tensors(batch)
        prefix = self._prefix_for("zitools" if babelstone_rerank else dialect)
        grouped: dict[tuple[str | None, bool], list[int]] = {}
        for idx, adapter in enumerate(chosen):
            grouped.setdefault((adapter, idx in fitted), []).append(idx)
        out: list[list[Reading]] = [[] for _ in range(len(images))]
        try:
            for (adapter, has_fit), indices in grouped.items():
                set_adapter(self.model, adapter)
                views = [batch[indices]]
                if has_fit:
                    views.append(torch.stack([fitted[i] for i in indices]).to(self.device))
                beam_lists = generate_beam_batch(
                    self.model, views, self.itos, k=k, prefix_token=prefix, merge=merge,
                    merge_normalize=lambda text: self._normalize_output(text, dialect),
                )
                tag = "tta-ens" if has_fit else "em"
                if adapter:
                    tag += f":{adapter}"
                for i, readings in zip(indices, beam_lists):
                    normed = [
                        Reading(nt, float(score), tag, valid_ids(nt))
                        for text, score in readings
                        for nt in (text if merge else self._normalize_output(text, dialect),)
                    ]
                    ranked = self._dedup_readings(normed, k)
                    if babelstone_rerank:
                        ranked = rerank_babelstone(ranked, text=lambda item: item.ids)
                    out[i] = ranked
        finally:
            if self.loaded_adapters:
                set_adapter(self.model, None)
        return out, chosen

    def read_path(self, path: str | Path, tta: bool = True, dialect: str = "raw") -> Reading:
        with Image.open(path) as image:
            return self.read(image, tta=tta, dialect=dialect)
