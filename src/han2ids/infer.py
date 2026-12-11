"""Load the checkpoint and read an IDS from an image."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from .dialects import convert_dialect
from .forms import unify
from .grammar import generate, generate_beam, generate_beam_batch, generate_beam_ensemble, valid_ids
from .lora import load_adapter, set_adapter
from .model import GlyphIDS
from .router import DomainRouter
from .tokenizer import Vocabulary

SIZE = 224


def _gray(image: Image.Image) -> Image.Image:
    if image.mode in ("LA", "RGBA", "PA"):
        ground = Image.new("RGBA", image.size, (255, 255, 255, 255))
        ground.alpha_composite(image.convert("RGBA"))
        image = ground.convert("L")
    else:
        image = image.convert("L")
    array = np.asarray(image)
    # Judge paper vs ink polarity from the border pixels rather than whole-image mean,
    # so ultra-heavy Black/UltraBold glyphs (>50% dark ink) are not wrongly inverted.
    border = np.concatenate([array[0, :], array[-1, :], array[:, 0], array[:, -1]])
    if float(np.median(border)) < 127.0:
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
    def read_topk(self, image: Image.Image, k: int = 3, tta: bool = True, dialect: str = "raw") -> list[Reading]:
        choices = variants(image)
        adapter = self.route_tensors(tensor(choices[0][1]).unsqueeze(0).to(self.device))[0]
        prefix = self._prefix_for(dialect)
        set_adapter(self.model, adapter)
        try:
            if not tta or len(choices) < 2:
                readings = generate_beam(
                    self.model, tensor(choices[0][1]).unsqueeze(0).to(self.device), self.itos, k=k, prefix_token=prefix
                )
                normed = [
                    Reading(nt, float(score), choices[0][0], valid_ids(nt))
                    for text, score in readings
                    for nt in (self._normalize_output(text, dialect),)
                ]
                return self._dedup_readings(normed, k)
            # Probability-level ensemble over em-box and ink-fitted 0.08 margin view.
            em_pic = choices[0][1]
            fit_pic = choices[2][1] if len(choices) > 2 else choices[1][1]
            pairs = [
                (self.model, tensor(em_pic).unsqueeze(0).to(self.device)),
                (self.model, tensor(fit_pic).unsqueeze(0).to(self.device)),
            ]
            readings = generate_beam_ensemble(pairs, self.itos, k=k, prefix_token=prefix)[0]
            normed = [
                Reading(nt, float(score), "tta-ens", valid_ids(nt))
                for text, score in readings
                for nt in (self._normalize_output(text, dialect),)
            ]
            return self._dedup_readings(normed, k)
        finally:
            if self.loaded_adapters:
                set_adapter(self.model, None)

    @torch.no_grad()
    def read_batch_topk(
        self, images: list[Image.Image], k: int = 5, dialect: str = "raw"
    ) -> tuple[list[list[Reading]], list[str | None]]:
        """Batched em-box beam search with per-image domain routing."""
        batch = torch.stack([tensor(variants(image)[0][1]) for image in images]).to(self.device)
        chosen = self.route_tensors(batch)
        prefix = self._prefix_for(dialect)
        grouped: dict[str | None, list[int]] = {}
        for idx, adapter in enumerate(chosen):
            grouped.setdefault(adapter, []).append(idx)
        out: list[list[Reading]] = [[] for _ in range(len(images))]
        try:
            for adapter, indices in grouped.items():
                set_adapter(self.model, adapter)
                sub = batch[indices]
                beam_lists = generate_beam_batch(self.model, sub, self.itos, k=k, prefix_token=prefix)
                tag = f"em:{adapter}" if adapter else "em"
                for i, readings in zip(indices, beam_lists):
                    normed = [
                        Reading(nt, float(score), tag, valid_ids(nt))
                        for text, score in readings
                        for nt in (self._normalize_output(text, dialect),)
                    ]
                    out[i] = self._dedup_readings(normed, k)
        finally:
            if self.loaded_adapters:
                set_adapter(self.model, None)
        return out, chosen

    def read_path(self, path: str | Path, tta: bool = True, dialect: str = "raw") -> Reading:
        with Image.open(path) as image:
            return self.read(image, tta=tta, dialect=dialect)
