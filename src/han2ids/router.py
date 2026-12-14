"""Lightweight domain/style router operating on frozen ViT encoder features.

Classifies an encoded glyph representation (CLS + mean-pooled patch tokens) into
named domains (e.g. ``print-mincho``, ``print-style``, ``historical``) with near-zero
latency overhead (~0.1 ms/batch, ~100K parameters).
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn


DOMAINS = ("print-mincho", "print-style", "historical")


class DomainRouter(nn.Module):
    """Two-layer MLP classifier on concatenated [CLS, mean-patch] encoder features."""

    def __init__(self, d_model: int = 384, hidden: int = 128, domains: tuple[str, ...] = DOMAINS):
        super().__init__()
        self.d_model = d_model
        self.hidden = hidden
        self.domains = tuple(domains)
        self.net = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Linear(d_model * 2, hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, len(self.domains)),
        )

    @staticmethod
    def pool(memory: torch.Tensor) -> torch.Tensor:
        """Concatenate token 0 (CLS) with mean over remaining spatial tokens."""
        cls = memory[:, 0]
        spatial = memory[:, 1:].mean(dim=1) if memory.size(1) > 1 else cls
        return torch.cat([cls, spatial], dim=-1)

    def forward(self, memory: torch.Tensor) -> torch.Tensor:
        return self.net(self.pool(memory))

    @torch.no_grad()
    def predict(self, memory: torch.Tensor) -> tuple[list[str], torch.Tensor]:
        was_training = self.training
        self.eval()
        try:
            probs = torch.softmax(self.forward(memory).float(), dim=-1)
        finally:
            if was_training:
                self.train()
        conf, idx = probs.max(dim=-1)
        return [self.domains[i] for i in idx.tolist()], conf

    def save(self, path: str | Path, meta: dict | None = None) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "format": "han2ids-router-v1",
                "d_model": self.d_model,
                "hidden": self.hidden,
                "domains": list(self.domains),
                "state": self.state_dict(),
                "meta": meta or {},
            },
            out,
        )

    @classmethod
    def load(cls, path: str | Path, device: str | torch.device = "cpu") -> "DomainRouter":
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        router = cls(
            d_model=payload["d_model"],
            hidden=payload["hidden"],
            domains=tuple(payload["domains"]),
        )
        router.load_state_dict(payload["state"])
        return router.to(device).eval()
