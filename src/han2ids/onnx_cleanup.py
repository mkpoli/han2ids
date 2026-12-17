"""Differentiable, ONNX opset-17-native glyph clean-up for unpreprocessed inputs.

Runs directly inside the exported encoder graph on (B, 3, 224, 224) float32 tensors
in [-1, 1], keeping the external ONNX input/output contract unchanged.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class OnnxCleanup(nn.Module):
    """Polarity check, paper flattening, gentle contrast stretch, and connected-extent despeckle."""

    def __init__(
        self,
        size: int = 224,
        *,
        cell_size: int = 16,
        ink_cut: float = 0.64,
        min_component_px: float = 5.5,
        despeckle_passes: int = 8,
    ):
        super().__init__()
        self.size = size
        self.cell_size = cell_size
        self.ink_cut = ink_cut
        self.min_component_px = min_component_px
        self.despeckle_passes = despeckle_passes

        # Store 1D coordinate vectors (~1.8 KB instead of ~800 KB 2D buffers in ONNX).
        self.register_buffer("coords_x", torch.arange(size, dtype=torch.float32).view(1, 1, 1, size), persistent=False)
        self.register_buffer("coords_y", torch.arange(size, dtype=torch.float32).view(1, 1, size, 1), persistent=False)
        bg_fill = torch.tensor([-1.0, -(size + 1.0), -1.0, -(size + 1.0)], dtype=torch.float32).view(1, 4, 1, 1)
        self.register_buffer("bg_fill", bg_fill, persistent=False)

    def _auto_polarity(self, g: torch.Tensor) -> torch.Tensor:
        # Outer 2-pixel border mean vs global mean.
        top = g[:, :, :2, :].mean(dim=(2, 3), keepdim=True)
        bot = g[:, :, -2:, :].mean(dim=(2, 3), keepdim=True)
        left = g[:, :, :, :2].mean(dim=(2, 3), keepdim=True)
        right = g[:, :, :, -2:].mean(dim=(2, 3), keepdim=True)
        border_mean = 0.25 * (top + bot + left + right)
        global_mean = g.mean(dim=(2, 3), keepdim=True)
        invert = (border_mean < 0.5) & (global_mean < 0.65)
        return torch.where(invert, 1.0 - g, g)

    def _flatten_paper(self, g: torch.Tensor) -> torch.Tensor:
        cell = F.max_pool2d(g, kernel_size=self.cell_size, stride=self.cell_size)
        nbr = F.max_pool2d(cell, kernel_size=3, stride=1, padding=1)
        # Borrow brightest neighbor when a cell is buried in ink.
        paper_grid = torch.where(cell < 0.7 * nbr, nbr, cell)
        paper = F.interpolate(paper_grid, size=(self.size, self.size), mode="bilinear", align_corners=False)
        return (g / paper.clamp(min=0.15)).clamp(0.0, 1.0)

    def _stretch_levels(self, g: torch.Tensor) -> torch.Tensor:
        # Three-step iterative 2-means threshold initialized at the image's own [min, max] midpoint
        # so light-gray strokes (#666-#999 on white) split cleanly without histogram loops.
        g_min = g.amin(dim=(2, 3), keepdim=True)
        g_max = g.amax(dim=(2, 3), keepdim=True)
        has_contrast = (g_max - g_min) > 0.05
        thresh = 0.5 * (g_min + g_max)
        mu_ink = torch.zeros_like(thresh)
        mu_paper = torch.ones_like(thresh)
        for _ in range(3):
            ink_m = (g <= thresh).to(g.dtype)
            paper_m = 1.0 - ink_m
            ink_cnt = ink_m.sum(dim=(2, 3), keepdim=True).clamp(min=1.0)
            paper_cnt = paper_m.sum(dim=(2, 3), keepdim=True).clamp(min=1.0)
            mu_ink = (g * ink_m).sum(dim=(2, 3), keepdim=True) / ink_cnt
            mu_paper = (g * paper_m).sum(dim=(2, 3), keepdim=True) / paper_cnt
            thresh = 0.5 * (mu_ink + mu_paper)
        # Smooth levels stretch: exact identity on clean black-on-white fonts (mu_ink <= 0.10, mu_paper >= 0.96),
        # gentle on anti-aliased low-res fonts, and full black-point stretch on gray canvas strokes (#666-#999).
        ramp = ((mu_ink - 0.10) / 0.15).clamp(0.0, 1.0)
        low = (ramp * (mu_ink - 0.02)).clamp(0.0, 0.75)
        high = torch.where(mu_paper >= 0.96, torch.ones_like(mu_paper), (mu_paper + 0.03).clamp(0.65, 1.0))
        denom = (high - low).clamp(min=0.15)
        stretched = ((g - low) / denom).clamp(0.0, 1.0)
        return torch.where(has_contrast, stretched, g)

    def _despeckle(self, g: torch.Tensor) -> torch.Tensor:
        ink = g < self.ink_cut
        ink4 = ink.expand(-1, 4, -1, -1)
        cx = self.coords_x.expand(1, 1, self.size, self.size)
        cy = self.coords_y.expand(1, 1, self.size, self.size)
        init_coords = torch.cat([cx, -cx, cy, -cy], dim=1)
        state = torch.where(ink4, init_coords, self.bg_fill)
        for _ in range(self.despeckle_passes):
            state = torch.where(ink4, F.max_pool2d(state, kernel_size=3, stride=1, padding=1), self.bg_fill)
        span_x = state[:, 0:1] + state[:, 1:2] + 1.0
        span_y = state[:, 2:3] + state[:, 3:4] + 1.0
        extent = torch.maximum(span_x, span_y)
        speck = ink & (extent < self.min_component_px)
        kept_ink = ink & (~speck)
        # Erase specks plus their 1-px anti-aliased halos, without touching pixels next to kept ink.
        speck_halo = F.max_pool2d(speck.to(g.dtype), kernel_size=3, stride=1, padding=1) > 0.5
        kept_halo = F.max_pool2d(kept_ink.to(g.dtype), kernel_size=3, stride=1, padding=1) > 0.5
        erase = speck | (speck_halo & (~kept_halo))
        return torch.where(erase, torch.ones_like(g), g)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        # images: (B, 3, H, W) in [-1, 1] -> grayscale in [0, 1]
        g = (images.mean(dim=1, keepdim=True) + 1.0) * 0.5
        g = g.clamp(0.0, 1.0)
        g = self._auto_polarity(g)
        g = self._flatten_paper(g)
        g = self._stretch_levels(g)
        g = self._despeckle(g)
        out = (g - 0.5) * 2.0
        return out.expand(-1, 3, -1, -1)
