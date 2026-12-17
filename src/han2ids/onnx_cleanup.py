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
        min_component_px: float = 6.5,
        despeckle_passes: int = 16,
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
        # Measure paper grain/noise on the background side so dirty woodblock paper pulls the
        # white point down to erase mid-gray foxing, while clean white paper stays an exact identity.
        paper_m = (g > thresh).to(g.dtype)
        paper_cnt = paper_m.sum(dim=(2, 3), keepdim=True).clamp(min=1.0)
        paper_mad = ((g - mu_paper).abs() * paper_m).sum(dim=(2, 3), keepdim=True) / paper_cnt
        grain_strength = ((paper_mad - 0.02) / 0.06).clamp(0.0, 1.0)
        shade_strength = ((0.96 - mu_paper) / 0.12).clamp(0.0, 1.0)
        paper_dirty = torch.maximum(grain_strength, shade_strength)

        # Smooth levels stretch: exact identity on clean black-on-white fonts (mu_ink <= 0.10, clean paper),
        # gentle on anti-aliased low-res fonts, and full black-point stretch on gray canvas strokes (#666-#999).
        ramp = ((mu_ink - 0.10) / 0.15).clamp(0.0, 1.0)
        low = (ramp * (mu_ink - 0.02)).clamp(0.0, 0.75)
        span = (mu_paper - mu_ink).clamp(min=0.15)
        dirty_high = (mu_paper - (0.10 + 0.22 * paper_dirty) * span).clamp(0.50, 0.96)
        high = torch.where(paper_dirty > 0.05, dirty_high, torch.ones_like(mu_paper))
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
        max_x = state[:, 0:1]
        min_x = -state[:, 1:2]
        max_y = state[:, 2:3]
        min_y = -state[:, 3:4]
        span_x = max_x - min_x + 1.0
        span_y = max_y - min_y + 1.0
        extent = torch.maximum(span_x, span_y)

        # 1. Small isolated speckles / woodblock dust
        speck = ink & (extent < self.min_component_px)

        # 2. Woodblock 界欄 (thin vertical/horizontal border rule lines disconnected from the glyph).
        # Keep rule detection strictly in the outer edge on clean digital fonts so Song-style 一/丨 strokes
        # inside the glyph body are never touched; allow inset vertical rules only when paper is shaded/grained
        # or the bar reaches nearly the full frame height (> 0.75).
        col_frac = ink.to(g.dtype).mean(dim=2, keepdim=True)
        tall_col = F.max_pool2d(col_frac, kernel_size=(1, 7), stride=1, padding=(0, 3)) > 0.72
        v_rule = ink & tall_col & (span_x <= 7.0) & ((max_x <= 52.0) | (min_x >= self.size - 53.0))
        row_frac = ink.to(g.dtype).mean(dim=3, keepdim=True)
        wide_row = F.max_pool2d(row_frac, kernel_size=(7, 1), stride=1, padding=(3, 0)) > 0.78
        h_edge_rule = (span_y <= 5.0) & (span_x >= 12.0) & ((max_y <= 9.0) | (min_y >= self.size - 10.0))
        h_full_rule = wide_row & (span_y <= 7.0) & ((max_y <= 18.0) | (min_y >= self.size - 19.0))
        h_rule = ink & (h_edge_rule | h_full_rule)

        # 3. Border-clipped neighbor intrusions confined strictly inside the propagation radius (< despeckle_passes)
        # so connected glyph strokes touching the frame edge (like tight-cropped 辦) are never clipped.
        intr_limit = float(max(4, self.despeckle_passes - 2))
        left_intr = ink & (min_x <= 2.0) & (max_x <= intr_limit)
        right_intr = ink & (max_x >= self.size - 3.0) & (min_x >= self.size - 1.0 - intr_limit)
        top_intr = ink & (min_y <= 2.0) & (max_y <= intr_limit)
        bot_intr = ink & (max_y >= self.size - 3.0) & (min_y >= self.size - 1.0 - intr_limit)

        remove = speck | v_rule | h_rule | left_intr | right_intr | top_intr | bot_intr
        kept_ink = ink & (~remove)
        # Erase removed artifacts plus their 1-px anti-aliased halos, without touching pixels next to kept ink.
        rem_halo = F.max_pool2d(remove.to(g.dtype), kernel_size=3, stride=1, padding=1) > 0.5
        kept_halo = F.max_pool2d(kept_ink.to(g.dtype), kernel_size=3, stride=1, padding=1) > 0.5
        erase = remove | (rem_halo & (~kept_halo))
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
