"""Lightweight, dependency-free LoRA adapters for frozen GlyphIDS checkpoints.

Adapters attach to selected linear layers while keeping base weights frozen.
Disabling adapters restores the exact base model output (0.0 pp regression).
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """Wraps a frozen nn.Linear with one or more named low-rank adapters."""

    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 16.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.adapters_A = nn.ParameterDict()
        self.adapters_B = nn.ParameterDict()
        self.scales: dict[str, float] = {}
        self.active: str | None = None
        self.default_rank = rank
        self.default_alpha = alpha

    def add_adapter(self, name: str, rank: int | None = None, alpha: float | None = None) -> None:
        r = rank if rank is not None else self.default_rank
        a = alpha if alpha is not None else self.default_alpha
        device = self.base.weight.device
        dtype = self.base.weight.dtype
        p_a = nn.Parameter(torch.empty((r, self.in_features), device=device, dtype=dtype))
        p_b = nn.Parameter(torch.zeros((self.out_features, r), device=device, dtype=dtype))
        nn.init.kaiming_uniform_(p_a, a=math.sqrt(5))
        self.adapters_A[name] = p_a
        self.adapters_B[name] = p_b
        self.scales[name] = float(a) / float(r)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.active is not None and self.active in self.adapters_A:
            a = self.adapters_A[self.active]
            b = self.adapters_B[self.active]
            delta = F.linear(F.linear(x, a), b) * self.scales[self.active]
            out = out + delta
        return out


def _target_match(name: str, scope: str) -> bool:
    if scope == "encoder":
        return name.startswith("encoder.blocks.") and (
            name.endswith(".attn.qkv")
            or name.endswith(".attn.proj")
            or name.endswith(".mlp.fc1")
            or name.endswith(".mlp.fc2")
        )
    if scope == "all":
        if _target_match(name, "encoder"):
            return True
        return name.startswith("decoder.layers.") and (
            name.endswith(".linear1")
            or name.endswith(".linear2")
        )
    raise ValueError(f"unknown LoRA scope: {scope}")


def attach_lora(model: nn.Module, adapter_name: str, rank: int = 16, alpha: float = 16.0, scope: str = "all") -> list[str]:
    """Freeze base model and attach a named LoRA adapter to target linear layers."""
    for p in model.parameters():
        p.requires_grad_(False)
    attached: list[str] = []
    # Collect targets first to avoid mutating modules during iteration.
    targets: list[tuple[nn.Module, str, str, nn.Module]] = []
    for full_name, module in model.named_modules():
        if isinstance(module, LoRALinear) and _target_match(full_name, scope):
            targets.append((module, "", full_name, module))
        elif isinstance(module, nn.Linear) and _target_match(full_name, scope):
            parent_name, _, attr = full_name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            if not isinstance(parent, LoRALinear):
                targets.append((parent, attr, full_name, module))

    for parent, attr, full_name, module in targets:
        if isinstance(module, LoRALinear):
            wrapper = module
        else:
            wrapper = LoRALinear(module, rank=rank, alpha=alpha)
            setattr(parent, attr, wrapper)
        if adapter_name not in wrapper.adapters_A:
            wrapper.add_adapter(adapter_name, rank=rank, alpha=alpha)
        wrapper.active = adapter_name
        wrapper.adapters_A[adapter_name].requires_grad_(True)
        wrapper.adapters_B[adapter_name].requires_grad_(True)
        attached.append(full_name)
    return attached


def set_adapter(model: nn.Module, adapter_name: str | None) -> None:
    """Activate a named adapter across all LoRA layers, or None for exact frozen base."""
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.active = adapter_name


def adapter_parameters(model: nn.Module, adapter_name: str) -> list[nn.Parameter]:
    params: list[nn.Parameter] = []
    for module in model.modules():
        if isinstance(module, LoRALinear) and adapter_name in module.adapters_A:
            params.append(module.adapters_A[adapter_name])
            params.append(module.adapters_B[adapter_name])
    return params


def save_adapter(model: nn.Module, adapter_name: str, path: str | Path, meta: dict | None = None) -> None:
    state: dict[str, torch.Tensor] = {}
    ranks: dict[str, int] = {}
    scales: dict[str, float] = {}
    for full_name, module in model.named_modules():
        if isinstance(module, LoRALinear) and adapter_name in module.adapters_A:
            state[f"{full_name}.A"] = module.adapters_A[adapter_name].detach().cpu().half()
            state[f"{full_name}.B"] = module.adapters_B[adapter_name].detach().cpu().half()
            ranks[full_name] = module.adapters_A[adapter_name].shape[0]
            scales[full_name] = module.scales[adapter_name]
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"format": "han2ids-lora-v1", "name": adapter_name, "ranks": ranks, "scales": scales,
         "state": state, "meta": meta or {}},
        out,
    )


def load_adapter(model: nn.Module, path: str | Path, adapter_name: str | None = None) -> str:
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    name = adapter_name or payload["name"]
    ranks = payload["ranks"]
    scales = payload["scales"]
    state = payload["state"]
    for full_name, r in ranks.items():
        mod = model.get_submodule(full_name)
        if not isinstance(mod, LoRALinear):
            parent_name, _, attr = full_name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            mod = LoRALinear(mod, rank=r, alpha=scales[full_name] * r)
            setattr(parent, attr, mod)
        if name not in mod.adapters_A:
            mod.add_adapter(name, rank=r, alpha=scales[full_name] * r)
        device = mod.base.weight.device
        dtype = mod.base.weight.dtype
        with torch.no_grad():
            mod.adapters_A[name].copy_(state[f"{full_name}.A"].to(device=device, dtype=dtype))
            mod.adapters_B[name].copy_(state[f"{full_name}.B"].to(device=device, dtype=dtype))
            mod.scales[name] = scales[full_name]
    return name
