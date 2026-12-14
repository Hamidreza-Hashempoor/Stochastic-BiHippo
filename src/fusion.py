"""Fusion modules for forward and backward HiPPO states.

Each module takes two tensors of shape (..., N) — the forward and backward
states at the same time step — and returns a fused tensor of shape (..., out_dim).
The output dim is N for sum/average/linear/gated/mlp, and 2N for concat.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class SumFusion(nn.Module):
    def forward(self, f: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return f + b


class AverageFusion(nn.Module):
    def forward(self, f: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return 0.5 * (f + b)


class ConcatFusion(nn.Module):
    def forward(self, f: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.cat([f, b], dim=-1)


class LinearFusion(nn.Module):
    def __init__(self, N: int):
        super().__init__()
        self.lin = nn.Linear(2 * N, N)

    def forward(self, f: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return self.lin(torch.cat([f, b], dim=-1))


class GatedFusion(nn.Module):
    def __init__(self, N: int):
        super().__init__()
        self.gate = nn.Linear(2 * N, N)

    def forward(self, f: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        g = torch.sigmoid(self.gate(torch.cat([f, b], dim=-1)))
        return g * f + (1.0 - g) * b


class MaskGatedFusion(nn.Module):
    """Gated fusion whose gate also sees the mask and a normalized time index.

    Motivation: under a right-aligned FORECASTING gap the backward scan
    integrates only the flat prefill, so its state is uninformative — but the
    plain GatedFusion gate sees only ``[f, b]`` and cannot systematically learn
    "trust the forward state inside the gap". Here the gate input is
    ``[f, b, mask, t/T]`` so it can drive ``g -> 1`` (all-forward) at masked
    tail positions.

    API: the fusion call stays 2-arg ``fusion(f, b)``; the reconstructor
    provides the per-batch context beforehand via ``set_context(mask)`` (a
    side-channel that persists until the next set_context, so per-block mixture
    fusions reuse it). When no context was ever set the two extra gate inputs
    are fed zeros — and because their weight columns are ZERO-INITIALIZED, a
    fresh module behaves exactly like a fresh GatedFusion.
    """

    def __init__(self, N: int):
        super().__init__()
        self.gate = nn.Linear(2 * N + 2, N)
        with torch.no_grad():
            self.gate.weight[:, -2:].zero_()     # start as plain gated fusion
        self._mask: torch.Tensor | None = None

    def set_context(self, mask: torch.Tensor) -> None:
        """Store the (B, T) / (Bv, D, T) mask for the next forward call(s)."""
        self._mask = mask

    def forward(self, f: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        if self._mask is not None:
            m = self._mask.to(f.dtype).unsqueeze(-1)              # (..., T, 1)
            T = f.shape[-2]
            t_idx = torch.linspace(0.0, 1.0, T, device=f.device, dtype=f.dtype)
            t_idx = t_idx.view(*([1] * (f.dim() - 2)), T, 1).expand(*f.shape[:-1], 1)
            ctx = torch.cat([m.expand(*f.shape[:-1], 1), t_idx], dim=-1)
        else:
            ctx = f.new_zeros(*f.shape[:-1], 2)
        g = torch.sigmoid(self.gate(torch.cat([f, b, ctx], dim=-1)))
        return g * f + (1.0 - g) * b


class MLPFusion(nn.Module):
    def __init__(self, N: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * N, hidden),
            nn.GELU(),
            nn.Linear(hidden, N),
        )

    def forward(self, f: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([f, b], dim=-1))


def build_fusion(method: str, N: int, hidden: int = 128) -> nn.Module:
    method = method.lower()
    if method == "sum":
        return SumFusion()
    if method in ("avg", "average", "mean"):
        return AverageFusion()
    if method == "concat":
        return ConcatFusion()
    if method == "linear":
        return LinearFusion(N)
    if method == "gated":
        return GatedFusion(N)
    if method == "maskgated":
        return MaskGatedFusion(N)
    if method == "mlp":
        return MLPFusion(N, hidden=hidden)
    raise ValueError(f"unknown fusion method: {method!r}")


def fused_dim(method: str, N: int) -> int:
    method = method.lower()
    if method == "concat":
        return 2 * N
    if method in ("sum", "avg", "average", "mean", "linear", "gated", "maskgated", "mlp"):
        return N
    raise ValueError(f"unknown fusion method: {method!r}")
