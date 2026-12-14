"""Reconstruction decoder: linear or MLP, optionally probabilistic."""
from __future__ import annotations

import torch
import torch.nn as nn

from src.probabilistic import GaussianHead


def _activation(name: str) -> nn.Module:
    name = name.lower()
    if name == "gelu":
        return nn.GELU()
    if name == "relu":
        return nn.ReLU()
    if name == "tanh":
        return nn.Tanh()
    raise ValueError(f"Unknown activation: {name!r}")


def build_decoder(
    cfg: dict,
    input_dim: int,
    probabilistic: bool = False,
    sigma_min: float = 1e-4,
) -> nn.Module:
    decoder_type = cfg["type"]
    if decoder_type == "linear":
        base = nn.Linear(input_dim, 1)
    elif decoder_type == "mlp":
        hidden_dim = cfg["hidden_dim"]
        num_layers = cfg.get("num_layers", 2)
        act_name = cfg.get("activation", "gelu")

        layers = [nn.Linear(input_dim, hidden_dim), _activation(act_name)]
        for _ in range(max(0, num_layers - 1)):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(_activation(act_name))
        layers.append(nn.Linear(hidden_dim, 1))
        base = nn.Sequential(*layers)
    else:
        raise ValueError(f"Unknown decoder type: {decoder_type!r}")

    if not probabilistic:
        return base

    # For Sequential the trunk has its own hidden width; for Linear we
    # fall back to input_dim (GaussianHead handles this).
    hidden = cfg["hidden_dim"] if decoder_type == "mlp" else input_dim
    return GaussianHead(base, hidden_dim=hidden, sigma_min=sigma_min)
