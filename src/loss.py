"""Weighted reconstruction loss (full + masked-region).

Modes:
  - ``"mse"`` (default): ``alpha * MSE_full + beta * MSE_masked``.
  - ``"gaussian_nll"``: same weighting but Gaussian NLL — caller passes
    ``x_hat = (mu, sigma)``. Enabled when the decoder has a Gaussian
    output head.

Add-on terms (used by the probabilistic-operator paths):

  ``kl``, ``stability``, ``orthogonality``, ``entropy`` and ``diversity``
  (scalar tensors) are summed in when supplied, weighted by ``beta_kl``,
  ``lambda_stability``, ``lambda_orth``, ``lambda_entropy`` and
  ``lambda_diversity`` respectively. Defaults preserve the deterministic
  behaviour exactly.
"""
from __future__ import annotations

from typing import Optional, Tuple, Union

import torch
import torch.nn.functional as F

from src.probabilistic import gaussian_nll


def compute_loss(
    x_hat: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
    x_clean: torch.Tensor,
    mask: torch.Tensor,
    alpha: float = 1.0,
    beta: float = 1.0,
    mode: str = "mse",
    kl: Optional[torch.Tensor] = None,
    stability: Optional[torch.Tensor] = None,
    orthogonality: Optional[torch.Tensor] = None,
    entropy: Optional[torch.Tensor] = None,
    diversity: Optional[torch.Tensor] = None,
    beta_kl: float = 0.0,
    lambda_stability: float = 0.0,
    lambda_orth: float = 0.0,
    lambda_entropy: float = 0.0,
    lambda_diversity: float = 0.0,
    horizon_gamma: Optional[float] = None,
) -> torch.Tensor:
    if mode == "mse":
        full = F.mse_loss(x_hat, x_clean)
        if mask.any():
            if horizon_gamma is not None:
                # Horizon-decayed masked MSE (forecasting): inside a masked run
                # that touches the right edge, weight position h into the run
                # by gamma^h so the unpredictable far horizon contributes less
                # gradient; all other masked positions keep weight 1. With no
                # trailing run (interior gaps) this equals the uniform term.
                m = mask.bool()
                rev = torch.flip(m.to(x_hat.dtype), dims=[1])
                tail = torch.flip(torch.cumprod(rev, dim=1), dims=[1]).bool()
                w = torch.ones_like(x_hat)
                if tail.any():
                    T = m.shape[1]
                    L_i = tail.sum(dim=1, keepdim=True)
                    idx = torch.arange(T, device=x_hat.device).unsqueeze(0)
                    h = (idx - (T - L_i)).clamp(min=0).to(x_hat.dtype)
                    g = x_hat.new_tensor(float(horizon_gamma))
                    w = torch.where(tail, g ** h, w)
                se = (x_hat[m] - x_clean[m]) ** 2
                wm = w[m]
                masked = (wm * se).sum() / wm.sum().clamp(min=1e-8)
            else:
                masked = F.mse_loss(x_hat[mask], x_clean[mask])
        else:
            masked = x_hat.new_zeros(())
        base = alpha * full + beta * masked
    elif mode == "gaussian_nll":
        if not isinstance(x_hat, tuple):
            raise TypeError("gaussian_nll mode expects x_hat=(mu, sigma) tuple")
        mu, sigma = x_hat
        base = gaussian_nll(mu, sigma, x_clean, mask, alpha=alpha, beta=beta)
    else:
        raise ValueError(f"unknown loss mode: {mode!r}")

    if kl is not None and beta_kl != 0.0:
        base = base + beta_kl * kl
    if stability is not None and lambda_stability != 0.0:
        base = base + lambda_stability * stability
    if orthogonality is not None and lambda_orth != 0.0:
        base = base + lambda_orth * orthogonality
    if entropy is not None and lambda_entropy != 0.0:
        base = base + lambda_entropy * entropy
    if diversity is not None and lambda_diversity != 0.0:
        base = base + lambda_diversity * diversity
    return base
