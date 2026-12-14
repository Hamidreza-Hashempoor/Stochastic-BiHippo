"""Probabilistic-output utilities for the BiHiPPO Gaussian output head.

The decoder emits a Gaussian likelihood
``p(x_t | z_t) = N(mu_t, sigma_t^2)`` instead of a point estimate, and
training optimises NLL rather than MSE. The HiPPO operator and basis remain
deterministic on this path.

Three pieces live here so the modifications to ``model.py``/``loss.py``/
``registry.py``/``experiment.py`` stay tiny:

- ``GaussianHead`` — wraps a base decoder (Linear or MLP from
  ``build_decoder``); replaces the final 1-D head with two parallel
  ``Linear -> 1`` heads producing ``(mu, log_sigma)``, then maps the
  scale through ``softplus`` with a floor ``sigma_min`` so it is
  strictly positive.
- ``gaussian_nll`` — scalar NLL with the same ``alpha * full +
  beta * masked`` weighting as ``compute_loss`` so the two losses
  remain comparable when toggling the flag.
- ``predictive_metrics`` — NLL, coverage at multiple confidence levels,
  average 95% interval width, and predictive-mean MSE. Used by
  ``experiment._metrics`` when sigma is available.
"""
from __future__ import annotations

import math
from typing import Iterable, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------- normal-quantile table (avoid pulling scipy for one function)
# Two-sided z-scores for a few common confidence levels.
_Z_FOR_LEVEL = {
    0.50: 0.6744897501960817,
    0.80: 1.2815515655446004,
    0.90: 1.6448536269514722,
    0.95: 1.959963984540054,
    0.99: 2.5758293035489004,
}


def _z_for(level: float) -> float:
    if level in _Z_FOR_LEVEL:
        return _Z_FOR_LEVEL[level]
    # Acklam's rational approximation, accurate to ~1e-9 in body.
    # Only hit when caller asks for a non-standard level.
    from math import erf, sqrt
    # crude bisection on the inverse erf — exact value is rarely needed.
    lo, hi = 0.0, 10.0
    target = level
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        p = 0.5 * (1 + erf(mid / sqrt(2))) - 0.5 * (1 - erf(mid / sqrt(2)))
        if p < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# ---------- closed-form Gaussian CRPS
_INV_SQRT_PI = 1.0 / math.sqrt(math.pi)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


def crps_gaussian(
    mu: np.ndarray, sigma: np.ndarray, y: np.ndarray, sigma_min: float = 1e-6
) -> np.ndarray:
    """Elementwise CRPS of a Gaussian predictive ``N(mu, sigma^2)`` at ``y``.

    Uses the exact closed form:

        CRPS = sigma * [ z (2 Phi(z) - 1) + 2 phi(z) - 1/sqrt(pi) ],
        z = (y - mu) / sigma,

    with ``Phi``/``phi`` the standard-normal CDF/PDF. Exact for the
    aggregated Gaussian predictive ``(mu, sigma_total)`` the pipeline
    produces, so no raw posterior samples are needed. Lower is better; CRPS
    reduces to |y - mu| as sigma -> 0.
    """
    mu = np.asarray(mu, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    sigma = np.maximum(np.asarray(sigma, dtype=np.float64), float(sigma_min))
    z = (y - mu) / sigma
    # Standard-normal CDF via torch.erf (fast, avoids a scipy dependency).
    cdf = 0.5 * (1.0 + torch.erf(torch.from_numpy(z / math.sqrt(2.0))).numpy())
    pdf = _INV_SQRT_2PI * np.exp(-0.5 * z * z)
    return sigma * (z * (2.0 * cdf - 1.0) + 2.0 * pdf - _INV_SQRT_PI)


# ============================================================ GaussianHead

class GaussianHeadND(nn.Module):
    """Replaces the last linear layer of ``base`` with two parallel
    ``Linear(hidden_dim, output_dim)`` heads producing ``(mu, sigma)``.

    Works for any base whose final layer is a ``nn.Linear`` (whether
    inside an ``nn.Sequential`` or stand-alone). ``output_dim`` controls
    the trailing dim of the predictive distribution (1 for the existing
    1-D BiHiPPO decoder, ``D`` for the video deep variant where each
    timestep emits a ``D``-dim latent).
    """

    def __init__(
        self,
        base: nn.Module,
        hidden_dim: int,
        output_dim: int = 1,
        sigma_min: float = 1e-4,
    ):
        super().__init__()
        self.sigma_min = float(sigma_min)
        self.output_dim = int(output_dim)
        if isinstance(base, nn.Sequential):
            trunk = nn.Sequential(*list(base.children())[:-1])
        elif isinstance(base, nn.Linear):
            trunk = nn.Identity()
            hidden_dim = base.in_features
        else:
            raise TypeError(
                f"GaussianHeadND expects nn.Sequential or nn.Linear as base, "
                f"got {type(base).__name__}"
            )
        self.trunk = trunk
        self.mu_head = nn.Linear(hidden_dim, self.output_dim)
        self.log_sigma_head = nn.Linear(hidden_dim, self.output_dim)
        nn.init.zeros_(self.log_sigma_head.weight)
        # Initial sigma ≈ 0.5 (was 0.1). Targets are normalised (std~1)
        # so a residual scale of ~0.5 is closer to what mu will produce
        # at the end of MSE warm-up. With the old 0.1 init, the NLL
        # `(y-mu)^2 / sigma^2` term blows up ~25x early in training,
        # destabilising the joint optimisation of mu and sigma.
        nn.init.constant_(self.log_sigma_head.bias, math.log(math.expm1(0.5)))

    def forward(self, x: torch.Tensor):
        h = self.trunk(x)
        mu = self.mu_head(h)
        log_sigma = self.log_sigma_head(h)
        sigma = F.softplus(log_sigma) + self.sigma_min
        return mu, sigma


class GaussianHead(GaussianHeadND):
    """Backwards-compatible alias for the scalar-output case."""

    def __init__(self, base: nn.Module, hidden_dim: int, sigma_min: float = 1e-4):
        super().__init__(base, hidden_dim=hidden_dim, output_dim=1, sigma_min=sigma_min)


# ============================================================ NLL loss

_LOG_2PI = math.log(2.0 * math.pi)


def gaussian_nll(
    mu: torch.Tensor,
    sigma: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    alpha: float = 1.0,
    beta: float = 1.0,
) -> torch.Tensor:
    """Weighted Gaussian NLL ``alpha * NLL_full + beta * NLL_masked``.

    Per-element NLL: ``0.5 * [log(2*pi*sigma^2) + (y - mu)^2 / sigma^2]``.
    Reduction is mean (matching ``compute_loss``'s MSE reduction) so the
    two losses live on comparable scales for diagnostic plots.
    """
    sigma_sq = sigma * sigma
    nll_elem = 0.5 * (_LOG_2PI + torch.log(sigma_sq) + (target - mu) ** 2 / sigma_sq)
    full = nll_elem.mean()
    if mask.any():
        masked = nll_elem[mask].mean()
    else:
        masked = nll_elem.new_zeros(())
    return alpha * full + beta * masked


def _nll_array(mu: np.ndarray, sigma: np.ndarray, target: np.ndarray) -> np.ndarray:
    sigma_sq = sigma * sigma
    return 0.5 * (_LOG_2PI + np.log(sigma_sq) + (target - mu) ** 2 / sigma_sq)


# ============================================================ KL utilities (CC1)

def kl_gaussian_gaussian(
    mu_q: torch.Tensor,
    sigma_q: torch.Tensor,
    mu_p: torch.Tensor,
    sigma_p: torch.Tensor,
) -> torch.Tensor:
    """Analytical KL[ N(mu_q, sigma_q^2) || N(mu_p, sigma_p^2) ], summed.

    Element-wise formula: 0.5 * [ log(s_p^2/s_q^2) + (s_q^2 + (m_q-m_p)^2)/s_p^2 - 1 ].
    Returns a scalar (sum over all elements). Broadcasts shapes.
    """
    var_q = sigma_q * sigma_q
    var_p = sigma_p * sigma_p
    return (0.5 * (torch.log(var_p / var_q) + (var_q + (mu_q - mu_p) ** 2) / var_p - 1.0)).sum()


def kl_lognormal_lognormal(
    log_mu_q: torch.Tensor,
    sigma_q: torch.Tensor,
    log_mu_p: torch.Tensor,
    sigma_p: torch.Tensor,
) -> torch.Tensor:
    """KL between two LogNormal distributions, parameterised by the
    underlying Normal's mean and std. Equals the Normal KL on those
    parameters (the change of variables Jacobian cancels).
    """
    return kl_gaussian_gaussian(log_mu_q, sigma_q, log_mu_p, sigma_p)


# ========================================================== orthogonality

def orthogonality_penalty(T: torch.Tensor) -> torch.Tensor:
    """Frobenius-norm penalty ``||T T^T - I||_F^2``.

    Used by the basis-coefficient perturbation: if the perturbed basis
    is ``P = T p`` with the original ``{p_n}`` orthonormal, the Gram matrix
    of the perturbed basis is ``G = T T^T``. Returning zero means the
    perturbed basis is exactly orthonormal; growing values mean it has
    drifted away.

    Accepts an ``(N, N)`` matrix and returns a scalar tensor.
    """
    if T.dim() != 2 or T.shape[0] != T.shape[1]:
        raise ValueError(f"orthogonality_penalty expects a square matrix, got {tuple(T.shape)}")
    N = T.shape[0]
    eye = torch.eye(N, dtype=T.dtype, device=T.device)
    TTt = T @ T.transpose(-1, -2)
    return ((TTt - eye) ** 2).sum()


# ============================================================ stability (CC2)

def spectral_radius_penalty(
    A: torch.Tensor,
    rho_max: float = 1.0,
    n_iter: int = 5,
) -> torch.Tensor:
    """Power-iteration estimate of |lambda_max(A)|, returns
    ``max(0, rho - rho_max)^2`` (zero when the recurrence is contractive).

    A: (..., N, N). For (N, N) returns a scalar. For batched matrices the
    sum across the leading dims is returned.
    """
    if A.dim() < 2:
        raise ValueError(f"spectral_radius_penalty needs a matrix, got shape {tuple(A.shape)}")
    N = A.shape[-1]
    # Initialise with a fixed direction so the estimate is deterministic
    # given A (matters for the sigma=0 reduction test).
    v = torch.ones(N, device=A.device, dtype=A.dtype) / (N ** 0.5)
    # Broadcast v across batch dims.
    if A.dim() == 2:
        for _ in range(n_iter):
            v = A @ v
            v = v / (v.norm() + 1e-12)
        rho = (A @ v).norm()
    else:
        # batched: A shape (..., N, N). Treat each independently.
        flat = A.reshape(-1, N, N)
        rhos = []
        for k in range(flat.shape[0]):
            v_k = v.clone()
            for _ in range(n_iter):
                v_k = flat[k] @ v_k
                v_k = v_k / (v_k.norm() + 1e-12)
            rhos.append((flat[k] @ v_k).norm())
        rho = torch.stack(rhos).sum()
    excess = torch.clamp(rho - rho_max, min=0.0)
    return excess * excess


# ============================================================ metrics

def predictive_metrics(
    mu: np.ndarray,
    sigma: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    levels: Iterable[float] = (0.5, 0.9, 0.95),
) -> dict:
    """Calibration and likelihood metrics from a predictive distribution.

    Keys:
      - ``nll_full``, ``nll_masked``
      - ``coverage_<int(100*level)>`` for each requested level (full)
      - ``coverage_masked_<int(100*level)>`` (over corrupted positions)
      - ``avg_interval_width_95``, ``avg_interval_width_masked_95``
      - ``mse_predictive_mean`` (same as ``mse_full`` — kept as an alias)
      - ``sigma_mean_full``, ``sigma_mean_masked`` (diagnostic; aleatoric
        scale before any operator uncertainty is applied)
    """
    mu = np.asarray(mu, dtype=np.float64)
    sigma = np.asarray(sigma, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    mask_b = np.asarray(mask, dtype=bool)

    nll = _nll_array(mu, sigma, target)
    crps = crps_gaussian(mu, sigma, target)
    out = {
        "nll_full": float(nll.mean()),
        "nll_masked": float(nll[mask_b].mean()) if mask_b.any() else 0.0,
        "crps_full": float(crps.mean()),
        "crps_masked": float(crps[mask_b].mean()) if mask_b.any() else 0.0,
        "mse_predictive_mean": float(((mu - target) ** 2).mean()),
        "sigma_mean_full": float(sigma.mean()),
        "sigma_mean_masked": float(sigma[mask_b].mean()) if mask_b.any() else 0.0,
    }
    abs_err = np.abs(target - mu)
    for lvl in levels:
        z = _z_for(float(lvl))
        half_w = z * sigma
        inside = abs_err <= half_w
        tag = int(round(100 * float(lvl)))
        out[f"coverage_{tag}"] = float(inside.mean())
        if mask_b.any():
            out[f"coverage_masked_{tag}"] = float(inside[mask_b].mean())
        else:
            out[f"coverage_masked_{tag}"] = 0.0
        if abs(lvl - 0.95) < 1e-9:
            out["avg_interval_width_95"] = float((2.0 * half_w).mean())
            out["avg_interval_width_masked_95"] = (
                float((2.0 * half_w)[mask_b].mean()) if mask_b.any() else 0.0
            )
    return out
