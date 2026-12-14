"""HiPPO matrices, discretization, and forward/backward passes for multiple bases.

Bases supported (continuous-time A, B):
- LegT  (Legendre Translated, sliding window [t-θ, t])           — closed form
- LegS  (Legendre Scaled, growing window [0, t])                  — closed form
- LagT  (Laguerre Translated, exponential decay memory)           — closed form
- LagS  (Scaled Laguerre — non-canonical structural analog)
- Cheb  (Chebyshev Translated — approximate, non-canonical)
- FouT  (Fourier Translated — closed form via complex eigenvalues)

Plus:
- Multi-basis runner: split state size N across several bases (constant total N).
- Mask-aware forward pass: at masked time steps, skip the input contribution
  (predict-only update like a Kalman filter).
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


# --------------------------------------------------------------- bases

def legt_matrices(N: int, theta: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """LegT (Legendre Translated). DC steady state c_0 = x*sqrt(theta).

        R[n]    = sqrt(2n + 1)
        A[n,k]  = -R[n] R[k] (1 if n>=k else (-1)^(n-k)) / theta
        B[n]    = R[n] / theta
    """
    Q = np.arange(N, dtype=np.float64)
    R = np.sqrt(2.0 * Q + 1.0)
    ii, jj = np.meshgrid(Q, Q, indexing="ij")
    sign_mat = np.where(ii >= jj, 1.0, (-1.0) ** (ii - jj))
    A = -(R[:, None] * R[None, :]) * sign_mat / theta
    B = R / theta
    return A, B


def legs_matrices(N: int) -> Tuple[np.ndarray, np.ndarray]:
    """LegS (Legendre Scaled). Time-scaled dynamics: dc/dt = -(1/t) A c + (1/t) B x.

    Returns *positive* A; the LegS runner negates when integrating.
    """
    Q = np.arange(N, dtype=np.float64)
    R = np.sqrt(2.0 * Q + 1.0)
    ii, jj = np.meshgrid(Q, Q, indexing="ij")
    A = np.where(ii > jj, R[:, None] * R[None, :], 0.0)
    np.fill_diagonal(A, Q + 1.0)
    B = R.copy()
    return A, B


def lagt_matrices(N: int, theta: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """LagT (Laguerre Translated). Closed form:

        A = -(0.5 * I + tril(ones, k=-1))         (continuous, scaled by 1/theta)
        B = ones(N)                                (scaled by 1/theta)

    Memory is exponentially weighted toward recent inputs (Laguerre measure
    e^{-x} on [0, ∞)). Window length controlled by theta — same role as LegT.
    """
    A = -(0.5 * np.eye(N) + np.tril(np.ones((N, N)), k=-1))
    A = A / theta
    B = np.ones(N) / theta
    return A, B


def lags_matrices(N: int) -> Tuple[np.ndarray, np.ndarray]:
    """LagS (scaled Laguerre — NON-CANONICAL).

    There is no closed form for "LagS", so we use a structural analog:
    combine LagT's lower-triangular pattern with LegS's
    -(n+1) diagonal, to give exponentially-decaying memory with diagonal
    eigenvalues that depend on state index. Documented as non-canonical.

        A[n,n] = -(n + 1)
        A[n,k] = -1 for k < n
        A[n,k] = 0 for k > n
        B[n]    = 1
    """
    A = -np.tril(np.ones((N, N)), k=-1)
    A -= np.diag(np.arange(1, N + 1, dtype=np.float64))
    B = np.ones(N)
    return A, B


def chebyshev_matrices(N: int, theta: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """Chebyshev Translated (approximate / NON-CANONICAL).

    Uses the same lower-triangular structure as LegT but with Chebyshev
    orthonormality factors:
        R[0]=sqrt(1/pi), R[n>0]=sqrt(2/pi)
        A[n,k] = -R[n] R[k] (1 if n>=k else (-1)^(n-k)) / theta
        B[n]    = R[n] / theta

    Documented as approximate — a rigorous Chebyshev HiPPO operator is not
    derived here.
    """
    Q = np.arange(N, dtype=np.float64)
    R = np.where(Q == 0, np.sqrt(1.0 / np.pi), np.sqrt(2.0 / np.pi))
    ii, jj = np.meshgrid(Q, Q, indexing="ij")
    sign_mat = np.where(ii >= jj, 1.0, (-1.0) ** (ii - jj))
    A = -(R[:, None] * R[None, :]) * sign_mat / theta
    B = R / theta
    return A, B


def fourier_matrices(N: int, theta: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """FouT (Fourier Translated). Real 2x2-block form of the closed form via
    complex eigenvalues.

    For k = 0 .. N/2 - 1, frequency ω_k = 2π(k+1)/θ:
        A[2k:2k+2, 2k:2k+2] = [[-1/θ, -ω_k], [ω_k, -1/θ]]
        B[2k]   = sqrt(2/θ)
        B[2k+1] = 0

    The diagonal -1/θ provides leakage so the window is approximately [t-θ, t].
    Best inductive bias for periodic data. N must be even.
    """
    if N % 2 != 0:
        raise ValueError(f"Fourier basis requires even N; got {N}")
    K = N // 2
    A = np.zeros((N, N))
    B = np.zeros(N)
    leak = 1.0 / theta
    for k in range(K):
        omega = 2.0 * np.pi * (k + 1) / theta
        i = 2 * k
        A[i, i] = -leak
        A[i + 1, i + 1] = -leak
        A[i, i + 1] = -omega
        A[i + 1, i] = omega
        B[i] = np.sqrt(2.0 / theta)
    return A, B


# ------------------------------------------------------- discretization

def discretize_bilinear(
    A: np.ndarray, B: np.ndarray, dt: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Bilinear (Tustin) discretization of (A, B) with step dt."""
    N = A.shape[0]
    I = np.eye(N, dtype=A.dtype)
    M = I - 0.5 * dt * A
    M_inv = np.linalg.inv(M)
    A_bar = M_inv @ (I + 0.5 * dt * A)
    B_bar = M_inv @ (dt * B)
    return A_bar, B_bar


# Bases that use bilinear discretization with a fixed dt
_FIXED_DT_BASES = {"legt", "lagt", "lags", "chebyshev", "fourier"}


def _continuous_AB(variant: str, N: int, theta: float) -> Tuple[np.ndarray, np.ndarray]:
    variant = variant.lower()
    if variant == "legt":
        return legt_matrices(N, theta)
    if variant == "legs":
        return legs_matrices(N)
    if variant == "lagt":
        return lagt_matrices(N, theta)
    if variant == "lags":
        return lags_matrices(N)
    if variant == "chebyshev":
        return chebyshev_matrices(N, theta)
    if variant == "fourier":
        return fourier_matrices(N, theta)
    raise NotImplementedError(f"unknown HiPPO variant: {variant!r}")


# -------------------------------------------------- runners (per basis)

def _maskaware_input(x: np.ndarray, mask: np.ndarray, mode: str = "zoh") -> np.ndarray:
    """Replace masked entries in `x` with a non-zero fill.

    Modes:
      - "zoh"    : zero-order hold of the last unmasked value (leading masked
                   stretch is filled with the first unmasked value, or 0 if
                   the sequence has no unmasked entries).
      - "linear" : linear interpolation between unmasked anchors (endpoints
                   are constant-extrapolated by numpy.interp).
      - "fcast"  : like "linear" for interior gaps, but a trailing run with no
                   right anchor decays from the last observed value toward the
                   observed-context mean (damped hold, for forecasting masks).

    The aim is the same in both modes: avoid injecting a spurious 0-pulse into
    the HiPPO state during the masked region, which is what the standard
    mask_value=0.0 setup would otherwise do.
    """
    out = x.copy()
    if not mask.any():
        return out
    if mode == "zoh":
        first_ok = int(np.argmin(mask))  # first False
        if mask[0]:
            if first_ok < len(mask) and not mask[first_ok]:
                out[:first_ok] = x[first_ok]
            else:
                out[:first_ok] = 0.0
        last = float(out[0])
        for t in range(out.shape[0]):
            if mask[t]:
                out[t] = last
            else:
                last = float(out[t])
        return out
    if mode == "linear":
        idx_unmasked = np.where(~mask)[0]
        if len(idx_unmasked) == 0:
            return np.zeros_like(x)
        all_idx = np.arange(len(x))
        out[mask] = np.interp(
            all_idx[mask].astype(np.float64),
            idx_unmasked.astype(np.float64),
            x[idx_unmasked].astype(np.float64),
        ).astype(x.dtype)
        return out
    if mode == "fcast":
        # Interior gaps: identical to "linear". A trailing run with no right
        # anchor (right-aligned / forecasting gap) gets a damped hold-to-mean
        # fill instead of numpy.interp's flat constant extrapolation:
        #   out[t0+h] = mu_ctx + (x_last - mu_ctx) * exp(-h/tau)
        # so the scan input (and the residual baseline) holds the boundary
        # value briefly and then decays toward the observed-context mean.
        idx_unmasked = np.where(~mask)[0]
        if len(idx_unmasked) == 0:
            return np.zeros_like(x)
        all_idx = np.arange(len(x))
        out[mask] = np.interp(
            all_idx[mask].astype(np.float64),
            idx_unmasked.astype(np.float64),
            x[idx_unmasked].astype(np.float64),
        ).astype(x.dtype)
        last_ok = int(idx_unmasked[-1])
        if last_ok < len(x) - 1:  # trailing masked run
            L_tail = len(x) - 1 - last_ok
            mu_ctx = float(x[idx_unmasked].mean())
            x_last = float(x[last_ok])
            tau = max(4.0, L_tail / 4.0)
            h = np.arange(1, L_tail + 1, dtype=np.float64)
            fill = mu_ctx + (x_last - mu_ctx) * np.exp(-h / tau)
            out[last_ok + 1:] = fill.astype(x.dtype)
        return out
    raise ValueError(f"unknown _maskaware_input mode: {mode!r}")


def _run_forward_fixed_dt(
    x: np.ndarray,
    variant: str,
    N: int,
    theta: float,
    dt: float,
    mask: Optional[np.ndarray] = None,
    mask_mode: str = "zoh",
) -> np.ndarray:
    """Forward pass for bases that use bilinear discretization at a fixed dt.

    If `mask` is provided (boolean array, True = corrupted), pre-fill the
    masked entries with `_maskaware_input(mode=mask_mode)` ('zoh' or 'linear')
    instead of the raw input. This is a strict improvement over the typical
    mask_value=0.0 setup, which injects a "0 pulse" into the state during the
    gap.

    `mask_mode='coast'` is different: rather than feeding any fill into the
    scan, the input term is *gated off* at masked positions so the state
    coasts on the autonomous dynamics ``c_{t+1} = A_bar c_t``. For a Fourier
    basis (unit-circle eigenvalues) this continues the captured oscillation
    through the gap; for polynomial/exponential bases it extrapolates with a
    distance-decaying confidence.
    """
    coast = mask is not None and mask_mode == "coast"
    if mask is not None and not coast:
        x = _maskaware_input(x, mask, mode=mask_mode)
    A, B = _continuous_AB(variant, N, theta)
    A_bar, B_bar = discretize_bilinear(A, B, dt)
    T = x.shape[0]
    c = np.zeros((T, N), dtype=np.float64)
    c_t = np.zeros(N, dtype=np.float64)
    for t in range(T):
        if coast and mask[t]:
            c_t = A_bar @ c_t  # autonomous coast: drop the input term
        else:
            c_t = A_bar @ c_t + B_bar * float(x[t])
        c[t] = c_t
    return c.astype(np.float32)


def _run_forward_legs(
    x: np.ndarray, N: int, mask: Optional[np.ndarray] = None, mask_mode: str = "zoh"
) -> np.ndarray:
    """LegS forward pass with per-step bilinear discretization.

    Discrete bilinear of (-A_t, B_t) with step 1, where A_t = A/t, B_t = B/t:
        A_bar = (I + A/(2t))^{-1} (I - A/(2t))
        B_bar = (I + A/(2t))^{-1} (B / t)

    `mask_mode='coast'` gates off the input term at masked positions so the
    state coasts on the (time-varying) autonomous dynamics through the gap.
    """
    coast = mask is not None and mask_mode == "coast"
    if mask is not None and not coast:
        x = _maskaware_input(x, mask, mode=mask_mode)
    A, B = legs_matrices(N)
    T = x.shape[0]
    I = np.eye(N, dtype=np.float64)
    c = np.zeros((T, N), dtype=np.float64)
    c_t = np.zeros(N, dtype=np.float64)
    for t in range(T):
        k = float(t + 1)
        M = I + A / (2.0 * k)
        M_inv = np.linalg.inv(M)
        A_bar = M_inv @ (I - A / (2.0 * k))
        B_bar = M_inv @ (B / k)
        if coast and mask[t]:
            c_t = A_bar @ c_t  # autonomous coast: drop the input term
        else:
            c_t = A_bar @ c_t + B_bar * float(x[t])
        c[t] = c_t
    return c.astype(np.float32)


# ------------------------------------------------- public dispatch

def run_forward_hippo(
    x: np.ndarray,
    hippo_cfg: dict,
    mask: Optional[np.ndarray] = None,
    mask_mode: str = "zoh",
) -> np.ndarray:
    """Causal forward HiPPO pass.

    `hippo_cfg`:
        variant: 'legt' | 'legs' | 'lagt' | 'lags' | 'chebyshev' | 'fourier' | 'multi'
        N: state size (used for single-basis variants)
        theta, dt: required for fixed-dt bases (LegT, LagT, LagS, Chebyshev, Fourier)
        bases: required for variant='multi' — list of [variant, sub_N] pairs
        two_scale_thetas: optional list of two theta values; when present the
            basis is run twice with those thetas and the per-step states are
            concatenated (output dim = 2*N).

    `mask`: optional bool array length T. When supplied, masked positions are
    pre-filled by `_maskaware_input(mode=mask_mode)` before the recurrence.
    """
    if x.ndim != 1:
        raise ValueError(f"run_forward_hippo expects 1-D input; got shape {x.shape}")
    variant = hippo_cfg.get("variant", "legt").lower()

    # two-scale: run the same basis twice with two thetas, concat states.
    two_scale_thetas = hippo_cfg.get("two_scale_thetas")
    if two_scale_thetas:
        return _run_forward_two_scale(
            x, hippo_cfg, two_scale_thetas, mask=mask, mask_mode=mask_mode
        )

    if variant == "multi":
        return run_forward_hippo_multi(x, hippo_cfg, mask=mask, mask_mode=mask_mode)

    N = int(hippo_cfg["N"])
    if variant == "legs":
        return _run_forward_legs(x, N, mask=mask, mask_mode=mask_mode)
    if variant in _FIXED_DT_BASES:
        return _run_forward_fixed_dt(
            x,
            variant=variant,
            N=N,
            theta=float(hippo_cfg["theta"]),
            dt=float(hippo_cfg["dt"]),
            mask=mask,
            mask_mode=mask_mode,
        )
    raise NotImplementedError(f"Unknown HiPPO variant: {variant!r}")


def run_backward_hippo(
    x: np.ndarray,
    hippo_cfg: dict,
    mask: Optional[np.ndarray] = None,
    mask_mode: str = "zoh",
) -> np.ndarray:
    """Anti-causal backward HiPPO pass.

    Runs the same HiPPO update on the reversed input, then flips the states
    back to the original time axis. If a mask is provided, we also reverse it
    so the predict-only steps line up correctly.
    """
    x_rev = x[::-1].copy()
    mask_rev = mask[::-1].copy() if mask is not None else None
    c_rev = run_forward_hippo(x_rev, hippo_cfg, mask=mask_rev, mask_mode=mask_mode)
    return c_rev[::-1].copy()


# ------------------------------------------------- multi-basis runner

def run_forward_hippo_multi(
    x: np.ndarray,
    hippo_cfg: dict,
    mask: Optional[np.ndarray] = None,
    mask_mode: str = "zoh",
) -> np.ndarray:
    """Concatenate forward passes from several bases along the state axis.

    `hippo_cfg["bases"]` is `[[variant_str, sub_N_int], ...]`. The output has
    shape (T, sum_of_sub_Ns). `theta` and `dt` (if needed) are taken from the
    top-level hippo_cfg and shared across sub-bases.
    """
    bases = hippo_cfg.get("bases")
    if not bases:
        raise ValueError("hippo_cfg['bases'] is required for variant='multi'")
    parts = []
    for variant_str, sub_N in bases:
        sub_cfg = dict(hippo_cfg)
        sub_cfg["variant"] = variant_str
        sub_cfg["N"] = int(sub_N)
        sub_cfg.pop("bases", None)
        sub_cfg.pop("two_scale_thetas", None)  # multi+two_scale not supported here
        parts.append(run_forward_hippo(x, sub_cfg, mask=mask, mask_mode=mask_mode))
    return np.concatenate(parts, axis=-1)


def _run_forward_two_scale(
    x: np.ndarray,
    hippo_cfg: dict,
    thetas,
    mask: Optional[np.ndarray] = None,
    mask_mode: str = "zoh",
) -> np.ndarray:
    """Run the configured basis twice with two thetas and concat along state.

    Output shape: (T, 2*total_state_size_single). The doubled state dim grows
    the downstream decoder input, so this is not an iso-N comparison.
    """
    if len(thetas) != 2:
        raise ValueError(f"two_scale_thetas must have length 2; got {thetas!r}")
    parts = []
    for t in thetas:
        sub_cfg = dict(hippo_cfg)
        sub_cfg.pop("two_scale_thetas", None)
        sub_cfg["theta"] = float(t)
        parts.append(run_forward_hippo(x, sub_cfg, mask=mask, mask_mode=mask_mode))
    return np.concatenate(parts, axis=-1)


def total_state_size(hippo_cfg: dict) -> int:
    """Compute the total state dimension implied by hippo_cfg."""
    base = (
        int(sum(sub_N for _, sub_N in hippo_cfg["bases"]))
        if hippo_cfg.get("variant", "legt").lower() == "multi"
        else int(hippo_cfg["N"])
    )
    if hippo_cfg.get("two_scale_thetas"):
        return 2 * base
    return base


# ============================================================ torch builders
# Differentiable basis builders for the probabilistic operator paths. The
# numpy paths above are unchanged — deterministic runs keep using
# them. These torch versions are activated only when ``probabilistic.
# enabled = 1`` and ``uncertainty_level in {basis_parameters, operator,
# full}``.

def legt_matrices_torch(N: int, theta) -> Tuple["torch.Tensor", "torch.Tensor"]:  # type: ignore[name-defined]
    """Torch / differentiable version of ``legt_matrices``.

    ``theta`` can be a Python float or a 0-D torch tensor (then gradients
    flow back through the basis parameter).
    """
    import torch
    if not torch.is_tensor(theta):
        theta = torch.tensor(float(theta))
    device = theta.device
    dtype = theta.dtype if theta.dtype.is_floating_point else torch.float32
    theta = theta.to(dtype=dtype)
    Q = torch.arange(N, dtype=dtype, device=device)
    R = torch.sqrt(2.0 * Q + 1.0)
    Q_int = torch.arange(N, dtype=torch.long, device=device)
    ii = Q_int.unsqueeze(-1).expand(N, N)
    jj = Q_int.unsqueeze(0).expand(N, N)
    # sign = +1 when n>=k, (-1)^(n-k) otherwise. Compute with parity.
    parity = ((ii - jj) % 2).to(dtype=dtype)            # 0 (even) or 1 (odd)
    alt_sign = 1.0 - 2.0 * parity                       # +1 or -1
    sign_mat = torch.where(ii >= jj, torch.ones_like(alt_sign), alt_sign)
    A = -(R.unsqueeze(-1) * R.unsqueeze(0)) * sign_mat / theta
    B = R / theta
    return A, B


def fourier_matrices_torch(N: int, theta) -> Tuple["torch.Tensor", "torch.Tensor"]:  # type: ignore[name-defined]
    """Torch / differentiable version of ``fourier_matrices``.

    ``theta`` can be a Python float or a 0-D torch tensor. The frequencies
    ``omega_k = 2π(k+1)/theta`` and the leak ``1/theta`` are both
    differentiable through ``theta``. ``N`` must be even.
    """
    import torch
    if N % 2 != 0:
        raise ValueError(f"Fourier basis requires even N; got {N}")
    if not torch.is_tensor(theta):
        theta = torch.tensor(float(theta))
    device = theta.device
    dtype = theta.dtype if theta.dtype.is_floating_point else torch.float32
    theta = theta.to(dtype=dtype)
    K = N // 2
    leak = 1.0 / theta
    A = torch.zeros(N, N, dtype=dtype, device=device)
    B = torch.zeros(N, dtype=dtype, device=device)
    k_idx = torch.arange(K, dtype=dtype, device=device)
    omegas = 2.0 * torch.pi * (k_idx + 1.0) / theta
    # Build A entries one block at a time. We avoid scatter so gradients
    # are clean; small K (≤ 32 in practice) keeps the Python loop cheap.
    for k in range(K):
        i = 2 * k
        A = A.clone()  # ensure autograd handles repeated index writes safely
        A[i, i] = -leak
        A[i + 1, i + 1] = -leak
        A[i, i + 1] = -omegas[k]
        A[i + 1, i] = omegas[k]
        B = B.clone()
        B[i] = torch.sqrt(2.0 / theta)
    return A, B


def lagt_matrices_torch(N: int, theta) -> Tuple["torch.Tensor", "torch.Tensor"]:  # type: ignore[name-defined]
    """Torch / differentiable version of ``lagt_matrices``."""
    import torch
    if not torch.is_tensor(theta):
        theta = torch.tensor(float(theta))
    device = theta.device
    dtype = theta.dtype if theta.dtype.is_floating_point else torch.float32
    theta = theta.to(dtype=dtype)
    eye = torch.eye(N, dtype=dtype, device=device)
    tril = torch.tril(torch.ones(N, N, dtype=dtype, device=device), diagonal=-1)
    A = -(0.5 * eye + tril) / theta
    B = torch.ones(N, dtype=dtype, device=device) / theta
    return A, B


def chebyshev_matrices_torch(N: int, theta) -> Tuple["torch.Tensor", "torch.Tensor"]:  # type: ignore[name-defined]
    """Torch / differentiable version of ``chebyshev_matrices``."""
    import torch
    import math
    if not torch.is_tensor(theta):
        theta = torch.tensor(float(theta))
    device = theta.device
    dtype = theta.dtype if theta.dtype.is_floating_point else torch.float32
    theta = theta.to(dtype=dtype)
    R = torch.empty(N, dtype=dtype, device=device)
    R[0] = math.sqrt(1.0 / math.pi)
    if N > 1:
        R[1:] = math.sqrt(2.0 / math.pi)
    Q_int = torch.arange(N, dtype=torch.long, device=device)
    ii = Q_int.unsqueeze(-1).expand(N, N)
    jj = Q_int.unsqueeze(0).expand(N, N)
    parity = ((ii - jj) % 2).to(dtype=dtype)
    alt_sign = 1.0 - 2.0 * parity
    sign_mat = torch.where(ii >= jj, torch.ones_like(alt_sign), alt_sign)
    A = -(R.unsqueeze(-1) * R.unsqueeze(0)) * sign_mat / theta
    B = R / theta
    return A, B


def legs_matrices_torch(N: int, dtype=None, device=None) -> Tuple["torch.Tensor", "torch.Tensor"]:  # type: ignore[name-defined]
    """Torch port of ``legs_matrices`` (parameter-free)."""
    import torch
    dtype = dtype or torch.float32
    Q = torch.arange(N, dtype=dtype, device=device)
    R = torch.sqrt(2.0 * Q + 1.0)
    Q_int = torch.arange(N, dtype=torch.long, device=device)
    ii = Q_int.unsqueeze(-1).expand(N, N)
    jj = Q_int.unsqueeze(0).expand(N, N)
    A = torch.where(ii > jj, R.unsqueeze(-1) * R.unsqueeze(0), torch.zeros(N, N, dtype=dtype, device=device))
    # diagonal = Q + 1
    A = A + torch.diag((Q + 1.0))
    B = R.clone()
    return A, B


def lags_matrices_torch(N: int, dtype=None, device=None) -> Tuple["torch.Tensor", "torch.Tensor"]:  # type: ignore[name-defined]
    """Torch port of ``lags_matrices`` (parameter-free)."""
    import torch
    dtype = dtype or torch.float32
    tril = torch.tril(torch.ones(N, N, dtype=dtype, device=device), diagonal=-1)
    A = -tril - torch.diag(torch.arange(1, N + 1, dtype=dtype, device=device))
    B = torch.ones(N, dtype=dtype, device=device)
    return A, B


_BILINEAR_LSTSQ_WARNED = False


def discretize_bilinear_torch(A, B, dt):
    """Bilinear (Tustin) discretisation in torch — same formula as the
    numpy version, but differentiable through both ``A``/``B`` and a
    tensor-valued ``dt``.

    Adds a tiny Tikhonov regulariser to the Tustin matrix
    ``M = I - 0.5*dt*A`` so that a freshly-sampled near-singular ``A``
    (which arises in the probabilistic mixture path when an unstable
    basis like LegS is perturbed) still produces a usable
    discretisation. On the rare residual failure it falls back to a
    Tikhonov normal-equations solve ``(MᵀM + λI)⁻¹ Mᵀ rhs``.

    The fallback is deliberately **SVD-free**: an earlier version used
    ``torch.linalg.lstsq``, whose forward succeeds on a singular ``M``
    but whose *backward* computes an SVD. On GPU the cusolver SVD driver
    fails to converge on such ill-conditioned matrices
    (``linalg.svd ... error code 63``), crashing ``loss.backward()``.
    The normal-equations system ``MᵀM + λI`` is SPD for ``λ>0``, so
    ``torch.linalg.solve`` never raises and its backward is LU-based
    (stable, no SVD) — same least-squares solution, safe gradients.
    """
    import torch
    import warnings

    N = A.shape[0]
    dtype = A.dtype
    device = A.device
    if not torch.is_tensor(dt):
        dt = torch.tensor(float(dt), dtype=dtype, device=device)
    eye = torch.eye(N, dtype=dtype, device=device)
    M = eye - 0.5 * dt * A
    M = M + 1e-8 * eye
    rhs_A = eye + 0.5 * dt * A
    rhs_B = dt * B
    try:
        A_bar = torch.linalg.solve(M, rhs_A)
        B_bar = torch.linalg.solve(M, rhs_B)
    except (RuntimeError, torch._C._LinAlgError):
        global _BILINEAR_LSTSQ_WARNED
        if not _BILINEAR_LSTSQ_WARNED:
            warnings.warn(
                "discretize_bilinear_torch: Tustin matrix singular after Tikhonov; "
                "falling back to a Tikhonov normal-equations solve. "
                "Suppressing further warnings.",
                RuntimeWarning,
            )
            _BILINEAR_LSTSQ_WARNED = True
        # SVD-free least-squares: solve the SPD normal equations via LU.
        lam = 1e-6 * M.detach().abs().max() + 1e-8
        Mt = M.transpose(-1, -2)
        MtM = Mt @ M + lam * eye
        A_bar = torch.linalg.solve(MtM, Mt @ rhs_A)
        B_bar = torch.linalg.solve(MtM, (Mt @ rhs_B.unsqueeze(-1))).squeeze(-1)
    return A_bar, B_bar
