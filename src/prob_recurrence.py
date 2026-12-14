"""Torch HiPPO recurrence (forward + backward), differentiable through
the discretised matrices ``(A_bar, B_bar)``.

Used by the operator-uncertainty and basis-parameter
uncertainty) paths of the probabilistic operator design.

Deterministic runs continue to use the numpy implementations in
[`src/hippo.py`](src/hippo.py); this module is only active when
``probabilistic.enabled = 1`` and
``uncertainty_level in {basis_parameters, operator, full}``.
"""
from __future__ import annotations

import torch


def _apply_coast(x: torch.Tensor, coast_mask) -> torch.Tensor:
    """Zero the input at masked positions so the scan coasts autonomously.

    With the input term dropped, the recurrence becomes ``c_{t+1} = A_bar c_t``
    inside the gap — the state extrapolates the captured dynamics rather than
    integrating a fill value. ``coast_mask`` is a bool tensor (True = masked)
    broadcastable to ``x``; ``None`` leaves ``x`` unchanged.
    """
    if coast_mask is None:
        return x
    keep = (~coast_mask.bool()).to(x.dtype)
    return x * keep


def run_forward_hippo_torch(
    x: torch.Tensor,
    A_bar: torch.Tensor,
    B_bar: torch.Tensor,
    coast_mask: "torch.Tensor | None" = None,
) -> torch.Tensor:
    """Forward HiPPO scan, fully differentiable.

    Parameters
    ----------
    x       : (B, T) float tensor — scalar input per time step
    A_bar   : (N, N) — discretised state-transition matrix
    B_bar   : (N,)   — discretised input vector
    coast_mask : (B, T) bool tensor or None — when given, the input term is
        gated off (autonomous coast) at True positions.

    Returns
    -------
    c : (B, T, N) — hidden states at every time step
    """
    if x.dim() != 2:
        raise ValueError(f"expected x of shape (B, T); got {tuple(x.shape)}")
    if A_bar.dim() != 2 or A_bar.shape[0] != A_bar.shape[1]:
        raise ValueError(f"expected A_bar (N, N); got {tuple(A_bar.shape)}")
    if B_bar.dim() != 1 or B_bar.shape[0] != A_bar.shape[0]:
        raise ValueError(f"expected B_bar (N,); got {tuple(B_bar.shape)}")
    x = _apply_coast(x, coast_mask)
    B_dim, T = x.shape
    N = A_bar.shape[0]
    c = x.new_zeros(B_dim, N)
    outs = []
    AT = A_bar.transpose(-1, -2)
    for t in range(T):
        # c_{t+1} = A_bar c_t + B_bar x_t  →  c @ A_bar^T + x_t * B_bar
        c = c @ AT + x[:, t:t + 1] * B_bar.unsqueeze(0)
        outs.append(c)
    return torch.stack(outs, dim=1)


def run_backward_hippo_torch(
    x: torch.Tensor,
    A_bar: torch.Tensor,
    B_bar: torch.Tensor,
    coast_mask: "torch.Tensor | None" = None,
) -> torch.Tensor:
    """Backward HiPPO scan = forward scan on the time-reversed input,
    then flip the time axis back. Same shapes as ``run_forward_hippo_torch``.
    """
    x_rev = x.flip(-1)
    cm_rev = coast_mask.flip(-1) if coast_mask is not None else None
    c_rev = run_forward_hippo_torch(x_rev, A_bar, B_bar, coast_mask=cm_rev)
    return c_rev.flip(1)


# ---------------------------------------------------------- channel wrapper

def run_forward_hippo_torch_channels(
    x: torch.Tensor,
    A_bar: torch.Tensor,
    B_bar: torch.Tensor,
    coast_mask: "torch.Tensor | None" = None,
) -> torch.Tensor:
    """Channel-wise forward scan for the deep (video) variant.

    Parameters
    ----------
    x       : (Bv, D, T) — per-channel input; Bv videos, D latent dims, T time
    A_bar   : (N, N) — shared across channels
    B_bar   : (N,)
    coast_mask : (Bv, D, T) bool or None — autonomous-coast gate.

    Returns
    -------
    c : (Bv, D, T, N)

    Implementation: flatten (Bv, D) → (Bv*D,), run the existing scan, then
    reshape. The same ``(A_bar, B_bar)`` is reused across every channel —
    per-channel ``T_d`` is a follow-up (follow-up work).
    """
    if x.dim() != 3:
        raise ValueError(f"expected x of shape (Bv, D, T); got {tuple(x.shape)}")
    Bv, D, T = x.shape
    x_flat = x.reshape(Bv * D, T)
    cm_flat = coast_mask.reshape(Bv * D, T) if coast_mask is not None else None
    c_flat = run_forward_hippo_torch(x_flat, A_bar, B_bar, coast_mask=cm_flat)  # (Bv*D, T, N)
    return c_flat.reshape(Bv, D, T, -1)


def run_backward_hippo_torch_channels(
    x: torch.Tensor,
    A_bar: torch.Tensor,
    B_bar: torch.Tensor,
    coast_mask: "torch.Tensor | None" = None,
) -> torch.Tensor:
    """Channel-wise backward scan; same shapes as :func:`run_forward_hippo_torch_channels`."""
    if x.dim() != 3:
        raise ValueError(f"expected x of shape (Bv, D, T); got {tuple(x.shape)}")
    Bv, D, T = x.shape
    x_flat = x.reshape(Bv * D, T)
    cm_flat = coast_mask.reshape(Bv * D, T) if coast_mask is not None else None
    c_flat = run_backward_hippo_torch(x_flat, A_bar, B_bar, coast_mask=cm_flat)
    return c_flat.reshape(Bv, D, T, -1)


# ---------------------------------------------------------- batched A/B

def run_forward_hippo_torch_batched(
    x: torch.Tensor,
    A_bar: torch.Tensor,
    B_bar: torch.Tensor,
    coast_mask: "torch.Tensor | None" = None,
) -> torch.Tensor:
    """Forward scan with **per-batch** ``(A_bar, B_bar)``.

    Used by the amortised posterior path where the encoder emits a
    different operator for every window in the minibatch.

    Parameters
    ----------
    x       : (B, T)
    A_bar   : (B, N, N)
    B_bar   : (B, N)
    coast_mask : (B, T) bool or None — autonomous-coast gate.

    Returns
    -------
    c : (B, T, N)
    """
    if x.dim() != 2:
        raise ValueError(f"expected x of shape (B, T); got {tuple(x.shape)}")
    if A_bar.dim() != 3 or A_bar.shape[1] != A_bar.shape[2]:
        raise ValueError(f"expected A_bar (B, N, N); got {tuple(A_bar.shape)}")
    if B_bar.dim() != 2 or B_bar.shape[1] != A_bar.shape[1]:
        raise ValueError(f"expected B_bar (B, N); got {tuple(B_bar.shape)}")
    x = _apply_coast(x, coast_mask)
    B, T = x.shape
    N = A_bar.shape[1]
    if A_bar.shape[0] != B or B_bar.shape[0] != B:
        raise ValueError(
            f"batch mismatch: x={B}, A_bar={A_bar.shape[0]}, B_bar={B_bar.shape[0]}"
        )
    c = x.new_zeros(B, N)
    outs = []
    AT = A_bar.transpose(-1, -2)   # (B, N, N)
    for t in range(T):
        # c_{t+1} = A_bar c_t + B_bar x_t (per-batch)
        c = torch.bmm(c.unsqueeze(1), AT).squeeze(1) + x[:, t:t + 1] * B_bar
        outs.append(c)
    return torch.stack(outs, dim=1)


def run_backward_hippo_torch_batched(
    x: torch.Tensor,
    A_bar: torch.Tensor,
    B_bar: torch.Tensor,
    coast_mask: "torch.Tensor | None" = None,
) -> torch.Tensor:
    """Batched backward scan; same shapes as :func:`run_forward_hippo_torch_batched`."""
    x_rev = x.flip(-1)
    cm_rev = coast_mask.flip(-1) if coast_mask is not None else None
    c_rev = run_forward_hippo_torch_batched(x_rev, A_bar, B_bar, coast_mask=cm_rev)
    return c_rev.flip(1)
