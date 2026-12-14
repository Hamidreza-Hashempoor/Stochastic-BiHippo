"""Window corruption: four mask types (block / random / channel / forecasting) x two fill modes.

Mask types
----------
- "block":   one contiguous missing block per window, random location per
             window.
- "random":  scattered missing positions, drawn uniformly without replacement,
             independently per window.
- "channel": blackout — a single shared contiguous outage; the SAME slice is
             masked in every window of the split.
- "forecasting": right-aligned contiguous missing block per window — the block
             always ends at the last step, so no observation lies beyond the
             forecast origin (forecasting as the boundary case of imputation).
             Length randomness matches "block" (per-window rng, same
             missing_ratio semantics); only the start is deterministic
             (T - L).

The missing extent is controlled by ``missing_ratio`` (fraction of T, default
0.3). A config that instead carries ``min_block_ratio``/``max_block_ratio``
and no ``missing_ratio`` draws a per-window ratio uniformly from that range
for the "block" and "forecasting" types.

Fill modes (``mode``): "missing_block" replaces masked values with the constant
``mask_value``; "noisy_block" adds Gaussian noise (``noise_std``) at masked
positions while keeping the underlying values.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np

MASK_TYPES = ("block", "random", "channel", "forecasting")
DEFAULT_MISSING_RATIO = 0.3


def _missing_len(cfg: dict, T: int, rng: np.random.Generator, mask_type: str) -> int:
    """Number of masked positions for one window.

    ``missing_ratio`` may be a fixed fraction (e.g. 0.3) or a ``[min, max]``
    range, in which case a per-window ratio is drawn uniformly from it —
    one rng call per window, before the block location is drawn.
    """
    ratio = cfg.get("missing_ratio")
    if ratio is None:
        if mask_type in ("block", "forecasting") and "min_block_ratio" in cfg and "max_block_ratio" in cfg:
            # Fallback: per-window ratio drawn from the configured range.
            ratio = rng.uniform(float(cfg["min_block_ratio"]), float(cfg["max_block_ratio"]))
        else:
            ratio = DEFAULT_MISSING_RATIO
    elif isinstance(ratio, (list, tuple)):
        if len(ratio) != 2:
            raise ValueError(f"missing_ratio range must be [min, max]; got {ratio!r}")
        ratio = rng.uniform(float(ratio[0]), float(ratio[1]))
    ratio = float(ratio)
    return max(1, min(T - 1, int(round(ratio * T))))


def make_mask(
    n: int, T: int, cfg: dict, seed: int, mask_type: str = "block"
) -> np.ndarray:
    """Build an (n, T) boolean missingness mask of the requested type.

    Args:
        n: number of windows.
        T: window length.
        cfg: corruption config (missing_ratio or min/max block ratios).
        seed: base seed; window i uses seed + i ("channel" uses seed alone so
            the shared outage is identical for every window of the split).
        mask_type: "block", "random", "channel", or "forecasting".
    """
    if mask_type not in MASK_TYPES:
        raise ValueError(f"unsupported mask_type: {mask_type!r} (expected one of {MASK_TYPES})")
    mask = np.zeros((n, T), dtype=bool)

    if mask_type == "channel":
        rng = np.random.default_rng(seed)
        L = _missing_len(cfg, T, rng, mask_type)
        start = int(rng.integers(0, T - L + 1))
        mask[:, start:start + L] = True
        return mask

    for i in range(n):
        rng = np.random.default_rng(seed + i)
        L = _missing_len(cfg, T, rng, mask_type)
        if mask_type == "block":
            start = int(rng.integers(0, T - L + 1))
            mask[i, start:start + L] = True
        elif mask_type == "forecasting":
            # Right-aligned block: everything beyond the forecast origin is
            # missing, so no future observation reaches the model.
            mask[i, T - L:] = True
        else:  # random
            idx = rng.choice(T, size=L, replace=False)
            mask[i, idx] = True
    return mask


def corrupt_windows(
    x_clean: np.ndarray, cfg: dict, seed: int, mask_type: str = "block"
) -> Tuple[np.ndarray, np.ndarray]:
    """Corrupt each window with the requested mask type and fill mode.

    Args:
        x_clean: (N_windows, T) clean signal.
        cfg: corruption config (mode, mask_value, missing_ratio or
            min/max_block_ratio, noise_std).
        seed: base seed (see make_mask for per-window seeding).
        mask_type: "block", "random", "channel", or "forecasting".

    Returns:
        x_corrupted: (N_windows, T) — corrupted signal.
        mask:        (N_windows, T) bool — True where the window was corrupted.
    """
    if x_clean.ndim != 2:
        raise ValueError(f"expected (N, T); got shape {x_clean.shape}")
    mode = cfg["mode"]
    if mode not in ("missing_block", "noisy_block"):
        raise ValueError(f"unsupported corruption mode: {mode!r}")

    N, T = x_clean.shape
    mask_value = float(cfg["mask_value"])
    noise_std = float(cfg.get("noise_std", 0.0))

    mask = make_mask(N, T, cfg, seed, mask_type)
    x_corrupted = x_clean.copy()
    if mode == "missing_block":
        x_corrupted[mask] = mask_value
    else:  # noisy_block
        rng = np.random.default_rng(seed + 987_654)
        noise = rng.normal(0.0, noise_std, size=int(mask.sum())).astype(x_clean.dtype)
        x_corrupted[mask] = x_clean[mask] + noise
    return x_corrupted, mask


def resolve_mask_types(cfg: dict) -> list:
    """Read the mask-type list from a corruption config (default: all three)."""
    types = cfg.get("mask_types", list(MASK_TYPES))
    if isinstance(types, str):
        types = [types]
    types = list(types)
    for t in types:
        if t not in MASK_TYPES:
            raise ValueError(f"unsupported mask_type in config: {t!r} (expected subset of {MASK_TYPES})")
    if not types:
        raise ValueError("corruption.mask_types must not be empty")
    return types
