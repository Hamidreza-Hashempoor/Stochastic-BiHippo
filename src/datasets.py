"""Synthetic datasets used by the released experiments.

Only the in-code generators are shipped here (Multi-sine and Regime-switch,
plus two small extra variants), so no download or cache folder is needed.
"""
from __future__ import annotations

from typing import Dict

import numpy as np


def load_synthetic(cfg: dict) -> Dict:
    """Generate one synthetic dataset, split it, and z-score it.

    Each of the ``n_series`` realizations is one window of length T (no
    re-windowing of a long series, so there is no overlap leakage).
    ``dataset.signal_type`` selects the generator:

    * ``multi_sine_trend`` -- ``x(t) = sum_k a_k sin(2 pi f_k t + phi_k)``
      plus a random per-series linear trend; phases are i.i.d. uniform.
    * ``regime_switching`` -- four consecutive regions per window (cubic
      polynomial, exponential transient, Brownian-like drift, high-frequency
      sinusoid), blended at the borders by a raised-cosine envelope.
    * ``periodic_extrap`` / ``sine`` -- extra variants kept for completeness.

    Optional i.i.d. Gaussian noise (``noise_std``) is added at the end. The
    train/val/test split is by series in order (``train_ratio``,
    ``val_ratio``, test = the rest); normalization statistics come from the
    train split only.
    """
    dataset_cfg = cfg["dataset"]
    T = int(dataset_cfg["window_length"])
    n_series = int(dataset_cfg.get("n_series", 1024))
    signal_type = dataset_cfg.get("signal_type", "multi_sine_trend")
    freqs = list(dataset_cfg.get("frequencies", [3, 7]))
    amps = list(dataset_cfg.get("amplitudes", [1.0, 0.5]))
    trend = float(dataset_cfg.get("trend_strength", 0.0))
    noise_std = float(dataset_cfg.get("noise_std", 0.0))
    normalize = bool(dataset_cfg.get("normalize", True))
    seed = int(dataset_cfg.get("seed", 0))

    rng = np.random.default_rng(seed)
    t_grid = np.linspace(0.0, 1.0, T, endpoint=False, dtype=np.float64)
    series = np.zeros((n_series, T), dtype=np.float64)
    if signal_type not in (
        "multi_sine_trend", "sine", "regime_switching", "periodic_extrap",
    ):
        raise ValueError(f"unknown synthetic signal_type: {signal_type!r}")
    if signal_type == "regime_switching":
        regime_cfg = dataset_cfg.get("regime_switching", {}) or {}
        overlap = int(regime_cfg.get("overlap_frames", 8))
        poly_coef_range = float(regime_cfg.get("poly_coef_range", 1.0))
        exp_amp_range = list(regime_cfg.get("exp_amplitude_range", [0.5, 1.5]))
        exp_decay_range = list(regime_cfg.get("exp_decay_range", [0.1, 0.3]))
        drift_sigma = float(regime_cfg.get("drift_sigma", 1.0))
        sine_freq_choices = list(regime_cfg.get("sine_freq_choices", [6, 7, 8, 9, 10]))
        sine_amp_range = list(regime_cfg.get("sine_amplitude_range", [0.8, 1.2]))
        region_scale = float(regime_cfg.get("region_scale", 1.0))
        K_regions = 4
        T_reg = T // K_regions

        def raised_cosine_envelope(length: int, overlap_n: int) -> np.ndarray:
            w = np.ones(length, dtype=np.float64)
            overlap_n = max(0, min(overlap_n, length // 2))
            if overlap_n > 0:
                ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(overlap_n) / overlap_n))
                w[:overlap_n] = ramp
                w[-overlap_n:] = ramp[::-1]
            return w

        envelope = raised_cosine_envelope(T_reg, overlap)

        # Region 1 (LegT-favoured): cubic polynomial trend on local tau in [0,1]
        tau_reg = np.linspace(0.0, 1.0, T_reg, endpoint=False, dtype=np.float64)
        c3 = rng.uniform(-poly_coef_range, poly_coef_range, size=(n_series, 1))
        c2 = rng.uniform(-poly_coef_range, poly_coef_range, size=(n_series, 1))
        c1 = rng.uniform(-poly_coef_range, poly_coef_range, size=(n_series, 1))
        c0 = rng.uniform(-poly_coef_range, poly_coef_range, size=(n_series, 1))
        f_poly = c3 * tau_reg[None, :] ** 3 + c2 * tau_reg[None, :] ** 2 \
            + c1 * tau_reg[None, :] + c0

        # Region 2 (LagT-favoured): exponential transient
        amp_exp = rng.uniform(exp_amp_range[0], exp_amp_range[1], size=(n_series, 1))
        sign_exp = rng.choice([-1.0, 1.0], size=(n_series, 1))
        tau_decay = rng.uniform(exp_decay_range[0], exp_decay_range[1], size=(n_series, 1))
        f_exp = sign_exp * amp_exp * np.exp(-tau_reg[None, :] / tau_decay)

        # Region 3 (LegS-favoured): Brownian-like long-memory drift
        increments = rng.normal(0.0, 1.0, size=(n_series, T_reg))
        walk = np.cumsum(increments, axis=1)
        walk = walk - walk.mean(axis=1, keepdims=True)
        walk_amp = np.maximum(np.abs(walk).max(axis=1, keepdims=True), 1e-6)
        f_drift = drift_sigma * walk / walk_amp

        # Region 4 (Fourier-favoured): high-frequency sinusoid
        freq_choice = rng.choice(sine_freq_choices, size=(n_series, 1)).astype(np.float64)
        amp_sin = rng.uniform(sine_amp_range[0], sine_amp_range[1], size=(n_series, 1))
        phase_sin = rng.uniform(0.0, 2.0 * np.pi, size=(n_series, 1))
        f_sine = amp_sin * np.sin(
            2.0 * np.pi * freq_choice * tau_reg[None, :] + phase_sin
        )

        components = [f_poly, f_exp, f_drift, f_sine]
        for k, comp in enumerate(components):
            start = k * T_reg
            stop = start + T_reg
            series[:, start:stop] = region_scale * comp * envelope[None, :]
        # Final partial slice if T % 4 != 0 — leave as zeros (rare; T=256 → exact).
    elif signal_type == "periodic_extrap":
        # Long-range periodic extrapolation regime. Each series is a sum of
        # `n_harmonics` sinusoids whose frequency, amplitude and phase are
        # drawn INDEPENDENTLY PER SERIES (plus an optional per-series linear
        # trend). Because the frequency is per-series random, a model cannot
        # memorise a single global frequency — it must infer it from the
        # visible context and continue it across the gap. With a long
        # contiguous mask spanning many periods, linear interpolation degrades
        # to a flat line and gated RNNs lose phase coherence, while a Fourier
        # HiPPO scan that coasts autonomously through the gap continues the
        # captured oscillation.
        pe_cfg = dataset_cfg.get("periodic_extrap", {}) or {}
        freq_range = list(pe_cfg.get("freq_range", [5.0, 20.0]))
        amp_range = list(pe_cfg.get("amplitude_range", [0.8, 1.2]))
        n_harmonics = int(pe_cfg.get("n_harmonics", 1))
        pe_trend = float(pe_cfg.get("trend_strength", trend))
        for _h in range(max(1, n_harmonics)):
            f_h = rng.uniform(freq_range[0], freq_range[1], size=(n_series, 1))
            a_h = rng.uniform(amp_range[0], amp_range[1], size=(n_series, 1))
            ph_h = rng.uniform(0.0, 2.0 * np.pi, size=(n_series, 1))
            series += a_h * np.sin(2.0 * np.pi * f_h * t_grid[None, :] + ph_h)
        if pe_trend != 0.0:
            per_series_trend = rng.uniform(-pe_trend, pe_trend, size=(n_series, 1))
            series += per_series_trend * t_grid[None, :]
    elif signal_type == "sine":
        freqs = [freqs[0]]
        amps = [1.0]
        for f, a in zip(freqs, amps):
            phases = rng.uniform(0.0, 2.0 * np.pi, size=(n_series, 1))
            series += a * np.sin(2.0 * np.pi * f * t_grid[None, :] + phases)
        if trend != 0.0:
            per_series_trend = rng.uniform(-trend, trend, size=(n_series, 1))
            series += per_series_trend * t_grid[None, :]
    else:  # multi_sine_trend
        for f, a in zip(freqs, amps):
            phases = rng.uniform(0.0, 2.0 * np.pi, size=(n_series, 1))
            series += a * np.sin(2.0 * np.pi * f * t_grid[None, :] + phases)
        if trend != 0.0:
            per_series_trend = rng.uniform(-trend, trend, size=(n_series, 1))
            series += per_series_trend * t_grid[None, :]
    if noise_std > 0.0:
        series += rng.normal(0.0, noise_std, size=series.shape)
    series = series.astype(np.float32)

    n = series.shape[0]
    train_r = float(dataset_cfg["train_ratio"])
    val_r = float(dataset_cfg["val_ratio"])
    n_train = int(round(train_r * n))
    n_val = int(round(val_r * n))
    n_test = n - n_train - n_val

    train_clean = series[:n_train]
    val_clean = series[n_train : n_train + n_val]
    test_clean = series[n_train + n_val :]

    if normalize:
        mean = float(train_clean.mean())
        std = float(train_clean.std() + 1e-8)
        train_clean = (train_clean - mean) / std
        val_clean = (val_clean - mean) / std
        test_clean = (test_clean - mean) / std
    else:
        mean, std = 0.0, 1.0

    return {
        "train_clean": train_clean,
        "val_clean": val_clean,
        "test_clean": test_clean,
        "normalization": {"mean": mean, "std": std},
        "channel": signal_type,
        "window_length": T,
        "meta": {
            "rows_total": int(n * T),
            "rows_after_ffill_valid": int(n * T),
            "windows_total": int(n),
            "windows_after_filter": int(n),
            "n_train": int(n_train),
            "n_val": int(n_val),
            "n_test": int(n_test),
            "signal_type": signal_type,
            "frequencies": freqs,
            "amplitudes": amps,
            "trend_strength": trend,
            "noise_std": noise_std,
            "seed": seed,
            "regime_switching": (
                {
                    "K_regions": 4,
                    "T_per_region": T // 4,
                    "overlap_frames": int(
                        (dataset_cfg.get("regime_switching", {}) or {}).get(
                            "overlap_frames", 8
                        )
                    ),
                    "region_order": ["legt_poly", "lagt_exp", "legs_drift", "fourier_sine"],
                }
                if signal_type == "regime_switching"
                else None
            ),
        },
    }


def load_dataset(cfg: dict) -> Dict:
    """Dispatch on cfg['dataset']['name'] (only ``"synthetic"`` is shipped)."""
    name = cfg["dataset"]["name"]
    if name == "synthetic":
        return load_synthetic(cfg)
    raise ValueError(f"unknown dataset: {name!r} (this release ships 'synthetic' only)")
