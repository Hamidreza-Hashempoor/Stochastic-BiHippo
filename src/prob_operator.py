"""Probabilistic HiPPO operator.

Two flavours:

- **Basis-parameter uncertainty** via :class:`ProbabilisticBasisParams`.
  A LogNormal posterior over a single positive scalar parameter — currently
  LegT's ``theta`` and Fourier's ``theta`` (which controls all per-block
  frequencies ``omega_k = 2π(k+1)/theta`` and the leak ``1/theta``). The
  posterior is parameterised in log-space so samples are strictly positive.
- **Operator uncertainty** via diagonal Gaussian noise on the
  discretised ``A_bar`` (diagonal) and full ``B_bar`` inside
  :class:`ProbabilisticHiPPOOperator`. Reparameterisation gradients;
  prior centred on the deterministic value.

Both can be active simultaneously (``uncertainty_target = "full"``): the
basis parameter is sampled first, then the discretised matrices are
perturbed.

The operator class also exposes:
  - ``sample()``        — returns ``(A_bar, B_bar)`` for a fresh MC draw
  - ``mean()``          — returns the deterministic ``(A_bar_det, B_bar_det)``
  - ``kl()``            — analytical KL summed over all variational params
  - ``current_dt``      — the discretisation step used to rebuild matrices

Deterministic runs bypass this module entirely (they keep using
the numpy path in [`src/hippo.py`](src/hippo.py)).
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.hippo import (
    chebyshev_matrices_torch,
    discretize_bilinear_torch,
    fourier_matrices_torch,
    lags_matrices_torch,
    lagt_matrices_torch,
    legs_matrices_torch,
    legt_matrices_torch,
)
from src.probabilistic import kl_gaussian_gaussian, orthogonality_penalty


# ============================================================ basis params

# Builders that take a positive scalar ``theta`` argument.
_TORCH_BASIS_BUILDERS = {
    "legt": legt_matrices_torch,
    "fourier": fourier_matrices_torch,
    "lagt": lagt_matrices_torch,
    "chebyshev": chebyshev_matrices_torch,
}
# Builders that are parameter-free (no scalar theta → only operator
# uncertainty is meaningful for these bases).
_TORCH_BASIS_BUILDERS_PARAMFREE = {
    "legs": legs_matrices_torch,
    "lags": lags_matrices_torch,
}
# Union — every basis the prob operator can build matrices for.
_TORCH_BASIS_ALL = {**_TORCH_BASIS_BUILDERS, **_TORCH_BASIS_BUILDERS_PARAMFREE}


def supported_prob_basis(basis_name: str) -> bool:
    """Return True for any basis the operator can sample / discretise in
    torch — i.e. both parameter-bearing ({legt, fourier, lagt,
    chebyshev}) and parameter-free ({legs, lags}) bases."""
    return basis_name.lower() in _TORCH_BASIS_ALL


def has_basis_parameter(basis_name: str) -> bool:
    """True if the basis has a positive scalar parameter we can put a
    LogNormal posterior on."""
    return basis_name.lower() in _TORCH_BASIS_BUILDERS


class ProbabilisticBasisParams(nn.Module):
    """LogNormal posterior over a single positive basis parameter.

    Parameters
    ----------
    basis_name        : ``"legt"`` or ``"fourier"``
    param_init        : deterministic value (prior mean for the underlying
                        Normal, in log-space)
    prior_sigma       : prior std on the *underlying* Normal in log-space
                        (interpret as a coefficient-of-variation on theta)
    posterior_init_std: initial std for the variational posterior on the
                        underlying Normal (≈ 0 ⇒ collapses to prior mean)
    """

    def __init__(
        self,
        basis_name: str,
        param_init: float,
        prior_sigma: float = 0.01,
        posterior_init_std: float = 1e-3,
        min_std: float = 1e-5,
    ):
        super().__init__()
        basis_name = basis_name.lower()
        if basis_name not in _TORCH_BASIS_BUILDERS:
            raise NotImplementedError(
                f"basis {basis_name!r} has no scalar parameter to put a "
                f"LogNormal posterior on. Parameter-free bases (legs, lags) "
                f"can still use operator-only uncertainty."
            )
        self.basis_name = basis_name
        self.min_std = float(min_std)

        # Variational params (initial mean = deterministic, std small).
        self.log_mu_q = nn.Parameter(torch.tensor(float(math.log(float(param_init)))))
        # Parameterise log_sigma_q through softplus to keep it positive without
        # breaking the gradient. Map a "desired init std" → raw param value.
        init_raw = float(_inv_softplus(max(posterior_init_std - min_std, 1e-8)))
        self.log_sigma_q_raw = nn.Parameter(torch.tensor(init_raw))

        # Prior (fixed): centred at the deterministic value, in log-space.
        self.register_buffer("prior_log_mu", torch.tensor(float(math.log(float(param_init)))))
        self.register_buffer("prior_log_sigma", torch.tensor(float(prior_sigma)))

    @property
    def sigma_q(self) -> torch.Tensor:
        return F.softplus(self.log_sigma_q_raw) + self.min_std

    def sample(self) -> torch.Tensor:
        """Draw a positive sample of the basis parameter."""
        eps = torch.randn_like(self.log_mu_q)
        log_theta = self.log_mu_q + self.sigma_q * eps
        return torch.exp(log_theta)

    def mean(self) -> torch.Tensor:
        """Posterior median (== exp(mu_q))."""
        return torch.exp(self.log_mu_q)

    def kl(self) -> torch.Tensor:
        """KL[q || p] under the underlying Normal in log-space (== KL on
        the LogNormals themselves; Jacobian cancels)."""
        return kl_gaussian_gaussian(
            self.log_mu_q, self.sigma_q,
            self.prior_log_mu, self.prior_log_sigma,
        )

    def diag_arrays(self) -> dict:
        """Read-only snapshot of the trained variational state — for plotting.

        Returns scalars only; no autograd. Used by the experiment driver
        to write per-method ``.npz`` diagnostics consumed by
        inspection of the basis-scale posterior.
        """
        return {
            "kind": "basis_params",
            "basis_name": str(self.basis_name),
            "theta_init": float(math.exp(float(self.prior_log_mu.detach().cpu()))),
            "log_mu_q": float(self.log_mu_q.detach().cpu()),
            "sigma_q": float(self.sigma_q.detach().cpu()),
            "prior_log_mu": float(self.prior_log_mu.detach().cpu()),
            "prior_sigma": float(self.prior_log_sigma.detach().cpu()),
        }


def _inv_softplus(y: float) -> float:
    """Numerical inverse of softplus for a positive scalar."""
    if y > 20:
        return y          # softplus ≈ identity for large input
    return math.log(math.expm1(y))


# ================================================== basis-coefficient sampling

class ProbabilisticBasisCoefficients(nn.Module):
    """Finite-coefficient perturbation of the orthogonal basis.

    The perturbed basis is

        P_n(x) = p_n(x) + sum_m alpha_{n, m} p_m(x),       (1)

    i.e. ``P = T p`` with ``T = I + alpha``. Because the original
    ``{p_n}`` is orthonormal, the HiPPO recurrence on the perturbed state
    ``c_pert = T c_det`` yields the *exact* algebraic identities

        A_bar_pert = T A_bar T^{-1},     B_bar_pert = T B_bar,

    and the Gram matrix of the perturbed basis is ``G = T T^T``. The
    orthogonality regulariser ``lambda_orth * ||T T^T - I||_F^2`` keeps
    ``T`` close to an orthogonal transformation, so the perturbed basis
    stays well-conditioned.

    This is the auxiliary-basis form of finite-coefficient perturbation
    with the auxiliary functions
    chosen to be the original basis itself (``r_j = p_j``).

    Variational posterior: ``alpha_{n,m} ~ N(mu[n,m], sigma[n,m]^2)``
    parameterised by a free mean tensor and a softplus'd raw scale.
    Prior: ``alpha_{n,m} ~ N(0, sigma_basis^2)`` — fixed, centred on the
    deterministic basis. With ``mu`` initialised to 0 and ``sigma_q``
    initialised to ``posterior_init_std``, the sampled ``alpha`` is
    effectively zero, ``T ≈ I``, and ``(A_bar_pert, B_bar_pert)`` reduces
    to ``(A_bar_det, B_bar_det)`` — the deterministic reduction.
    """

    def __init__(
        self,
        N: int,
        prior_sigma: float = 0.05,
        posterior_init_std: float = 1e-3,
        min_std: float = 1e-5,
    ):
        super().__init__()
        self.N = int(N)
        self.min_std = float(min_std)
        # mu_alpha init = 0 so the initial sample is alpha ≈ 0 → T ≈ I.
        self.mu_alpha = nn.Parameter(torch.zeros(self.N, self.N))
        init_raw = float(_inv_softplus(max(posterior_init_std - min_std, 1e-8)))
        self.log_sigma_alpha_raw = nn.Parameter(torch.full((self.N, self.N), init_raw))
        self.register_buffer("prior_sigma", torch.tensor(float(prior_sigma)))

    @property
    def sigma_alpha(self) -> torch.Tensor:
        return F.softplus(self.log_sigma_alpha_raw) + self.min_std

    def _eye(self, like: torch.Tensor) -> torch.Tensor:
        return torch.eye(self.N, dtype=like.dtype, device=like.device)

    def sample_T(self) -> torch.Tensor:
        """Draw ``T = I + alpha`` with ``alpha`` reparameterised."""
        eps = torch.randn_like(self.mu_alpha)
        alpha = self.mu_alpha + self.sigma_alpha * eps
        return self._eye(alpha) + alpha

    def mean_T(self) -> torch.Tensor:
        return self._eye(self.mu_alpha) + self.mu_alpha

    @staticmethod
    def apply_T(T: torch.Tensor, A_bar: torch.Tensor, B_bar: torch.Tensor):
        """Similarity transform of the discretised HiPPO pair.

        ``A_bar_pert = T A_bar T^{-1}``, ``B_bar_pert = T B_bar``.
        Both directions of similarity are preserved through bilinear
        discretisation, so applying ``T`` here is equivalent to applying
        it to the continuous ``(A, B)`` and re-discretising.
        """
        T_inv = torch.linalg.inv(T)
        A_pert = T @ A_bar @ T_inv
        B_pert = T @ B_bar
        return A_pert, B_pert

    def kl(self) -> torch.Tensor:
        """KL[q(alpha) || p(alpha)] summed over (N, N) entries.

        ``q = N(mu, sigma^2)``, ``p = N(0, prior_sigma^2)``.
        """
        zeros = torch.zeros_like(self.mu_alpha)
        prior_sigma_full = self.prior_sigma.expand_as(self.mu_alpha)
        return kl_gaussian_gaussian(self.mu_alpha, self.sigma_alpha, zeros, prior_sigma_full)

    def orth_penalty_from_T(self, T: torch.Tensor) -> torch.Tensor:
        """``||T T^T - I||_F^2`` — call with the sampled (or mean) T."""
        return orthogonality_penalty(T)

    def diag_arrays(self) -> dict:
        """Read-only snapshot — for plotting.

        Returns the (N, N) variational mean and std of ``alpha``, plus the
        scalar prior std. Consumed by
        inspection of the perturbed basis.
        """
        return {
            "kind": "basis_coefficients",
            "N": int(self.N),
            "mu_alpha": self.mu_alpha.detach().cpu().numpy(),
            "sigma_alpha": self.sigma_alpha.detach().cpu().numpy(),
            "prior_sigma": float(self.prior_sigma.detach().cpu()),
        }


# ======================================================== amortised posterior

class AmortizedPosterior(nn.Module):
    """Amortised encoder ``q_phi(theta, alpha | x_corr, mask)``.

    A small shared backbone maps each window
    ``(x_corr_b, mask_b) in R^(2T)`` to a hidden representation; two
    heads then emit:

      * ``theta_head``: ``(mu_q, log_sigma_q)`` per window — the
        LogNormal posterior moments for the basis parameter
        :math:`\\theta`.
      * ``alpha_head``: ``(mu_q, log_sigma_q)`` per window per
        ``(n, m)`` entry of the basis-coefficient perturbation matrix.

    The encoder replaces the per-parameter ``nn.Parameter`` moments of
    :class:`ProbabilisticBasisParams` and
    :class:`ProbabilisticBasisCoefficients` when
    ``posterior.amortized = true``. Samples become batch-shaped — the
    consumer must batch the recurrence (see
    :func:`src.prob_recurrence.run_forward_hippo_torch_batched`).

    Heads can be selectively disabled via ``emit_theta`` /
    ``emit_alpha`` so the encoder can serve operators that only have a
    basis-coefficient path (e.g. LegS/LagS, which carry no scalar parameter).
    """

    def __init__(
        self,
        T: int,
        N: int,
        hidden_dim: int = 64,
        emit_theta: bool = True,
        emit_alpha: bool = True,
        theta_log_init: float = 0.0,
        min_std: float = 1e-5,
    ):
        super().__init__()
        if not (emit_theta or emit_alpha):
            raise ValueError("AmortizedPosterior needs at least one of theta / alpha heads")
        self.T = int(T)
        self.N = int(N)
        self.emit_theta = bool(emit_theta)
        self.emit_alpha = bool(emit_alpha)
        self.min_std = float(min_std)
        self.enc = nn.Sequential(
            nn.Linear(2 * self.T, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        # log_mu_theta initialised to log(theta_init); log_sigma init very small.
        if self.emit_theta:
            self.theta_head = nn.Linear(hidden_dim, 2)
            with torch.no_grad():
                self.theta_head.weight.zero_()
                self.theta_head.bias[0] = float(theta_log_init)
                self.theta_head.bias[1] = float(_inv_softplus(1e-3))
        if self.emit_alpha:
            self.alpha_head = nn.Linear(hidden_dim, 2 * self.N * self.N)
            with torch.no_grad():
                self.alpha_head.weight.zero_()
                # First half = mu_alpha (zero init), second half = raw log-sigma.
                init_raw = float(_inv_softplus(1e-3))
                bias = self.alpha_head.bias
                bias.zero_()
                bias[self.N * self.N:].fill_(init_raw)

    def forward(self, x_corr: torch.Tensor, mask: torch.Tensor) -> dict:
        """Run the encoder on a minibatch of windows.

        Parameters
        ----------
        x_corr : (B, T)
        mask   : (B, T) — bool or float

        Returns
        -------
        dict with keys (only those for which the head is active):
          - ``"theta_log_mu"``: (B,)
          - ``"theta_sigma"``:  (B,)   (positive)
          - ``"alpha_mu"``:     (B, N, N)
          - ``"alpha_sigma"``:  (B, N, N)
        """
        if x_corr.dim() != 2 or x_corr.shape[1] != self.T:
            raise ValueError(
                f"x_corr must be (B, T={self.T}); got {tuple(x_corr.shape)}"
            )
        feats = torch.cat([x_corr, mask.float()], dim=-1)   # (B, 2T)
        h = self.enc(feats)                                  # (B, H)
        out: dict = {}
        if self.emit_theta:
            th = self.theta_head(h)                          # (B, 2)
            out["theta_log_mu"] = th[..., 0]
            out["theta_sigma"] = F.softplus(th[..., 1]) + self.min_std
        if self.emit_alpha:
            B = h.shape[0]
            al = self.alpha_head(h).view(B, 2, self.N, self.N)
            out["alpha_mu"] = al[:, 0]                       # (B, N, N)
            out["alpha_sigma"] = F.softplus(al[:, 1]) + self.min_std
        return out


# ============================================================ operator

class ProbabilisticHiPPOOperator(nn.Module):
    """Holds the deterministic ``(A_bar_det, B_bar_det)`` plus optional
    variational uncertainty on either the basis parameter or the
    discretised matrices. Switched by ``uncertainty_target``.
    """

    VALID_TARGETS = {
        "none", "theta", "frequency", "a", "b", "a_b",
        "basis_coefficients", "basis_functions",
        "full",
    }

    def __init__(
        self,
        basis_name: str,
        N: int,
        theta: float,
        dt: float,
        prob_cfg: dict,
        uncertainty_target: str = "theta",
        T_window: int = 0,
    ):
        super().__init__()
        basis_name = basis_name.lower()
        if basis_name not in _TORCH_BASIS_ALL:
            raise NotImplementedError(
                f"basis {basis_name!r} not supported; available: {sorted(_TORCH_BASIS_ALL.keys())}"
            )
        uncertainty_target = uncertainty_target.lower()
        if uncertainty_target not in self.VALID_TARGETS:
            raise ValueError(
                f"uncertainty_target must be in {self.VALID_TARGETS}; got {uncertainty_target!r}"
            )
        # "basis_functions" is the config-facing name for this; internally
        # we treat it as the same code path as "basis_coefficients".
        if uncertainty_target == "basis_functions":
            uncertainty_target = "basis_coefficients"
        self.basis_name = basis_name
        self.N = int(N)
        self.theta_init = float(theta)
        self.dt = float(dt)
        self.uncertainty_target = uncertainty_target
        self.T_window = int(T_window)

        prior = prob_cfg.get("prior", {})
        posterior = prob_cfg.get("posterior", {})
        reg = prob_cfg.get("regularization", {})
        self.rho_max = float(reg.get("rho_max", 1.0))
        self.min_std = float(posterior.get("min_std", 1e-5))
        # Amortised posterior on the alpha matrix. Theta keeps
        # its global posterior even when amortised=true (theta is a single
        # scalar; per-window inference is most meaningful for the high-dim
        # alpha matrix). Activated only when basis_coeffs are active AND
        # a window length is supplied.
        self.amortized = bool(posterior.get("amortized", False))

        # Basis-parameter posterior (active when target hits theta or full).
        wants_param = uncertainty_target in {"theta", "frequency", "full"}
        # Operator noise: diagonal on A_bar, full on B_bar.
        operator_active = uncertainty_target in {"a", "b", "a_b", "full"}
        # Finite-coefficient basis perturbation. Active alone
        # ("basis_coefficients") or stacked on the other two under "full".
        basis_coeffs_active = uncertainty_target in {"basis_coefficients", "full"}
        if wants_param and not has_basis_parameter(basis_name):
            if uncertainty_target == "full":
                # silently downgrade: keep operator perturbation only
                wants_param = False
            else:
                raise ValueError(
                    f"basis {basis_name!r} has no scalar parameter; use "
                    f"uncertainty_target='a_b' (operator) instead of "
                    f"{uncertainty_target!r}"
                )
        if wants_param:
            sigma_param_key = (
                "sigma_frequency" if basis_name == "fourier" else "sigma_theta"
            )
            self.basis_params: Optional[ProbabilisticBasisParams] = ProbabilisticBasisParams(
                basis_name=basis_name,
                param_init=theta,
                prior_sigma=float(prior.get(sigma_param_key, 0.01)),
                posterior_init_std=float(posterior.get("init_std", 1e-3)),
                min_std=self.min_std,
            )
        else:
            self.basis_params = None

        # Finite-coefficient basis perturbation.
        self.basis_coeffs_active = basis_coeffs_active
        # Effective amortisation flag: only meaningful when alpha is
        # active AND a window length is known. Falls back to the
        # free-parameter ProbabilisticBasisCoefficients otherwise.
        self._amortized_alpha_active = (
            self.amortized and basis_coeffs_active and self.T_window > 0
        )
        if basis_coeffs_active and not self._amortized_alpha_active:
            self.basis_coeffs: Optional[ProbabilisticBasisCoefficients] = ProbabilisticBasisCoefficients(
                N=self.N,
                prior_sigma=float(prior.get("sigma_basis", 0.05)),
                posterior_init_std=float(posterior.get("init_std", 1e-3)),
                min_std=self.min_std,
            )
        else:
            self.basis_coeffs = None
        if self._amortized_alpha_active:
            self.amort_alpha: Optional[AmortizedPosterior] = AmortizedPosterior(
                T=self.T_window, N=self.N,
                hidden_dim=int(posterior.get("amortized_hidden_dim", 64)),
                emit_theta=False, emit_alpha=True,
                min_std=self.min_std,
            )
            # Prior on alpha (fixed Gaussian centred on 0) — same as in
            # ProbabilisticBasisCoefficients.
            self.register_buffer(
                "amort_alpha_prior_sigma",
                torch.tensor(float(prior.get("sigma_basis", 0.05))),
            )
        else:
            self.amort_alpha = None
            self.amort_alpha_prior_sigma = None
        # Cached per-batch encoder output. Set by ``set_window`` before
        # ``sample()`` / ``mean()``; populated only when amortised.
        self._batch_alpha_mu: Optional[torch.Tensor] = None
        self._batch_alpha_sigma: Optional[torch.Tensor] = None
        self._batch_size: int = 0

        self.operator_active = operator_active
        if operator_active:
            prior_sigma_A = float(prior.get("sigma_A", 0.01))
            prior_sigma_B = float(prior.get("sigma_B", 0.01))
            init_std = float(posterior.get("init_std", 1e-3))
            init_raw = float(_inv_softplus(max(init_std - self.min_std, 1e-8)))
            self.diag_log_sigma_A = nn.Parameter(torch.full((self.N,), init_raw))
            self.full_log_sigma_B = nn.Parameter(torch.full((self.N,), init_raw))
            self.register_buffer("prior_sigma_A", torch.tensor(prior_sigma_A))
            self.register_buffer("prior_sigma_B", torch.tensor(prior_sigma_B))
        else:
            # Make linter happy — these are unused.
            self.diag_log_sigma_A = None
            self.full_log_sigma_B = None
            self.prior_sigma_A = None
            self.prior_sigma_B = None

        # Pre-compute the deterministic matrices once.
        A_det, B_det = self._build_AB(self.theta_init)
        A_bar_det, B_bar_det = discretize_bilinear_torch(A_det, B_det, self.dt)
        self.register_buffer("A_bar_det", A_bar_det.detach())
        self.register_buffer("B_bar_det", B_bar_det.detach())
        # Cached most-recently-sampled T; None until first sample().
        self._last_T: Optional[torch.Tensor] = None

    def _build_AB(self, theta) -> tuple:
        if self.basis_name in _TORCH_BASIS_BUILDERS:
            return _TORCH_BASIS_BUILDERS[self.basis_name](self.N, theta)
        # Parameter-free bases (legs / lags): ignore the supplied theta.
        A, B = _TORCH_BASIS_BUILDERS_PARAMFREE[self.basis_name](self.N)
        if self.basis_name == "legs":
            # legs_matrices returns the *positive* A by contract ("the LegS
            # runner negates when integrating", src/hippo.py) — the numpy path
            # discretizes -A/t per step. This fixed-dt path must negate too:
            # bilinear of the positive A has rho(A_bar) > 1 for every dt > 0
            # (e.g. 1.0645 at N=16, dt=1/256), which explodes over long windows.
            A = -A
        return A, B

    def set_window(self, x_corr: torch.Tensor, mask: torch.Tensor):
        """Run the amortised encoder once per minibatch and cache its
        moments. No-op when ``amortized=false``.
        """
        if not self._amortized_alpha_active:
            self._batch_alpha_mu = None
            self._batch_alpha_sigma = None
            self._batch_size = 0
            return
        out = self.amort_alpha(x_corr, mask)
        self._batch_alpha_mu = out["alpha_mu"]            # (B, N, N)
        self._batch_alpha_sigma = out["alpha_sigma"]
        self._batch_size = int(self._batch_alpha_mu.shape[0])

    def _sample_AB(self) -> tuple:
        """Apply the basis-parameter perturbation, then the
        basis-coefficient perturbation, then the operator noise.

        Returns either ``(A_bar, B_bar)`` of shape ``(N, N), (N,)`` in
        the global path, or the batched shapes ``(B, N, N), (B, N)``
        when the amortised alpha posterior is active.
        """
        # Step 1: basis parameter — stays global even under amortisation.
        # If the sampled θ produces a singular Tustin matrix the
        # bilinear discretisation can raise even after the hippo-level
        # Tikhonov+lstsq guard; fall back to the deterministic operator
        # for this step so the forward survives.
        if self.basis_params is not None:
            try:
                theta_sample = self.basis_params.sample()
                A, B = self._build_AB(theta_sample)
                A_bar, B_bar = discretize_bilinear_torch(A, B, self.dt)
            except (RuntimeError, torch._C._LinAlgError):
                if not getattr(self, "_p3_fallback_warned", False):
                    import warnings
                    warnings.warn(
                        f"_sample_AB({self.basis_name}): θ-resample discretisation "
                        "failed; falling back to deterministic A_bar/B_bar for this step.",
                        RuntimeWarning,
                    )
                    self._p3_fallback_warned = True
                A_bar = self.A_bar_det
                B_bar = self.B_bar_det
        else:
            A_bar = self.A_bar_det
            B_bar = self.B_bar_det

        # Step 1.5: basis-coefficient perturbation.
        try:
            if self._amortized_alpha_active:
                if self._batch_alpha_mu is None:
                    raise RuntimeError(
                        "AmortizedPosterior is active but set_window() was not called this forward."
                    )
                eps = torch.randn_like(self._batch_alpha_mu)
                alpha_b = self._batch_alpha_mu + self._batch_alpha_sigma * eps   # (B, N, N)
                T_b = torch.eye(self.N, dtype=alpha_b.dtype, device=alpha_b.device) + alpha_b
                self._last_T = T_b                                              # (B, N, N)
                T_b_inv = torch.linalg.inv(T_b)
                A_bar = T_b @ A_bar.unsqueeze(0) @ T_b_inv                      # (B, N, N)
                B_bar = (T_b @ B_bar.unsqueeze(0).unsqueeze(-1)).squeeze(-1)     # (B, N)
            elif self.basis_coeffs is not None:
                T = self.basis_coeffs.sample_T()
                self._last_T = T
                A_bar, B_bar = ProbabilisticBasisCoefficients.apply_T(T, A_bar, B_bar)
            else:
                self._last_T = None
        except (RuntimeError, torch._C._LinAlgError):
            if not getattr(self, "_p6_fallback_warned", False):
                import warnings
                warnings.warn(
                    f"_sample_AB({self.basis_name}): similarity-transform inversion "
                    "failed; falling back to deterministic A_bar/B_bar for this step.",
                    RuntimeWarning,
                )
                self._p6_fallback_warned = True
            A_bar = self.A_bar_det
            B_bar = self.B_bar_det
            self._last_T = None

        # Step 2: diagonal A_bar and full B_bar Gaussian noise.
        # Batched mode skips it — same scope choice as the original
        # global path, which stacks operator noise on top of the
        # basis-parameter and basis-coefficient draws; that noise
        # is out of scope under amortised inference.
        if self.operator_active and not self._amortized_alpha_active:
            sigma_A = F.softplus(self.diag_log_sigma_A) + self.min_std
            eps_A = torch.randn_like(sigma_A)
            A_bar = A_bar + torch.diag(sigma_A * eps_A)
            sigma_B = F.softplus(self.full_log_sigma_B) + self.min_std
            eps_B = torch.randn_like(sigma_B)
            B_bar = B_bar + sigma_B * eps_B

        return A_bar, B_bar

    def sample(self) -> tuple:
        return self._sample_AB()

    def mean(self) -> tuple:
        """Posterior median of (A_bar, B_bar). Rebuilds from posterior-mean
        theta when the basis-parameter posterior is active, then applies
        the posterior-mean T from the basis-coefficient perturbation if
        active; else returns ``A_bar_det, B_bar_det``.

        Under amortisation, the mean T is the encoder's posterior mean
        for the most recently set window. If no window has been set,
        falls back to the deterministic ``A_bar_det / B_bar_det``."""
        if self.basis_params is not None:
            theta_mean = self.basis_params.mean()
            A, B = self._build_AB(theta_mean)
            A_bar, B_bar = discretize_bilinear_torch(A, B, self.dt)
        else:
            A_bar = self.A_bar_det
            B_bar = self.B_bar_det
        if self._amortized_alpha_active:
            if self._batch_alpha_mu is None:
                # No window cached — return deterministic.
                return A_bar, B_bar
            eye = torch.eye(self.N, dtype=A_bar.dtype, device=A_bar.device)
            T_b = eye + self._batch_alpha_mu
            T_b_inv = torch.linalg.inv(T_b)
            A_bar = T_b @ A_bar.unsqueeze(0) @ T_b_inv
            B_bar = (T_b @ B_bar.unsqueeze(0).unsqueeze(-1)).squeeze(-1)
        elif self.basis_coeffs is not None:
            T_mean = self.basis_coeffs.mean_T()
            A_bar, B_bar = ProbabilisticBasisCoefficients.apply_T(T_mean, A_bar, B_bar)
        return A_bar, B_bar

    def kl(self) -> torch.Tensor:
        """Total KL across all active variational components.

        For the amortised alpha posterior, KL is computed per-window and averaged
        across the cached batch — matches the global path's scale so
        ``beta_kl`` keeps its meaning.
        """
        total = self.A_bar_det.new_zeros(())
        if self.basis_params is not None:
            total = total + self.basis_params.kl()
        if self._amortized_alpha_active and self._batch_alpha_mu is not None:
            zeros = torch.zeros_like(self._batch_alpha_mu)
            prior_sigma_full = self.amort_alpha_prior_sigma.expand_as(self._batch_alpha_mu)
            kl_b = kl_gaussian_gaussian(
                self._batch_alpha_mu, self._batch_alpha_sigma, zeros, prior_sigma_full,
            )
            total = total + kl_b
        elif self.basis_coeffs is not None:
            total = total + self.basis_coeffs.kl()
        if self.operator_active and not self._amortized_alpha_active:
            zero = self.A_bar_det.new_zeros(())
            sigma_A = F.softplus(self.diag_log_sigma_A) + self.min_std
            sigma_B = F.softplus(self.full_log_sigma_B) + self.min_std
            # Posterior on the perturbation is N(0, sigma_A^2), prior is N(0, prior_sigma_A^2).
            zeros = torch.zeros_like(sigma_A)
            total = total + kl_gaussian_gaussian(
                zeros, sigma_A, zeros, self.prior_sigma_A.expand_as(sigma_A)
            )
            total = total + kl_gaussian_gaussian(
                zeros, sigma_B, zeros, self.prior_sigma_B.expand_as(sigma_B)
            )
        return total

    def orth_penalty(self) -> torch.Tensor:
        """``||T T^T - I||_F^2`` for the most recently sampled T.

        Returns 0 when the basis-coefficient perturbation is inactive or
        ``_sample_AB`` has not yet been called. Under amortisation the
        penalty is the mean over the
        batch of per-window penalties.
        """
        if self._last_T is None:
            return self.A_bar_det.new_zeros(())
        T = self._last_T
        if T.dim() == 3:
            # Batched T: mean over batch of per-window penalties.
            eye = torch.eye(T.shape[-1], dtype=T.dtype, device=T.device)
            G = torch.bmm(T, T.transpose(-1, -2))
            return ((G - eye) ** 2).sum(dim=(-1, -2)).mean()
        return orthogonality_penalty(T)

    def orth_penalty_mean(self) -> torch.Tensor:
        """Orthogonality penalty evaluated at the posterior-mean T."""
        if self._amortized_alpha_active and self._batch_alpha_mu is not None:
            eye = torch.eye(self.N, dtype=self._batch_alpha_mu.dtype,
                            device=self._batch_alpha_mu.device)
            T_mean = eye + self._batch_alpha_mu
            G = torch.bmm(T_mean, T_mean.transpose(-1, -2))
            return ((G - eye) ** 2).sum(dim=(-1, -2)).mean()
        if self.basis_coeffs is None:
            return self.A_bar_det.new_zeros(())
        return self.basis_coeffs.orth_penalty_from_T(self.basis_coeffs.mean_T())

    @property
    def is_amortized(self) -> bool:
        return bool(self._amortized_alpha_active)

    def is_active(self) -> bool:
        """Returns ``False`` only when operator, basis-parameter and
        basis-coefficient uncertainty are all off."""
        return (
            self.basis_params is not None
            or self.basis_coeffs is not None
            or self._amortized_alpha_active
            or self.operator_active
        )

    def posterior_summary(self) -> dict:
        """For diagnostics in the outcome report."""
        out = {"uncertainty_target": self.uncertainty_target}
        if self.basis_params is not None:
            out["theta_posterior_mean"] = float(self.basis_params.mean().detach().cpu())
            out["theta_posterior_sigma"] = float(self.basis_params.sigma_q.detach().cpu())
        if self.basis_coeffs is not None:
            out["basis_alpha_mu_norm"] = float(self.basis_coeffs.mu_alpha.detach().norm().cpu())
            out["basis_sigma_alpha_mean"] = float(self.basis_coeffs.sigma_alpha.detach().mean().cpu())
            out["basis_orth_penalty_mean"] = float(self.orth_penalty_mean().detach().cpu())
        if self._amortized_alpha_active:
            out["amortized_alpha"] = True
            if self._batch_alpha_mu is not None:
                out["basis_alpha_mu_norm"] = float(self._batch_alpha_mu.detach().norm().cpu())
                out["basis_sigma_alpha_mean"] = float(self._batch_alpha_sigma.detach().mean().cpu())
                out["basis_orth_penalty_mean"] = float(self.orth_penalty_mean().detach().cpu())
        if self.operator_active and not self._amortized_alpha_active:
            sigma_A = F.softplus(self.diag_log_sigma_A) + self.min_std
            sigma_B = F.softplus(self.full_log_sigma_B) + self.min_std
            out["sigma_A_diag_mean"] = float(sigma_A.detach().mean().cpu())
            out["sigma_B_mean"] = float(sigma_B.detach().mean().cpu())
        return out

    def diag_arrays(self) -> dict:
        """Composite read-only snapshot for plotting.

        Returns a dict with shape metadata + a ``blocks`` list of
        per-sub-module dicts (each tagged with ``kind``).
        Single-basis operator → one entry per active stage. Inactive
        stages are omitted.

        When amortisation is active, the latest cached batch moments
        ``(_batch_alpha_mu, _batch_alpha_sigma)`` are averaged over the
        batch dim to expose a typical (μ_α, σ_α) for the plot.
        """
        blocks = []
        if self.basis_params is not None:
            blocks.append(self.basis_params.diag_arrays())
        if self.basis_coeffs is not None:
            blocks.append(self.basis_coeffs.diag_arrays())
        elif self._amortized_alpha_active and self._batch_alpha_mu is not None:
            # Amortised alpha: batch-mean moments as the "typical" posterior.
            mu_b = self._batch_alpha_mu.detach().cpu().numpy()      # (B, N, N)
            sigma_b = self._batch_alpha_sigma.detach().cpu().numpy()
            blocks.append({
                "kind": "basis_coefficients",
                "N": int(self.N),
                "mu_alpha": mu_b.mean(axis=0),
                "sigma_alpha": sigma_b.mean(axis=0),
                "prior_sigma": float(self.amort_alpha_prior_sigma.detach().cpu()) if self.amort_alpha_prior_sigma is not None else 0.05,
                "amortized": True,
            })
        if self.operator_active and not self._amortized_alpha_active:
            sigma_A = F.softplus(self.diag_log_sigma_A) + self.min_std
            sigma_B = F.softplus(self.full_log_sigma_B) + self.min_std
            blocks.append({
                "kind": "operator_noise",
                "N": int(self.N),
                "sigma_A_diag": sigma_A.detach().cpu().numpy(),
                "sigma_B": sigma_B.detach().cpu().numpy(),
                "prior_sigma_A": float(self.prior_sigma_A.detach().cpu()),
                "prior_sigma_B": float(self.prior_sigma_B.detach().cpu()),
            })
        return {
            "multi": False,
            "basis_name": str(self.basis_name),
            "N": int(self.N),
            "theta_init": float(self.theta_init),
            "dt": float(self.dt),
            "blocks": blocks,
        }


# ========================================================= two-scale operator

class ProbabilisticTwoScaleOperator(nn.Module):
    """Two-scale probabilistic HiPPO operator.

    Mirrors the deterministic two-scale path in
    ``src/hippo.py:_run_forward_two_scale``: run the same basis twice
    with two different theta values and concatenate state along the
    last axis. Algebraically equivalent to a block-diagonal pair
    ``A_bar = blkdiag(A_theta1, A_theta2)``, ``B_bar = [B_theta1; B_theta2]``
    of size ``2N``.

    Each block carries its own independent variational posterior (a
    LogNormal on theta and an N x N alpha matrix). KL and orthogonality
    penalty sum across the two scales.

    multi-basis x two-scale is not supported (no production config
    uses it).
    """

    def __init__(
        self,
        basis_name: str,
        sub_N: int,
        thetas,
        dt: float,
        prob_cfg: dict,
        uncertainty_target: str = "theta",
        T_window: int = 0,
    ):
        super().__init__()
        if len(thetas) != 2:
            raise ValueError(
                f"ProbabilisticTwoScaleOperator expects exactly two thetas; got {thetas!r}"
            )
        self.basis_name = basis_name.lower()
        self.sub_N = int(sub_N)
        self.dt = float(dt)
        self.uncertainty_target = uncertainty_target.lower()
        self.ops = nn.ModuleList([
            ProbabilisticHiPPOOperator(
                basis_name=self.basis_name,
                N=self.sub_N,
                theta=float(t),
                dt=self.dt,
                prob_cfg=prob_cfg,
                uncertainty_target=self.uncertainty_target,
                T_window=int(T_window),
            )
            for t in thetas
        ])

    def set_window(self, x_corr: torch.Tensor, mask: torch.Tensor):
        for op in self.ops:
            op.set_window(x_corr, mask)

    @property
    def is_amortized(self) -> bool:
        return any(op.is_amortized for op in self.ops)

    def sample(self):
        per_block = [op.sample() for op in self.ops]
        if any(A_i.dim() == 3 for A_i, _ in per_block):
            return ProbabilisticMultiBasisOperator._assemble_batched(per_block)
        A_blocks, B_blocks = zip(*per_block)
        return torch.block_diag(*A_blocks), torch.cat(B_blocks, dim=0)

    def mean(self):
        per_block = [op.mean() for op in self.ops]
        if any(A_i.dim() == 3 for A_i, _ in per_block):
            return ProbabilisticMultiBasisOperator._assemble_batched(per_block)
        A_blocks, B_blocks = zip(*per_block)
        return torch.block_diag(*A_blocks), torch.cat(B_blocks, dim=0)

    def kl(self) -> torch.Tensor:
        return sum(op.kl() for op in self.ops)

    def orth_penalty(self) -> torch.Tensor:
        terms = [op.orth_penalty() for op in self.ops]
        return sum(terms) if terms else self.ops[0].A_bar_det.new_zeros(())

    def is_active(self) -> bool:
        return any(op.is_active() for op in self.ops)

    @property
    def A_bar_det(self) -> torch.Tensor:
        return torch.block_diag(*(op.A_bar_det for op in self.ops))

    def posterior_summary(self) -> dict:
        return {
            f"scale_{i}_{op.basis_name}_theta={float(op.theta_init):.4g}":
                op.posterior_summary()
            for i, op in enumerate(self.ops)
        }

    def diag_arrays(self) -> dict:
        """Read-only snapshot for plotting: one entry per scale."""
        return {
            "multi": True,
            "topology": "two_scale",
            "blocks": [op.diag_arrays() for op in self.ops],
        }


# ======================================================= multi-basis operator

class ProbabilisticMultiBasisOperator(nn.Module):
    """K independent :class:`ProbabilisticHiPPOOperator` blocks assembled
    into a single block-diagonal ``(A_bar, B_bar)``.

    Mirrors the deterministic multi-basis path in
    [`src/hippo.py`](src/hippo.py) (`run_forward_hippo_multi`,
    line ~351) but every block carries its own variational posterior.
    KL is summed across blocks.
    """

    def __init__(
        self,
        bases: list,            # list of (basis_name, sub_N)
        theta: float,
        dt: float,
        prob_cfg: dict,
        uncertainty_target: str = "theta",
        T_window: int = 0,
    ):
        super().__init__()
        if not bases:
            raise ValueError("ProbabilisticMultiBasisOperator needs at least one block")
        self.dt = float(dt)
        self.uncertainty_target = uncertainty_target.lower()

        multi_cfg = prob_cfg.get("multi_basis", {})
        basis_specific = bool(multi_cfg.get("basis_specific_scales", True))

        self.ops = nn.ModuleList()
        for (basis_name, sub_N) in bases:
            basis_name = basis_name.lower()
            # Allow each block to opt in/out of the basis-parameter
            # posterior based on whether the
            # basis is parameter-bearing. If the basis is parameter-free
            # but the target is "theta"/"frequency", we silently fall
            # back to operator-only for that block (still a meaningful
            # source of uncertainty).
            block_target = uncertainty_target
            if not has_basis_parameter(basis_name) and block_target in {"theta", "frequency"}:
                block_target = "a_b"
            self.ops.append(
                ProbabilisticHiPPOOperator(
                    basis_name=basis_name,
                    N=int(sub_N),
                    theta=theta,
                    dt=dt,
                    prob_cfg=prob_cfg,
                    uncertainty_target=block_target,
                    T_window=int(T_window),
                )
            )
        self.basis_specific_scales = basis_specific

    def set_window(self, x_corr: torch.Tensor, mask: torch.Tensor):
        for op in self.ops:
            op.set_window(x_corr, mask)

    @property
    def is_amortized(self) -> bool:
        return any(op.is_amortized for op in self.ops)

    def _is_batched_sample(self, A_i: torch.Tensor) -> bool:
        return A_i.dim() == 3

    def sample(self):
        per_block = [op.sample() for op in self.ops]
        # If any block emits a batched (B, N_k, N_k) sample (amortised
        # posterior), assemble a batched block-diagonal pair; otherwise
        # use the non-batched path.
        if any(self._is_batched_sample(A_i) for A_i, _ in per_block):
            return ProbabilisticMultiBasisOperator._assemble_batched(per_block)
        A_blocks, B_blocks = zip(*per_block)
        return torch.block_diag(*A_blocks), torch.cat(B_blocks, dim=0)

    @staticmethod
    def _assemble_batched(per_block):
        # Each per_block entry is either (A: (B,N,N), B: (B,N)) or
        # (A: (N,N), B: (N,)). Broadcast non-batched entries to batched.
        B = next(A_i.shape[0] for A_i, _ in per_block if A_i.dim() == 3)
        A_full_blocks = []
        B_full_blocks = []
        for A_i, B_i in per_block:
            if A_i.dim() == 2:
                A_i = A_i.unsqueeze(0).expand(B, -1, -1)
            if B_i.dim() == 1:
                B_i = B_i.unsqueeze(0).expand(B, -1)
            A_full_blocks.append(A_i)
            B_full_blocks.append(B_i)
        Ns = [A.shape[-1] for A in A_full_blocks]
        N_total = sum(Ns)
        A_out = A_full_blocks[0].new_zeros((B, N_total, N_total))
        B_out = B_full_blocks[0].new_zeros((B, N_total))
        offset = 0
        for A_i, B_i, n in zip(A_full_blocks, B_full_blocks, Ns):
            A_out[:, offset:offset + n, offset:offset + n] = A_i
            B_out[:, offset:offset + n] = B_i
            offset += n
        return A_out, B_out

    def mean(self):
        per_block = [op.mean() for op in self.ops]
        if any(self._is_batched_sample(A_i) for A_i, _ in per_block):
            return ProbabilisticMultiBasisOperator._assemble_batched(per_block)
        A_blocks, B_blocks = zip(*per_block)
        return torch.block_diag(*A_blocks), torch.cat(B_blocks, dim=0)

    def kl(self) -> torch.Tensor:
        return sum(op.kl() for op in self.ops)

    def orth_penalty(self) -> torch.Tensor:
        """Sum of basis-coefficient orthogonality penalties across all blocks (each
        block carries its own ``T_k`` — penalty is block-local)."""
        terms = [op.orth_penalty() for op in self.ops]
        return sum(terms) if terms else self.ops[0].A_bar_det.new_zeros(())

    def is_active(self) -> bool:
        return any(op.is_active() for op in self.ops)

    @property
    def A_bar_det(self) -> torch.Tensor:
        """Compatibility shim — return the block-diagonal deterministic
        ``A_bar`` so callers that previously relied on
        ``operator.A_bar_det`` (e.g. the stability penalty in
        ``_train_prob_epoch_cadence``) keep working."""
        return torch.block_diag(*(op.A_bar_det for op in self.ops))

    def posterior_summary(self) -> dict:
        return {
            f"block_{i}_{op.basis_name}": op.posterior_summary()
            for i, op in enumerate(self.ops)
        }

    def diag_arrays(self) -> dict:
        """Read-only snapshot for plotting: one entry per multi-basis block."""
        return {
            "multi": True,
            "topology": "block_diagonal",
            "blocks": [op.diag_arrays() for op in self.ops],
        }

    def sample_per_block(self):
        """Return ``[(A_k, B_k), ...]`` — one pair per block, *not* stacked.

        Used by :class:`ProbMixtureBidirReconstructor` to scan each block
        independently and mix per-time outputs with a learnt
        :class:`MixtureHead`.
        """
        return [op.sample() for op in self.ops]

    def mean_per_block(self):
        return [op.mean() for op in self.ops]


# ================================================== Dirichlet mixture head

class MixtureHead(nn.Module):
    """Per-time softmax weights over ``K`` mixture components.

    Given per-block fused states ``z^k_t`` of shape ``(B, T, F_proj)``
    (already projected to a common feature dim), emit
    ``pi_k(t) ∈ Δ^{K-1}`` from a small MLP on the concatenation
    ``[z^1_t, ..., z^K_t] ∈ R^(K * F_proj)``.

    Prior on the latent logits ``rho``: ``N(0, prior_sigma^2 I)``,
    which gives a soft uniform mixture at init via ``pi = softmax(rho)``
    when ``rho ≈ 0``. The KL is computed analytically against the
    learnt per-time logits (treated as the posterior mean) with the
    same softplus-scaled std as the rest of the stack.

    A ``dirichlet_prior=true`` toggle is exposed for future
    work (analytic Dirichlet(α) KL); the default path uses the
    Gaussian-logit MC KL via :func:`kl_gaussian_gaussian`.
    """

    def __init__(
        self,
        K: int,
        feat_dim: int,
        hidden_dim: int = 64,
        prior_sigma: float = 1.0,
        dirichlet_prior: bool = False,
    ):
        super().__init__()
        self.K = int(K)
        self.feat_dim = int(feat_dim)
        self.dirichlet_prior = bool(dirichlet_prior)
        self.mlp = nn.Sequential(
            nn.Linear(self.K * self.feat_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, self.K),
        )
        self.register_buffer("prior_sigma", torch.tensor(float(prior_sigma)))
        self._last_logits: Optional[torch.Tensor] = None

    def forward(self, z_blocks):
        """Compute mixture weights from a list of per-block states.

        Parameters
        ----------
        z_blocks : list of K tensors of shape ``(B, T, F_proj)``

        Returns
        -------
        pi : (B, T, K) — softmax weights summing to 1 along the K axis.
        """
        if len(z_blocks) != self.K:
            raise ValueError(f"expected {self.K} blocks; got {len(z_blocks)}")
        # Defensive: if a block emits inf/NaN (e.g. an unstable basis like
        # LegS on extreme inputs), zero-fill it so it doesn't poison the
        # downstream softmax-weighted combination.
        z_blocks = [
            torch.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0) for z in z_blocks
        ]
        z_cat = torch.cat(z_blocks, dim=-1)
        rho = self.mlp(z_cat)
        self._last_logits = rho
        return torch.softmax(rho, dim=-1)

    def kl(self) -> torch.Tensor:
        """KL[q(rho) || N(0, prior_sigma^2)] aggregated over time, mean over batch.

        Treat the learnt logits as the posterior mean of a deterministic
        variational family (sigma ≈ 0); the KL is then a soft penalty
        on the logit magnitude, equivalent to a Gaussian-prior weight
        decay on ``rho``.
        """
        if self._last_logits is None:
            return torch.zeros((), dtype=self.prior_sigma.dtype, device=self.prior_sigma.device)
        rho = self._last_logits
        # Match the existing kl_gaussian_gaussian signature shape.
        return 0.5 * ((rho ** 2) / (self.prior_sigma ** 2)).sum() / max(1, rho.shape[0])

    def entropy(self) -> torch.Tensor:
        """Mean per-time Shannon entropy of pi(t) = softmax(rho(t)).

        Returns a positive scalar; lower values mean the mixture is more
        peaked. Used in the composite loss as a positive penalty
        (lambda_entropy > 0) to discourage the collapsed-to-uniform
        failure mode where pi(t) ignores the input.
        """
        if self._last_logits is None:
            return torch.zeros((), dtype=self.prior_sigma.dtype,
                               device=self.prior_sigma.device)
        log_pi = torch.log_softmax(self._last_logits, dim=-1)
        pi = log_pi.exp()
        # H(pi) = -sum_k pi_k log pi_k, then mean over (batch, time).
        return -(pi * log_pi).sum(dim=-1).mean()

    def diversity(self) -> torch.Tensor:
        """Negative Shannon entropy of the time-averaged mixture weights.

        Let bar_pi_k = mean_{B, t}[pi_k(t)]. This returns
        ``-H(bar_pi) = sum_k bar_pi_k * log bar_pi_k`` (which is negative
        when bar_pi is non-degenerate). Adding it to the loss with a
        positive coefficient (lambda_diversity > 0) drives bar_pi
        towards the uniform distribution (1/K each), which combined
        with the per-time entropy penalty forces pi(t) to actually
        change across t (different bases dominate at different times).
        """
        if self._last_logits is None:
            return torch.zeros((), dtype=self.prior_sigma.dtype,
                               device=self.prior_sigma.device)
        pi = torch.softmax(self._last_logits, dim=-1)         # (B, T, K)
        bar_pi = pi.mean(dim=tuple(range(pi.dim() - 1)))      # (K,)
        # Clamp for numerical stability in the log.
        bar_pi_safe = bar_pi.clamp(min=1e-8)
        return (bar_pi * bar_pi_safe.log()).sum()

    def last_pi_mean_per_block(self) -> Optional[list]:
        if self._last_logits is None:
            return None
        pi = torch.softmax(self._last_logits, dim=-1)    # (B, T, K)
        return [float(pi[..., k].mean().detach().cpu()) for k in range(self.K)]

    def diag_arrays(self) -> dict:
        """Read-only snapshot for plotting.

        ``last_pi_test`` is the batch-mean ``pi_k(t)`` of shape ``(T, K)``
        from the most recent forward pass — typically the final test-set
        evaluation when called at end-of-training. Returns shape-zero
        arrays for ``T`` if the head has never been called.
        """
        out = {
            "kind": "mixture",
            "K": int(self.K),
            "prior_sigma": float(self.prior_sigma.detach().cpu()),
            "dirichlet_prior": bool(self.dirichlet_prior),
        }
        if self._last_logits is None:
            out["last_pi_test"] = np.zeros((0, int(self.K)), dtype=np.float64)
        else:
            # (B, T, K) -> mean over batch -> (T, K)
            pi = torch.softmax(self._last_logits, dim=-1).mean(dim=0).detach().cpu().numpy()
            out["last_pi_test"] = pi
        return out
