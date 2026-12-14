"""Method runner for Stochastic BiHiPPO.

``run_method(name, ctx, seed)`` builds, trains and evaluates one
``bidir_hippo_*`` model and returns a :class:`MethodResult` with the test
predictions (plus the predictive std when the Gaussian head is on).

The method name encodes the architecture, e.g.
``bidir_hippo_fourier_concat_maskaware_linear_maskcond_selfrefine``; see
:func:`_parse_bidir_method` for the grammar. Two runners exist:

* ``_run_bidir_hippo_prob`` -- the stochastic operator (basis-scale posterior,
  spectrum-preserving operator posterior, optional per-time basis mixture,
  heteroscedastic Gaussian head). Used whenever ``probabilistic.enabled=1``
  and ``probabilistic.uncertainty_level`` names an operator-level source.
* ``_run_bidir_hippo_v2`` -- the deterministic bidirectional HiPPO backbone on
  precomputed states (``probabilistic.enabled=0``).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from src.fusion import build_fusion, fused_dim
from src.hippo import (
    _maskaware_input,
    run_backward_hippo,
    run_forward_hippo,
    total_state_size,
)
from src.loss import compute_loss
from src.model import build_decoder
from src.utils import pick_device, set_seed


# ----------------------------------------------------------- shared classes

@dataclass
class MethodResult:
    test_pred: np.ndarray
    train_losses: Optional[List[float]] = None
    val_losses: Optional[List[float]] = None
    info: dict = field(default_factory=dict)


def _apply_xcorr_passthrough(
    out,
    x_corr: torch.Tensor,
    mask: torch.Tensor,
    x_tilde: Optional[torch.Tensor] = None,
):
    """Force unmasked positions to return ``x_corr`` verbatim, optionally
    adding a residual on top of the linear-interp baseline ``x_tilde``.

    For imputation, the corrupted input equals the clean signal off the
    mask, so the model output on unmasked positions should pass through
    unchanged.

    When ``x_tilde`` is supplied (the linear-interp / ZOH-filled scan
    input used by the mask-aware HiPPO path), the decoder output is
    treated as a **residual** on top of that baseline at masked
    positions: ``out_masked = x_tilde + decoder_out``. This gives the
    model a strong starting point (linear-interp is already a passable
    imputation) so the decoder can concentrate its capacity on the
    delta that the multi-basis structure is actually good at modelling.

    Handles both deterministic outputs (single tensor) and Gaussian-head
    outputs (``(mu, sigma)`` tuple), and broadcasts the mask across any
    trailing channel dim.
    """
    mask_f = mask.float()
    if isinstance(out, tuple):
        mu, sigma = out
        m = mask_f
        while m.dim() < mu.dim():
            m = m.unsqueeze(-1)
        xc = x_corr if x_corr.dim() == mu.dim() else x_corr.unsqueeze(-1)
        if x_tilde is not None:
            xt = x_tilde if x_tilde.dim() == mu.dim() else x_tilde.unsqueeze(-1)
            mu = xt + mu
        return (1.0 - m) * xc + m * mu, sigma
    m = mask_f
    while m.dim() < out.dim():
        m = m.unsqueeze(-1)
    xc = x_corr if x_corr.dim() == out.dim() else x_corr.unsqueeze(-1)
    if x_tilde is not None:
        xt = x_tilde if x_tilde.dim() == out.dim() else x_tilde.unsqueeze(-1)
        out = xt + out
    return (1.0 - m) * xc + m * out


def _decode(decoder: nn.Module, x: torch.Tensor, probabilistic: bool):
    """Apply decoder and squeeze the trailing dim, dispatching on prob/det."""
    if probabilistic:
        mu, sigma = decoder(x)
        return mu.squeeze(-1), sigma.squeeze(-1)
    return decoder(x).squeeze(-1)


class BidirReconstructor(nn.Module):
    def __init__(self, fusion: nn.Module, decoder: nn.Module, probabilistic: bool = False):
        super().__init__()
        self.fusion = fusion
        self.decoder = decoder
        self.probabilistic = bool(probabilistic)

    def forward(self, c_fwd, c_bwd):
        z = self.fusion(c_fwd, c_bwd)
        return _decode(self.decoder, z, self.probabilistic)


class MaskCondBidirReconstructor(nn.Module):
    """Decoder also sees x_corrupted and mask at each time step.

    Input to the decoder is `[fused_state | x_corr | mask]` along the last
    axis — two extra channels. Adds ~+(2 * hidden) params to the decoder
    relative to plain BidirReconstructor; ~256 params for hidden=128.
    """

    def __init__(self, fusion: nn.Module, decoder: nn.Module, probabilistic: bool = False):
        super().__init__()
        self.fusion = fusion
        self.decoder = decoder  # decoder.input_dim must be fused_dim + 2
        self.probabilistic = bool(probabilistic)

    def forward(self, c_fwd, c_bwd, x_corr, mask):
        if hasattr(self.fusion, "set_context"):
            self.fusion.set_context(mask)
        z = self.fusion(c_fwd, c_bwd)
        x = x_corr.unsqueeze(-1)
        m = mask.float().unsqueeze(-1)
        return _decode(self.decoder, torch.cat([z, x, m], dim=-1), self.probabilistic)


class ProbBidirReconstructor(nn.Module):
    """Bidirectional HiPPO reconstructor with variational uncertainty over
    the recurrence matrices, the basis parameter, and/or a
    finite-coefficient basis perturbation.

    Owns a ``ProbabilisticHiPPOOperator`` and runs forward / backward
    scans in torch so that gradients flow through the sampled
    ``(A_bar, B_bar)``. The fused state is decoded by a (probabilistic)
    Gaussian-head decoder built via ``model.build_decoder``.

    During ``forward()`` the module also stashes the current-batch KL
    (``self.last_kl``), stability penalty (``self.last_stab``), and
    orthogonality penalty (``self.last_orth``) so the trainer can read
    them and fold them into the loss.
    """

    def __init__(
        self,
        fusion: nn.Module,
        decoder: nn.Module,
        operator: nn.Module,                # ProbabilisticHiPPOOperator
        mask_cond: bool,
        probabilistic_output: bool,
        rho_max: float = 1.0,
        coast: bool = False,
        residual_baseline: bool = True,
    ):
        super().__init__()
        self.fusion = fusion
        self.decoder = decoder
        self.operator = operator
        self.mask_cond = bool(mask_cond)
        self.probabilistic_output = bool(probabilistic_output)
        self.rho_max = float(rho_max)
        # coast: gate the scan input off inside the gap so the state
        # extrapolates autonomously. residual_baseline: add the linear-interp
        # x_tilde back as a residual at masked positions (toggle for fairness).
        self.coast = bool(coast)
        self.residual_baseline = bool(residual_baseline)
        self.last_kl: Optional[torch.Tensor] = None
        self.last_stab: Optional[torch.Tensor] = None
        self.last_orth: Optional[torch.Tensor] = None

    def forward(self, x_tilde, x_corr, mask):
        from src.prob_recurrence import (
            run_backward_hippo_torch,
            run_backward_hippo_torch_batched,
            run_forward_hippo_torch,
            run_forward_hippo_torch_batched,
        )
        from src.probabilistic import spectral_radius_penalty

        if getattr(self.operator, "is_amortized", False):
            self.operator.set_window(x_corr, mask)
        A_bar, B_bar = self.operator.sample()
        coast_mask = mask if self.coast else None
        if A_bar.dim() == 3:
            c_fwd = run_forward_hippo_torch_batched(x_tilde, A_bar, B_bar, coast_mask=coast_mask)
            c_bwd = run_backward_hippo_torch_batched(x_tilde, A_bar, B_bar, coast_mask=coast_mask)
            # Stability penalty against a representative (mean over batch)
            # A_bar — keeps the spectral-radius term scalar.
            stab_in = A_bar.detach().mean(dim=0)
        else:
            c_fwd = run_forward_hippo_torch(x_tilde, A_bar, B_bar, coast_mask=coast_mask)
            c_bwd = run_backward_hippo_torch(x_tilde, A_bar, B_bar, coast_mask=coast_mask)
            stab_in = A_bar.detach()
        if hasattr(self.fusion, "set_context"):
            self.fusion.set_context(mask)
        z = self.fusion(c_fwd, c_bwd)
        self.last_kl = self.operator.kl()
        self.last_stab = spectral_radius_penalty(stab_in, rho_max=self.rho_max)
        self.last_orth = self.operator.orth_penalty()
        if self.mask_cond:
            inp = torch.cat([z, x_corr.unsqueeze(-1), mask.float().unsqueeze(-1)], dim=-1)
        else:
            inp = z
        out = _decode(self.decoder, inp, self.probabilistic_output)
        # x_corr passthrough on unmasked + (optional) residual on top of the
        # linear-interp baseline x_tilde on masked positions. See helper.
        resid = x_tilde if self.residual_baseline else None
        return _apply_xcorr_passthrough(out, x_corr, mask, x_tilde=resid)


class ProbMixtureBidirReconstructor(nn.Module):
    """Multi-basis bidirectional reconstructor with a per-time Dirichlet
    mixture over the K blocks (mixture mode).

    Runs each block's HiPPO scan independently, projects each fused
    state to a common feature dim, and mixes them with weights emitted
    by a :class:`src.prob_operator.MixtureHead`. Falls out to the
    block-diagonal :class:`ProbBidirReconstructor` if ``basis_mixture``
    is off (handled at the dispatcher level).
    """

    def __init__(
        self,
        fusion: nn.Module,
        decoder: nn.Module,
        operator: nn.Module,            # ProbabilisticMultiBasisOperator
        mask_cond: bool,
        probabilistic_output: bool,
        block_dims,                      # list[int] — per-block fused dim
        common_feat_dim: int,
        mixture_hidden: int = 64,
        mixture_prior_sigma: float = 1.0,
        rho_max: float = 1.0,
        coast: bool = False,
        residual_baseline: bool = True,
    ):
        super().__init__()
        from src.prob_operator import MixtureHead

        self.fusion = fusion
        self.decoder = decoder
        self.operator = operator
        self.mask_cond = bool(mask_cond)
        self.probabilistic_output = bool(probabilistic_output)
        self.rho_max = float(rho_max)
        self.coast = bool(coast)
        self.residual_baseline = bool(residual_baseline)
        self.K = len(block_dims)
        self.common_feat_dim = int(common_feat_dim)
        # Per-block projection to a shared feature dim so the mixture
        # combination is well-defined regardless of N_k.
        self.block_projs = nn.ModuleList([
            nn.Linear(int(F_k), self.common_feat_dim) for F_k in block_dims
        ])
        self.mixture = MixtureHead(
            K=self.K,
            feat_dim=self.common_feat_dim,
            hidden_dim=mixture_hidden,
            prior_sigma=mixture_prior_sigma,
        )
        self.last_kl: Optional[torch.Tensor] = None
        self.last_stab: Optional[torch.Tensor] = None
        self.last_orth: Optional[torch.Tensor] = None
        self.last_entropy: Optional[torch.Tensor] = None
        self.last_diversity: Optional[torch.Tensor] = None

    def forward(self, x_tilde, x_corr, mask):
        from src.prob_recurrence import (
            run_backward_hippo_torch,
            run_forward_hippo_torch,
        )
        from src.probabilistic import spectral_radius_penalty

        # Run K parallel scans (one per block).
        per_block_AB = self.operator.sample_per_block()
        coast_mask = mask if self.coast else None
        z_blocks_proj = []
        for proj, (A_k, B_k) in zip(self.block_projs, per_block_AB):
            c_f = run_forward_hippo_torch(x_tilde, A_k, B_k, coast_mask=coast_mask)   # (B, T, N_k)
            c_b = run_backward_hippo_torch(x_tilde, A_k, B_k, coast_mask=coast_mask)
            if hasattr(self.fusion, "set_context"):
                self.fusion.set_context(mask)
            z_k = self.fusion(c_f, c_b)                         # (B, T, F_k)
            z_blocks_proj.append(proj(z_k))                     # (B, T, common)
        pi = self.mixture(z_blocks_proj)                        # (B, T, K)
        # Mix: z_mix_t = sum_k pi_k(t) * z_k_proj_t. Sanitize per-block
        # states first so a single divergent basis cannot poison the
        # weighted sum via inf*0 → NaN arithmetic.
        z_blocks_proj = [
            torch.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)
            for z in z_blocks_proj
        ]
        z_stack = torch.stack(z_blocks_proj, dim=-1)            # (B, T, F, K)
        z_mix = (z_stack * pi.unsqueeze(-2)).sum(dim=-1)        # (B, T, F)

        # Aggregate operator-level penalties: sum of per-block KL +
        # mixture KL; orth penalty from operator (it knows whether the
        # basis-coefficient perturbation
        # is on per block); stability from the block-diagonal A_bar_det.
        # Also cache the mean per-time entropy H(pi(t)) so the trainer
        # can add a peakedness penalty (lambda_entropy * H) to the loss.
        self.last_kl = self.operator.kl() + self.mixture.kl()
        self.last_stab = spectral_radius_penalty(
            self.operator.A_bar_det.detach(), rho_max=self.rho_max,
        )
        self.last_orth = self.operator.orth_penalty()
        self.last_entropy = self.mixture.entropy()
        self.last_diversity = self.mixture.diversity()

        if self.mask_cond:
            inp = torch.cat(
                [z_mix, x_corr.unsqueeze(-1), mask.float().unsqueeze(-1)],
                dim=-1,
            )
        else:
            inp = z_mix
        out = _decode(self.decoder, inp, self.probabilistic_output)
        resid = x_tilde if self.residual_baseline else None
        return _apply_xcorr_passthrough(out, x_corr, mask, x_tilde=resid)


class SelfRefineReconstructor(nn.Module):
    """Self-refinement wrapper around a bidirectional reconstructor.

    Runs the inner reconstructor ``n_passes`` times, feeding each pass's full
    reconstruction back as the next pass's proxy fill (``x_tilde``). Pass 1
    sees the linear-interp proxy; later passes see the model's own in-gap
    predictions, so the HiPPO scan integrates a structure-consistent fill
    instead of a straight line.

    Weights are shared across passes and the wrapper is unrolled — gradients
    flow through every pass (train + test). The inner reconstructor's output
    already passes through ``_apply_xcorr_passthrough`` (observed positions =
    ``x_corr`` verbatim, masked positions = the prediction), so the pass-k
    output *is* the refined proxy fed to pass k+1. ``x_corr`` and ``mask`` are
    held fixed across passes, so an amortised operator's ``set_window`` stays
    consistent.

    The per-batch penalty terms (``last_kl``/``last_stab``/...) are copied from
    the final pass so the trainer's ``getattr(model, "last_kl", ...)`` reads
    pick them up unchanged.
    """

    def __init__(self, inner: nn.Module, n_passes: int = 2):
        super().__init__()
        self.inner = inner
        self.n_passes = max(1, int(n_passes))
        # When True, later passes also receive the previous pass's in-gap
        # prediction through the ``x_corr`` argument (observed positions keep
        # the true values), completing the "self-refill" used by the showcase
        # figures: both the decoder's mask_cond channel and the residual
        # baseline then see a structure-consistent tail instead of the stale
        # flat prefill. Set by the runner for FORECASTING runs only, so
        # block/random/channel behaviour is unchanged.
        self.refill_xcorr = False

    def forward(self, x_tilde, x_corr, mask):
        out = self.inner(x_tilde, x_corr, mask)
        for _ in range(self.n_passes - 1):
            # The refined proxy is the previous pass's full reconstruction.
            mu = out[0] if isinstance(out, tuple) else out
            xc = torch.where(mask.bool(), mu, x_corr) if self.refill_xcorr else x_corr
            out = self.inner(mu, xc, mask)
        # Surface the final pass's penalties so _train can fold them in.
        for attr in ("last_kl", "last_stab", "last_orth", "last_entropy", "last_diversity"):
            if hasattr(self.inner, attr):
                setattr(self, attr, getattr(self.inner, attr))
        return out


# ----------------------------------------------------------- training core

def _train(
    model: nn.Module,
    feat_train_cb: Callable[[], Tuple[torch.Tensor, ...]],
    feat_val_cb: Callable[[], Tuple[torch.Tensor, ...]],
    y_train: torch.Tensor,
    y_val: torch.Tensor,
    mask_train: torch.Tensor,
    mask_val: torch.Tensor,
    training_cfg: dict,
    probabilistic: bool = False,
    beta_kl: float = 0.0,
    lambda_stability: float = 0.0,
    lambda_orth: float = 0.0,
    lambda_entropy: float = 0.0,
    lambda_diversity: float = 0.0,
    grad_clip: Optional[float] = None,
    mse_warmup_frac: float = 0.0,
    beta_kl_anneal_epochs: int = 0,
) -> Tuple[nn.Module, List[float], List[float], dict]:
    device = pick_device(training_cfg.get("device", "cpu"))
    model.to(device)
    y_train = y_train.to(device)
    y_val = y_val.to(device)
    mask_train = mask_train.to(device)
    mask_val = mask_val.to(device)

    lr = training_cfg["learning_rate"]
    wd = training_cfg.get("weight_decay", 0.0)
    optim = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    epochs = int(training_cfg["epochs"])
    patience = int(training_cfg.get("early_stopping_patience", epochs))
    alpha = float(training_cfg["alpha_full_loss"])
    beta = float(training_cfg["beta_mask_loss"])
    batch_size = int(training_cfg.get("batch_size", 32))
    # private key, injected by the prob-path callers on forecasting runs only
    horizon_gamma = training_cfg.get("_horizon_gamma")
    nll_mode = "gaussian_nll" if probabilistic else "mse"
    # MSE warm-up: when probabilistic, optionally train with MSE on mu
    # for the first `mse_warmup_frac * epochs` epochs (log_sigma_head
    # frozen at its init). Lets the mu head converge before sigma
    # starts competing for gradient and stops the early-training NLL
    # blow-up when sigma ~ 0.1 (where (y-mu)^2/sigma^2 dominates).
    warmup_epochs = int(round(max(0.0, float(mse_warmup_frac)) * epochs)) if probabilistic else 0
    log_sigma_params = (
        [p for n, p in model.named_parameters() if "log_sigma_head" in n]
        if probabilistic else []
    )

    n_train = y_train.shape[0]
    indices = torch.arange(n_train, device=device)
    feat_tr = tuple(t.to(device) for t in feat_train_cb())
    feat_va = tuple(t.to(device) for t in feat_val_cb())

    best_val = float("inf")
    best_state = None
    epochs_since_improve = 0
    train_losses = []
    val_losses = []

    t0 = time.time()
    # If warmup is active, freeze the log_sigma head until warmup ends
    # so the sigma signal does not pollute mu convergence.
    in_warmup = warmup_epochs > 0
    if in_warmup:
        for p in log_sigma_params:
            p.requires_grad = False
    for ep in range(epochs):
        if in_warmup and ep >= warmup_epochs:
            for p in log_sigma_params:
                p.requires_grad = True
            in_warmup = False
        # During warmup we train mu with MSE (NLL on a frozen sigma
        # adds noise the mu head cannot fix). After warmup we use the
        # method's actual loss_mode.
        loss_mode_ep = "mse" if (probabilistic and ep < warmup_epochs) else nll_mode
        eff_beta_kl = beta_kl
        if beta_kl_anneal_epochs and beta_kl_anneal_epochs > 0:
            eff_beta_kl = beta_kl * min(1.0, ep / float(beta_kl_anneal_epochs))
        model.train()
        # full-batch through random mini-batches per epoch
        perm = torch.randperm(n_train, device=device)
        loss_acc = 0.0
        n_batches = 0
        for start in range(0, n_train, batch_size):
            sel = perm[start : start + batch_size]
            sub_feats = tuple(t[sel] for t in feat_tr)
            out = model(*sub_feats)
            # Compatibility: when loss_mode_ep is "mse" but the model
            # emits (mu, sigma), keep only mu for the MSE computation.
            if loss_mode_ep == "mse" and isinstance(out, tuple):
                out = out[0]
            # If the model exposes a probabilistic operator,
            # read the last-batch KL, stability, and orthogonality terms.
            kl_term = getattr(model, "last_kl", None)
            stab_term = getattr(model, "last_stab", None)
            orth_term = getattr(model, "last_orth", None)
            entropy_term = getattr(model, "last_entropy", None)
            diversity_term = getattr(model, "last_diversity", None)
            loss = compute_loss(
                out, y_train[sel], mask_train[sel],
                alpha=alpha, beta=beta, mode=loss_mode_ep,
                kl=kl_term, stability=stab_term, orthogonality=orth_term,
                entropy=entropy_term, diversity=diversity_term,
                beta_kl=eff_beta_kl, lambda_stability=lambda_stability,
                lambda_orth=lambda_orth, lambda_entropy=lambda_entropy,
                lambda_diversity=lambda_diversity,
                horizon_gamma=horizon_gamma,
            )
            optim.zero_grad()
            loss.backward()
            if grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optim.step()
            loss_acc += loss.item()
            n_batches += 1
        train_losses.append(loss_acc / max(1, n_batches))

        model.eval()
        with torch.no_grad():
            out_v = model(*feat_va)
            # Selection metric is mse_masked on the predictive mean so
            # det/prob runs are comparable and so enabled=1 with sigma→0
            # still reduces to the deterministic result.
            mu_v = out_v[0] if isinstance(out_v, tuple) else out_v
            if mask_val.any():
                v_mse_masked = float(((mu_v - y_val)[mask_val] ** 2).mean().item())
            else:
                v_mse_masked = float(((mu_v - y_val) ** 2).mean().item())
        val_losses.append(v_mse_masked)

        if v_mse_masked < best_val - 1e-8:
            best_val = v_mse_masked
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_since_improve = 0
        else:
            epochs_since_improve += 1
            if epochs_since_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    info = {
        "best_val_loss": best_val,
        "epochs_run": len(train_losses),
        "train_time_s": time.time() - t0,
        "params": int(sum(p.numel() for p in model.parameters())),
    }
    return model, train_losses, val_losses, info


@torch.no_grad()
def _predict(model: nn.Module, feat: Tuple[torch.Tensor, ...], device: torch.device) -> np.ndarray:
    model.eval()
    feat = tuple(t.to(device) for t in feat)
    out = model(*feat)
    if isinstance(out, tuple):
        out = out[0]
    return out.cpu().numpy()


@torch.no_grad()
def _predict_probabilistic(
    model: nn.Module,
    feat: Tuple[torch.Tensor, ...],
    device: torch.device,
    mc_samples: int = 1,
    collect_samples: int = 0,
):
    """Return (predictive_mean, predictive_std)[, ensemble_samples].

    With an output head only, the operator/basis are deterministic so all
    MC samples produce identical ``(mu, sigma)`` — the loop is a no-op
    cost-wise but keeps the scaffolding for operator uncertainty, where mu_s varies
    across samples and the total predictive variance is
    ``Var[mu_s] + E[sigma_s^2]``.

    ``collect_samples=M > 0`` additionally returns M stochastic imputations
    drawn from the full predictive: per stochastic pass, ``mu_s + sigma_s *
    eps`` (operator/basis draw + Gaussian-head noise), as a float32 numpy
    array with the sample axis FIRST (``[M, *mu.shape]``). The MC loop then
    runs ``max(mc_samples, M)`` passes so (mu, sigma) aggregate over at
    least as many draws as before. Each draw moves to CPU immediately, so
    GPU peak matches the plain path.
    """
    model.eval()
    feat = tuple(t.to(device) for t in feat)
    collect = max(0, int(collect_samples))
    n_passes = max(1, int(mc_samples), collect)
    mus = []
    sigmas: List[torch.Tensor] = []
    draws: List[torch.Tensor] = []
    for _ in range(n_passes):
        out = model(*feat)
        if isinstance(out, tuple):
            mu, sigma = out
            sigmas.append(sigma)
        else:
            mu = out
            sigma = None
        mus.append(mu)
        if collect and len(draws) < collect:
            draw = mu if sigma is None else mu + sigma * torch.randn_like(mu)
            draws.append(draw.cpu())
    mu_stack = torch.stack(mus, dim=0)
    mu_mean = mu_stack.mean(dim=0)
    epistemic_var = mu_stack.var(dim=0, unbiased=False) if mu_stack.shape[0] > 1 else torch.zeros_like(mu_mean)
    if sigmas:
        sigma_stack = torch.stack(sigmas, dim=0)
        aleatoric_var = (sigma_stack ** 2).mean(dim=0)
    else:
        aleatoric_var = torch.zeros_like(mu_mean)
    sigma_total = torch.sqrt(aleatoric_var + epistemic_var)
    if collect:
        samples = torch.stack(draws, dim=0).numpy().astype(np.float32)
        return mu_mean.cpu().numpy(), sigma_total.cpu().numpy(), samples
    return mu_mean.cpu().numpy(), sigma_total.cpu().numpy()


def _prob_cfg(cfg: dict) -> Tuple[bool, dict]:
    """Return (enabled, prob_block). Centralises the truthy parsing
    (``enabled`` may be int 0/1 or bool)."""
    block = dict(cfg.get("probabilistic", {}))
    enabled = bool(int(block.get("enabled", 0)))
    return enabled, block


def _crps_ensemble_cfg(cfg: dict) -> int:
    """Number of stochastic imputations M to retain for the empirical
    ensemble CRPS (``probabilistic.crps_ensemble = {enabled, num_samples}``),
    or 0 when disabled (the default — existing configs are unaffected).

    When M > 0, probabilistic runners attach ``info["test_samples"]`` as a
    float32 ``[N, M, T]`` array of raw stochastic imputations (normalized
    space, no observed-value passthrough) and ``experiment._metrics`` scores
    ``crps_ensemble_masked`` on the frozen evaluation mask.
    """
    _, block = _prob_cfg(cfg)
    ce = block.get("crps_ensemble") or {}
    if not bool(int(ce.get("enabled", 0))):
        return 0
    return max(1, int(ce.get("num_samples", 100)))


def _prob_output_active(prob_enabled: bool, prob_block: dict) -> bool:
    """True iff the *output likelihood* is probabilistic (Gaussian).

    When ``output_distribution`` is ``"deterministic"`` (or absent and
    the user has not flipped it), the decoder stays a scalar head and
    the loss stays MSE — regardless of whether ``probabilistic.enabled``
    is set or which ``uncertainty_level`` is configured. This is what
    So ``enabled=1`` with deterministic output and
    ``uncertainty_level=none`` reduces to deterministic behaviour
    bit-exactly (modulo extra unused config).
    """
    if not prob_enabled:
        return False
    out_dist = str(prob_block.get("output_distribution", "deterministic")).lower()
    return out_dist != "deterministic"


def _prob_warmup_schedule(prob_block: dict) -> Tuple[float, int]:
    """Return (mse_warmup_frac, beta_kl_anneal_epochs) from the
    probabilistic block. Defaults: 20 % MSE warm-up on mu, 15-epoch
    linear KL anneal.

    Both knobs are skipped (no-op) for runs where the output is
    deterministic — the warm-up has no effect when there is no
    log_sigma head, and the KL anneal has no effect when there is no
    operator KL term.
    """
    training_block = prob_block.get("training", {}) if isinstance(prob_block, dict) else {}
    mse_warmup_frac = float(training_block.get("mse_warmup_frac", 0.2))
    beta_kl_anneal_epochs = int(training_block.get("beta_kl_anneal_epochs", 15))
    return mse_warmup_frac, beta_kl_anneal_epochs


# ----------------------------------------------------------- run_method

_PROB_UNCERTAINTY_LEVELS = {"basis_parameters", "basis_functions", "operator", "full"}


def run_method(name: str, ctx, seed: int) -> MethodResult:
    """Dispatch on method name. `ctx` is a RunContext instance."""
    name_lower = name.lower()
    if not name_lower.startswith("bidir_hippo_"):
        raise ValueError(
            f"unknown method: {name!r} (expected a 'bidir_hippo_*' method name)"
        )
    set_seed(seed)
    # If operator or basis-parameter uncertainty is requested, route to the
    # operator-aware runner. Otherwise (output likelihood only, or fully
    # deterministic), keep the fast pre-computed-features path.
    prob_enabled, prob_block = _prob_cfg(ctx.cfg)
    u_level = str(prob_block.get("uncertainty_level", "none")).lower()
    if prob_enabled and u_level in _PROB_UNCERTAINTY_LEVELS:
        return _run_bidir_hippo_prob(name_lower, ctx, seed=seed)
    return _run_bidir_hippo_v2(name_lower, ctx, seed=seed)


_KNOWN_BASES = {"legt", "legs", "lagt", "lags", "chebyshev", "fourier"}
_KNOWN_FUSIONS = {"sum", "average", "concat", "linear", "gated", "maskgated", "mlp"}


# Multi-basis presets — each gives a list of (basis, sub_N) pairs that sum to 64.
_MULTI_PRESETS = {
    "lf":   [["legt", 32],   ["fourier", 32]],
    "ll":   [["legt", 32],   ["legs", 32]],
    "all4": [["legt", 16],   ["legs", 16], ["lagt", 16], ["fourier", 16]],
    "stable4": [["legt", 16], ["chebyshev", 16], ["lagt", 16], ["fourier", 16]],
    # K-sweep companions to stable4 with uniform sub_N=16, so K in {3,4,5,6}
    # is a capacity-controlled mixture-size ablation (K=6 = all6 below).
    "stable3": [["legt", 16], ["chebyshev", 16], ["fourier", 16]],
    "stable5": [["legt", 16], ["chebyshev", 16], ["lagt", 16], ["fourier", 16], ["legs", 16]],
    # All six supported bases (K=6). Useful for the basis-selection
    # diagnostic: bases the data does not need stay low in pi(t).
    # N = 6*16 = 96.
    "all6": [["legt", 16], ["fourier", 16], ["lagt", 16],
             ["chebyshev", 16], ["legs", 16], ["lags", 16]],
    # K=6 preset with double the per-block state (sub_N=32), mirroring
    # stable4 -> stable4_big; total N=192.
    "all6_big": [["legt", 32], ["fourier", 32], ["lagt", 32],
                 ["chebyshev", 32], ["legs", 32], ["lags", 32]],
    # K=2 preset with double the per-block state (sub_N=64); total N=128.
    "lf_big": [["legt", 64], ["fourier", 64]],
    # K=4 preset with double the per-block state (sub_N=32); total N=128.
    "stable4_big": [["legt", 32], ["chebyshev", 32], ["lagt", 32], ["fourier", 32]],
    # 4x the per-block state of stable4 (sub_N=64 each, total N=256).
    "stable4_huge": [["legt", 64], ["chebyshev", 64], ["lagt", 64], ["fourier", 64]],
}


def expand_hippo_methods(spec: dict) -> list:
    """Expand a declarative `hippo_methods` config block into method names.

    Honored keys (all optional; sensible defaults):
        variants: list of single-basis names, e.g. ['legt', 'fourier']
        multi_presets: list of preset keys, e.g. ['lf', 'stable4']
        fusions: list of fusion names, default ['gated']
        mask_aware: list of bools/str, default [False]
            Accepted entries: False/'none', True/'zoh', 'linear', 'coast'
        mask_cond: list of bools, default [False]
        two_scale: list of bools, default [False]

    Returns method names in a stable, readable order. Duplicates are
    deduplicated while preserving first occurrence.
    """
    variants = spec.get("variants") or []
    multi_presets = spec.get("multi_presets") or []
    fusions = spec.get("fusions") or ["gated"]
    mask_aware_options = spec.get("mask_aware", [False])
    mask_cond_options = spec.get("mask_cond", [False])
    two_scale_options = spec.get("two_scale", [False])

    def _norm_mask(opt) -> tuple:
        # Return (suffix_or_none, mode_or_none) describing the variant.
        if opt in (False, "none", None, ""):
            return (None, None)
        if opt in (True, "zoh"):
            return ("maskaware", "zoh")
        if opt == "linear":
            return ("maskaware_linear", "linear")
        if opt == "coast":
            return ("maskaware_coast", "coast")
        raise ValueError(f"unknown mask_aware option: {opt!r}")

    out = []

    def _push(name: str):
        if name not in out:
            out.append(name)

    basis_tokens = []
    for v in variants:
        if v not in _KNOWN_BASES:
            raise ValueError(f"unknown variant in hippo_methods: {v!r}")
        basis_tokens.append(v)
    for p in multi_presets:
        if p not in _MULTI_PRESETS:
            raise ValueError(f"unknown multi preset in hippo_methods: {p!r}")
        basis_tokens.append(f"multi_{p}")

    for basis in basis_tokens:
        for fusion in fusions:
            if fusion not in _KNOWN_FUSIONS:
                raise ValueError(f"unknown fusion in hippo_methods: {fusion!r}")
            for ma in mask_aware_options:
                ma_suffix, _ = _norm_mask(ma)
                for mc in mask_cond_options:
                    for ts in two_scale_options:
                        parts = [f"bidir_hippo_{basis}_{fusion}"]
                        if ma_suffix:
                            parts.append(ma_suffix)
                        if mc:
                            parts.append("maskcond")
                        if ts:
                            parts.append("2scale")
                        _push("_".join(parts))
    return out


def _parse_bidir_method(name: str, default_basis: str) -> dict:
    """Parse ``bidir_hippo_<basis>_<fusion>[<suffix>...]`` into a spec dict.

    Recognized bases: legt, legs, lagt, lags, chebyshev, fourier, multi_<preset>.
    Recognized trailing suffixes (any combination, in any order, all optional):
        _maskaware           — ZOH pre-fill at masked positions
        _maskaware_linear    — linear-interp pre-fill (implies mask-aware)
        _maskaware_coast     — autonomous gap-coasting: the scan input term is
                               gated off inside the gap so the state extrapolates
                               the captured dynamics (``c_{t+1}=A_bar c_t``); a
                               linear-interp baseline is still used for the
                               residual passthrough.
        _maskcond            — decoder also sees x_corr and mask
        _2scale              — two-scale theta (state doubled)
        _selfrefine[N]       — self-refinement: run the reconstructor N times
                               (default 2), feeding each pass's reconstruction
                               back as the next pass's proxy fill. Shared
                               weights, unrolled (train + test). ``selfrefine``
                               → 2 passes; ``selfrefine3`` → 3 passes.

    The shorthand ``bidir_hippo_gated`` (no basis token) is still
    accepted and routed through `default_basis`.
    """
    suffix = name[len("bidir_hippo_"):]
    parts = suffix.split("_")

    mask_aware = False
    mask_mode = "zoh"
    mask_cond = False
    two_scale = False
    self_refine = False
    n_refine = 2
    # Strip optional trailing suffix tokens (order-agnostic).
    # Recognised tokens at the tail: "2scale", "maskcond", "maskaware"
    # optionally followed by a mode ("linear" / "coast" / "fcast"), and
    # "selfrefine[N]". Anything else ends the suffix scan.
    while parts:
        if parts[-1] == "selfrefine":
            self_refine = True
            n_refine = 2
            parts = parts[:-1]
            continue
        if parts[-1].startswith("selfrefine") and parts[-1][len("selfrefine"):].isdigit():
            self_refine = True
            n_refine = int(parts[-1][len("selfrefine"):])
            parts = parts[:-1]
            continue
        if parts[-1] == "2scale":
            two_scale = True
            parts = parts[:-1]
            continue
        if parts[-1] == "maskcond":
            mask_cond = True
            parts = parts[:-1]
            continue
        if parts[-1] == "linear" and len(parts) >= 2 and parts[-2] == "maskaware":
            mask_aware = True
            mask_mode = "linear"
            parts = parts[:-2]
            continue
        if parts[-1] == "coast" and len(parts) >= 2 and parts[-2] == "maskaware":
            mask_aware = True
            mask_mode = "coast"
            parts = parts[:-2]
            continue
        if parts[-1] == "fcast" and len(parts) >= 2 and parts[-2] == "maskaware":
            mask_aware = True
            mask_mode = "fcast"
            parts = parts[:-2]
            continue
        if parts[-1] == "maskaware":
            mask_aware = True
            parts = parts[:-1]
            continue
        break

    if not parts:
        raise ValueError(f"empty fusion in {name!r}")

    fusion = parts[-1]
    if fusion not in _KNOWN_FUSIONS:
        raise ValueError(f"unknown fusion in {name!r}: {fusion!r}")
    parts = parts[:-1]

    # Now parts is the basis tokens (or empty).
    if not parts:
        basis_kind = "single"
        basis_name = default_basis
        multi_preset = None
    elif parts[0] == "multi":
        basis_kind = "multi"
        basis_name = None
        if len(parts) < 2:
            raise ValueError(f"multi-basis method needs preset key in {name!r}")
        multi_preset = "_".join(parts[1:])
        if multi_preset not in _MULTI_PRESETS:
            raise ValueError(
                f"unknown multi preset {multi_preset!r}; "
                f"available: {list(_MULTI_PRESETS)}"
            )
    else:
        basis_kind = "single"
        basis_name = "_".join(parts)
        if basis_name not in _KNOWN_BASES:
            raise ValueError(f"unknown basis in {name!r}: {basis_name!r}")
        multi_preset = None

    return {
        "fusion": fusion,
        "mask_aware": mask_aware,
        "mask_mode": mask_mode,
        "mask_cond": mask_cond,
        "two_scale": two_scale,
        "self_refine": self_refine,
        "n_refine": n_refine,
        "basis_kind": basis_kind,
        "basis_name": basis_name,
        "multi_preset": multi_preset,
    }


def _build_hippo_cfg_for_method(spec: dict, run_hippo_cfg: dict) -> dict:
    """Build a per-method hippo_cfg from the spec and the run-level defaults."""
    cfg = dict(run_hippo_cfg)
    if spec["basis_kind"] == "single":
        cfg["variant"] = spec["basis_name"]
        cfg.pop("bases", None)
    elif spec["basis_kind"] == "multi":
        cfg["variant"] = "multi"
        cfg["bases"] = list(_MULTI_PRESETS[spec["multi_preset"]])
    if spec.get("two_scale"):
        thetas = run_hippo_cfg.get("two_scale_thetas", [1.0, 0.25])
        cfg["two_scale_thetas"] = list(thetas)
    else:
        cfg.pop("two_scale_thetas", None)
    return cfg


def _hippo_cache_key(hippo_cfg: dict, mask_aware: bool, mask_mode: str) -> tuple:
    """Hashable key identifying a unique HiPPO feature pre-compute."""
    bases = hippo_cfg.get("bases")
    bases_key = tuple(tuple(b) for b in bases) if bases else None
    ts = hippo_cfg.get("two_scale_thetas")
    ts_key = tuple(float(t) for t in ts) if ts else None
    return (
        hippo_cfg.get("variant", "legt"),
        int(hippo_cfg.get("N", 0)),
        float(hippo_cfg.get("theta", 0.0)),
        float(hippo_cfg.get("dt", 0.0)),
        bases_key,
        bool(mask_aware),
        str(mask_mode if mask_aware else "none"),
        ts_key,
    )


def _get_or_compute_hippo_features(
    ctx, hippo_cfg: dict, mask_aware: bool, mask_mode: str = "zoh"
):
    """Return (c_fwd_tr, c_bwd_tr, c_fwd_va, c_bwd_va, c_fwd_te, c_bwd_te) as torch
    tensors. Caches per-config on the ctx so multi-method runs reuse work."""
    cache = getattr(ctx, "_hippo_cache", None)
    if cache is None:
        cache = {}
        setattr(ctx, "_hippo_cache", cache)
    key = _hippo_cache_key(hippo_cfg, mask_aware, mask_mode)
    if key in cache:
        return cache[key]

    def stack_split(x_corr: np.ndarray, mask_arr: np.ndarray):
        n = int(x_corr.shape[0])
        m_arg = mask_arr if mask_aware else None
        fwd_rows = []
        bwd_rows = []
        for i in range(n):
            mi = m_arg[i] if m_arg is not None else None
            fwd_rows.append(
                run_forward_hippo(x_corr[i], hippo_cfg, mask=mi, mask_mode=mask_mode)
            )
            bwd_rows.append(
                run_backward_hippo(x_corr[i], hippo_cfg, mask=mi, mask_mode=mask_mode)
            )
        return np.stack(fwd_rows, axis=0), np.stack(bwd_rows, axis=0)

    c_fwd_tr, c_bwd_tr = stack_split(ctx.x_train_corr, ctx.mask_train)
    c_fwd_va, c_bwd_va = stack_split(ctx.x_val_corr, ctx.mask_val)
    c_fwd_te, c_bwd_te = stack_split(ctx.x_test_corr, ctx.mask_test)

    feats = (
        torch.from_numpy(c_fwd_tr).float(),
        torch.from_numpy(c_bwd_tr).float(),
        torch.from_numpy(c_fwd_va).float(),
        torch.from_numpy(c_bwd_va).float(),
        torch.from_numpy(c_fwd_te).float(),
        torch.from_numpy(c_bwd_te).float(),
    )
    cache[key] = feats
    return feats


def _resolve_pretrained_state(ctx, name_lower: str, seed: Optional[int]):
    """Config-driven pretrained-checkpoint lookup for bidir_hippo methods.

    Returns ``None`` (train from scratch — the default; a config without a
    ``pretrained`` block is completely unaffected) or ``(state_dict, meta)``
    when ``cfg["pretrained"][<method>]`` names a previous run to load:

        "pretrained": {
          "<method_name>": {
            "run_dir": "runs/multi_sine/001",
            "layout": "flat",                # "flat" | "mask_type"
            "checkpoint_pattern": "per_method/{method}__seed{seed}.pt",
            "source_method": null,            # defaults to <method_name>
            "mask_type_fallback": "block",    # used when {mask_type} path is absent
            "check_normalization": true
          }
        }

    ``checkpoint_pattern`` may contain a ``{mask_type}`` placeholder
    (mask-type-layout source runs keep per-type checkpoints, e.g.
    ``"{mask_type}/per_method/{method}__seed{seed}.pt"``). It resolves to
    the active mask type of the current pass; when the source run never
    trained on that mask type the ``mask_type_fallback`` checkpoint is
    loaded instead, so a block-trained model can still be evaluated on
    random/channel/forecasting corruption.

    The caller reconstructs the model exactly as it would for training
    (same spec-parse/build path), loads the state dict strict, and skips
    the training loop. A normalization mismatch between the checkpoint's
    run and the current data context is a hard error (a silently wrong
    scale would corrupt every metric); set ``check_normalization: false``
    to bypass (e.g. deliberately cross-dataset).
    """
    from pathlib import Path

    entry = (ctx.cfg.get("pretrained") or {}).get(name_lower)
    if entry is None:
        return None
    if seed is None:
        raise ValueError(
            f"pretrained entry for {name_lower!r} requires a seed-aware runner"
        )
    root = Path(__file__).resolve().parent.parent
    run_dir = Path(entry["run_dir"])
    if not run_dir.is_absolute():
        run_dir = root / run_dir
    source_method = entry.get("source_method") or name_lower
    pattern = entry.get("checkpoint_pattern", "per_method/{method}__seed{seed}.pt")
    active = str(ctx.cfg.get("corruption", {}).get("active_mask_type", "block"))
    fallback = str(entry.get("mask_type_fallback", "block"))
    ckpt = run_dir / pattern.format(method=source_method, seed=int(seed), mask_type=active)
    used_mask_type = active
    if not ckpt.is_file() and "{mask_type}" in pattern and fallback != active:
        fb = run_dir / pattern.format(method=source_method, seed=int(seed), mask_type=fallback)
        if fb.is_file():
            ckpt, used_mask_type = fb, fallback
    if not ckpt.is_file():
        raise FileNotFoundError(
            f"pretrained checkpoint for {name_lower!r} (seed {seed}) not found: {ckpt}"
        )

    if bool(entry.get("check_normalization", True)):
        layout = str(entry.get("layout", "flat")).lower()
        if layout == "mask_type":
            norm_path = run_dir / used_mask_type / "normalization.json"
            if not norm_path.is_file():
                norm_path = run_dir / fallback / "normalization.json"
        else:
            norm_path = run_dir / "normalization.json"
        if norm_path.is_file():
            import json
            with open(norm_path) as fh:
                src_norm = json.load(fh)
            cur_norm = ctx.normalization or {}
            for key in ("mean", "std"):
                a, b = src_norm.get(key), cur_norm.get(key)
                if a is not None and b is not None and not np.allclose(
                    np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64),
                    rtol=1e-5,
                ):
                    raise ValueError(
                        f"pretrained {name_lower!r}: normalization mismatch vs "
                        f"{norm_path} ({key}: checkpoint-run {a} vs current {b}). "
                        f"The checkpoint was trained on differently-scaled data; "
                        f"set check_normalization=false only if this is deliberate."
                    )

    state = torch.load(ckpt, map_location="cpu")
    meta = {"pretrained_from": str(ckpt)}
    if "{mask_type}" in pattern:
        meta["pretrained_mask_type"] = used_mask_type
    return state, meta


def _run_bidir_hippo_v2(name_lower: str, ctx, seed: Optional[int] = None) -> MethodResult:
    spec = _parse_bidir_method(name_lower, default_basis=ctx.cfg["hippo"].get("variant", "legt"))
    hippo_cfg = _build_hippo_cfg_for_method(spec, ctx.cfg["hippo"])
    N_total = total_state_size(hippo_cfg)

    prob_enabled, prob_block = _prob_cfg(ctx.cfg)
    prob_output = _prob_output_active(prob_enabled, prob_block)
    sigma_min = float(prob_block.get("sigma_min", 1e-4))
    mc_eval = int(prob_block.get("mc_samples_eval", 20))
    mse_warmup_frac, beta_kl_anneal_epochs = _prob_warmup_schedule(prob_block)

    feats = _get_or_compute_hippo_features(
        ctx,
        hippo_cfg,
        mask_aware=spec["mask_aware"],
        mask_mode=spec.get("mask_mode", "zoh"),
    )
    c_fwd_tr_t, c_bwd_tr_t, c_fwd_va_t, c_bwd_va_t, c_fwd_te_t, c_bwd_te_t = feats

    fused = fused_dim(spec["fusion"], N_total)
    fusion = build_fusion(
        spec["fusion"], N=N_total,
        hidden=int(ctx.cfg["fusion"].get("hidden_dim", 128)),
    )
    if spec["mask_cond"]:
        decoder = build_decoder(
            ctx.cfg["decoder"], input_dim=fused + 2,
            probabilistic=prob_output, sigma_min=sigma_min,
        )
        model = MaskCondBidirReconstructor(fusion, decoder, probabilistic=prob_output)
        feat_tr = (c_fwd_tr_t, c_bwd_tr_t, ctx.x_train_corr_t, ctx.mask_train_t)
        feat_va = (c_fwd_va_t, c_bwd_va_t, ctx.x_val_corr_t, ctx.mask_val_t)
        feat_te = (c_fwd_te_t, c_bwd_te_t, ctx.x_test_corr_t, ctx.mask_test_t)
    else:
        decoder = build_decoder(
            ctx.cfg["decoder"], input_dim=fused,
            probabilistic=prob_output, sigma_min=sigma_min,
        )
        model = BidirReconstructor(fusion, decoder, probabilistic=prob_output)
        feat_tr = (c_fwd_tr_t, c_bwd_tr_t)
        feat_va = (c_fwd_va_t, c_bwd_va_t)
        feat_te = (c_fwd_te_t, c_bwd_te_t)

    pretrained = _resolve_pretrained_state(ctx, name_lower, seed)
    if pretrained is not None:
        state, pre_meta = pretrained
        model.load_state_dict(state)
        model.to(ctx.device)
        tr, va = None, None
        info = {
            "epochs_run": 0,
            "params": int(sum(p.numel() for p in model.parameters())),
            **pre_meta,
        }
    else:
        model, tr, va, info = _train(
            model,
            feat_train_cb=lambda: feat_tr,
            feat_val_cb=lambda: feat_va,
            y_train=ctx.x_train_clean_t,
            y_val=ctx.x_val_clean_t,
            mask_train=ctx.mask_train_t,
            mask_val=ctx.mask_val_t,
            training_cfg=ctx.cfg["training"],
            probabilistic=prob_output,
            mse_warmup_frac=mse_warmup_frac,
            beta_kl_anneal_epochs=beta_kl_anneal_epochs,
        )
    info["spec"] = {
        "basis_kind": spec["basis_kind"],
        "basis_name": spec["basis_name"],
        "multi_preset": spec["multi_preset"],
        "fusion": spec["fusion"],
        "mask_aware": spec["mask_aware"],
        "mask_mode": spec.get("mask_mode", "zoh"),
        "mask_cond": spec["mask_cond"],
        "two_scale": spec["two_scale"],
        "N_total": N_total,
        "probabilistic": prob_output,
    }
    extra = {"state_dict_cpu": {k: v.cpu() for k, v in model.state_dict().items()}}
    if prob_output:
        crps_M = _crps_ensemble_cfg(ctx.cfg)
        if crps_M:
            mu, sigma, draws = _predict_probabilistic(
                model, feat_te, device=ctx.device, mc_samples=mc_eval, collect_samples=crps_M,
            )
            extra["test_samples"] = np.moveaxis(draws, 0, 1)  # [N, M, T]
        else:
            mu, sigma = _predict_probabilistic(model, feat_te, device=ctx.device, mc_samples=mc_eval)
        pred = mu
        extra["test_std"] = sigma
    else:
        pred = _predict(model, feat_te, device=ctx.device)
    return MethodResult(
        test_pred=pred, train_losses=tr, val_losses=va,
        info={**info, **extra},
    )


def _train_prob_epoch_cadence(
    model,                # ProbBidirReconstructor
    operator,             # ProbabilisticHiPPOOperator / MultiBasis
    *,
    x_tilde_tr, x_corr_tr, mask_tr, y_tr,
    x_tilde_va, x_corr_va, mask_va, y_va,
    training_cfg: dict,
    beta_kl: float = 0.0,
    lambda_stability: float = 0.0,
    lambda_orth: float = 0.0,
    lambda_entropy: float = 0.0,
    lambda_diversity: float = 0.0,
    sigma_min_inactive: float = 1e-4,
    grad_clip: Optional[float] = None,
    mc_samples_train: int = 1,
    mse_warmup_frac: float = 0.0,
    beta_kl_anneal_epochs: int = 0,
):
    """Per-epoch resampling training loop for the probabilistic runner.

    Sample ``(A_bar, B_bar)`` ``mc_samples_train`` times per epoch (default
    1). For each sample run the **full** training-set torch scan once
    with grad enabled, then iterate minibatches over those precomputed
    states. The operator gets gradients from both the NLL (back through
    the cached states) and the KL term, so the loop is statistically
    equivalent to minibatch-cadence with the same number of operator
    samples per epoch — just amortised. Cost: one O(T·N²·N_train) scan
    per epoch instead of one per minibatch.
    """
    from src.prob_recurrence import run_backward_hippo_torch, run_forward_hippo_torch
    from src.probabilistic import spectral_radius_penalty

    device = pick_device(training_cfg.get("device", "cpu"))
    model.to(device)
    operator.to(device)
    x_tilde_tr = x_tilde_tr.to(device)
    x_corr_tr = x_corr_tr.to(device)
    mask_tr = mask_tr.to(device)
    y_tr = y_tr.to(device)
    x_tilde_va = x_tilde_va.to(device)
    x_corr_va = x_corr_va.to(device)
    mask_va = mask_va.to(device)
    y_va = y_va.to(device)

    optim = torch.optim.Adam(
        model.parameters(),
        lr=training_cfg["learning_rate"],
        weight_decay=training_cfg.get("weight_decay", 0.0),
    )
    epochs = int(training_cfg["epochs"])
    patience = int(training_cfg.get("early_stopping_patience", epochs))
    alpha = float(training_cfg["alpha_full_loss"])
    beta = float(training_cfg["beta_mask_loss"])
    batch_size = int(training_cfg.get("batch_size", 32))
    horizon_gamma = training_cfg.get("_horizon_gamma")
    n_train = y_tr.shape[0]
    probabilistic_output = bool(model.probabilistic_output)
    mask_cond = bool(model.mask_cond)
    rho_max = float(getattr(model, "rho_max", 1.0))

    train_losses: List[float] = []
    val_losses: List[float] = []
    best_val = float("inf")
    best_state = None
    epochs_since_improve = 0

    # Warm-up + KL anneal (mirrors the deterministic _train path).
    warmup_epochs = int(round(max(0.0, float(mse_warmup_frac)) * epochs)) if probabilistic_output else 0
    log_sigma_params = (
        [p for n, p in model.named_parameters() if "log_sigma_head" in n]
        if probabilistic_output else []
    )
    in_warmup = warmup_epochs > 0
    if in_warmup:
        for p in log_sigma_params:
            p.requires_grad = False

    t0 = time.time()
    for ep in range(epochs):
        if in_warmup and ep >= warmup_epochs:
            for p in log_sigma_params:
                p.requires_grad = True
            in_warmup = False
        loss_mode_ep = "mse" if (probabilistic_output and ep < warmup_epochs) else (
            "gaussian_nll" if probabilistic_output else "mse"
        )
        eff_beta_kl = beta_kl
        if beta_kl_anneal_epochs and beta_kl_anneal_epochs > 0:
            eff_beta_kl = beta_kl * min(1.0, ep / float(beta_kl_anneal_epochs))
        model.train()
        # MC samples per epoch (typically 1). For each sample, run the
        # FULL-dataset torch scan once (no grad → no shared autograd
        # graph). Then iterate minibatches over the DETACHED precomputed
        # states. The decoder gets per-minibatch SGD-style updates; the
        # operator is updated through the KL term only (added once per
        # minibatch, scaled by 1/n_batches so the per-epoch KL
        # contribution matches the minibatch-cadence path).
        #
        # Trade-off: the operator no longer learns from the
        # within-epoch data signal — only from KL. In
        # exchange the scan runs once per epoch instead of once per
        # minibatch, which is the bulk of the wall-clock cost.
        sample_losses: List[float] = []
        for _ in range(max(1, int(mc_samples_train))):
            with torch.no_grad():
                A_bar, B_bar = operator.sample()
                c_fwd_full = run_forward_hippo_torch(x_tilde_tr, A_bar, B_bar)
                c_bwd_full = run_backward_hippo_torch(x_tilde_tr, A_bar, B_bar)

            perm = torch.randperm(n_train, device=device)
            n_batches = (n_train + batch_size - 1) // batch_size
            loss_acc = 0.0
            for b_idx, start in enumerate(range(0, n_train, batch_size)):
                sel = perm[start: start + batch_size]
                # Fresh KL/stability/orthogonality each minibatch — these
                # flow back to the operator params even though the scan
                # is detached.
                kl_term = operator.kl()
                stab_term = spectral_radius_penalty(operator.A_bar_det if hasattr(operator, "A_bar_det") else A_bar.detach(), rho_max=rho_max)
                orth_term = operator.orth_penalty() if hasattr(operator, "orth_penalty") else None
                # mixture entropy/diversity emitted only by the mixture-aware path via _train
                entropy_term = None
                diversity_term = None
                c_f = c_fwd_full[sel]
                c_b = c_bwd_full[sel]
                if hasattr(model.fusion, "set_context"):
                    model.fusion.set_context(mask_tr[sel])
                z = model.fusion(c_f, c_b)
                if mask_cond:
                    inp = torch.cat(
                        [z, x_corr_tr[sel].unsqueeze(-1), mask_tr[sel].float().unsqueeze(-1)],
                        dim=-1,
                    )
                else:
                    inp = z
                out = model.decoder(inp)
                if isinstance(out, tuple):
                    mu_b, sigma_b = out
                    sub_out = (mu_b.squeeze(-1), sigma_b.squeeze(-1))
                else:
                    sub_out = out.squeeze(-1)
                # During MSE warm-up, drop sigma for the loss so the mu
                # head can converge before sigma starts competing.
                if loss_mode_ep == "mse" and isinstance(sub_out, tuple):
                    sub_out = sub_out[0]
                batch_loss = compute_loss(
                    sub_out, y_tr[sel], mask_tr[sel],
                    alpha=alpha, beta=beta,
                    mode=loss_mode_ep,
                    kl=kl_term, stability=stab_term, orthogonality=orth_term,
                    entropy=entropy_term, diversity=diversity_term,
                    beta_kl=eff_beta_kl / n_batches,
                    lambda_stability=lambda_stability / n_batches,
                    lambda_orth=lambda_orth / n_batches,
                    lambda_entropy=lambda_entropy / n_batches,
                    lambda_diversity=lambda_diversity / n_batches,
                    horizon_gamma=horizon_gamma,
                )
                optim.zero_grad()
                batch_loss.backward()
                if grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optim.step()
                loss_acc += float(batch_loss.item())
            sample_losses.append(loss_acc / max(1, n_batches))
        train_losses.append(sum(sample_losses) / len(sample_losses))

        # Validation: posterior-mean operator, single scan.
        model.eval()
        with torch.no_grad():
            A_v, B_v = operator.mean()
            c_fwd_v = run_forward_hippo_torch(x_tilde_va, A_v, B_v)
            c_bwd_v = run_backward_hippo_torch(x_tilde_va, A_v, B_v)
            if hasattr(model.fusion, "set_context"):
                model.fusion.set_context(mask_va)
            z_v = model.fusion(c_fwd_v, c_bwd_v)
            if mask_cond:
                inp_v = torch.cat([z_v, x_corr_va.unsqueeze(-1), mask_va.float().unsqueeze(-1)], dim=-1)
            else:
                inp_v = z_v
            out_v = model.decoder(inp_v)
            mu_v = out_v[0].squeeze(-1) if isinstance(out_v, tuple) else out_v.squeeze(-1)
            if mask_va.any():
                v_mse_masked = float(((mu_v - y_va)[mask_va] ** 2).mean().item())
            else:
                v_mse_masked = float(((mu_v - y_va) ** 2).mean().item())
        val_losses.append(v_mse_masked)

        if v_mse_masked < best_val - 1e-8:
            best_val = v_mse_masked
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_since_improve = 0
        else:
            epochs_since_improve += 1
            if epochs_since_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    info = {
        "best_val_loss": best_val,
        "epochs_run": len(train_losses),
        "train_time_s": time.time() - t0,
        "params": int(sum(p.numel() for p in model.parameters())),
    }
    return model, train_losses, val_losses, info


def _run_bidir_hippo_prob(name_lower: str, ctx, seed: Optional[int] = None) -> MethodResult:
    """Probabilistic HiPPO operator runner.

    Covers diagonal A_bar/B_bar operator noise, the basis-parameter
    posterior (LegT/Fourier and LagT/Chebyshev), operator-only
    uncertainty for LegS/LagS, and **multi-basis blocks** via
    ``ProbabilisticMultiBasisOperator``.

    Routing:
      - ``spec["basis_kind"] == "single"`` → single-basis operator,
        accepts every basis in ``_TORCH_BASIS_ALL``.
      - ``spec["basis_kind"] == "multi"`` → block-diagonal
        multi-basis operator over the preset's blocks.
    """
    from src.prob_operator import (
        ProbabilisticHiPPOOperator,
        ProbabilisticMultiBasisOperator,
        ProbabilisticTwoScaleOperator,
        supported_prob_basis,
    )

    spec = _parse_bidir_method(name_lower, default_basis=ctx.cfg["hippo"].get("variant", "legt"))
    if spec.get("two_scale") and spec["basis_kind"] == "multi":
        raise NotImplementedError(
            "multi-basis combined with two_scale is not supported "
            "(no production config uses this combination)."
        )

    prob_enabled, prob_block = _prob_cfg(ctx.cfg)
    if not prob_enabled:
        raise RuntimeError("_run_bidir_hippo_prob requires probabilistic.enabled=1")

    hippo_cfg = _build_hippo_cfg_for_method(spec, ctx.cfg["hippo"])
    N = int(total_state_size(hippo_cfg))
    theta = float(hippo_cfg.get("theta", 1.0))
    dt = float(hippo_cfg.get("dt", 0.05))

    uncertainty_level = str(prob_block.get("uncertainty_level", "none")).lower()
    uncertainty_target = str(prob_block.get("uncertainty_target", "theta")).lower()
    # When the user picks uncertainty_level=basis_functions, the
    # natural target is the basis-coefficient perturbation. Allow
    # 'theta' (smoke default) or 'frequency' to mean
    # "basis_coefficients" in this case. **Explicit "none" is preserved**
    # below so the operator runs in fully-deterministic mode (cached
    # A_bar_det, B_bar_det) — the user opted out of all variational
    # stages.
    if uncertainty_level == "basis_functions" and uncertainty_target != "none":
        if uncertainty_target in {"theta", "frequency"}:
            uncertainty_target = "basis_coefficients"
    # Only fall back to a default when the *user did not explicitly pick
    # "none"*. The historical behaviour silently remapped "none" → "theta"
    # which forced stochastic theta sampling on every forward pass, even
    # when the user wanted a deterministic operator. Keep the user's
    # explicit "none" as-is; ProbabilisticHiPPOOperator handles it by
    # leaving every uncertainty source inactive and using the cached
    # deterministic discretisation.
    if uncertainty_target == "_unset_":
        if spec["basis_kind"] == "single":
            uncertainty_target = "theta" if spec["basis_name"] == "legt" else "frequency"
        else:
            uncertainty_target = "theta"   # multi-basis: most blocks have theta

    sigma_min = float(prob_block.get("sigma_min", 1e-4))
    mc_eval = int(prob_block.get("mc_samples_eval", 20))
    reg = prob_block.get("regularization", {})
    beta_kl = float(reg.get("beta_kl", 1e-4))
    lambda_stability = float(reg.get("lambda_stability", 1e-3))
    lambda_orth = float(reg.get("lambda_orth", 0.0))
    lambda_entropy = float(reg.get("lambda_entropy", 0.0))
    lambda_diversity = float(reg.get("lambda_diversity", 0.0))
    rho_max = float(reg.get("rho_max", 1.0))

    if spec["basis_kind"] == "multi":
        preset = spec["multi_preset"]
        bases = list(_MULTI_PRESETS[preset])
        # Validate every block basis is supported.
        for (bname, _) in bases:
            if not supported_prob_basis(bname):
                raise NotImplementedError(
                    f"multi-basis preset {preset!r} contains unsupported "
                    f"probabilistic basis {bname!r}"
                )
        operator = ProbabilisticMultiBasisOperator(
            bases=bases, theta=theta, dt=dt,
            prob_cfg=prob_block, uncertainty_target=uncertainty_target,
            T_window=int(ctx.T),
        )
        basis_name = f"multi_{preset}"
    elif spec.get("two_scale"):
        basis_name = spec["basis_name"]
        if not supported_prob_basis(basis_name):
            raise NotImplementedError(
                f"basis {basis_name!r} not supported by the probabilistic operator"
            )
        thetas = ctx.cfg["hippo"].get("two_scale_thetas", [1.0, 0.25])
        sub_N = N // 2  # total_state_size already returns 2*base for two-scale
        operator = ProbabilisticTwoScaleOperator(
            basis_name=basis_name,
            sub_N=sub_N,
            thetas=thetas,
            dt=dt,
            prob_cfg=prob_block,
            uncertainty_target=uncertainty_target,
            T_window=int(ctx.T),
        )
        basis_name = f"{basis_name}_2scale"
    else:
        basis_name = spec["basis_name"]
        if not supported_prob_basis(basis_name):
            raise NotImplementedError(
                f"basis {basis_name!r} not supported by the probabilistic operator"
            )
        operator = ProbabilisticHiPPOOperator(
            basis_name=basis_name,
            N=N,
            theta=theta,
            dt=dt,
            prob_cfg=prob_block,
            uncertainty_target=uncertainty_target,
            T_window=int(ctx.T),
        )

    # Mask-aware pre-fill (numpy) — turns masked positions into ZOH / linear
    # interpolant so the torch HiPPO scan does not see fake zero-pulses.
    #
    # Coast mode is special: the scan input is gated off inside the gap at
    # run time (autonomous coasting), so the pre-fill value there is unused by
    # the scan. We still build a *linear-interp* x_tilde so it can serve as the
    # residual baseline in the passthrough (when residual_baseline is on).
    coast = spec.get("mask_mode") == "coast"
    # The residual baseline adds the linear-interp x_tilde back at masked
    # positions. For *coast* this is counter-productive: the coasted state does
    # not encode x_tilde, so the decoder cannot form the residual (target -
    # x_tilde) and incurs irreducible error. Coast therefore defaults the
    # residual OFF (the decoder predicts the full signal from the coasted
    # state), while prefill modes keep it ON. Either default is overridable via
    # ``probabilistic.residual_baseline``.
    residual_baseline = bool(prob_block.get("residual_baseline", not coast))
    if coast:
        mode = "linear"
    else:
        mode = spec.get("mask_mode", "zoh") if spec.get("mask_aware") else "zoh"
    def _prefill(x_corr_np, mask_np):
        out = np.empty_like(x_corr_np, dtype=np.float64)
        for i in range(x_corr_np.shape[0]):
            out[i] = _maskaware_input(x_corr_np[i].astype(np.float64), mask_np[i], mode=mode)
        return out.astype(np.float32)

    x_tr_corr_np, m_tr_np = ctx.x_train_corr, ctx.mask_train
    x_tr_corr_t, m_tr_t = ctx.x_train_corr_t, ctx.mask_train_t

    x_tilde_tr = torch.from_numpy(_prefill(x_tr_corr_np, m_tr_np))
    x_tilde_va = torch.from_numpy(_prefill(ctx.x_val_corr, ctx.mask_val))
    x_tilde_te = torch.from_numpy(_prefill(ctx.x_test_corr, ctx.mask_test))

    fused = fused_dim(spec["fusion"], N)
    fusion = build_fusion(
        spec["fusion"], N=N,
        hidden=int(ctx.cfg["fusion"].get("hidden_dim", 128)),
    )
    prob_output = _prob_output_active(prob_enabled, prob_block)
    mse_warmup_frac, beta_kl_anneal_epochs = _prob_warmup_schedule(prob_block)

    # Dirichlet mixture mode. Active only for multi-basis
    # configs that flip ``multi_basis.basis_mixture = true``. Defaults
    # to the block-diagonal path (mixture off).
    multi_cfg = prob_block.get("multi_basis", {})
    mixture_active = (
        spec["basis_kind"] == "multi"
        and bool(multi_cfg.get("basis_mixture", False))
    )

    if mixture_active:
        # Per-block fused dim depends on the per-block N_k under the
        # chosen fusion. Build a fusion per-block so each scan can be
        # fused independently before mixing.
        block_dims = []
        block_fusions = []
        for (_, sub_N) in bases:
            block_dims.append(fused_dim(spec["fusion"], int(sub_N)))
            block_fusions.append(
                build_fusion(
                    spec["fusion"], N=int(sub_N),
                    hidden=int(ctx.cfg["fusion"].get("hidden_dim", 128)),
                )
            )
        # Common feature dim into the decoder: use the same as the
        # block-diag path's fused dim so the decoder hidden width
        # stays comparable across mixture vs. block-diag runs.
        common_feat_dim = int(fused)
        # Gating-residual: the decoder sees the mixed z_mix AND the
        # concatenation of the K per-block projected states. Mixture
        # remains data-dependent and interpretable, but the decoder
        # also has access to the full per-block information so it can
        # exploit basis-specific structure that the soft blend
        # discards.
        K = len(bases)
        decoder_input_dim = (
            common_feat_dim
            + K * common_feat_dim
            + (2 if spec["mask_cond"] else 0)
        )
        decoder = build_decoder(
            ctx.cfg["decoder"], input_dim=decoder_input_dim,
            probabilistic=prob_output, sigma_min=sigma_min,
        )
        # ProbMixtureBidirReconstructor expects a single "fusion" — we
        # override its self.fusion attribute below to access per-block.
        model = ProbMixtureBidirReconstructor(
            fusion=block_fusions[0],   # placeholder; replaced below per call
            decoder=decoder, operator=operator,
            mask_cond=spec["mask_cond"], probabilistic_output=prob_output,
            block_dims=block_dims,
            common_feat_dim=common_feat_dim,
            mixture_hidden=int(multi_cfg.get("basis_mixture_hidden", 64)),
            mixture_prior_sigma=float(multi_cfg.get("basis_mixture_prior_sigma", 1.0)),
            rho_max=rho_max,
            coast=coast,
            residual_baseline=residual_baseline,
        )
        # Replace the placeholder fusion with a ModuleList; forward()
        # below knows to iterate it.
        model.fusion = nn.ModuleList(block_fusions)
        # Patch forward to dispatch to the per-block fusion.
        def _mixture_forward(x_tilde, x_corr, mask, _model=model):
            from src.prob_recurrence import (
                run_backward_hippo_torch,
                run_backward_hippo_torch_batched,
                run_forward_hippo_torch,
                run_forward_hippo_torch_batched,
            )
            from src.probabilistic import spectral_radius_penalty

            if getattr(_model.operator, "is_amortized", False):
                _model.operator.set_window(x_corr, mask)
            per_block_AB = _model.operator.sample_per_block()
            coast_mask = mask if _model.coast else None
            z_blocks_proj = []
            for fus, proj, (A_k, B_k) in zip(_model.fusion, _model.block_projs, per_block_AB):
                if A_k.dim() == 3:
                    c_f = run_forward_hippo_torch_batched(x_tilde, A_k, B_k, coast_mask=coast_mask)
                    c_b = run_backward_hippo_torch_batched(x_tilde, A_k, B_k, coast_mask=coast_mask)
                else:
                    c_f = run_forward_hippo_torch(x_tilde, A_k, B_k, coast_mask=coast_mask)
                    c_b = run_backward_hippo_torch(x_tilde, A_k, B_k, coast_mask=coast_mask)
                if hasattr(fus, "set_context"):
                    fus.set_context(mask)
                z_k = fus(c_f, c_b)
                z_blocks_proj.append(proj(z_k))
            pi = _model.mixture(z_blocks_proj)
            z_stack = torch.stack(z_blocks_proj, dim=-1)
            z_mix = (z_stack * pi.unsqueeze(-2)).sum(dim=-1)
            # Gating-residual: also pass the raw concatenation of the K
            # per-block projected states to the decoder so it sees the
            # full per-block info, not just the soft blend.
            z_concat = torch.cat(z_blocks_proj, dim=-1)
            _model.last_kl = _model.operator.kl() + _model.mixture.kl()
            _model.last_stab = spectral_radius_penalty(
                _model.operator.A_bar_det.detach(), rho_max=_model.rho_max,
            )
            _model.last_orth = _model.operator.orth_penalty()
            _model.last_entropy = _model.mixture.entropy()
            _model.last_diversity = _model.mixture.diversity()
            if _model.mask_cond:
                inp = torch.cat(
                    [z_mix, z_concat,
                     x_corr.unsqueeze(-1), mask.float().unsqueeze(-1)],
                    dim=-1,
                )
            else:
                inp = torch.cat([z_mix, z_concat], dim=-1)
            out = _decode(_model.decoder, inp, _model.probabilistic_output)
            resid = x_tilde if _model.residual_baseline else None
            return _apply_xcorr_passthrough(
                out, x_corr, mask, x_tilde=resid,
            )
        # Bind the patched forward — keep nn.Module's __call__ chain
        # intact (we only swap the forward implementation).
        model.forward = _mixture_forward
    else:
        decoder_input_dim = fused + (2 if spec["mask_cond"] else 0)
        decoder = build_decoder(
            ctx.cfg["decoder"], input_dim=decoder_input_dim,
            probabilistic=prob_output, sigma_min=sigma_min,
        )
        model = ProbBidirReconstructor(
            fusion=fusion, decoder=decoder, operator=operator,
            mask_cond=spec["mask_cond"], probabilistic_output=prob_output,
            rho_max=rho_max,
            coast=coast,
            residual_baseline=residual_baseline,
        )

    # Self-refinement: wrap the reconstructor so a single
    # model(*feat) call runs it n_refine times, re-feeding each pass's
    # reconstruction as the next pass's proxy fill. Transparent to _train and
    # _predict_probabilistic (both still call model(*feat) once); penalties are
    # surfaced from the final pass. Applies to single- and mixture-basis alike.
    if spec.get("self_refine"):
        model = SelfRefineReconstructor(model, n_passes=int(spec.get("n_refine", 2)))
        # Forecasting runs only: complete the self-refill by also feeding the
        # refined in-gap values through x_corr on later passes (see the
        # wrapper's refill_xcorr docstring). Other mask types are unchanged.
        if ctx.cfg.get("corruption", {}).get("active_mask_type") == "forecasting":
            model.refill_xcorr = True

    feat_tr = (x_tilde_tr, x_tr_corr_t, m_tr_t)
    feat_va = (x_tilde_va, ctx.x_val_corr_t, ctx.mask_val_t)
    feat_te = (x_tilde_te, ctx.x_test_corr_t, ctx.mask_test_t)

    cadence = str(prob_block.get("resample_cadence", "minibatch")).lower()
    if cadence not in {"minibatch", "epoch"}:
        raise ValueError(f"probabilistic.resample_cadence must be 'minibatch' or 'epoch'; got {cadence!r}")
    if mixture_active and cadence == "epoch":
        # Epoch-cadence trainer assumes a single block-diagonal scan;
        # mixture mode needs K parallel scans. Fall back to minibatch
        # cadence (no other behaviour change).
        import warnings
        warnings.warn(
            "basis_mixture=true forces resample_cadence=minibatch "
            "(epoch cadence skips per-block mixture scans).",
            stacklevel=2,
        )
        cadence = "minibatch"
    if getattr(operator, "is_amortized", False) and cadence == "epoch":
        # The amortised posterior needs per-batch set_window — incompatible with the
        # epoch-cadence trainer which samples the operator once per epoch.
        import warnings
        warnings.warn(
            "posterior.amortized=true forces resample_cadence=minibatch "
            "(epoch-cadence trainer samples operator once per epoch with no window).",
            stacklevel=2,
        )
        cadence = "minibatch"
    if spec.get("self_refine") and cadence == "epoch":
        # The self-refine wrapper drives multiple inner forward() calls per
        # model(*feat) and is validated for the minibatch _train path; the
        # epoch-cadence trainer bypasses model.forward, so fall back to
        # minibatch (no other behaviour change).
        import warnings
        warnings.warn(
            "self_refine forces resample_cadence=minibatch "
            "(epoch-cadence trainer bypasses the self-refine wrapper).",
            stacklevel=2,
        )
        cadence = "minibatch"

    # Optional horizon-decayed masked loss (training.horizon_gamma), applied
    # ONLY on forecasting runs: inject a private key into a COPY of the
    # training cfg so the shared trainers pick it up without affecting any
    # other mask type, method, or config.
    _train_cfg = ctx.cfg["training"]
    _hg = _train_cfg.get("horizon_gamma")
    if _hg is not None and ctx.cfg.get("corruption", {}).get("active_mask_type") == "forecasting":
        _train_cfg = dict(_train_cfg)
        _train_cfg["_horizon_gamma"] = float(_hg)

    pretrained = _resolve_pretrained_state(ctx, name_lower, seed)
    if pretrained is not None:
        state, pre_meta = pretrained
        model.load_state_dict(state)
        model.to(ctx.device)
        tr, va = None, None
        info = {
            "epochs_run": 0,
            "params": int(sum(p.numel() for p in model.parameters())),
            **pre_meta,
        }
    elif cadence == "epoch":
        model, tr, va, info = _train_prob_epoch_cadence(
            model, operator,
            x_tilde_tr=x_tilde_tr, x_corr_tr=x_tr_corr_t, mask_tr=m_tr_t, y_tr=ctx.x_train_clean_t,
            x_tilde_va=x_tilde_va, x_corr_va=ctx.x_val_corr_t, mask_va=ctx.mask_val_t, y_va=ctx.x_val_clean_t,
            training_cfg=_train_cfg,
            beta_kl=beta_kl, lambda_stability=lambda_stability,
            lambda_orth=lambda_orth,
            lambda_entropy=lambda_entropy,
            lambda_diversity=lambda_diversity,
            sigma_min_inactive=sigma_min,
            grad_clip=5.0,
            mc_samples_train=int(prob_block.get("mc_samples_train", 1)),
            mse_warmup_frac=mse_warmup_frac,
            beta_kl_anneal_epochs=beta_kl_anneal_epochs,
        )
    else:
        model, tr, va, info = _train(
            model,
            feat_train_cb=lambda: feat_tr,
            feat_val_cb=lambda: feat_va,
            y_train=ctx.x_train_clean_t,
            y_val=ctx.x_val_clean_t,
            mask_train=m_tr_t,
            mask_val=ctx.mask_val_t,
            training_cfg=_train_cfg,
            probabilistic=prob_output,
            beta_kl=beta_kl,
            lambda_stability=lambda_stability,
            lambda_orth=lambda_orth,
            lambda_entropy=lambda_entropy,
            lambda_diversity=lambda_diversity,
            grad_clip=5.0,
            mse_warmup_frac=mse_warmup_frac,
            beta_kl_anneal_epochs=beta_kl_anneal_epochs,
        )

    info["spec"] = {
        "basis_kind": spec["basis_kind"],
        "basis_name": basis_name,
        "multi_preset": spec["multi_preset"],
        "fusion": spec["fusion"],
        "mask_aware": spec["mask_aware"],
        "mask_mode": spec.get("mask_mode", "zoh"),
        "mask_cond": spec["mask_cond"],
        "two_scale": spec["two_scale"],
        "N_total": N,
        "probabilistic": prob_output,
        "uncertainty_level": prob_block.get("uncertainty_level", "basis_parameters"),
        "uncertainty_target": uncertainty_target,
        "beta_kl": beta_kl,
        "lambda_stability": lambda_stability,
        "resample_cadence": cadence,
    }
    info["posterior_summary"] = operator.posterior_summary()
    if mixture_active and hasattr(model, "mixture"):
        pi_mean = model.mixture.last_pi_mean_per_block()
        if pi_mean is not None:
            info["posterior_summary"]["pi_mean_per_block"] = pi_mean

    extra = {"state_dict_cpu": {k: v.cpu() for k, v in model.state_dict().items()}}
    if prob_output:
        crps_M = _crps_ensemble_cfg(ctx.cfg)
        if crps_M:
            mu, sigma, draws = _predict_probabilistic(
                model, feat_te, device=ctx.device, mc_samples=mc_eval, collect_samples=crps_M,
            )
            extra["test_samples"] = np.moveaxis(draws, 0, 1)  # [N, M, T]
        else:
            mu, sigma = _predict_probabilistic(model, feat_te, device=ctx.device, mc_samples=mc_eval)
        pred = mu
        extra["test_std"] = sigma
    else:
        # Stochastic operator but deterministic output: still take the
        # mean over MC samples so the prediction reflects the operator
        # posterior, but the decoder is scalar so there is no sigma.
        mu, _ = _predict_probabilistic(model, feat_te, device=ctx.device, mc_samples=mc_eval)
        pred = mu
    # End-of-training operator diagnostics for plot dispatch. Call
    # diag_arrays() AFTER _predict_probabilistic so the mixture head's
    # latest test-time logits are reflected.
    op_diag = operator.diag_arrays() if hasattr(operator, "diag_arrays") else None
    if mixture_active and hasattr(model, "mixture") and hasattr(model.mixture, "diag_arrays"):
        if op_diag is None:
            op_diag = {}
        op_diag["mixture"] = model.mixture.diag_arrays()
    if op_diag is not None:
        extra["operator_diag"] = op_diag
    return MethodResult(
        test_pred=pred, train_losses=tr, val_losses=va,
        info={**info, **extra},
    )
