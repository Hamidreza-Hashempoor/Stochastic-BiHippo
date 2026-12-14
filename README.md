# Stochastic BiHiPPO: Calibrated, Interpretable Imputation and Forecasting

<div align="center">

[**Hamidreza Hashempoor**](https://hamidreza-hashempoor.github.io/)<sup>1,2&dagger;</sup>, **Aishwarya Venkataramanan**<sup>3</sup>, **Lluís Pastor Pérez**<sup>1</sup>, **Steffen Staab**<sup>1,4</sup>

<sup>1</sup>Institute for AI, University of Stuttgart &nbsp; <sup>2</sup>AMLab, University of Amsterdam <br>
<sup>3</sup>Friedrich Schiller University Jena &nbsp; <sup>4</sup>University of Southampton, Southampton, UK

&dagger;corresponding author

**AAAI 2027**

[![Python](https://img.shields.io/badge/python-3.10%E2%80%933.12-green)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange)](https://pytorch.org/)

</div>

<div align="center">
  <img src="./web_sources/main_figure.png" alt="Stochastic BiHiPPO overview" width="95%">
</div>

This is the official code of *Stochastic BiHiPPO*. The model fills in missing parts of a time series and forecasts its future. It also says how sure it is about each value. A gap in the signal is first filled with a straight line. Then a **random** HiPPO operator reads the signal forwards and backwards, and a small decoder fixes the fill. Because the operator itself is random, the model gives calibrated error bars and shows which basis family it uses at each time step. Forecasting is the special case where the gap sits at the end of the window. The figure is also available as a PDF: [`web_sources/main_figure.pdf`](./web_sources/main_figure.pdf).

This folder contains only our method and the two synthetic experiments (**Multi-sine** and **Regime-switch**).

## Main formulation

**1. A random operator that stays stable.** A HiPPO operator $(\mathbf{A},\mathbf{B})$ keeps a running summary $\mathbf{c}_t$ of the signal in an orthogonal basis. We make it random in two ways. First, the basis scale $\theta$ gets a LogNormal posterior. Second, the basis is mixed by a random matrix $\mathbf{W}=\mathbf{I}+\boldsymbol{\alpha}$ with $\boldsymbol{\alpha}\sim\mathcal{N}(\boldsymbol{\mu},\boldsymbol{\sigma}^2)$:

$$
\mathbf{c}_{t+1} = \bar{\mathbf{A}}_{\mathrm{pert}}\,\mathbf{c}_t + \bar{\mathbf{B}}_{\mathrm{pert}}\,\tilde{x}_t,
\qquad
\bar{\mathbf{A}}_{\mathrm{pert}} = \mathbf{W}\bar{\mathbf{A}}\mathbf{W}^{-1},
\qquad
\bar{\mathbf{B}}_{\mathrm{pert}} = \mathbf{W}\bar{\mathbf{B}} .
$$

Here $\bar{\mathbf{A}},\bar{\mathbf{B}}$ are the discretized (bilinear) operator and $\tilde{x}_t$ is the gap-filled input. $\mathbf{W}\bar{\mathbf{A}}\mathbf{W}^{-1}$ has the same eigenvalues as $\bar{\mathbf{A}}$, so **every sample is stable**.

**2. Picking a basis at each time step.** With $K$ basis families (e.g. Legendre, Chebyshev, Laguerre, Fourier), each family gives a fused forward/backward state $\mathbf{z}^{(k)}_t$. A small network outputs scores $\boldsymbol{\ell}(t)$, and the model mixes the families:

$$
\boldsymbol{\pi}(t) = \mathrm{softmax}\big(\boldsymbol{\ell}(t)\big),
\qquad
\mathbf{z}_t = \sum_{k=1}^{K} \pi_k(t)\,\mathbf{U}_k\,\mathbf{z}^{(k)}_t .
$$

The curve $\boldsymbol{\pi}(t)$ shows which basis the model trusts at each moment.

**3. One training objective.** The decoder predicts a mean $\mu_t$ and a standard deviation $\sigma_t$. Everything is trained with one evidence lower bound (ELBO), and all KL terms have a closed form:

$$
\mathcal{L} = \mathcal{L}_{\mathrm{NLL}}
+ \beta_{\mathrm{KL}}(e)\big[\mathrm{KL}_\theta + \mathrm{KL}_{\boldsymbol{\alpha}} + \mathrm{KL}_{\mathrm{mix}}\big]
+ \lambda_{\mathrm{orth}}\,\lVert \mathbf{W}\mathbf{W}^{\top} - \mathbf{I} \rVert_F^2
+ \lambda_{\mathrm{stab}}\,\mathcal{L}_{\mathrm{stab}}(\bar{\mathbf{A}}) .
$$

At test time we draw several operator samples $\phi$. The total uncertainty splits exactly into a noise part and a model part: $\mathrm{Var}[x_t] = \mathbb{E}_\phi[\sigma_t^2(\phi)] + \mathrm{Var}_\phi[\mu_t(\phi)]$ (aleatoric + epistemic).

## Run the code

**Install** (Python 3.10–3.12; a GPU is optional):

```bash
pip install -r requirements.txt
```

**Run** one config. Each run does both mask types (a gap inside the window and a gap at the end, i.e. forecasting) for every seed:

```bash
python src/experiment.py --config configs/multi_sine.json
python src/experiment.py --config configs/regime_switch.json
```

**Change any setting from the command line** without editing the file (`key.subkey=value`, JSON values):

```bash
python src/experiment.py --config configs/multi_sine.json \
  --override training.epochs=5 training.seeds='[1]' training.device='"cpu"'
```

**Results** are saved in `runs/<experiment_family>/<NNN>/<mask_type>/`: `metrics.json` holds every metric per seed, and `summary.csv` holds the averages. Metrics include masked MSE/MAE and, when the Gaussian head is on, CRPS, NLL and 95% coverage. `<NNN>` counts up, so old runs are never overwritten.

## What is inside a config

| Block | Key | Meaning (plain words) |
|---|---|---|
| `project` | `experiment_family` | Name of the results folder. `name`/`description` are just labels. |
| `paths` | `runs_root` | Where results are written. |
| `dataset` | `signal_type` | `multi_sine_trend` (sum of sines + trend) or `regime_switching` (4 different regions per window). |
| | `n_series`, `window_length` | Number of windows and their length $T$. |
| | `frequencies`, `amplitudes`, `trend_strength` | Shape of the multi-sine signal. |
| | `regime_switching` | Shape of the 4 regions (polynomial, decay, drift, sine) and how they blend. |
| | `noise_std` | Noise added to the clean signal. |
| | `train_ratio`, `val_ratio` | Split sizes; the rest is the test set. |
| | `normalize`, `seed` | Z-score with train statistics; random seed of the data. |
| `corruption` | `mask_types` | `block` = gap inside the window, `forecasting` = gap at the end (also `random`, `channel`). |
| | `missing_ratio` | Fraction of the window that is hidden (0.3 = 30%). |
| | `min_block_ratio`, `max_block_ratio` | Only used if `missing_ratio` is `null`: random gap size per window in this range. |
| | `mode`, `mask_value`, `noise_std` | `missing_block` sets hidden values to `mask_value`; `noisy_block` adds noise of size `noise_std` instead. |
| | `seed_train/val/test` | Fixed seeds, so every run sees the same gaps. |
| `methods` | — | Models to run, written as a name (see below). |
| `hippo` | `N` | Size of the HiPPO state (number of basis functions). |
| | `theta`, `dt` | Starting basis scale and time step. |
| | `variant` | Default basis if the method name has none. |
| | `two_scale_thetas` | Two scales, used only by `_2scale` methods. |
| `fusion`, `decoder` | `hidden_dim`, `num_layers`, `activation` | Width and depth of the forward/backward fusion and of the MLP decoder. |
| `probabilistic` | `enabled` | `1` = random (stochastic) operator, `0` = plain deterministic model. |
| | `output_distribution` | `gaussian` = predict mean and std; `deterministic` = mean only. |
| | `uncertainty_target` | Which parts are random: `full` (basis scale + operator + basis mixing $\boldsymbol{\alpha}$), `basis_coefficients` (only $\boldsymbol{\alpha}$), `theta`, `a_b`, or `none`. |
| | `uncertainty_level` | Turns on the random-operator code path (`basis_functions`). |
| | `mc_samples_train`, `mc_samples_eval` | Operator samples per training step / at test time. |
| | `resample_cadence` | Draw a new operator sample every mini-batch or every epoch. |
| | `sigma_min` | Smallest allowed predicted std. |
| | `prior.sigma_*` | Prior spread of each random part. |
| | `posterior.*` | Start/minimum spread of the posterior; `amortized=true` lets it depend on the input window. |
| | `multi_basis.*` | For `multi_*` methods: one scale per basis, per-time mixture on/off, mixture network width and prior spread. |
| | `regularization.*` | Weights of the KL term (`beta_kl`), orthogonality, stability (`rho_max` = largest allowed eigenvalue size), and mixture entropy/diversity. |
| | `training.*` | Train the mean with plain MSE for the first part of training (`mse_warmup_frac`); slowly raise the KL weight (`beta_kl_anneal_epochs`). |
| `training` | `epochs`, `batch_size`, `learning_rate`, `weight_decay` | Usual training settings. |
| | `alpha_full_loss`, `beta_mask_loss` | Loss weight on the whole window and on the hidden part. |
| | `early_stopping_patience` | Stop if validation does not improve for this many epochs. |
| | `seeds`, `device` | Seeds to repeat the run with; `auto`, `cpu` or `cuda`. |

**Method names.** A method name lists the model parts, for example `bidir_hippo_fourier_concat_maskaware_linear_maskcond_selfrefine`:

- `fourier`: the basis (`legt`, `legs`, `lagt`, `lags`, `chebyshev`, `fourier`). Use `multi_<preset>` for several bases at once, e.g. `multi_stable4` = LegT + Chebyshev + LagT + Fourier ($K=4$). With `multi_basis.basis_mixture=true` this turns on the per-time basis choice $\boldsymbol{\pi}(t)$ (formulation 2).
- `concat`: how forward and backward states are joined (`concat`, `gated`, `sum`, `average`, `linear`, `maskgated`, `mlp`).
- `maskaware_linear`: fill gaps with a straight line before reading the signal (`maskaware` = hold the last value, `maskaware_coast` = let the state run freely through the gap).
- `maskcond`: the decoder also sees the corrupted value and the mask.
- `selfrefine`: run the model twice, feeding its own fill back in (`selfrefine3` = three passes).
- `2scale`: use two time scales at once.

## Code layout

```
configs/          multi_sine.json, regime_switch.json
src/experiment.py data -> gaps -> train/evaluate -> metrics
src/registry.py   builds and trains the model from its method name
src/prob_operator.py, prob_recurrence.py, probabilistic.py   random operator, scans, KL terms
src/hippo.py      HiPPO bases (LegT, LegS, LagT, LagS, Chebyshev, Fourier)
src/fusion.py, model.py, loss.py, corruption.py, datasets.py, utils.py
web_sources/      main figure (PNG for this page, PDF original)
```
