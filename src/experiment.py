"""Experiment driver: data -> corruption -> train/evaluate -> metrics.

Usage:
    python src/experiment.py --config configs/multi_sine.json
    python src/experiment.py --config configs/regime_switch.json \
        --override training.epochs=5 training.seeds='[1]'

For every mask type in ``corruption.mask_types`` the driver builds the
corrupted train/val/test windows, runs every method in ``methods`` for every
seed in ``training.seeds``, and writes ``metrics.json`` + ``summary.csv``
under ``runs/<experiment_family>/<NNN>/<mask_type>/``.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Summaries/notes/tqdm bars contain non-ASCII glyphs (—, ±, ≥). Under a
# batch scheduler the process locale is often POSIX/C, so stdout/stderr
# and file writes default to ASCII and crash on those glyphs. Force UTF-8
# on the console streams once at startup (file writes pass encoding="utf-8"
# explicitly). errors="replace" keeps output flowing even on odd chars.
for _stream in (sys.stdout, sys.stderr):
    _reconfigure = getattr(_stream, "reconfigure", None)
    if _reconfigure is not None:
        try:
            _reconfigure(encoding="utf-8", errors="replace")
        except (ValueError, OSError):
            pass

import numpy as np
import torch
from tqdm import tqdm

from src.corruption import corrupt_windows, resolve_mask_types
from src.datasets import load_dataset
from src.registry import expand_hippo_methods, run_method
from src.utils import create_run_dir, load_json, pick_device, save_json, set_seed


# ---------------------------------------------------------- run context

@dataclass
class RunContext:
    cfg: dict
    device: torch.device

    # raw
    x_train_clean: np.ndarray; x_val_clean: np.ndarray; x_test_clean: np.ndarray
    x_train_corr: np.ndarray;  x_val_corr: np.ndarray;  x_test_corr: np.ndarray
    mask_train: np.ndarray;    mask_val: np.ndarray;    mask_test: np.ndarray

    # tensors
    x_train_clean_t: torch.Tensor; x_val_clean_t: torch.Tensor; x_test_clean_t: torch.Tensor
    x_train_corr_t: torch.Tensor;  x_val_corr_t: torch.Tensor;  x_test_corr_t: torch.Tensor
    mask_train_t: torch.Tensor;    mask_val_t: torch.Tensor;    mask_test_t: torch.Tensor

    # meta
    T: int
    dataset_meta: dict
    normalization: dict


def build_context(cfg: dict, base_seed: int, mask_type: str = "block") -> RunContext:
    set_seed(base_seed)
    cfg["corruption"]["active_mask_type"] = mask_type
    data = load_dataset(cfg)
    print(f"[data] {cfg['dataset']['name']} meta: {data['meta']}", flush=True)

    corr_cfg = cfg["corruption"]
    x_train_clean = data["train_clean"]; x_val_clean = data["val_clean"]; x_test_clean = data["test_clean"]

    # Frozen corruption: each split gets its own fixed seed, so every run and
    # every seed sees exactly the same masks.
    x_train_corr, mask_train = corrupt_windows(x_train_clean, corr_cfg, seed=corr_cfg["seed_train"], mask_type=mask_type)
    x_val_corr, mask_val = corrupt_windows(x_val_clean, corr_cfg, seed=corr_cfg["seed_val"], mask_type=mask_type)
    x_test_corr, mask_test = corrupt_windows(x_test_clean, corr_cfg, seed=corr_cfg["seed_test"], mask_type=mask_type)

    print(
        f"[corruption] type={mask_type} train mask={mask_train.mean():.3f} val={mask_val.mean():.3f} test={mask_test.mean():.3f}",
        flush=True,
    )

    device = pick_device(cfg["training"].get("device", "cpu"))

    to_t = lambda a: torch.from_numpy(a).float()

    return RunContext(
        cfg=cfg, device=device,
        x_train_clean=x_train_clean, x_val_clean=x_val_clean, x_test_clean=x_test_clean,
        x_train_corr=x_train_corr, x_val_corr=x_val_corr, x_test_corr=x_test_corr,
        mask_train=mask_train, mask_val=mask_val, mask_test=mask_test,
        x_train_clean_t=to_t(x_train_clean), x_val_clean_t=to_t(x_val_clean), x_test_clean_t=to_t(x_test_clean),
        x_train_corr_t=to_t(x_train_corr),   x_val_corr_t=to_t(x_val_corr),   x_test_corr_t=to_t(x_test_corr),
        mask_train_t=torch.from_numpy(mask_train).bool(),
        mask_val_t=torch.from_numpy(mask_val).bool(),
        mask_test_t=torch.from_numpy(mask_test).bool(),
        T=x_train_clean.shape[1], dataset_meta=data["meta"], normalization=data["normalization"],
    )


# ---------------------------------------------------------- metrics

def _metrics(
    pred: np.ndarray,
    clean: np.ndarray,
    mask: np.ndarray,
    sigma: np.ndarray | None = None,
    samples: np.ndarray | None = None,
) -> dict:
    d = pred - clean
    denom_full = float(np.sum(np.abs(clean)))
    out = {
        "mse_full": float(np.mean(d ** 2)),
        "mae_full": float(np.mean(np.abs(d))),
        "rmse_full": float(np.sqrt(np.mean(d ** 2))),
        "mre_full": float(np.sum(np.abs(d)) / denom_full) if denom_full > 0 else 0.0,
    }
    if mask.any():
        dm = d[mask]
        denom_m = float(np.sum(np.abs(clean[mask])))
        out["mse_masked"] = float(np.mean(dm ** 2))
        out["mae_masked"] = float(np.mean(np.abs(dm)))
        out["rmse_masked"] = float(np.sqrt(np.mean(dm ** 2)))
        out["mre_masked"] = float(np.sum(np.abs(dm)) / denom_m) if denom_m > 0 else 0.0
    else:
        out["mse_masked"] = 0.0; out["mae_masked"] = 0.0; out["rmse_masked"] = 0.0
        out["mre_masked"] = 0.0
    if sigma is not None:
        from src.probabilistic import predictive_metrics
        out.update(predictive_metrics(pred, sigma, clean, mask))
    return out


def aggregate_metrics(metrics_per_seed: dict) -> dict:
    """metrics_per_seed: {method: {seed: {metric: val}}}. Returns {method: {metric: {mean, std, min, max}}}."""
    summary = {}
    for method, seeds in metrics_per_seed.items():
        seed_metrics = list(seeds.values())
        if not seed_metrics:
            continue
        agg = {}
        for k in seed_metrics[0].keys():
            vals = np.array([m[k] for m in seed_metrics], dtype=float)
            agg[k] = {
                "mean": float(vals.mean()),
                "std": float(vals.std(ddof=0)),
                "min": float(vals.min()),
                "max": float(vals.max()),
                "values_per_seed": [float(v) for v in vals],
            }
        summary[method] = agg
    return summary


_PROB_SUMMARY_KEYS = (
    "crps_masked", "nll_masked", "coverage_95", "avg_interval_width_95",
)


def _has_any_prob_metrics(summary: dict) -> bool:
    return any(k in summary[m] for m in summary for k in _PROB_SUMMARY_KEYS)


def write_summary_csv(summary: dict, info_per_seed: dict, path: Path) -> None:
    fieldnames = [
        "method", "mse_masked_mean", "mse_masked_std",
        "mae_masked_mean", "rmse_masked_mean", "mre_masked_mean", "mse_full_mean",
        "params", "epochs_run_mean", "train_time_s_mean",
    ]
    prob_present = _has_any_prob_metrics(summary)
    if prob_present:
        fieldnames += ["crps_masked_mean", "nll_masked_mean", "coverage_95_mean",
                       "avg_interval_width_95_mean"]
    sorted_methods = sorted(summary.keys(), key=lambda m: summary[m]["mse_masked"]["mean"])
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for m in sorted_methods:
            # info: take first seed's params (constant) and average epochs/time across seeds.
            info_seeds = info_per_seed.get(m, {})
            params_vals = [info.get("params") for info in info_seeds.values() if info.get("params")]
            epochs_vals = [info.get("epochs_run") for info in info_seeds.values() if info.get("epochs_run")]
            tt_vals = [info.get("train_time_s") for info in info_seeds.values() if info.get("train_time_s")]
            params = int(params_vals[0]) if params_vals else 0
            row = {
                "method": m,
                "mse_masked_mean": summary[m]["mse_masked"]["mean"],
                "mse_masked_std": summary[m]["mse_masked"]["std"],
                "mae_masked_mean": summary[m]["mae_masked"]["mean"],
                "rmse_masked_mean": summary[m]["rmse_masked"]["mean"],
                "mre_masked_mean": summary[m]["mre_masked"]["mean"] if "mre_masked" in summary[m] else "",
                "mse_full_mean": summary[m]["mse_full"]["mean"],
                "params": params,
                "epochs_run_mean": float(np.mean(epochs_vals)) if epochs_vals else 0,
                "train_time_s_mean": float(np.mean(tt_vals)) if tt_vals else 0,
            }
            if prob_present:
                for k, csv_key in zip(_PROB_SUMMARY_KEYS,
                                      ("crps_masked_mean", "nll_masked_mean", "coverage_95_mean",
                                       "avg_interval_width_95_mean")):
                    row[csv_key] = summary[m][k]["mean"] if k in summary[m] else ""
            w.writerow(row)


def _apply_overrides(cfg, overrides):
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"override must be key=value: {item!r}")
        k, raw = item.split("=", 1)
        try:
            v = json.loads(raw)
        except Exception:
            v = raw
        node = cfg
        parts = k.split(".")
        for p in parts[:-1]:
            node = node[p]
        node[parts[-1]] = v
    return cfg


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--override", nargs="*", default=[])
    args = parser.parse_args()

    cfg = load_json(args.config)
    cfg = _apply_overrides(cfg, args.override)

    # Declarative hippo_methods block (optional): expand into method names
    # and merge with existing cfg["methods"], preserving first-seen order.
    spec = cfg.get("hippo_methods")
    if spec:
        expanded = expand_hippo_methods(spec)
        existing = list(cfg.get("methods", []))
        merged = list(existing)
        for n in expanded:
            if n not in merged:
                merged.append(n)
        cfg["methods"] = merged
        print(f"[run] hippo_methods expanded -> +{len(merged) - len(existing)} new methods "
              f"(total {len(merged)})", flush=True)

    runs_root = Path(cfg["paths"]["runs_root"])
    if not runs_root.is_absolute():
        runs_root = ROOT / runs_root
    family = cfg["project"]["experiment_family"]
    run_dir, run_id = create_run_dir(runs_root, family=family)
    print(f"[run] family={family} run {run_id:03d} -> {run_dir}", flush=True)
    save_json(cfg, run_dir / "config.json")

    seeds = list(cfg["training"]["seeds"])
    base_seed = seeds[0]

    # One full pass (methods + metrics + plots) per requested mask type;
    # every artifact lands under runs/<family>/<NNN>/<mask_type>/.
    mask_types = resolve_mask_types(cfg["corruption"])
    print(f"[run] mask types: {mask_types}", flush=True)
    combined: dict = {}
    t_all = time.time()
    for mask_type in mask_types:
        combined[mask_type] = _run_mask_type(cfg, run_dir, run_id, family, seeds, base_seed, mask_type)
    save_json(combined, run_dir / "combined_summary.json")
    print(f"[run] all mask types {mask_types} done in {time.time() - t_all:.1f}s -> {run_dir}", flush=True)
    return 0


def _run_mask_type(
    cfg: dict, run_dir_root: Path, run_id: int, family: str,
    seeds: list, base_seed: int, mask_type: str,
) -> dict:
    """Run the full method suite for one mask type.

    Outputs (metrics.json, summary.csv) go to run_dir_root/<mask_type>/.
    Returns the aggregated summary for combined_summary.json.
    """
    run_dir = run_dir_root / mask_type
    run_dir.mkdir(exist_ok=True)
    print(f"[run] ===== mask_type={mask_type} -> {run_dir} =====", flush=True)
    ctx = build_context(cfg, base_seed=base_seed, mask_type=mask_type)
    save_json(ctx.normalization, run_dir / "normalization.json")
    save_json(ctx.dataset_meta, run_dir / "data_meta.json")

    metrics_per_seed: dict = {}
    info_per_seed: dict = {}

    methods = list(cfg["methods"])
    t_total = time.time()

    # Optional observed-position passthrough (evaluation.observed_passthrough):
    # force the prediction to equal the input at observed (non-masked)
    # positions and zero its sigma there, so only the gap is imputed.
    # mse_masked is unchanged; mse_full reflects the exactness.
    ev_pass = bool(int(cfg.get("evaluation", {}).get("observed_passthrough", 0)))
    obs_test = ~ctx.mask_test  # True at observed positions

    def _obs_passthrough(pred, sigma):
        if not ev_pass:
            return pred, sigma
        pred = np.array(pred, copy=True)
        pred[obs_test] = ctx.x_test_corr[obs_test]
        if sigma is not None:
            sigma = np.array(sigma, copy=True)
            sigma[obs_test] = 0.0
        return pred, sigma

    for method in tqdm(methods, desc="methods", unit="method"):
        metrics_per_seed[method] = {}
        info_per_seed[method] = {}
        for s in tqdm(seeds, desc=f"{method}", leave=False, unit="seed"):
            t0 = time.time()
            result = run_method(method, ctx, seed=int(s))
            took = time.time() - t0
            seed_sigma = (
                np.asarray(result.info["test_std"])
                if "test_std" in result.info else None
            )
            # Raw stochastic imputations for the ensemble CRPS. No
            # passthrough: only frozen-mask entries are ever scored.
            seed_samples = (
                np.asarray(result.info["test_samples"])
                if "test_samples" in result.info else None
            )
            result.test_pred, seed_sigma = _obs_passthrough(result.test_pred, seed_sigma)
            m = _metrics(result.test_pred, ctx.x_test_clean, ctx.mask_test,
                         sigma=seed_sigma, samples=seed_samples)
            metrics_per_seed[method][s] = m
            # Keep only JSON-serializable entries: tensors and diagnostic
            # arrays would break the metrics.json dump.
            info_per_seed[method][s] = {
                k: v for k, v in result.info.items()
                if k not in ("state_dict_cpu", "test_std", "operator_diag", "test_samples")
            }
            tqdm.write(
                f"  [{method}] seed={s} mse_masked={m['mse_masked']:.4f}  "
                f"params={result.info.get('params')} epochs={result.info.get('epochs_run')}  {took:.1f}s"
            )
    duration = time.time() - t_total

    summary = aggregate_metrics(metrics_per_seed)
    meta = {"run_id": run_id, "duration_s": duration,
            "dataset": cfg["dataset"]["name"], "T": ctx.T,
            "mask_type": mask_type,
            "missing_ratio": cfg["corruption"].get("missing_ratio"),
            "test_mask_fraction": float(ctx.mask_test.mean()),
            "n_train": int(ctx.x_train_clean.shape[0]),
            "n_val": int(ctx.x_val_clean.shape[0]),
            "n_test": int(ctx.x_test_clean.shape[0]),
            "seeds": seeds}
    save_json(
        {"metrics_per_seed": metrics_per_seed, "summary": summary,
         "info_per_seed": info_per_seed,
         "meta": meta},
        run_dir / "metrics.json",
    )
    write_summary_csv(summary, info_per_seed, run_dir / "summary.csv")

    # Notes
    sorted_methods = sorted(summary.keys(), key=lambda m: summary[m]["mse_masked"]["mean"])
    notes = [
        f"run_id: {run_id}",
        f"family: {family}",
        f"mask_type: {mask_type}  (missing_ratio={cfg['corruption'].get('missing_ratio')}, test mask fraction={ctx.mask_test.mean():.3f})",
        f"duration: {duration:.1f}s",
        f"dataset: {cfg['dataset']['name']}",
        f"T={ctx.T}  n_train={ctx.x_train_clean.shape[0]} n_val={ctx.x_val_clean.shape[0]} n_test={ctx.x_test_clean.shape[0]}",
        f"seeds: {seeds}",
        "",
        "ranking by mean test mse_masked (lower = better):",
    ]
    for m in sorted_methods:
        mm = summary[m]
        notes.append(
            f"  {m:<26s}  mse_masked={mm['mse_masked']['mean']:.4f} ± {mm['mse_masked']['std']:.4f}  "
            f"mae_masked={mm['mae_masked']['mean']:.4f}  mse_full={mm['mse_full']['mean']:.4f}"
        )
    notes_text = "\n".join(notes) + "\n"
    print(notes_text, flush=True)

    print(f"[run][{mask_type}] done in {duration:.1f}s -> {run_dir}", flush=True)
    return summary


if __name__ == "__main__":
    raise SystemExit(main())
