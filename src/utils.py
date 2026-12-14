"""Run-directory management, seeding, JSON IO."""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Tuple

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def create_run_dir(
    runs_root: str | Path, family: str | None = None
) -> Tuple[Path, int]:
    """Create a new numbered run directory.

    If `family` is given, the run is placed under `runs_root/family/`. Otherwise
    it goes directly under `runs_root/`. Numbering scans whichever folder the
    new run will live in, so families have independent counters.
    """
    base = Path(runs_root) if family is None else Path(runs_root) / family
    base.mkdir(parents=True, exist_ok=True)
    existing = [int(p.name) for p in base.iterdir() if p.is_dir() and p.name.isdigit()]
    next_id = max(existing) + 1 if existing else 1
    run_dir = base / f"{next_id:03d}"
    run_dir.mkdir()
    return run_dir, next_id


def save_json(obj: Any, path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def load_json(path: str | Path) -> Any:
    with open(path, "r") as f:
        return json.load(f)


def pick_device(spec: str | None) -> torch.device:
    """Resolve a config device spec to a torch.device.

    "auto"  → cuda if available, else cpu
    "cuda"  → cuda if available, else cpu (with no warning — fail-soft)
    "cpu"   → cpu
    None    → auto
    Any other valid torch device string is passed through.
    """
    if spec in (None, "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if spec == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(spec)
