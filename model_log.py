"""Write one JSON log file to logs/ each time a model is trained and tested."""

from __future__ import annotations

import datetime as dt
import json
import math
import re
from pathlib import Path

import numpy as np

LOG_DIR = Path(__file__).resolve().parent / "logs"


def _plain(value):
    """Turn numpy numbers and other objects into values JSON can store."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None  # JSON has no NaN or infinity
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def log_model(model: str, model_type: str, hyperparameters: dict, metrics: dict) -> Path:
    """Save a new log file for one trained model and return its path.

    model_type is "baseline" or "optimized". Files are named
    <YYYY-MM-DD_HHMMSS>_<type>_<model>.json, so every run keeps its own file.
    """
    if model_type not in ("baseline", "optimized"):
        raise ValueError('model_type must be "baseline" or "optimized"')
    now = dt.datetime.now()
    slug = re.sub(r"[^a-z0-9]+", "_", model.lower()).strip("_")
    LOG_DIR.mkdir(exist_ok=True)
    path = LOG_DIR / f"{now:%Y-%m-%d_%H%M%S}_{model_type}_{slug}.json"
    n = 2
    while path.exists():
        path = LOG_DIR / f"{now:%Y-%m-%d_%H%M%S}_{model_type}_{slug}_{n}.json"
        n += 1
    entry = {"model": model, "type": model_type, "created_at": now.isoformat(timespec="seconds"),
             "hyperparameters": _plain(hyperparameters), "metrics": _plain(metrics)}
    path.write_text(json.dumps(entry, indent=2, allow_nan=False) + "\n")
    return path


def log_cv_results(model: str, cv_results: dict) -> Path:
    """Save every combination a hyperparameter search tried, as one new file in logs/.

    cv_results is a fitted search's cv_results_ (for example from RandomizedSearchCV).
    The file is named <YYYY-MM-DD_HHMMSS>_cv_<model>.json and lists the combinations from best to worst.
    """
    now = dt.datetime.now()
    slug = re.sub(r"[^a-z0-9]+", "_", model.lower()).strip("_")
    n_folds = len([k for k in cv_results if re.fullmatch(r"split\d+_test_score", k)])
    combos = []
    for i in range(len(cv_results["params"])):
        combos.append({
            "rank": cv_results["rank_test_score"][i],
            "hyperparameters": {k.split("__")[-1]: v for k, v in cv_results["params"][i].items()},
            "mean_score": cv_results["mean_test_score"][i],
            "std_score": cv_results["std_test_score"][i],
            "fold_scores": [cv_results[f"split{f}_test_score"][i] for f in range(n_folds)],
            "mean_fit_seconds": cv_results["mean_fit_time"][i],
        })
    combos.sort(key=lambda c: c["rank"])
    LOG_DIR.mkdir(exist_ok=True)
    path = LOG_DIR / f"{now:%Y-%m-%d_%H%M%S}_cv_{slug}.json"
    n = 2
    while path.exists():
        path = LOG_DIR / f"{now:%Y-%m-%d_%H%M%S}_cv_{slug}_{n}.json"
        n += 1
    entry = {"model": model, "type": "cv_results", "created_at": now.isoformat(timespec="seconds"),
             "n_combinations": len(combos), "n_folds": n_folds, "combinations": combos}
    path.write_text(json.dumps(_plain(entry), indent=2, allow_nan=False) + "\n")
    return path
