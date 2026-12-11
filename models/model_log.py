"""Write one JSON log file to logs/ each time a model is trained and tested."""

from __future__ import annotations

import datetime as dt
import json
import math
import re
from pathlib import Path

import numpy as np

LOG_DIR = Path(__file__).resolve().parents[1] / "logs"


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


def _write_log(model, kind, entry):
    now = dt.datetime.now()
    slug = re.sub(r"[^a-z0-9]+", "_", model.lower()).strip("_")
    LOG_DIR.mkdir(exist_ok=True)
    stem = f"{now:%Y-%m-%d_%H%M%S}_{kind}_{slug}"
    path = LOG_DIR / f"{stem}.json"
    suffix = 2
    while path.exists():
        path = LOG_DIR / f"{stem}_{suffix}.json"
        suffix += 1
    entry = {"model": model, "created_at": now.isoformat(timespec="seconds"), **entry}
    path.write_text(json.dumps(_plain(entry), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return path


def log_model(model: str, model_type: str, hyperparameters: dict, metrics: dict) -> Path:
    """Save settings and metrics without replacing earlier runs."""
    if model_type not in ("baseline", "optimized"):
        raise ValueError('model_type must be "baseline" or "optimized"')
    return _write_log(model, model_type, {
        "type": model_type, "hyperparameters": hyperparameters, "metrics": metrics,
    })


def log_cv_results(model: str, cv_results: dict) -> Path:
    """Save search combinations in rank order, with scores for each fold."""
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
    return _write_log(model, "cv", {
        "type": "cv_results", "n_combinations": len(combos),
        "n_folds": n_folds, "combinations": combos,
    })
