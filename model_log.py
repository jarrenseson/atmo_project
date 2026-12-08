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
