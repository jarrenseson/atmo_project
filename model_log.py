"""Keep model_log.json up to date with each trained and tested model."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

LOG_PATH = Path(__file__).resolve().parent / "model_log.json"


def _plain(value):
    """Turn numpy numbers and other objects into values JSON can store."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def log_model(model: str, model_type: str, hyperparameters: dict, metrics: dict) -> None:
    """Add or replace one model's entry in model_log.json.

    model_type is "baseline" or "optimized". An entry with the same model name and
    type is replaced, so retraining a model updates its entry instead of adding another.
    """
    if model_type not in ("baseline", "optimized"):
        raise ValueError('model_type must be "baseline" or "optimized"')
    entries = json.loads(LOG_PATH.read_text()) if LOG_PATH.exists() else []
    entry = {"model": model, "type": model_type,
             "hyperparameters": _plain(hyperparameters), "metrics": _plain(metrics)}
    entries = [e for e in entries if (e["model"], e["type"]) != (model, model_type)] + [entry]
    LOG_PATH.write_text(json.dumps(entries, indent=2) + "\n")
