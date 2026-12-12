"""Test landscape-only XGBoost with the existing tuned XGBoost settings."""

import json

from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from common import (LANDSCAPE_CAT, LANDSCAPE_NUM, ROOT, TARGET, clean,
                    load_sample, make_preprocessor, split_months)
from model_log import log_model

NAME = "XGBoost (tuned settings): landscape only"
FEATURES = LANDSCAPE_NUM + LANDSCAPE_CAT


def main():
    raw, meta = load_sample()
    data = clean(raw, meta["distance_search_miles"] * 1609.344)
    train, test = split_months(data)
    source_path = sorted((ROOT / "logs").glob("*_optimized_xgboost_tuned_climate_landscape.json"))[-1]
    source = json.loads(source_path.read_text())
    settings = {k: v for k, v in source["hyperparameters"].items() if v is not None}
    model = Pipeline([
        ("prep", make_preprocessor(LANDSCAPE_NUM, LANDSCAPE_CAT)),
        ("model", XGBClassifier(**settings)),
    ])
    print(f"Fitting {NAME} on {len(train):,} rows", flush=True)
    model.fit(train[FEATURES], train[TARGET])
    scores = model.predict_proba(test[FEATURES])[:, 1]
    metrics = {
        "pr_auc": average_precision_score(test[TARGET], scores),
        "auroc": roc_auc_score(test[TARGET], scores),
        "settings_source": source_path.name,
        "test_rows": len(test),
    }
    log_path = log_model(NAME, "optimized", model.named_steps["model"].get_params(), metrics)
    print(metrics, flush=True)
    print("Saved", log_path, flush=True)


if __name__ == "__main__":
    main()
