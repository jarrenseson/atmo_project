"""Rebuild the logged wildfire models and plot ROC curves on the sampled test months."""

import json
import inspect

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier


from common import (CLIMATE, FEATURES, OUT, ROOT, TARGET, clean, load_sample,
                    make_preprocessor, split_months)


def logged_params(fragment):
    matches = sorted((ROOT / "logs").glob(f"*{fragment}.json"))
    if not matches:
        raise ValueError(f"No model log for {fragment}")
    log = json.loads(matches[-1].read_text())
    return log["hyperparameters"], log["metrics"]["pr_auc"]


def main():
    raw, meta = load_sample()
    data = clean(raw, meta["distance_search_miles"] * 1609.344)
    train, test = split_months(data)
    OUT.mkdir(exist_ok=True)
    y_train, y_test = train[TARGET].to_numpy(), test[TARGET].to_numpy()
    print(f"Train {train.month.min()} to {train.month.max()}: {len(train):,} rows", flush=True)
    print(f"Test {test.month.min()} to {test.month.max()}: {len(test):,} rows", flush=True)

    scores = {}
    logged_pr_auc = {}
    dummy = DummyClassifier(strategy="prior").fit(train[CLIMATE], y_train)
    scores["Dummy (class prior)"] = dummy.predict_proba(test[CLIMATE])[:, 1]
    families = {
        "LogReg": FEATURES,
        "XGBoost": FEATURES,
        "XGBoost (tuned)": {name: cols for name, cols in FEATURES.items() if name != "landscape only"},
        "XGBoost (tuned settings)": {"landscape only": FEATURES["landscape only"]},
    }
    for family, feature_sets in families.items():
        for feature_name, (numeric, categorical) in feature_sets.items():
            label = f"{family}: {feature_name}"
            fragment = {
                "LogReg": "baseline_logreg",
                "XGBoost": "baseline_xgboost",
                "XGBoost (tuned)": "optimized_xgboost_tuned",
                "XGBoost (tuned settings)": "optimized_xgboost_tuned_settings",
            }[family] + "_" + feature_name.replace(" + ", "_").replace(" ", "_")
            params, expected_pr_auc = logged_params(fragment)
            if family == "LogReg":
                accepted = inspect.signature(LogisticRegression).parameters
                estimator = LogisticRegression(**{k: v for k, v in params.items() if k in accepted})
            else:
                estimator = XGBClassifier(**{k: v for k, v in params.items() if v is not None})
            columns = numeric + categorical
            model = Pipeline([("prep", make_preprocessor(numeric, categorical)), ("model", estimator)])
            print(f"Fitting {label}", flush=True)
            model.fit(train[columns], y_train)
            scores[label] = model.predict_proba(test[columns])[:, 1]
            actual_pr_auc = average_precision_score(y_test, scores[label])
            logged_pr_auc[label] = expected_pr_auc
            if not np.isclose(actual_pr_auc, expected_pr_auc, atol=1e-4):
                print(f"Warning: {label} PR-AUC {actual_pr_auc:.6f} differs from log {expected_pr_auc:.6f}", flush=True)

    fig, axes = plt.subplots(3, 4, figsize=(19, 13), layout="constrained")
    records = []
    for ax, (label, score) in zip(axes.flat, scores.items()):
        fpr, tpr, _ = roc_curve(y_test, score)
        auc = roc_auc_score(y_test, score)
        records.append({"model": label, "auroc": auc,
                        "pr_auc": average_precision_score(y_test, score),
                        "logged_pr_auc": logged_pr_auc.get(label)})
        ax.plot(fpr, tpr, lw=2, label=f"AUROC = {auc:.4f}")
        ax.plot([0, 1], [0, 1], "--", color="gray", lw=1, label="Chance = 0.5000")
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="False positive rate",
               ylabel="True positive rate", title=label)
        ax.legend(loc="lower right")
        ax.grid(alpha=0.15)
    for ax in axes.flat[len(scores):]:
        ax.set_visible(False)
    fig.suptitle("Wildfire models: ROC curves on sampled test months (2024-08 to 2024-12)")
    fig.savefig(OUT / "wildfire_model_roc_curves.png", dpi=180)
    plt.close(fig)
    pd.DataFrame(records).to_csv(OUT / "wildfire_model_auroc.csv", index=False)
    print(pd.DataFrame(records).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
