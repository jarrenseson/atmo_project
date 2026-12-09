"""Rebuild the logged wildfire models and plot ROC curves on the sampled test months."""

from pathlib import Path
import json
import inspect

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "wildfire_dataset_final.parquet"
OUT = Path(__file__).resolve().parent
RANDOM_STATE = 42
SAMPLE_FRAC = 0.10
CLIMATE = ["tmax_c", "tmin_c", "precip_mm", "wind_m_s"]
LANDSCAPE_NUM = ["ndvi_prior", "elevation_m", "road_distance_m", "stream_distance_m"]
LANDSCAPE_CAT = ["land_cover_previous_year"]
FEATURES = {
    "climate only": (CLIMATE, []),
    "climate + landscape": (CLIMATE + LANDSCAPE_NUM, LANDSCAPE_CAT),
}
KEY = ["cell_id", "month"]
TARGET = "wildfire_recorded"
SKEWED = {"precip_mm", "road_distance_m", "stream_distance_m"}


def clean(frame, search_radius_m):
    frame = frame.drop_duplicates(subset=KEY)
    frame = frame[frame[TARGET].isin([0, 1])].copy()
    frame.loc[frame.precip_mm < 0, "precip_mm"] = np.nan
    frame.loc[frame.wind_m_s < 0, "wind_m_s"] = np.nan
    frame.loc[frame.tmin_c > frame.tmax_c, ["tmin_c", "tmax_c"]] = np.nan
    frame.loc[~frame.ndvi_prior.between(-0.2, 1.0) & frame.ndvi_prior.notna(), "ndvi_prior"] = np.nan
    valid_cover = {11, 12, 21, 22, 23, 24, 31, 41, 42, 43, 51, 52,
                   71, 72, 73, 74, 81, 82, 90, 95}
    frame.land_cover_previous_year = frame.land_cover_previous_year.astype("float32")
    frame.loc[~frame.land_cover_previous_year.isin(valid_cover), "land_cover_previous_year"] = np.nan
    for column in ("road_distance_m", "stream_distance_m"):
        frame[column] = frame[column].fillna(search_radius_m)
    frame[TARGET] = frame[TARGET].astype("int8")
    return frame.sort_values(["month", "cell_id"]).reset_index(drop=True)


def preprocessor(numeric, categorical):
    transforms = [
        ("num_skewed", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scale", StandardScaler()),
        ]), [col for col in numeric if col in SKEWED]),
        ("num", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), [col for col in numeric if col not in SKEWED]),
    ]
    if categorical:
        transforms.append(("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), categorical))
    return ColumnTransformer(transforms, verbose_feature_names_out=False)


def logged_params(fragment):
    matches = list((ROOT / "logs").glob(f"*{fragment}.json"))
    if len(matches) != 1:
        raise ValueError(f"Expected one model log for {fragment}, found {len(matches)}")
    return json.loads(matches[0].read_text())["hyperparameters"], json.loads(matches[0].read_text())["metrics"]["pr_auc"]


def main():
    meta = json.loads(pq.ParquetFile(DATA).schema_arrow.metadata[b"wildfire_metadata_json"])
    months = sorted(meta["months_present"])
    cols = KEY + CLIMATE + LANDSCAPE_NUM + LANDSCAPE_CAT + [TARGET]
    parts = []
    for month in months:
        frame = pd.read_parquet(DATA, columns=cols, filters=[("month", "==", month)])
        parts.append(frame.groupby(TARGET, group_keys=False).sample(
            frac=SAMPLE_FRAC, random_state=RANDOM_STATE))
    data = clean(pd.concat(parts, ignore_index=True), meta["distance_search_miles"] * 1609.344)
    del parts
    sizes = data.groupby("month").size().sort_index()
    train_months = (sizes.cumsum() / sizes.sum()).loc[lambda s: s <= 0.80 + 1e-9].index
    train = data[data.month.isin(train_months)]
    test = data[~data.month.isin(train_months)]
    y_train, y_test = train[TARGET].to_numpy(), test[TARGET].to_numpy()
    print(f"Train {train.month.min()} to {train.month.max()}: {len(train):,} rows", flush=True)
    print(f"Test {test.month.min()} to {test.month.max()}: {len(test):,} rows", flush=True)

    scores = {}
    logged_pr_auc = {}
    dummy = DummyClassifier(strategy="prior").fit(train[CLIMATE], y_train)
    scores["Dummy (class prior)"] = dummy.predict_proba(test[CLIMATE])[:, 1]
    for family in ("LogReg", "XGBoost", "XGBoost (tuned)"):
        for feature_name, (numeric, categorical) in FEATURES.items():
            label = f"{family}: {feature_name}"
            fragment = {
                "LogReg": "baseline_logreg",
                "XGBoost": "baseline_xgboost",
                "XGBoost (tuned)": "optimized_xgboost_tuned",
            }[family] + "_" + feature_name.replace(" + ", "_").replace(" ", "_")
            params, expected_pr_auc = logged_params(fragment)
            if family == "LogReg":
                accepted = inspect.signature(LogisticRegression).parameters
                estimator = LogisticRegression(**{k: v for k, v in params.items() if k in accepted})
            else:
                estimator = XGBClassifier(**{k: v for k, v in params.items() if v is not None})
            columns = numeric + categorical
            model = Pipeline([("prep", preprocessor(numeric, categorical)), ("model", estimator)])
            print(f"Fitting {label}", flush=True)
            model.fit(train[columns], y_train)
            scores[label] = model.predict_proba(test[columns])[:, 1]
            actual_pr_auc = average_precision_score(y_test, scores[label])
            logged_pr_auc[label] = expected_pr_auc
            if not np.isclose(actual_pr_auc, expected_pr_auc, atol=1e-4):
                print(f"Warning: {label} PR-AUC {actual_pr_auc:.6f} differs from log {expected_pr_auc:.6f}", flush=True)

    fig, axes = plt.subplots(2, 4, figsize=(18, 9), layout="constrained")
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
