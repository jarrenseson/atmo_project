"""Data preparation shared by the model notebooks and plotting scripts."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "wildfire_dataset_final.parquet"
OUT = ROOT / "outputs"
RANDOM_STATE = 42
SAMPLE_FRAC = 0.10
CLIMATE = ["tmax_c", "tmin_c", "precip_mm", "wind_m_s"]
LANDSCAPE_NUM = ["ndvi_prior", "elevation_m", "road_distance_m", "stream_distance_m"]
LANDSCAPE_CAT = ["land_cover_previous_year"]
KEY = ["cell_id", "month"]
TARGET = "wildfire_recorded"
COLUMNS = KEY + CLIMATE + LANDSCAPE_NUM + LANDSCAPE_CAT + [TARGET]
FEATURES = {
    "climate only": (CLIMATE, []),
    "landscape only": (LANDSCAPE_NUM, LANDSCAPE_CAT),
    "climate + landscape": (CLIMATE + LANDSCAPE_NUM, LANDSCAPE_CAT),
}
SKEWED = {"precip_mm", "road_distance_m", "stream_distance_m"}
NLCD_CLASSES = {11, 12, 21, 22, 23, 24, 31, 41, 42, 43, 51, 52,
                71, 72, 73, 74, 81, 82, 90, 95}


def load_sample(path=DATA, fraction=SAMPLE_FRAC, random_state=RANDOM_STATE):
    """Sample each month's target classes before cleaning; return rows and metadata."""
    meta = json.loads(pq.ParquetFile(path).schema_arrow.metadata[b"wildfire_metadata_json"])
    parts = []
    for month in sorted(meta["months_present"]):
        frame = pd.read_parquet(path, columns=COLUMNS, filters=[("month", "==", month)])
        if fraction < 1.0:
            frame = frame.groupby(TARGET, group_keys=False).sample(
                frac=fraction, random_state=random_state)
        parts.append(frame)
    return pd.concat(parts, ignore_index=True), meta


def clean(frame, search_radius_m, report=None):
    """Remove invalid rows and values; fill missing distances with the search radius."""
    if report is None:
        report = {}
    report["rows loaded"] = len(frame)
    frame = frame.drop_duplicates(subset=KEY)
    report["after removing duplicate (cell_id, month)"] = len(frame)
    frame = frame[frame[TARGET].isin([0, 1])].copy()
    report["after dropping invalid targets"] = len(frame)
    invalid = {
        "precip_mm < 0": (frame.precip_mm < 0, ["precip_mm"]),
        "wind_m_s < 0": (frame.wind_m_s < 0, ["wind_m_s"]),
        "tmin_c > tmax_c": (frame.tmin_c > frame.tmax_c, ["tmin_c", "tmax_c"]),
        "ndvi outside [-0.2, 1]": (
            ~frame.ndvi_prior.between(-0.2, 1.0) & frame.ndvi_prior.notna(), ["ndvi_prior"]),
        "land cover not an NLCD class": (
            ~frame.land_cover_previous_year.isin(NLCD_CLASSES), ["land_cover_previous_year"]),
    }
    frame["land_cover_previous_year"] = frame.land_cover_previous_year.astype("float32")
    for name, (mask, columns) in invalid.items():
        report[f"invalid values: {name}"] = int(mask.sum())
        frame.loc[mask, columns] = np.nan
    for column in ("road_distance_m", "stream_distance_m"):
        report[f"{column} beyond {search_radius_m / 1609.344:g}-mile search (filled with radius)"] = int(frame[column].isna().sum())
        frame[column] = frame[column].fillna(search_radius_m)
    frame[TARGET] = frame[TARGET].astype("int8")
    return frame.sort_values(["month", "cell_id"]).reset_index(drop=True)


def split_months(frame):
    """Keep complete months in time order, with at most 80% of rows for training."""
    sizes = frame.groupby("month").size().sort_index()
    train_months = sizes.index[sizes.cumsum() / sizes.sum() <= 0.80 + 1e-9]
    return frame[frame.month.isin(train_months)], frame[~frame.month.isin(train_months)]


def make_preprocessor(numeric, categorical):
    transforms = [
        ("num_skewed", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scale", StandardScaler()),
        ]), [column for column in numeric if column in SKEWED]),
        ("num", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), [column for column in numeric if column not in SKEWED]),
    ]
    if categorical:
        transforms.append(("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), categorical))
    return ColumnTransformer(transforms, verbose_feature_names_out=False)
