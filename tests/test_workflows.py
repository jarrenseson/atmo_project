"""Checks for shared preparation, source caches, and Parquet assembly."""

import contextlib
import io
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT / ".deps", ROOT / "pipeline", ROOT / "models"):
    sys.path.insert(0, str(folder))

import numpy as np
import pandas as pd

import audit_wildfire_dataset as audit
import build_wildfire_dataset as builder
import common
import model_log
import prepare_sources as prepare


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=ROOT, prefix="tmp_test_")
        self.addCleanup(self.temporary.cleanup)
        self.folder = Path(self.temporary.name)

    def test_cleaning_preserves_keys_and_does_not_change_input(self):
        raw = pd.DataFrame({
            "cell_id": [2, 1, 1, 3], "month": ["2024-01"] * 4,
            "wildfire_recorded": [0, 1, 1, 7],
            "tmin_c": [5., 20., 20., 0.], "tmax_c": [10., 10., 10., 1.],
            "precip_mm": [1., -1., -1., 0.], "wind_m_s": [-1., 2., 2., 0.],
            "ndvi_prior": [0.5, 1.1, 1.1, 0.2],
            "land_cover_previous_year": [41, 999, 999, 42],
            "road_distance_m": [10., np.nan, np.nan, 0.],
            "stream_distance_m": [np.nan, 20., 20., 0.],
        })
        original = raw.copy(deep=True)
        report = {}
        cleaned = common.clean(raw, 50 * 1609.344, report)
        pd.testing.assert_frame_equal(raw, original)
        self.assertEqual(cleaned.cell_id.tolist(), [1, 2])
        self.assertTrue(cleaned.loc[0, ["tmin_c", "tmax_c", "precip_mm",
                                       "ndvi_prior", "land_cover_previous_year"]].isna().all())
        self.assertEqual(cleaned.road_distance_m.iloc[0], 50 * 1609.344)
        self.assertEqual(report["after removing duplicate (cell_id, month)"], 3)
        self.assertEqual(report["after dropping invalid targets"], 2)

    def test_split_keeps_months_whole(self):
        frame = pd.DataFrame({"month": ["2024-03"] * 4 + ["2024-01"] * 3 + ["2024-02"] * 3})
        train, test = common.split_months(frame)
        self.assertEqual(set(train.month), {"2024-01", "2024-02"})
        self.assertEqual(set(test.month), {"2024-03"})
        self.assertEqual(len(train) + len(test), len(frame))

    def test_distance_parts_resume_only_for_matching_source_and_cells(self):
        cells_path = self.folder / "cells.parquet"
        pd.DataFrame({"cell_id": [10, 20]}).to_parquet(cells_path)
        for kind, name in (("roads", "road"), ("streams", "stream")):
            with self.subTest(kind=kind):
                parts = self.folder / prepare.SOURCE_FOLDERS[kind] / f"{name}_cache_parts"
                parts.mkdir(parents=True)
                method = "distances_to_lines" if kind == "roads" else "distances_to_state_streams"
                with patch.object(builder, method, return_value=np.array([1., 2.])) as distances, \
                     patch.object(builder, "open_vector_source", return_value="source"), \
                     patch.object(builder, "select_layer", return_value="layer"):
                    args = (kind, 0, 0, 2, cells_path)
                    prepare.compute_part(*args, "first", self.folder)
                    prepare.compute_part(*args, "first", self.folder)
                    self.assertEqual(distances.call_count, 1)
                    prepare.compute_part(*args, "changed", self.folder)
                    self.assertEqual(distances.call_count, 2)
                    pd.DataFrame({"cell_id": [20, 10]}).to_parquet(cells_path)
                    prepare.compute_part(*args, "changed", self.folder)
                    self.assertEqual(distances.call_count, 3)
                    result = pd.read_parquet(parts / "part_0.parquet")
                    self.assertEqual(result.cell_id.tolist(), [20, 10])
                pd.DataFrame({"cell_id": [10, 20]}).to_parquet(cells_path)

    def test_extract_roads_writes_hash_and_rejects_wrong_existing_size(self):
        folder = self.folder / "USGS_Transportation"
        folder.mkdir()
        with zipfile.ZipFile(folder / "Transportation_National_GPKG.zip", "w") as archive:
            archive.writestr("Transportation_National_GPKG.gpkg", b"test road data")
        with contextlib.redirect_stdout(io.StringIO()):
            prepare.extract_roads(self.folder)
        output = folder / "Transportation_National_GPKG.gpkg"
        record = json.loads(output.with_suffix(".gpkg.json").read_text())
        self.assertEqual(output.read_bytes(), b"test road data")
        self.assertEqual(record["bytes"], len(b"test road data"))
        self.assertEqual(len(record["sha256"]), 64)
        output.write_bytes(b"short")
        with self.assertRaisesRegex(ValueError, "wrong size"):
            prepare.extract_roads(self.folder)

    def test_combine_then_audit_and_sample(self):
        months = ["2024-01", "2024-02"]
        metadata = {"months_present": months, "grid_crs": "EPSG:5070",
                    "cell_width_m": 3218.688, "distance_search_miles": 50}
        (self.folder / "_dataset_metadata.json").write_text(json.dumps(metadata))
        pd.DataFrame({"cell_id": [1, 2, 3, 4]}).to_parquet(self.folder / "_cells.parquet")
        for number, month in enumerate(months, 1):
            part = self.folder / "year=2024" / f"month_num={number:02d}" / "data.parquet"
            part.parent.mkdir(parents=True)
            frame = pd.DataFrame({name: [1., 2., 3., 4.] for name in common.COLUMNS})
            frame["cell_id"], frame["month"] = [1, 2, 3, 4], month
            frame["wildfire_recorded"], frame["fire_count"] = [0, 1, 0, 1], [0, 2, 0, 1]
            frame["land_cover_previous_year"] = [41, 42, 41, 42]
            frame["ndvi_prior"], frame["ndvi_age_days"] = [0.2, 0.4, 0.3, 0.5], [10] * 4
            frame.to_parquet(part, index=False)
        output = self.folder / "combined.parquet"
        with contextlib.redirect_stdout(io.StringIO()):
            builder.combine_partitions(self.folder, output)
            with patch.object(sys, "argv", ["audit", str(output)]):
                audit.main()
        report = json.loads(output.with_suffix(".audit.json").read_text())
        self.assertEqual((report["months"], report["rows"], report["positive_cells"]), (2, 8, 4))
        sample, meta = common.load_sample(output, fraction=1)
        self.assertEqual(len(sample), 8)
        self.assertEqual(meta, metadata)
        sample1, _ = common.load_sample(output, fraction=0.5)
        sample2, _ = common.load_sample(output, fraction=0.5)
        self.assertEqual(len(sample1), 4)
        self.assertEqual(sample1.groupby(["month", common.TARGET]).size().tolist(), [1] * 4)
        pd.testing.assert_frame_equal(sample1, sample2)
        (self.folder / "year=2024/month_num=02/data.parquet").unlink()
        with self.assertRaisesRegex(ValueError, "Monthly parts differ"):
            builder.combine_partitions(self.folder, output)

    def test_logs_keep_json_values_and_do_not_overwrite(self):
        with patch.object(model_log, "LOG_DIR", self.folder):
            first = model_log.log_model("example", "baseline", {"n": np.int64(2)}, {"score": np.nan})
            second = model_log.log_model("example", "baseline", {}, {"score": 0.5})
        self.assertNotEqual(first, second)
        entry = json.loads(first.read_text())
        self.assertEqual(entry["hyperparameters"], {"n": 2})
        self.assertIsNone(entry["metrics"]["score"])


if __name__ == "__main__":
    unittest.main()
