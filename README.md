# US wildfire occurrence by 2-mile grid cell

This project combines climate, land cover, vegetation, elevation, roads,
streams, and recorded wildfire locations. Each row describes one 2 x 2 mile
cell in the contiguous United States during one month. The key is
`(cell_id, month)`. The target, `wildfire_recorded`, is 1 when FPA-FOD records
a fire in that cell and month. A value of 0 means no fire was recorded.

The published `wildfire_dataset_final.parquet` covers January 2023 through
December 2024: 779,958 cells and 18,718,992 rows. Git LFS stores this file.
Raw sources and monthly build partitions stay local.

## Files

| Location | Contents |
| --- | --- |
| `pipeline/` | Source downloads, distance caches, dataset build, and audit |
| `models/` | Model notebooks, shared preparation code, maps, and curve scripts |
| `logs/` | Saved model settings and metrics, one JSON file per run |
| `outputs/` | Generated maps, curves, tables, and predictions |
| `docs/` | [Source files](docs/data_sources.md), [feature methods](docs/pipeline.md), and [PR graphs](docs/pr_graphs.md) |

## Build the dataset

Use Python 3.11 or newer. Install the packages in a virtual environment:

```powershell
python -m pip install -r requirements.txt
python pipeline/download_wildfire_sources.py
python pipeline/prepare_sources.py
python pipeline/build_wildfire_dataset.py --start 2023-01 --end 2024-12 --resume
python pipeline/audit_wildfire_dataset.py wildfire_dataset_final.parquet
```

Allow about 100 GiB for source downloads, plus room for extracted files and
outputs. NASA MODIS needs an Earthdata Login account; see the
[source instructions](docs/data_sources.md). The preparation script extracts
roads and caches road and stream distances. Use `--only roads`, `--only streams`,
or `--only extract` to run one step.

The builder keeps monthly files in `wildfire_dataset/` for resume. Use
`python pipeline/build_wildfire_dataset.py --combine-only` to recreate the final
file from those files. Read selected columns or months to limit memory use.

## Models and figures

Open `models/baseline.ipynb` for logistic regression,
`models/baseline_xgboost.ipynb` for untuned XGBoost, or
`models/optimized_xgboost.ipynb` for the tuning search.
`models/wildfire_risk_maps.ipynb` makes occurrence maps. Run notebooks from
the repository root or `models/`.

The notebooks and scripts use `models/common.py` for the same monthly sample,
cleaning rules, time split, and preprocessing. Model settings and results go
to `logs/`; figures and prediction tables go to `outputs/`.

```powershell
python models/generate_roc_curves.py
python models/generate_pr_curves.py
```

These scripts refit models from the latest matching logs. The PR report lists
saved and rebuilt scores. `python models/train_landscape_only.py` runs the
landscape-only XGBoost comparison with settings from the combined-model log.

Run the workflow checks with `python -m unittest discover -s tests`.
