# Wildfire aggregation pipeline

`pipeline/build_wildfire_dataset.py` combines the files in `raw_data` into one Parquet
file, `wildfire_dataset_final.parquet`. Each row represents one 2-mile by 2-mile cell in the
contiguous United States and one calendar month. The key is `(cell_id, month)`.
`wildfire_recorded` is `1` if USDA FPA-FOD lists at least one ignition in the
cell during that month. `0` means no fire was recorded. `fire_count` keeps the
number of records.

## Dataset

See [README](../README.md) for setup and build commands and
[source files](data_sources.md) for the required inputs.
The final dataset contains 24 months, 779,958 cells, and 18,718,992 unique
cell-month rows. The saved audit reports 147,295 fire-positive rows and
15,374,711 rows with every source feature present.

| Source | Output fields |
| --- | --- |
| gridMET | `tmax_c`, `tmin_c`, `precip_mm`, `wind_m_s` |
| Annual NLCD | `land_cover_previous_year`; 2025 NLCD also defines the CONUS grid mask |
| MOD13Q1 | `ndvi_prior`, `ndvi_age_days` |
| USGS 3DEP | `elevation_m` |
| USGS Transportation | `road_distance_m` |
| USGS Hydrography | `stream_distance_m` |
| USDA FPA-FOD | `fire_count`, `wildfire_recorded` |

## Output and audit

The final file has 20 columns, with aggregation metadata in its Parquet schema.
`wildfire_dataset/_cells.parquet` stores the static grid. Monthly files under
`wildfire_dataset/year=YYYY/month_num=MM/` support resume and recombination.

Read selected columns or months to limit memory use:

```python
import pandas as pd

climate = pd.read_parquet(
    "wildfire_dataset_final.parquet",
    columns=["cell_id", "month", "tmax_c", "tmin_c", "precip_mm", "wind_m_s"],
    filters=[("month", "==", "2024-08")],
)
```

The audit checks grid IDs, complete months, target labels, and source fields.
It writes `wildfire_dataset_final.audit.json` with row counts, positive labels,
complete feature rows, and nonmissing values for each source field.

Earlier builds need matching previous-year NLCD, gridMET, and MOD13Q1 files
before each target month. A 2025 MODIS collection cannot supply earlier NDVI.
Complete ZIP and NetCDF files are required; `.part` files are ignored.

## Feature timing and limits

- Temperature and wind are means from the **previous calendar month**.
  Precipitation is the previous month's total.
- NDVI is the mean of quality-screened pixels from the latest 16-day composite
  that ended before the target month. `ndvi_age_days` records its age.
- Land cover is the most common class in the cell from the **previous year**.
- Elevation comes from the available 3DEP service extracts. These extracts
  are about 1-3 km resolution.
- Road and stream distances are measured from each cell center to the nearest
  selected line within 50 miles by default. A missing value means no selected
  line was found within that search distance. Stream lines are NHD `FType=460`
  (Stream/River).
- Present-day road and stream geometry is used for historical months. Old road
  locations may differ from the present network.
- The grid uses EPSG:5070 and exact 3,218.688 m sides. The current 2025 NLCD
  footprint selects cells; Alaska and Hawaii are excluded.
- FPA-FOD point locations can be less precise than one 2-mile cell. Fire labels
  near cell edges can be uncertain.

Sources: [gridMET](https://www.climatologylab.org/gridmet.html),
[Annual NLCD](https://www.mrlc.gov/data),
[MOD13Q1](https://doi.org/10.5067/MODIS/MOD13Q1.061),
[3DEP](https://www.usgs.gov/3d-elevation-program),
[USGS Transportation](https://www.usgs.gov/the-national-map-data-delivery/gis-data-download),
[USGS Hydrography](https://www.usgs.gov/national-hydrography/access-national-hydrography-products),
[FPA-FOD](https://www.fs.usda.gov/rds/archive/catalog/RDS-2013-0009.7).
