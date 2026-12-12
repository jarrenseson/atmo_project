"""Extract the road GeoPackage and cache national road and stream distances."""

import argparse
import hashlib
import json
import os
import shutil
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import build_wildfire_dataset as wildfire
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE_FOLDERS = {"roads": "USGS_Transportation", "streams": "USGS_Hydrography"}


def extract_roads(raw):
    folder = raw / SOURCE_FOLDERS["roads"]
    archive = folder / "Transportation_National_GPKG.zip"
    output = folder / "Transportation_National_GPKG.gpkg"
    part = output.with_suffix(".gpkg.part")
    with zipfile.ZipFile(archive) as package:
        members = [item for item in package.infolist() if item.filename.lower().endswith(".gpkg")]
        if len(members) != 1 or Path(members[0].filename).name != output.name:
            raise ValueError(f"Expected one {output.name} in {archive}")
        member = members[0]
        if output.is_file() and output.stat().st_size != member.file_size:
            raise ValueError(f"Existing GeoPackage has the wrong size: {output}")
        if not output.is_file():
            part.unlink(missing_ok=True)
            if shutil.disk_usage(folder).free < member.file_size + 4 * 1024**3:
                raise OSError("Need GeoPackage size plus 4 GiB free before extraction")
            copied = 0
            with package.open(member) as source, part.open("wb") as target:
                while block := source.read(4 * 1024 * 1024):
                    target.write(block)
                    copied += len(block)
                    if copied // (1024**3) != (copied - len(block)) // (1024**3):
                        print(f"Extracted {copied / 1024**3:.1f} / {member.file_size / 1024**3:.1f} GiB", flush=True)
            if part.stat().st_size != member.file_size:
                raise IOError("Incomplete GeoPackage extraction")
            os.replace(part, output)
    with output.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    record = {
        "file": str(output.relative_to(raw)),
        "source_archive": str(archive.relative_to(raw)),
        "bytes": output.stat().st_size,
        "sha256": digest,
        "zip_crc32": f"{member.CRC:08x}",
    }
    output.with_suffix(".gpkg.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2), flush=True)


def compute_part(kind, index, start, end, cells_path, fingerprint, raw):
    folder = raw / SOURCE_FOLDERS[kind]
    name = "road" if kind == "roads" else "stream"
    parts = folder / f"{name}_cache_parts"
    output = parts / f"part_{index}.parquet"
    record_path = parts / f"part_{index}.json"
    source_key = "source_sha256" if kind == "roads" else "source_fingerprint"
    cells = pd.read_parquet(cells_path).iloc[start:end].copy()
    if output.is_file() and record_path.is_file():
        record = json.loads(record_path.read_text(encoding="utf-8"))
        if record.get(source_key) == fingerprint:
            existing = pd.read_parquet(output, columns=["cell_id"])
            if np.array_equal(existing.cell_id.to_numpy(), cells.cell_id.to_numpy()):
                return f"Part {index} already complete: {len(cells):,} cells"
    if kind == "roads":
        path = wildfire.open_vector_source(folder / "Transportation_National_GPKG.gpkg")
        layer = wildfire.select_layer(path, None, ("Trans_RoadSegment", "RoadSegment", "Road"))
        distances = wildfire.distances_to_lines(path, layer, cells, 50 * 1609.344, 64, False)
    else:
        distances = wildfire.distances_to_state_streams(raw, cells, 50 * 1609.344, 64, None)
    frame = pd.DataFrame({"cell_id": cells.cell_id, f"{name}_distance_m": distances})
    temporary = output.with_suffix(".parquet.part")
    frame.to_parquet(temporary, index=False, compression="zstd")
    os.replace(temporary, output)
    record_path.write_text(json.dumps({source_key: fingerprint, "cells": len(cells)}) + "\n", encoding="utf-8")
    return f"Part {index} complete: {len(cells):,} cells"


def cache_distances(kind, raw, grid_cells):
    folder = raw / SOURCE_FOLDERS[kind]
    name = "road" if kind == "roads" else "stream"
    cache = folder / f"{name}_distance_2mi_50mi.parquet"
    record_path = cache.with_suffix(".json")
    if cache.is_file() and record_path.is_file():
        print(f"Already complete: {cache}", flush=True)
        return
    if kind == "roads":
        source = folder / "Transportation_National_GPKG.gpkg"
        fingerprint = json.loads(source.with_suffix(".gpkg.json").read_text(encoding="utf-8"))["sha256"]
        source_record = {"source": str(source.relative_to(raw)), "source_sha256": fingerprint}
    else:
        wildfire.nhd_state_archives(raw)
        fingerprint = wildfire.nhd_state_fingerprint(raw)
        source_record = {"source_fingerprint": fingerprint,
                         "source_catalog": "USGS_Hydrography/nhd_conus_state_archives.json"}
    parts = folder / f"{name}_cache_parts"
    parts.mkdir(parents=True, exist_ok=True)
    if grid_cells.is_file():
        cells_path = grid_cells
        cells = pd.read_parquet(cells_path)
    else:
        cells, _, _ = wildfire.make_grid(raw, None)
        cells_path = parts / "grid_cells.parquet"
        cells.to_parquet(cells_path, index=False, compression="zstd")
    if cells.cell_id.duplicated().any():
        raise ValueError("National grid contains duplicate cell IDs")
    edges = np.linspace(0, len(cells), 5, dtype=int)
    with ProcessPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(compute_part, kind, index, int(edges[index]),
                               int(edges[index + 1]), cells_path, fingerprint, raw)
                   for index in range(4)]
        for future in as_completed(futures):
            print(future.result(), flush=True)
    frame = pd.concat([pd.read_parquet(parts / f"part_{index}.parquet")
                       for index in range(4)], ignore_index=True)
    if not np.array_equal(frame.cell_id.to_numpy(), cells.cell_id.to_numpy()):
        raise ValueError(f"{name.title()} cache cell IDs differ from the national grid")
    finite_count = int(np.isfinite(frame[f"{name}_distance_m"].to_numpy()).sum())
    if finite_count == 0:
        raise ValueError(f"The national {name} source returned no distances")
    temporary = cache.with_suffix(".parquet.part")
    frame.to_parquet(temporary, index=False, compression="zstd")
    os.replace(temporary, cache)
    record = {**source_record, "grid_crs": wildfire.CRS, "cell_width_m": wildfire.CELL_M,
              "search_miles": 50, "cells": len(cells), f"cells_with_{name}_distance": finite_count}
    record_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=("roads", "streams", "extract"))
    parser.add_argument("--raw", type=Path, default=ROOT / "raw_data")
    parser.add_argument("--grid-cells", type=Path, default=ROOT / "wildfire_dataset" / "_cells.parquet")
    args = parser.parse_args()
    if args.only in (None, "roads", "extract"):
        extract_roads(args.raw)
    for kind in ("roads", "streams"):
        if args.only in (None, kind):
            cache_distances(kind, args.raw, args.grid_cells)


if __name__ == "__main__":
    main()
