#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate/check CRS observations in an isolated Rasterio 1.4.3 wheel environment.

Run with the library's uv project and --python pointing to that environment.
--wheel and --source name the pinned upstream artifacts; every installed native
member and database is checked against the wheel. No cugeo package is imported.
Missing artifacts, empty populations and mismatched identities fail closed.
"""

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sqlite3
import tarfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
WHEEL_SHA256 = "8e90c2c300294265c16becc9822337ded0f01fb8664500b4d77890d633d8cd0e"
SOURCE_SHA256 = "201f05dbc7c4739dacb2c78a1cf4e09c0b7265b0a4d16ccbd1753ce4f2af350a"


def digest(value):
    return hashlib.sha256(value).hexdigest()


def observe(wheel, source):
    import rasterio
    from rasterio.crs import CRS

    if rasterio.__version__ != "1.4.3":
        raise ValueError("requires Rasterio 1.4.3")
    if digest(wheel.read_bytes()) != WHEEL_SHA256 or digest(source.read_bytes()) != SOURCE_SHA256:
        raise ValueError("reference artifact differs from the pinned upstream artifact")
    distribution = importlib.metadata.distribution("rasterio")
    members = {}
    with zipfile.ZipFile(wheel) as archive:
        for name in archive.namelist():
            if ".so" in name or name.endswith("/proj.db"):
                expected = digest(archive.read(name))
                if digest(Path(distribution.locate_file(name)).read_bytes()) != expected:
                    raise ValueError(f"installed reference differs from wheel: {name}")
                members[name] = expected
    if not members or not any(name.endswith("/proj.db") for name in members):
        raise ValueError("reference wheel has no native/database identity")
    with tarfile.open(source) as archive:
        crs_source = archive.extractfile("rasterio-1.4.3/rasterio/crs.pyx").read()
    database = Path(rasterio.__file__).parent / "proj_data/proj.db"
    with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as connection:
        database_metadata = dict(connection.execute("SELECT key, value FROM metadata"))
    inputs = json.loads((ROOT / "tests/fixtures/crs_inputs.json").read_text())
    if not inputs["definitions"] or not inputs["equality_pairs"]:
        raise ValueError("empty CRS reference population")

    def outcome(call):
        try:
            return {"value": call()}
        except rasterio.errors.CRSError:
            return {"error": "CRSError"}

    cases = []
    for definition in inputs["definitions"]:
        crs = CRS.from_string(definition)
        cases.append({
            "definition": definition,
            "is_geographic": crs.is_geographic,
            "is_projected": crs.is_projected,
            "linear_units": outcome(lambda: crs.linear_units),
            "linear_units_factor": outcome(lambda: crs.linear_units_factor),
            "units_factor": outcome(lambda: crs.units_factor),
            "authority": crs.to_authority(),
            "epsg": crs.to_epsg(),
            "wkt2": crs.to_wkt(version="WKT2_2019"),
            "legacy_mapping": crs.to_dict(),
        })
    equalities = [{"left": left, "right": right, "equal": CRS.from_string(left) == CRS.from_string(right)}
                  for left, right in inputs["equality_pairs"]]
    return {
        "source": {"tag": "1.4.3", "url": "https://github.com/rasterio/rasterio/tree/1.4.3",
                   "sdist_sha256": SOURCE_SHA256, "crs_pyx_sha256": digest(crs_source)},
        "artifact": {"filename": wheel.name, "sha256": WHEEL_SHA256, "native_members": members},
        "runtime": {"rasterio": rasterio.__version__, "gdal": rasterio.__gdal_version__,
                    "proj": rasterio.__proj_version__, "database_sha256": digest(database.read_bytes()),
                    "database_metadata": database_metadata},
        "cases": cases, "equalities": equalities,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "tests/fixtures/crs_rasterio.json")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = json.dumps(observe(args.wheel, args.source), indent=2, sort_keys=True) + "\n"
    if args.check:
        if args.output.read_text() != result:
            raise SystemExit("stale Rasterio CRS observations")
    else:
        args.output.write_text(result)


if __name__ == "__main__":
    main()
