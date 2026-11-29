# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from pathlib import Path
import struct


POINTS = [(1, "Library", 3.0, 45.0), (2, "Station", 3.001, 45.0),
          (3, None, 3.0, 45.0), (4, "Outside", 3.01, 45.0)]
REGIONS = [(10, "Depot", 499950.0, 4982900.0, 500050.0, 4983000.0),
           (20, "Corridor", 499990.0, 4982900.0, 500150.0, 4983000.0)]
QUERY = """
SELECT p.id, p.label, r.region_id, r.region_name
FROM points p JOIN regions r
  ON ST_Intersects(ST_GeomFromWKB(p.geom), ST_GeomFromWKB(r.geom))
ORDER BY p.id, r.region_id
"""


def input_digest():
    return hashlib.sha256(json.dumps([POINTS, REGIONS]).encode()).hexdigest()


def check_coordinates(x, y, status, expected):
    import numpy as np
    from cugeo.proj import RowStatus

    n = len(POINTS)
    if not n or np.shape(x) != (n,) or np.shape(y) != (n,):
        raise AssertionError("Missing transformed coordinates")
    np.testing.assert_array_equal(status, np.full(n, RowStatus.OK))
    reference = np.asarray(expected, dtype=np.float64)
    if reference.shape != (n, 2):
        raise AssertionError("Missing reference coordinates")
    error = np.hypot(x - reference[:, 0], y - reference[:, 1])
    if not np.all(np.isfinite(error)) or not np.all(error <= 1e-6):
        raise AssertionError(f"Coordinate error exceeds 1e-6 m: {error}")


def check_rows(actual, expected):
    actual = tuple(tuple(row) for row in actual)
    expected = tuple(tuple(row) for row in expected)
    if not expected or not actual or actual != expected:
        raise AssertionError(f"Join rows differ: {actual!r} != {expected!r}")


def polygon_wkb(region):
    _, _, west, south, east, north = region
    ring = [(west, south), (east, south), (east, north),
            (west, north), (west, south)]
    return struct.pack("<BIII", 1, 3, 1, len(ring)) + b"".join(
        struct.pack("<dd", x, y) for x, y in ring
    )


def main():
    import cupy as cp
    import numpy as np
    import pyarrow as pa
    import pyproj
    import cugeo.geometry
    from cugeo.proj import Transformer

    evidence = json.loads(Path(__file__).with_suffix(".json").read_text())
    if evidence["input_sha256"] != input_digest():
        raise AssertionError("Stored independent evidence belongs to other inputs")
    longitude = np.asarray([row[2] for row in POINTS], dtype=np.float64)
    latitude = np.asarray([row[3] for row in POINTS], dtype=np.float64)
    reference = pyproj.Transformer.from_crs(4326, 32631, always_xy=True)
    reference_xy = np.column_stack(reference.transform(longitude, latitude, errcheck=True))

    stream = cp.cuda.Stream(non_blocking=True)
    with Transformer.from_crs(4326, 32631, always_xy=True) as transformer:
        with stream:
            device_lon, device_lat = cp.asarray(longitude), cp.asarray(latitude)
            x, y, status = transformer.transform_device(
                device_lon, device_lat, return_status=True, stream=stream
            )
    x, y, status = map(cp.asnumpy, (x, y, status))
    check_coordinates(x, y, status, reference_xy)
    check_coordinates(x, y, status, evidence["pyproj_xy"])
    check_coordinates(x, y, status, evidence["postgis_xy"])

    points = pa.table({
        "id": pa.array([row[0] for row in POINTS], type=pa.int64()),
        "label": pa.array([row[1] for row in POINTS], type=pa.string()),
        "geom": pa.array([struct.pack("<BIdd", 1, 1, a, b) for a, b in zip(x, y)],
                         type=pa.binary()),
    })
    regions = pa.table({
        "region_id": pa.array([row[0] for row in REGIONS], type=pa.int64()),
        "region_name": pa.array([row[1] for row in REGIONS], type=pa.string()),
        "geom": pa.array([polygon_wkb(row) for row in REGIONS], type=pa.binary()),
    })
    with cugeo.geometry.Session() as session:
        tables = {"points": session.table_from_arrow(points, geometry="geom"),
                  "regions": session.table_from_arrow(regions, geometry="geom")}
        result = session.sql(QUERY, tables=tables)
        rows = result.rows
    check_rows(rows, evidence["rows"])
    for row in rows:
        print(row)
    print("Checked every coordinate (<= 1e-6 m) and every ordered join row")


if __name__ == "__main__":
    main()
