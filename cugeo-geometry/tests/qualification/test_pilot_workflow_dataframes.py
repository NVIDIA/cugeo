# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The GeoPandas insurance port keeps, per parcel, the qualifying zone of highest flood_ratio and,
among zones of equal ratio, the lowest zone_id, whatever order the zones arrive in: the total
order `parcel_id, flood_ratio DESC, zone_id` of the workflow's SQL (merge tier, CPU only).

The expected rows come from a model of that order over axis-aligned rectangles, computed from the
inputs here; nothing reads the port's intermediate state."""

from pathlib import Path
import sys
import tempfile
import unittest

import geopandas
import shapely

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import pilot_workflow_dataframes as dataframes  # noqa: E402

THRESHOLD = 0.15
PARCELS = [  # (parcel_id, policy_class, rectangle), not in parcel_id order
    (3, 13, (40, 0, 50, 10)),
    (1, 11, (0, 0, 10, 10)),
    (4, 14, (60, 0, 70, 10)),
    (2, 12, (20, 0, 30, 10)),
]
ZONES = [  # (zone_id, zone_type, rectangle), not in zone_id order
    (90, 1, (-1, -1, 11, 11)),  # parcel 1, ratio 1.0, ties with zone 10
    (40, 3, (20, 0, 25, 10)),  # parcel 2, ratio 0.5, ties with zone 20
    (70, 6, (40, 0, 50, 6)),  # parcel 3, ratio 0.6, beats zone 30 of lower id
    (10, 2, (-2, -2, 12, 12)),  # parcel 1, ratio 1.0
    (5, 5, (20, 0, 23, 10)),  # parcel 2, ratio 0.3, lowest id but not the maximum ratio
    (60, 7, (60, 0, 61, 10)),  # parcel 4, ratio 0.1, below the threshold
    (20, 4, (25, 0, 30, 10)),  # parcel 2, ratio 0.5
    (30, 8, (40, 0, 50, 3)),  # parcel 3, ratio 0.3
]
ADMIN = (-100, -100, 100, 100)


def overlap(a, b):
    """The rectangle `a` and `b` share, or None when they share no area."""
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    return (x0, y0, x1, y1) if x0 < x1 and y0 < y1 else None


def area(r):
    return (r[2] - r[0]) * (r[3] - r[1])


def expected_rows():
    """parcel_id order of the kept (parcel, zone) per `parcel_id, flood_ratio DESC, zone_id`."""
    rows = []
    for parcel_id, policy_class, box in sorted(PARCELS):
        qualifying = []
        for zone_id, zone_type, zone in ZONES:
            wet = overlap(box, zone)
            if wet is not None and area(wet) / area(box) >= THRESHOLD:
                qualifying.append((-area(wet) / area(box), zone_id, zone_type, wet))
        if qualifying:
            ratio, zone_id, zone_type, wet = min(qualifying, key=lambda q: q[:2])
            rows.append({"parcel_id": parcel_id, "policy_class": policy_class, "parcel_area": float(area(box)),
                         "zone_id": zone_id, "zone_type": zone_type, "wet_area": float(area(wet)),
                         "flood_ratio": -ratio, "wet": wet})
    return rows


class InsurancePort(unittest.TestCase):
    def test_equal_ratio_zones_keep_the_lowest_zone_id_in_any_arrival_order(self):
        want = expected_rows()
        self.assertEqual([(r["parcel_id"], r["zone_id"]) for r in want], [(1, 10), (2, 20), (3, 70)])
        with tempfile.TemporaryDirectory() as directory:
            def write(name, columns, rows):
                frame = geopandas.GeoDataFrame(
                    {**{c: [r[i] for r in rows] for i, c in enumerate(columns)},
                     "geometry": [shapely.box(*r[-1]) for r in rows]})
                path = Path(directory) / f"{name}.parquet"
                frame.to_parquet(path)
                return str(path)
            paths = {"parcels": write("parcels", ["parcel_id", "policy_class"], PARCELS),
                     "flood_zones": write("zones", ["zone_id", "zone_type"], ZONES),
                     "admin_boundary": write("admin", [], [(ADMIN,)])}
            got = dataframes.GEOPANDAS["insurance"](paths, {"threshold": THRESHOLD}).to_pylist()
        self.assertEqual(len(got), len(want))
        for g, w in zip(got, want):
            self.assertEqual({k: v for k, v in g.items() if k != "geom"}, {k: v for k, v in w.items() if k != "wet"})
            self.assertTrue(shapely.from_wkb(g["geom"]).equals(shapely.box(*w["wet"])))


if __name__ == "__main__":
    unittest.main()
