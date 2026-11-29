# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host checks of the stored projected taxi reverse-geocoding answers; no service, GPU or reference.

Each corruption is resealed into the manifest, so the domain checks, not the digests, must reject it.
"""

import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import oracle_manifest  # noqa: E402
import pilot_reference_capture as capture  # noqa: E402
import taxi_projected_file_fixture as fixture  # noqa: E402
import wkb_emptiness_file_fixture as wkb  # noqa: E402


class TaxiProjectedFixture(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name) / "projected"
        shutil.copytree(fixture.FIXTURE, self.root)

    def rewrite(self, file, change):
        """Apply ``change`` to the rows of ``file`` and reseal the manifest over the result."""
        path = self.root / file
        table = pq.read_table(path)
        rows = change(table.to_pylist())
        path.write_bytes(capture.parquet_bytes(pa.Table.from_pylist(rows, schema=table.schema)))
        manifest = json.loads((self.root / "manifest.json").read_text())
        for case in manifest["cases"]:
            if file.startswith(f"{case['name']}-"):
                case["rows"][file.removeprefix(f"{case['name']}-").removesuffix(".parquet")] = len(rows)
        names = set(manifest.pop("sha256"))
        capture_digest = manifest.pop("capture_sha256")
        sealed = json.loads(oracle_manifest.seal(self.root, manifest, names))
        sealed["capture_sha256"] = capture_digest
        (self.root / "manifest.json").write_text(json.dumps(sealed, indent=1, sort_keys=True) + "\n")

    def test_stored_answers_pass(self):
        self.assertEqual([case["name"] for case in fixture.check_assets()["cases"]],
                         [name for name, _ in fixture.CASES])
        self.assertEqual(fixture.check_assets(self.root)["cases"], fixture.check_assets()["cases"])

    def test_model_matches_stored_utm_coordinates(self):
        """The transverse Mercator model is exact at the central meridian on the equator and lies within
        1e-7 m, its series error, of every projected point the pinned PostGIS stored."""
        self.assertEqual(fixture.utm18n(-75.0, 0.0), (500000.0, 0.0))
        sources = {stage: {row[key]: row["geometry"] for row in fixture.input_tables()[table].to_pylist()}
                   for stage, table, key in (("projected_addresses", "addresses", "address_id"),
                                             ("projected_pickups", "trips", "trip_id"))}
        compared = 0
        for case, _ in fixture.CASES:
            for stage, points in sources.items():
                key = "address_id" if stage == "projected_addresses" else "trip_id"
                for row in pq.read_table(fixture.FIXTURE / f"{case}-{stage}.parquet").to_pylist():
                    model = fixture.utm18n(*fixture.spherical._xy(points[row[key]]))
                    stored = fixture.spherical._xy(row["geometry"])
                    self.assertLessEqual(max(abs(a - b) for a, b in zip(model, stored)), 1e-7, (case, stage, row[key]))
                    compared += 1
        self.assertEqual(compared, 3 * 17)

    def test_domain_corruptions_fail(self):
        def where(rows, key, item, **values):
            for row in rows:
                if row[key] == item:
                    row.update(values)
            return rows

        def nudge(rows, key, item, dx):
            for row in rows:
                if row[key] == item:
                    x, y = fixture.spherical._xy(row["geometry"])
                    row["geometry"] = wkb.point((x + dx, y))
            return rows

        corruptions = {
            "wrong nearest address": ("default-nearest_address.parquet",
                                      lambda rows: where(rows, "trip_id", 104, address_id=33)),
            "wrong nearest pickup": ("default-nearest_pickup.parquet",
                                     lambda rows: where(rows, "address_id", 22, trip_id=103)),
            "missing nearest row": ("default-nearest_pickup.parquet", lambda rows: rows[1:]),
            "duplicated nearest row": ("default-nearest_address.parquet", lambda rows: rows + rows[:1]),
            "distance outside the tolerance": ("default-nearest_address.parquet",
                                               lambda rows: [dict(rows[0], distance_km=rows[0]["distance_km"] *
                                                                  (1 + 1e-6)), *rows[1:]]),
            "projected ordinate off the model": ("default-projected_pickups.parquet",
                                                 lambda rows: nudge(rows, "trip_id", 104, 1e-5)),
            "missing projected point": ("variation-projected_addresses.parquet", lambda rows: rows[1:]),
            "swapped address association": ("default-final.parquet", lambda rows: where(
                rows, "trip_id", 102, pickup_address="3 ST MARKS PL")),
            "wrong zone ID": ("default-address_zones.parquet",
                              lambda rows: where(rows, "address_id", 31, location_id=13)),
            "nonempty excluded zone": ("subset_excluded-nearest_address.parquet", lambda rows: pq.read_table(
                self.root / "default-nearest_address.parquet").to_pylist()[:1]),
        }
        for label, (file, change) in corruptions.items():
            with self.subTest(label):
                self.setUp()
                self.rewrite(file, change)
                with self.assertRaises(ValueError):
                    fixture.check_assets(self.root)
        with self.subTest("infinite distance, consistent across nearest_address, final and complete"):
            self.setUp()
            for stage in ("nearest_address", "final", "complete"):
                self.rewrite(f"default-{stage}.parquet", lambda rows: where(rows, "trip_id", 104, distance_km=math.inf))
            with self.assertRaisesRegex(ValueError, "nearest_address differs"):
                fixture.check_assets(self.root)

    def test_tied_nearest_input_fails(self):
        """Restoring the spherical form's shared points ties pickup 105's and address 22's nearest rows."""
        for moved in ({("addresses", 24): (-74.003, 40.703)}, {("trips", 103): (-74.006, 40.714)}):
            with self.subTest(moved=moved), mock.patch.dict(fixture.MOVED, moved), \
                    self.assertRaisesRegex(ValueError, "tied nearest"):
                fixture.nearest_model(13, fixture.tiny_rows())

    def test_missing_case_answer_and_input_fail(self):
        manifest = json.loads((self.root / "manifest.json").read_text())
        manifest["cases"] = manifest["cases"][:-1]
        (self.root / "manifest.json").write_text(json.dumps(manifest))
        with self.assertRaises(SystemExit):
            fixture.check_assets(self.root)
        for file in ("default-nearest_address.parquet", "trips.parquet", "staged.sql"):
            with self.subTest(file):
                self.setUp()
                (self.root / file).unlink()
                with self.assertRaises((ValueError, OSError)):
                    fixture.check_assets(self.root)


if __name__ == "__main__":
    unittest.main()
