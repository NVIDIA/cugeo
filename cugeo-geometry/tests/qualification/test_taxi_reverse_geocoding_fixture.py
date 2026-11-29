# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host checks of the stored taxi reverse-geocoding answers; no service, GPU or reference.

Each corruption is resealed into the manifest, so the domain checks, not the digests, must reject it.
"""

import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import oracle_manifest  # noqa: E402
import pilot_reference_capture as capture  # noqa: E402
import taxi_reverse_geocoding_file_fixture as fixture  # noqa: E402


class TaxiFixture(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name) / "taxi"
        shutil.copytree(fixture.FIXTURE, self.root)

    def rewrite(self, file, change):
        """Apply ``change`` to the rows of ``file`` and reseal the manifest over the result."""
        path = self.root / file
        table = pq.read_table(path)
        rows = change(table.to_pylist())
        path.write_bytes(capture.parquet_bytes(pa.Table.from_pylist(rows, schema=table.schema)))
        manifest = json.loads((self.root / "manifest.json").read_text())
        for case in manifest["cases"]:
            stage = file.removeprefix(f"{case['name']}-").removesuffix(".parquet")
            if file.startswith(f"{case['name']}-"):
                case["rows"][stage] = len(rows)
        names = set(manifest.pop("sha256"))
        capture_digest = manifest.pop("capture_sha256")
        sealed = json.loads(oracle_manifest.seal(self.root, manifest, names))
        sealed["capture_sha256"] = capture_digest
        (self.root / "manifest.json").write_text(json.dumps(sealed, indent=1, sort_keys=True) + "\n")

    def test_stored_answers_pass(self):
        self.assertEqual([case["name"] for case in fixture.check_assets()["cases"]],
                         [name for name, _ in fixture.CASES])
        self.assertEqual(fixture.check_assets(self.root)["cases"], fixture.check_assets()["cases"])

    def test_domain_corruptions_fail(self):
        def swap(rows, key, value, first, second):
            i, j = (next(n for n, row in enumerate(rows) if row[key] == item) for item in (first, second))
            rows[i][value], rows[j][value] = rows[j][value], rows[i][value]
            return rows

        def where(rows, key, item, **values):
            for row in rows:
                if row[key] == item:
                    row.update(values)
            return rows

        corruptions = {
            "omitted candidate pair": ("default-candidates.parquet", lambda rows: rows[1:]),
            "duplicated candidate pair": ("default-candidates.parquet", lambda rows: rows + rows[:1]),
            "infinite distance": ("default-candidates.parquet",
                                  lambda rows: [dict(rows[0], distance_km=float("inf")), *rows[1:]]),
            "distance outside the tolerance": ("default-candidates.parquet",
                                               lambda rows: [dict(rows[0], distance_km=rows[0]["distance_km"] *
                                                                  (1 + 1e-6)), *rows[1:]]),
            "tie broken by file order": ("default-nearest_address.parquet",
                                         lambda rows: where(rows, "trip_id", 105, address_id=24)),
            "swapped address association": ("default-final.parquet",
                                             lambda rows: swap(rows, "trip_id", "pickup_address", 102, 104)),
            "swapped payload association": ("default-complete.parquet",
                                            lambda rows: swap(rows, "trip_id", "fare_amount", 101, 105)),
            "pickup count outside the zone subset": ("default-zone_counts.parquet",
                                                     lambda rows: where(rows, "location_id", 121, pickup_count=1)),
            "wrong address count": ("variation-zone_counts.parquet",
                                    lambda rows: where(rows, "location_id", 4, address_count=3)),
            "wrong zone ID": ("default-address_zones.parquet",
                              lambda rows: where(rows, "address_id", 31, location_id=13)),
            "nonempty excluded zone": ("subset_excluded-candidates.parquet", lambda rows: pq.read_table(
                self.root / "default-candidates.parquet").to_pylist()[:1]),
        }
        for label, (file, change) in corruptions.items():
            with self.subTest(label):
                self.setUp()
                self.rewrite(file, change)
                with self.assertRaises(ValueError):
                    fixture.check_assets(self.root)

    def test_missing_case_answer_and_input_fail(self):
        manifest = json.loads((self.root / "manifest.json").read_text())
        manifest["cases"] = manifest["cases"][:-1]
        (self.root / "manifest.json").write_text(json.dumps(manifest))
        with self.assertRaises(SystemExit):
            fixture.check_assets(self.root)
        for file in ("default-final.parquet", "trips.parquet", "staged.sql"):
            with self.subTest(file):
                self.setUp()
                (self.root / file).unlink()
                with self.assertRaises((ValueError, OSError)):
                    fixture.check_assets(self.root)


if __name__ == "__main__":
    unittest.main()
