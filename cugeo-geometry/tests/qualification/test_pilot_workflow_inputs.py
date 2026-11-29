# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier checks of the four pilot workflows' planar input contract."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import struct
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / "tools/pilot_workflow_inputs.py"
FIXTURE = ROOT / "tests/fixtures/pilot-workflow-inputs"
EXPECTED_IDS = {
    "parcels": [1, 2, 3, 4, 5, 6], "zones": [1, 2, 3, 4, 5, 6],
    "buildings": [1, 2, 3, 4, 5], "buildings_all_served": [1],
    "buildings_empty": [], "exclusion_zones": [1, 2],
    "transit": [1, 2, 3], "network": [1, 2, 3], "admin_boundary": [1],
}
EXPECTED_PRESENT = {"parcels": 5, "zones": 6, "buildings": 4,
                    "buildings_all_served": 1, "buildings_empty": 0,
                    "exclusion_zones": 2, "transit": 3, "network": 3,
                    "admin_boundary": 1}
EXPECTED_PARAMETERS = {"study_area_inset_fraction": 0.2, "site_transit_radius": 200.0,
                       "gap_transit_radius": 125.0, "gap_centroid_radius": 35.0,
                       "network_radius": 25.0, "buffer_segments_per_quadrant": 8}
PAYLOADS = {"zones": ("zone_type", "int32"),
            "exclusion_zones": ("exclusion_type", "int32"),
            "admin_boundary": ("admin_name", "string")}
ID_FIELDS = {"parcels": "parcel_id", "zones": "zone_id", "buildings": "building_id",
             "exclusion_zones": "exclusion_id", "transit": "station_id",
             "network": "segment_id", "admin_boundary": "admin_id"}
GEOMETRY_TYPES = {"transit": "Point", "network": "LineString"}
EXPECTED_WKB = {
    "admin_boundary": "44fe0058c5b307065b9942eb12c5d048f9293f8ca88a6a14af4adedebf6fa108",
    "buildings": "e304da684d6a4414cb8905c09dbb0663e109f4cc466680bd8d40bfdbb15ebdc7",
    "buildings_all_served": "3eff138e17b79fc5c97a1ffecc1b4bea3da78d1338d58029b2bf2b6f66240291",
    "buildings_empty": "4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945",
    "exclusion_zones": "a72fbedc32d28c23dbf2b5954859f0762a0dcc93e33b3100413e2bfeb789c8fb",
    "network": "524c255d975f4666644c4144d18e660792f912cd684a1e3ee5f126131f917f44",
    "parcels": "9e6e692fbfe53ec74d4461c04140d55e8d7b6050b0ff5f1bc5e3dd0d2b9491ac",
    "transit": "db9e3494c07a0840c62fb21e5cd9d0f5c07f45a8cf64ade6b579699867823892",
    "zones": "d41ebfe9b08f2aa706a6f8e0f300bf784dffdde46edfb4ce1662daecb86a64fb",
}
SPEC = importlib.util.spec_from_file_location("pilot_workflow_inputs", PATH)
assert SPEC and SPEC.loader
TOOL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TOOL)


def rings(blob: bytes) -> list[list[tuple[float, float]]]:
    assert struct.unpack_from("<BI", blob) == (1, 3)
    offset = 5
    count, = struct.unpack_from("<I", blob, offset)
    offset += 4
    result = []
    for _ in range(count):
        size, = struct.unpack_from("<I", blob, offset)
        offset += 4
        result.append([struct.unpack_from("<dd", blob, offset + 16 * i)
                       for i in range(size)])
        offset += 16 * size
    return result


def rows(name: str) -> list[dict]:
    return pq.read_table(FIXTURE / f"{name}.parquet").to_pylist()


def wkb_digest(table: pa.Table) -> str:
    values = [None if g is None else g.hex() for g in table["geometry"].to_pylist()]
    return hashlib.sha256(json.dumps(values, separators=(",", ":")).encode()).hexdigest()


class PilotWorkflowInputs(unittest.TestCase):
    def test_schema_ids_and_donor_anchors(self):
        contract = TOOL.check(FIXTURE)
        self.assertEqual(set(contract["layers"]), set(TOOL.LAYERS) | set(TOOL.VARIANTS))
        self.assertEqual(contract["space"], {"srid": 0, "axes": ["x", "y"],
                                            "units": "coordinate units"})
        self.assertEqual(contract["parameters"], EXPECTED_PARAMETERS)
        for name, info in contract["layers"].items():
            table = pq.read_table(FIXTURE / info["path"])
            base = TOOL.VARIANTS.get(name, name)
            expected = [(ID_FIELDS[base], "int64", False)]
            if base in PAYLOADS:
                expected.append((*PAYLOADS[base], False))
            expected.append(("geometry", "binary", True))
            self.assertEqual([(f.name, str(f.type), f.nullable) for f in table.schema], expected)
            geo = json.loads(table.schema.metadata[b"geo"])
            self.assertEqual(geo, {"version": "1.1.0", "primary_column": "geometry",
                                   "columns": {"geometry": {"encoding": "WKB",
                                   "geometry_types": [GEOMETRY_TYPES.get(base, "Polygon")], "crs": None}}})
            self.assertEqual(json.loads(table.schema.metadata[b"cugeo:space"]), contract["space"])
            self.assertEqual(info["id"], ID_FIELDS[base])
            ids = table[ID_FIELDS[base]].to_pylist()
            self.assertEqual(ids, EXPECTED_IDS[name])
            self.assertEqual(len(ids), info["rows"])
            self.assertEqual(info["non_null_geometry"], EXPECTED_PRESENT[name])
            self.assertEqual(wkb_digest(table), EXPECTED_WKB[name])
        parcels = {row["parcel_id"]: row for row in rows("parcels")}
        self.assertEqual(rings(parcels[1]["geometry"])[0][:2],
                         [(-10.0, -10.0), (10.0, -10.0)])
        self.assertEqual(rings(parcels[2]["geometry"])[1][:2],
                         [(23.0, 23.0), (23.0, 27.0)])
        self.assertIsNone(parcels[4]["geometry"])
        self.assertEqual(rings(parcels[5]["geometry"]), [])
        buildings = {row["building_id"]: row for row in rows("buildings")}
        self.assertIsNone(buildings[4]["geometry"])
        self.assertEqual(rings(buildings[5]["geometry"]), [])

    def test_discriminators_and_declared_empty(self):
        zones = {row["zone_id"]: rings(row["geometry"])[0] for row in rows("zones")}
        self.assertEqual(zones[1][0], (-5.0, -5.0))
        self.assertEqual(zones[2][0], (0.0, 0.0))
        self.assertEqual(zones[3][0], (10.0, 10.0))
        self.assertEqual(zones[4][0], (23.0, 23.0))
        self.assertEqual(zones[5][0], (20.0, 22.0))
        self.assertEqual(zones[6][0], (24.0, 24.0))
        self.assertEqual([row["zone_type"] for row in rows("zones")], [0, 1, 2, 3, 0, 1])
        exclusions = [rings(row["geometry"])[0] for row in rows("exclusion_zones")]
        self.assertEqual([ring[0] for ring in exclusions], [(-8.0, -8.0), (-1.0, -1.0)])
        self.assertEqual([row["exclusion_type"] for row in rows("exclusion_zones")], [0, 1])
        stations = [struct.unpack_from("<dd", row["geometry"], 5)
                    for row in rows("transit")]
        self.assertEqual(stations, [(-1.0, -1.0), (1.0, 1.0), (900.0, 900.0)])
        self.assertEqual(len(rows("buildings_all_served")), 1)
        self.assertEqual(len(rows("buildings_empty")), 0)
        self.assertEqual([r["building_id"] for r in rows("buildings")], [1, 2, 3, 4, 5])
        self.assertEqual(len(rows("network")), 3)
        self.assertEqual(rows("admin_boundary")[0]["admin_name"], "Region A")

    def test_reproduction_and_negative_controls(self):
        with tempfile.TemporaryDirectory() as directory:
            copy = Path(directory) / "copy"
            shutil.copytree(FIXTURE, copy)
            generated = TOOL.generate(Path(directory) / "again")
            checked = TOOL.check(FIXTURE)
            self.assertEqual(TOOL.check(Path(directory) / "again"), generated)
            self.assertEqual(generated["layers"].keys(), checked["layers"].keys())
            for name, info in generated["layers"].items():
                retained = checked["layers"][name]
                self.assertEqual({key: value for key, value in info.items() if key != "sha256"},
                                 {key: value for key, value in retained.items() if key != "sha256"})
                self.assertTrue(pq.read_table(Path(directory) / "again" / info["path"]).equals(
                    pq.read_table(FIXTURE / retained["path"]), check_metadata=True), name)
            self.assertEqual(generated["parameters"], checked["parameters"])
            (copy / "zones.parquet").unlink()
            with self.assertRaises((FileNotFoundError, ValueError)):
                TOOL.check(copy)

            shutil.copytree(FIXTURE, copy, dirs_exist_ok=True)
            (copy / "extra.parquet").write_bytes(b"extra")
            with self.assertRaisesRegex(ValueError, "missing or extra input layer"):
                TOOL.check(copy)
            (copy / "extra.parquet").unlink()

            catalog = json.loads((copy / "inputs.json").read_text())
            catalog["scale"] = 10_000
            (copy / "inputs.json").write_text(json.dumps(catalog))
            with self.assertRaisesRegex(ValueError, "input catalog contract"):
                TOOL.check(copy)

            shutil.copytree(FIXTURE, copy, dirs_exist_ok=True)
            catalog = json.loads((copy / "inputs.json").read_text())
            catalog["space"]["axes"] = ["y", "x"]
            (copy / "inputs.json").write_text(json.dumps(catalog))
            with self.assertRaisesRegex(ValueError, "coordinate contract"):
                TOOL.check(copy)

            shutil.copytree(FIXTURE, copy, dirs_exist_ok=True)
            table = pq.read_table(copy / "zones.parquet")
            bad = table.replace_schema_metadata({b"geo": b"{}"})
            pq.write_table(bad, copy / "zones.parquet")
            with self.assertRaisesRegex(ValueError, "schema or CRS"):
                TOOL.check(copy)

            shutil.copytree(FIXTURE, copy, dirs_exist_ok=True)
            table = pq.read_table(copy / "zones.parquet")
            col = table.column("zone_type").to_pylist()
            col[0] = 3
            table = table.set_column(1, table.schema.field(1), pa.array(col, type=pa.int32()))
            pq.write_table(table, copy / "zones.parquet")
            with self.assertRaisesRegex(ValueError, "content differs"):
                TOOL.check(copy)

            shutil.copytree(FIXTURE, copy, dirs_exist_ok=True)
            table = pq.read_table(copy / "parcels.parquet")
            ids = table.column("parcel_id").to_pylist()
            ids[1] = ids[0]
            table = table.set_column(0, table.schema.field(0), pa.array(ids, type=pa.int64()))
            pq.write_table(table, copy / "parcels.parquet")
            with self.assertRaisesRegex(ValueError, "source IDs differ"):
                TOOL.check(copy)

            shutil.copytree(FIXTURE, copy, dirs_exist_ok=True)
            table = pq.read_table(copy / "zones.parquet")
            geom = table.column("geometry").to_pylist()
            geom[2] = geom[0]
            table = table.set_column(2, table.schema.field(2), pa.array(geom, type=pa.binary()))
            pq.write_table(table, copy / "zones.parquet")
            with self.assertRaisesRegex(ValueError, "content differs"):
                TOOL.check(copy)


if __name__ == "__main__":
    unittest.main()
