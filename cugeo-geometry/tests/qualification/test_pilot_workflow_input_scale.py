# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check scaled donor inputs and their stored SQL repairs."""

import hashlib
import itertools
import json
import math
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import pilot_workflow_input_scale as scale  # noqa: E402
import pilot_workflow_inputs as inputs  # noqa: E402
import tiers  # noqa: E402

TOOL = ROOT / "tools/pilot_workflow_input_scale.py"
ANCHORS = ROOT / "tests/fixtures/pilot-workflow-input-repairs/anchors.parquet"
REPAIR_COUNTS = {10_000: {"zones": 0, "exclusion_zones": 3}, 100_000: {"zones": 7, "exclusion_zones": 45},
                 1_000_000: {"zones": 82, "exclusion_zones": 381}}

COUNTS = {
    10_000: (10_000, 100, 10_000, 500, 2_000, 1_000, 1),
    100_000: (100_000, 1_000, 100_000, 5_000, 20_000, 10_000, 1),
    1_000_000: (1_000_000, 10_000, 1_000_000, 50_000, 200_000, 100_000, 1),
}
LAYERS = ("parcels", "zones", "buildings", "exclusion_zones", "transit",
          "network", "admin_boundary")
RAW_POLYGONS = {
    10_000: ("84e7a2d8761d68a1450da965febeb76b51aaa4323c99ec3cb1fc639616471603",
             "381be9e326ad0e24c143d3d1bfe02b8403d11b57a2f32828f180bc6c5815d4de"),
    100_000: ("c1ccda305d3eaf830ee8add6662afc88a41e115e48bf161eb1364c7f10e13ce0",
              "58ec0341bb1ab09855fc8599e43c80c6507f54d7d24917539ab1aba66a4d0836"),
    1_000_000: ("3b028e90f4f1ebd1aa559ffb282992be6a2363b66f068b731426c50307aad1ae",
                "520989eaaa12470477af919be574229256cc69d745de42990f2643dbe8105500"),
}
TRANSIT_FIRST = {
    10_000: (294.3161702151494, 803.3753064789505),
    100_000: (213.4858149311855, 822.209697225593),
    1_000_000: (251.47392323998935, 804.8752803622641),
}
RAW_STREAM_10K = {
    "parcels": "b148aaf0a034039829c90e43d37dd229886ba9a5e4110e2787feeb19bdb9cbf6",
    "zones": "0792bc6ffdb934fac2ac9432afc467aded2783eacd1fd7ad73341c559aef46d9",
    "buildings": "b148aaf0a034039829c90e43d37dd229886ba9a5e4110e2787feeb19bdb9cbf6",
    "exclusion_zones": "a6f5eaa266433e7019ae23fcc9a789bc9f6a165dc2c12dda91d6c05de3596e7b",
    "transit": "1947ad20424b8fc5e423fafa92cd04536967a151a09a79ed4d7aff1106135e1f",
    "network": "331ada233e0cf8f5dc0229ce95bf2df38758ff3d3c80b566b41e02d9050ea964",
    "admin_boundary": "7ce3f9c43c2133ce64307bd5ad3aeffd0dc9fa3f086fb3b375314f060fb55fd1",
}
ADMIN_RAW_WKB = "c1238706782d864a6941cfa33470c4bb865af259c2254c5e5e5f5839679ec77c"
LARGE_RAW = {
    100_000: {
        "parcels": (318, "b02ec04a3b6c0e6cb9d0d9029e24cfb8480e70b27b235ba6039d6c7046789000"),
        "buildings": (318, "b02ec04a3b6c0e6cb9d0d9029e24cfb8480e70b27b235ba6039d6c7046789000"),
        "network": (204, "f57999e18da07a53ce7e8359fac752891fd52006ce84d199fb89370c029ffe8b"),
        "transit": (6, "313970c408fcd2df42bfad078ec840ee6b66474da5ee63144d05e19e564a8c85"),
    },
    1_000_000: {
        "parcels": (1001, "df851cab4b84d4d4bb5a53c5ea1d55f4511a415ea3ba1ec37bf7ef7ca97d131d"),
        "buildings": (1001, "df851cab4b84d4d4bb5a53c5ea1d55f4511a415ea3ba1ec37bf7ef7ca97d131d"),
        "network": (638, "defaff066adbcd0151af1b1c6a457a6cdfbf1160aeb42e746b68cfee29a50df5"),
        "transit": (5, "cb6d5b39e64b1acef3ec52ede37d8b11476e3a442098f27933952e6bb9798a45"),
    },
}


def row_at(layer, size, index):
    return next(itertools.islice(scale.source_rows(layer, size), index, None))


class SeededInputs(unittest.TestCase):
    def test_complete_10k_raw_streams(self):
        for layer, expected in RAW_STREAM_10K.items():
            with self.subTest(layer=layer):
                key, payload, _ = inputs.LAYERS[layer]
                digest = hashlib.sha256()
                count = 0
                for index, row in enumerate(scale.source_rows(layer, 10_000)):
                    count += 1
                    self.assertEqual(set(row), {key, "geometry"} | ({payload[0]} if payload else set()))
                    self.assertEqual(row[key], index)
                    scalar = row[payload[0]] if payload else None
                    if payload:
                        self.assertEqual(scalar, "Region A" if layer == "admin_boundary" else
                                         index % (4 if layer == "zones" else 3))
                    blob = row["geometry"]
                    self.assertIsInstance(blob, bytes)
                    digest.update(struct.pack("<q", row[key]))
                    if scalar is None:
                        digest.update(b"\x00")
                    elif isinstance(scalar, int):
                        digest.update(b"i" + struct.pack("<i", scalar))
                    else:
                        encoded = scalar.encode("utf-8")
                        digest.update(b"s" + struct.pack("<I", len(encoded)) + encoded)
                    digest.update(struct.pack("<I", len(blob)))
                    digest.update(blob)
                self.assertEqual(count, scale.counts(10_000)[layer])
                self.assertEqual(digest.hexdigest(), expected)
        self.assertEqual(hashlib.sha256(row_at("admin_boundary", 10_000, 0)["geometry"]
                                        ).hexdigest(), ADMIN_RAW_WKB)

    def test_larger_scale_raw_coordinate_anchors(self):
        for size, layers in LARGE_RAW.items():
            for layer, (index, expected) in layers.items():
                with self.subTest(scale=size, layer=layer):
                    row = row_at(layer, size, index)
                    self.assertEqual(row[inputs.LAYERS[layer][0]], index)
                    self.assertEqual(hashlib.sha256(row["geometry"]).hexdigest(), expected)
                    if layer == "transit":
                        self.assertEqual(struct.unpack_from("<d", row["geometry"], 13)[0], 1000.)

    def test_count_authority_and_invalid_inputs(self):
        for size, expected in COUNTS.items():
            self.assertEqual(tuple(scale.counts(size)[layer] for layer in LAYERS), expected)
            self.assertEqual(sum(expected), {10_000: 23_601, 100_000: 236_001,
                                             1_000_000: 2_360_001}[size])
        for invalid in (None, False, True, 10_000.0, "10000", 1, 10_001):
            with self.subTest(scale=invalid), self.assertRaises(ValueError):
                scale.counts(invalid)
        with self.assertRaises(ValueError):
            row_at("missing", 10_000, 0)
        with self.assertRaises(ValueError):
            row_at("zones", True, 0)

    def test_raw_polygon_anchors_and_scalar_associations(self):
        for size, (zone_hash, exclusion_hash) in RAW_POLYGONS.items():
            for layer, index, digest, scalar in (("zones", 0, zone_hash, 0),
                                                 ("exclusion_zones", 60, exclusion_hash, 0)):
                with self.subTest(scale=size, layer=layer):
                    row = row_at(layer, size, index)
                    key, payload, _ = inputs.LAYERS[layer]
                    self.assertEqual(row[key], index)
                    self.assertEqual(row[payload[0]], scalar)
                    self.assertEqual(set(row), {key, payload[0], "geometry"})
                    self.assertEqual(struct.unpack_from("<BI", row["geometry"]), (1, 3))
                    self.assertEqual(hashlib.sha256(row["geometry"]).hexdigest(), digest)
            for layer, index, scalar in (("zones", 5, 1), ("exclusion_zones", 5, 2)):
                row = row_at(layer, size, index)
                key, payload, _ = inputs.LAYERS[layer]
                self.assertEqual((row[key], row[payload[0]]), (index, scalar))

    def test_grid_network_transit_and_admin_donor_coordinates(self):
        for size in COUNTS:
            side = math.ceil(math.sqrt(size))
            grid = inputs.wkb.polygon([inputs.wkb.square(0., 0., 1000. / side,
                                                       1000. / side)])
            for layer in ("parcels", "buildings"):
                row = row_at(layer, size, 0)
                self.assertEqual(row[inputs.LAYERS[layer][0]], 0)
                self.assertEqual(row["geometry"], grid)
                self.assertEqual(row_at(layer, size, 1)[inputs.LAYERS[layer][0]], 1)
            network = row_at("network", size, 0)
            self.assertEqual(network, {"segment_id": 0, "geometry":
                                       inputs.wkb.line([(0., 0.), (1000., 0.)])})
            self.assertEqual(row_at("network", size, 1), {"segment_id": 1,
                "geometry": inputs.wkb.line([(0., 0.), (0., 1000.)])})
            transit = row_at("transit", size, 0)
            self.assertEqual(transit["station_id"], 0)
            self.assertEqual(struct.unpack_from("<BI", transit["geometry"]), (1, 1))
            self.assertEqual(struct.unpack_from("<dd", transit["geometry"], 5),
                             TRANSIT_FIRST[size])
            admin = row_at("admin_boundary", size, 0)
            self.assertEqual((admin["admin_id"], admin["admin_name"]), (0, "Region A"))
            self.assertEqual(struct.unpack_from("<dd", admin["geometry"], 13), (700., 500.))

    def test_repaired_scale_schema_and_unchanged_tiny(self):
        for layer in LAYERS:
            default = inputs.schema(layer)
            widened = inputs.schema(layer, repaired_scale=True)
            self.assertEqual(list(default), list(widened))
            geo = json.loads(default.metadata[b"geo"])
            kinds = geo["columns"]["geometry"]["geometry_types"]
            self.assertEqual(kinds, ["Point" if layer == "transit" else
                                     "LineString" if layer == "network" else "Polygon"])
            widened_kinds = json.loads(widened.metadata[b"geo"])["columns"]["geometry"]["geometry_types"]
            self.assertEqual(widened_kinds, ["Polygon", "MultiPolygon"] if layer in
                             {"zones", "exclusion_zones"} else kinds)
            self.assertEqual(default.metadata[b"cugeo:space"], widened.metadata[b"cugeo:space"])
            if layer not in {"zones", "exclusion_zones"}:
                self.assertTrue(default.equals(widened, check_metadata=True))
        for invalid in (None, 0, 1, "true"):
            with self.assertRaises(ValueError):
                inputs.schema("zones", repaired_scale=invalid)
        tiny = inputs.check(inputs.TINY)
        self.assertEqual(tiny["layers"]["buildings_empty"]["rows"], 0)
        self.assertEqual(json.loads(inputs.schema("buildings_empty").metadata[b"geo"])[
            "columns"]["geometry"]["geometry_types"], ["Polygon"])


def run_tool(*arguments):
    """The tool in a child process with an empty environment: no PATH to docker or psql, no PG* or DOCKER_*."""
    return subprocess.run([sys.executable, str(TOOL), *arguments], env={}, capture_output=True, text=True)


def read_layer(path):
    return pq.read_table(path).to_pylist()


def wkb_header(blob):
    return struct.unpack_from("<BI", blob)


class StoredRepairs(unittest.TestCase):
    def test_stored_repairs_are_the_self_crossing_rows_of_every_scale(self):
        repairs = scale.stored_repairs()
        for size, layers in REPAIR_COUNTS.items():
            for layer, count in layers.items():
                with self.subTest(scale=size, layer=layer):
                    stored = repairs.get((size, layer), {})
                    self.assertEqual(len(stored), count)
                    key = inputs.LAYERS[layer][0]
                    crossing = {row[key]: hashlib.sha256(row["geometry"]).hexdigest()
                                for row in scale.source_rows(layer, size) if scale._self_crossing(row["geometry"])}
                    self.assertEqual({k: v[0] for k, v in stored.items()}, crossing)
                    self.assertEqual({wkb_header(v[1]) for v in stored.values()} - {(1, 6)}, set())

    def test_rows_refuse_a_missing_misplaced_or_unmatched_repair(self):
        real = scale.stored_repairs()
        key = (10_000, "exclusion_zones")
        for name, repairs, message in (
                ("missing", {}, "no stored repair"),
                ("misplaced", {key: {**real[key], 60: ("0" * 64, real[key][60][1])}}, "another raw row"),
                ("unmatched", {key: {**real[key], 999_999: ("0" * 64, real[key][60][1])}}, "name rows it lacks")):
            with self.subTest(case=name), mock.patch.object(scale, "stored_repairs", return_value=repairs):
                with self.assertRaisesRegex(ValueError, message):
                    list(scale.rows("exclusion_zones", 10_000))

    def test_anchor_rows_equal_the_written_rows_with_their_source_ids(self):
        tiny = inputs.tiny_rows()
        for anchor in pq.read_table(ANCHORS).to_pylist():
            with self.subTest(case=anchor["case"]):
                layer, source_id = anchor["layer"], anchor["source_id"]
                key, payload, _ = inputs.LAYERS[layer]
                if anchor["scale"] is None:
                    row = next(r for r in tiny[layer] if r[key] == source_id)
                    self.assertEqual(row["geometry"], anchor["repaired"])
                    continue
                size = anchor["scale"]
                written = next(r for r in scale.rows(layer, size) if r[key] == source_id)
                raw = row_at(layer, size, source_id)
                self.assertEqual(raw["geometry"], anchor["raw"])
                self.assertEqual(written["geometry"], anchor["repaired"])
                self.assertEqual({k: v for k, v in written.items() if k != "geometry"},
                                 {k: v for k, v in raw.items() if k != "geometry"})
                self.assertEqual(str(written[payload[0]]), anchor["payload"])
                self.assertEqual(written["geometry"] == raw["geometry"], anchor["raw_valid"])
                if not anchor["raw_valid"]:
                    self.assertEqual((anchor["kind"], anchor["pieces"], anchor["valid"]), ("MultiPolygon", 2, True))
                    self.assertEqual(wkb_header(written["geometry"]), (1, 6))


class WrittenInputs(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def materialize(self, name, size=10_000):
        run = run_tool("materialize", "--root", str(self.root / name), "--scale", str(size))
        self.assertEqual(run.returncode, 0, run.stderr)
        return self.root / name / str(size)

    def test_command_writes_the_counted_and_typed_layers_without_postgresql_or_docker(self):
        directory = self.materialize("a")
        for layer, count in scale.counts(10_000).items():
            with self.subTest(layer=layer):
                parquet = pq.ParquetFile(directory / f"{layer}.parquet")
                self.assertEqual(parquet.metadata.num_rows, count)
                self.assertTrue(parquet.schema_arrow.equals(inputs.schema(layer, repaired_scale=True),
                                                            check_metadata=True))
                table = parquet.read().to_pylist()
                self.assertEqual([r[inputs.LAYERS[layer][0]] for r in table], list(range(count)))
                if layer in scale.REPAIRED:
                    self.assertTrue({wkb_header(r["geometry"]) for r in table} <= {(1, 3), (1, 6)})
        exclusion = read_layer(directory / "exclusion_zones.parquet")
        self.assertEqual(wkb_header(exclusion[60]["geometry"]), (1, 6))
        self.assertEqual(sum(wkb_header(r["geometry"]) == (1, 6) for r in exclusion),
                         REPAIR_COUNTS[10_000]["exclusion_zones"])
        check = run_tool("check", "--root", str(self.root / "a"), "--scale", "10000")
        self.assertEqual((check.returncode, check.stderr), (0, ""))

    def test_two_runs_write_identical_files_that_match_the_recorded_sha256(self):
        first, second = self.materialize("a"), self.materialize("b")
        for layer in inputs.LAYERS:
            self.assertEqual((first / f"{layer}.parquet").read_bytes(), (second / f"{layer}.parquet").read_bytes())
        for root in ("a", "b"):
            scale.check(self.root / root, 10_000)
        recorded = json.loads(scale.RECORD.read_text())["scales"]
        self.assertEqual(set(recorded), {str(size) for size in scale.SCALES})
        for size in scale.SCALES:
            self.assertEqual({layer: info["rows"] for layer, info in recorded[str(size)].items()}, scale.counts(size))

    def test_check_refuses_a_missing_extra_or_altered_file_and_a_missing_scale(self):
        directory = self.materialize("a")
        scale.check(self.root / "a", 10_000)
        with self.assertRaises(ValueError):
            scale.check(self.root / "a", 100_000)
        self.assertNotEqual(run_tool("check", "--root", str(self.root / "a"), "--scale", "100000").returncode, 0)
        (directory / "extra.parquet").write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "seven layer files"):
            scale.check(self.root / "a", 10_000)
        (directory / "extra.parquet").unlink()
        zones = (directory / "zones.parquet").read_bytes()
        (directory / "zones.parquet").write_bytes((directory / "parcels.parquet").read_bytes())
        with self.assertRaisesRegex(ValueError, "rows or schema"):
            scale.check(self.root / "a", 10_000)
        parcels = (directory / "parcels.parquet").read_bytes()
        (directory / "zones.parquet").write_bytes(zones[:-1] + bytes([zones[-1] ^ 1]))
        with self.assertRaisesRegex(ValueError, "sha256 differs|rows or schema|Parquet"):
            scale.check(self.root / "a", 10_000)
        (directory / "zones.parquet").write_bytes(zones)
        (directory / "parcels.parquet").unlink()
        with self.assertRaisesRegex(ValueError, "seven layer files"):
            scale.check(self.root / "a", 10_000)
        (directory / "parcels.parquet").write_bytes(parcels)
        scale.check(self.root / "a", 10_000)


@tiers.tier("on-demand")
class WrittenInputsAtEveryScale(unittest.TestCase):
    def test_every_scale_writes_identical_files_that_match_the_recorded_sha256(self):
        with tempfile.TemporaryDirectory() as temporary:
            roots = [Path(temporary) / name for name in ("a", "b")]
            for root in roots:
                run = run_tool("materialize", "--root", str(root))
                self.assertEqual(run.returncode, 0, run.stderr)
                run = run_tool("check", "--root", str(root))
                self.assertEqual((run.returncode, run.stderr), (0, ""))
            for size in scale.SCALES:
                for layer in inputs.LAYERS:
                    path = Path(str(size)) / f"{layer}.parquet"
                    self.assertEqual((roots[0] / path).read_bytes(), (roots[1] / path).read_bytes())
