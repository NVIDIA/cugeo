# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier contract comparison and CLI negative controls for the oracle pin."""

import copy
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from scripts.generate_sampling_policies import OUTPUT, check_fixture


class SamplingPolicyFixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pinned = json.loads(OUTPUT.read_text())

    def packet(self, predicate):
        case = next(c for c in self.pinned["cases"] if predicate(c))
        return {"gdal_release": "3.8.4", "cases": [copy.deepcopy(case)]}

    def computed(self):
        return self.packet(lambda c: c["dtype"] == "float32" and c["method"] == "bilinear"
                           and min(c["source_shape"][:2]) > 1)

    @staticmethod
    def valid_sample(packet):
        case = packet["cases"][0]
        return next(i for i, value in enumerate(case["values"])
                    if value is not None and case["status"][i // case["source_shape"][2]] == 0)

    def rejected(self, actual, pinned):
        with self.assertRaises(AssertionError) as error:
            check_fixture(actual, pinned)
        self.assertLess(len(str(error.exception)), 240)

    def test_arm_reference_variation(self):
        packet = self.packet(lambda c: c["name"] == "float32-zero-bilinear-3-all_bands-crs")
        actual = copy.deepcopy(packet)
        index = packet["cases"][0]["gdal_values"].index(1.180828768099218e-08)
        actual["cases"][0]["gdal_values"][index] = 1.1966787560879766e-08
        check_fixture(actual, packet)

    def test_computed_float_tolerance_and_every_sample(self):
        packet = self.computed()
        for field in ("values", "gdal_values"):
            for direction in (-1, 1):
                actual = copy.deepcopy(packet)
                case = actual["cases"][0]
                for i, value in enumerate(case[field]):
                    if value is not None and case["status"][i // case["source_shape"][2]] == 0:
                        case[field][i] += direction * (1e-5 + 1e-6 * abs(value)) / 2
                check_fixture(actual, packet)
            for i, value in enumerate(packet["cases"][0][field]):
                if value is None:
                    continue
                bad = copy.deepcopy(packet)
                bad["cases"][0][field][i] += 2 * (1e-5 + 1e-6 * abs(value))
                with self.subTest(field=field, sample=i):
                    self.rejected(bad, packet)

    def test_copies_integers_invalid_fill_and_nan_are_exact(self):
        predicates = (
            lambda c: c["dtype"] == "uint16",
            lambda c: c["dtype"] == "float32" and c["method"] == "nearest",
            lambda c: c["dtype"] == "float32" and c["method"] == "bilinear"
                      and min(c["source_shape"][:2]) == 1,
        )
        for predicate in predicates:
            packet = self.packet(predicate)
            for field in ("values", "gdal_values"):
                actual = copy.deepcopy(packet)
                index = self.valid_sample(packet)
                value = actual["cases"][0][field][index]
                actual["cases"][0][field][index] = math.nextafter(value, math.inf)
                self.rejected(actual, packet)
        packet = self.computed()
        for field in ("values", "gdal_values"):
            actual = copy.deepcopy(packet)
            case = actual["cases"][0]
            index = next(i for i, status in enumerate(case["status"]) if status != 0)
            case[field][index * case["source_shape"][2]] += 1e-7
            self.rejected(actual, packet)
        packet = self.packet(lambda c: c["dtype"] == "float32" and None in c["values"])
        check_fixture(packet, copy.deepcopy(packet))
        for field in ("values", "gdal_values", "source"):
            actual = copy.deepcopy(packet)
            index = actual["cases"][0][field].index(None)
            actual["cases"][0][field][index] = 0.0
            self.rejected(actual, packet)

    def test_exact_fields_schema_and_completeness(self):
        packet = self.computed()
        changes = (
            ("source", lambda v: [v[0] + 1e-7, *v[1:]]),
            ("mask", lambda v: [not v[0], *v[1:]]),
            ("validity", lambda v: [not v[0], *v[1:]]),
            ("status", lambda v: [1 if v[0] == 0 else 0, *v[1:]]),
            ("status", lambda v: [float(v[0]), *v[1:]]),
            ("shape", lambda v: [v[0] + 1, v[1]]),
            ("source_shape", lambda v: [*v[:2], v[2] + 1]),
            ("transform", lambda v: [math.nextafter(v[0], math.inf), *v[1:]]),
            ("fill", lambda v: v + 1e-7),
            ("nodata", lambda v: 1e-7),
            ("dtype", lambda v: "float64"),
            ("policy", lambda v: "all_bands" if v == "any_band" else "any_band"),
            ("method", lambda v: "nearest"),
            ("reproject", lambda v: int(v)),
            ("name", lambda v: v + "-different"),
            ("gdal_adjustment_indices", lambda v: [0]),
            ("values", lambda v: v[:-1]),
            ("gdal_values", lambda v: [*v, 0.0]),
            ("values", lambda v: [math.nan, *v[1:]]),
            ("values", lambda v: [None, *v[1:]]),
        )
        for field, change in changes:
            actual = copy.deepcopy(packet)
            actual["cases"][0][field] = change(actual["cases"][0][field])
            with self.subTest(field=field):
                self.rejected(actual, packet)
        for field in packet["cases"][0]:
            actual = copy.deepcopy(packet)
            del actual["cases"][0][field]
            self.rejected(actual, packet)
        for actual in ({}, {"gdal_release": "3.8.4", "cases": []},
                       {"gdal_release": "3.9.0", "cases": packet["cases"]},
                       {**packet, "unknown": 1},
                       {**packet, "cases": packet["cases"] * 2}):
            self.rejected(actual, packet)
        for field in ("source_grid", "destination_grid"):
            actual = copy.deepcopy(packet)
            actual["cases"][0][field] = [0, 1, 0, 0, 0, 1]
            self.rejected(actual, packet)
        incomplete = copy.deepcopy(self.pinned)
        incomplete["cases"].pop()
        self.rejected(incomplete, self.pinned)
        actual = copy.deepcopy(packet)
        actual["cases"][0]["unknown"] = 0
        self.rejected(actual, actual)
        packet = self.packet(lambda c: c["reproject"])
        actual = copy.deepcopy(packet)
        actual["cases"][0]["destination_grid"][0] += 1e-12
        self.rejected(actual, packet)
        packet = self.packet(lambda c: "source_epsg" in c)
        actual = copy.deepcopy(packet)
        actual["cases"][0]["source_epsg"] += 1
        self.rejected(actual, packet)

    def test_cli_checks_the_same_contract(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = Path(directory) / "fixture.json"
            command = [sys.executable, "-c", (
                "import sys; from pathlib import Path; "
                "from scripts import generate_sampling_policies as oracle; "
                "oracle.OUTPUT=Path(sys.argv[1]); sys.argv=['oracle','check']; oracle.main()"
            ), str(fixture)]
            computed = self.computed()["cases"][0]
            computed_index = self.pinned["cases"].index(computed)
            for mutation in ("within", "beyond", "integer", "status", "validity", "schema"):
                packet = copy.deepcopy(self.pinned)
                case = packet["cases"][computed_index]
                index = self.valid_sample({"cases": [case]})
                if mutation in ("within", "beyond"):
                    case["gdal_values"][index] += 1e-7 if mutation == "within" else 1.0
                elif mutation == "integer":
                    case = next(c for c in packet["cases"] if c["dtype"] == "uint16")
                    case["values"][0] += 1
                elif mutation == "status":
                    case["status"][0] = 3
                elif mutation == "validity":
                    case["validity"][0] = not case["validity"][0]
                else:
                    case["unknown"] = 1
                fixture.write_text(json.dumps(packet, allow_nan=False))
                result = subprocess.run(command, cwd=OUTPUT.parents[2], capture_output=True,
                                        text=True, timeout=30)
                with self.subTest(mutation=mutation):
                    if mutation == "within":
                        self.assertEqual(result.returncode, 0, result.stderr)
                    else:
                        self.assertNotEqual(result.returncode, 0)
                        self.assertLess(len(result.stderr), 2400)
