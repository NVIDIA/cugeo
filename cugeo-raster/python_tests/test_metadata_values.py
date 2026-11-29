# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier independent value checks for the dataset metadata contract."""

import hashlib
import importlib.util
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


values = load_module("metadata_values", ROOT / "cugeo/raster/io/_values.py")
reference = load_module(
    "metadata_reference", ROOT / "scripts/generate_metadata_values_reference.py"
)


class MetadataValuesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.oracle = json.loads(reference.PATH.read_text())
        if cls.oracle["inputs"] != reference.cases() or not all(cls.oracle["inputs"].values()):
            raise AssertionError("missing or incomplete metadata value matrix")
        if not cls.oracle["enum"]["members"]:
            raise AssertionError("empty color enum observations")

    def test_reference_provenance(self):
        self.assertEqual(self.oracle["schema"], "cugeo.raster.metadata-values/1")
        self.assertEqual(
            {key: self.oracle["reference"][key] for key in reference.REFERENCE},
            reference.REFERENCE,
        )
        self.assertTrue(self.oracle["reference"]["python"])
        self.assertTrue(self.oracle["reference"]["implementation"])
        self.assertEqual(
            self.oracle["generator"],
            {"path": "scripts/generate_metadata_values_reference.py",
             "sha256": hashlib.sha256(Path(reference.__file__).read_bytes()).hexdigest()},
        )

    def test_profile_mapping_and_copy(self):
        for case, expected in zip(
            self.oracle["inputs"]["profiles"], self.oracle["profiles"], strict=True
        ):
            with self.subTest(case=case):
                self.assertEqual(reference.observe_profile(case, values.Profile), expected)

    def test_profile_exact_shallow_payload(self):
        self.assertEqual(
            reference.observe_profile_payload(values.Profile), self.oracle["profile_payload"]
        )

    def test_profile_invalid_operations(self):
        for case, expected in zip(
            self.oracle["inputs"]["profile_errors"], self.oracle["profile_errors"], strict=True
        ):
            with self.subTest(operation=case):
                self.assertEqual(reference.observe_profile_error(case, values.Profile), expected)

    def test_bounds_tuple_and_named_values(self):
        for case, expected in zip(
            self.oracle["inputs"]["bounds"], self.oracle["bounds"], strict=True
        ):
            with self.subTest(fields=case):
                self.assertEqual(reference.observe_bounds(case, values.BoundingBox), expected)

    def test_bounds_immutability_and_arity(self):
        for case, expected in zip(
            self.oracle["inputs"]["bounds_errors"], self.oracle["bounds_errors"], strict=True
        ):
            with self.subTest(operation=case):
                self.assertEqual(reference.observe_bounds_error(case, values.BoundingBox), expected)

    def test_colorinterp_members_aliases_and_integer_behavior(self):
        self.assertEqual(reference.observe_enum(values.ColorInterp), self.oracle["enum"])

    def test_colorinterp_invalid_values(self):
        for case, expected in zip(
            self.oracle["inputs"]["enum_errors"], self.oracle["enum_errors"], strict=True
        ):
            with self.subTest(value=case):
                self.assertEqual(reference.observe_enum_error(case, values.ColorInterp), expected)


if __name__ == "__main__":
    unittest.main()
