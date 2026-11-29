# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier qualification origin controls using the real imported package."""

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cugeo.raster as raster
from python_tests.product_origin import assert_raster_python_origin


class ProductOrigin(unittest.TestCase):
    def setUp(self):
        environment = patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        os.environ.pop("CUGEO_RASTER_TEST_PYTHON_MODE", None)
        os.environ.pop("CUGEO_RASTER_TEST_PYTHON_ROOT", None)

    def test_source_default_and_explicit_root(self):
        assert_raster_python_origin()
        os.environ["CUGEO_RASTER_TEST_PYTHON_MODE"] = "SOURCE"
        os.environ["CUGEO_RASTER_TEST_PYTHON_ROOT"] = str(Path(__file__).resolve().parents[1])
        assert_raster_python_origin()

    def test_installed_requires_absolute_explicit_root(self):
        os.environ["CUGEO_RASTER_TEST_PYTHON_MODE"] = "INSTALLED"
        with self.assertRaises(AssertionError):
            assert_raster_python_origin()
        for root in ("", "."):
            with self.subTest(root=root):
                os.environ["CUGEO_RASTER_TEST_PYTHON_ROOT"] = root
                with self.assertRaises(AssertionError):
                    assert_raster_python_origin()

    def test_wrong_roots_reject_and_actual_root_restores(self):
        actual = Path(raster.__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as directory:
            for mode in ("SOURCE", "INSTALLED"):
                with self.subTest(mode=mode):
                    os.environ["CUGEO_RASTER_TEST_PYTHON_MODE"] = mode
                    os.environ["CUGEO_RASTER_TEST_PYTHON_ROOT"] = directory
                    with self.assertRaises(AssertionError):
                        assert_raster_python_origin()
                    os.environ["CUGEO_RASTER_TEST_PYTHON_ROOT"] = str(actual)
                    assert_raster_python_origin()

    def test_unknown_mode_rejects(self):
        os.environ["CUGEO_RASTER_TEST_PYTHON_MODE"] = "ANY"
        with self.assertRaises(AssertionError):
            assert_raster_python_origin()
