# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from affine import Affine

import json
from pathlib import Path
import unittest

import numpy as np

import cugeo.raster


def edge_cases():
    manifest = json.loads((Path(__file__).resolve().parents[1] /
                           "tests/data/bilinear_edges.json").read_text())
    assert manifest["gdal_release"] == "3.8.4"
    assert manifest["cases"]
    return manifest["cases"]


class BilinearEdges(unittest.TestCase):
    def test_values_validity_and_status_match_gdal(self):
        for case in edge_cases():
            with self.subTest(case=case["name"]):
                source = np.array(case["source"], dtype=np.float32).reshape(case["source_shape"])
                warp_result = cugeo.raster.warp_affine(
                    source, Affine.from_gdal(*case["transform"]),
                    destination_shape=tuple(case["destination_shape"]),
                    resampling=cugeo.raster.enums.Resampling.bilinear, output_fill=-999, return_status=True)
                values, validity, status = warp_result.data, warp_result.validity, warp_result.status
                np.testing.assert_array_equal(values.ravel(), case["values"])
                np.testing.assert_array_equal(validity.ravel(), case["validity"])
                np.testing.assert_array_equal(status.ravel(), case["status"])

    def test_gdal_generator_check(self):
        from scripts.generate_bilinear_edges import main
        from unittest.mock import patch

        with patch("sys.argv", ["generate_bilinear_edges.py", "check"]):
            main()
