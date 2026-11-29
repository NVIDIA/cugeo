# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
import pathlib
import unittest

import numpy as np

import cugeo.proj
from tools.cugeo_proj_dev.evidence import shape_corpus


ROOT = pathlib.Path(__file__).resolve().parents[1]
ROWS = 4096


def _version(text):
    return tuple(int(part) for part in text.split("."))


class TestHostDeviceDomainParity(unittest.TestCase):
    def setUp(self):
        if not cugeo.proj.built_with_cuda():
            reason = "the library was built without the cuda feature"
            if os.environ.get("CUGEO_PROJ_REQUIRE_CUDA_TESTS") == "1":
                self.fail(f"CUDA validation is required: {reason}")
            self.skipTest(f"UNTESTED: {reason}")
        try:
            import cupy as cp
        except ImportError:
            self.skipTest("UNTESTED: CuPy is unavailable")
        try:
            import pyproj
        except ImportError:
            self.skipTest("UNTESTED: pyproj is unavailable")
        try:
            cp.cuda.Device().use()
            cp.cuda.runtime.free(0)
        except Exception as error:
            self.skipTest(f"UNTESTED: CUDA device is unavailable: {error}")
        self.cp = cp
        self.pyproj = pyproj

    def test_every_projection_profile_reports_the_same_row_statuses(self):
        registry = json.loads((ROOT / "registry/operations.json").read_text())
        profiles = {
            profile["id"]: profile
            for operation in registry["operations"]
            for profile in operation["profiles"]
        }
        shapes = shape_corpus.projection_shapes(registry)
        expected = {
            (profile["id"], direction)
            for operation in registry["operations"]
            for profile in operation["profiles"]
            for direction in profile.get("directions", [])
        }
        self.assertEqual({(shape.profile, shape.direction) for shape in shapes}, expected)
        self.assertEqual(len({shape.id for shape in shapes}), len(shapes))
        compared = 0
        untested = set()
        for shape in shapes:
            with self.subTest(shape=shape.id):
                profile = profiles[shape.profile]
                if profile["status"] not in ("implemented", "qualified"):
                    source = self.pyproj.CRS(shape.source)
                    target = self.pyproj.CRS(shape.target)
                    geographic, projected = (
                        (source, target) if shape.direction == "forward" else (target, source)
                    )
                    self.assertTrue(geographic.is_geographic)
                    self.assertTrue(projected.is_projected)
                    self.assertIsNotNone(projected.coordinate_operation)
                    self.assertTrue(geographic.equals(projected.geodetic_crs))
                    with self.assertRaises(cugeo.proj.UnsupportedError):
                        cugeo.proj.Transformer.from_crs(shape.source, shape.target)
                    continue
                transformer = cugeo.proj.Transformer.from_crs(shape.source, shape.target)
                minimum = profile.get("minimum_cuda_proj_version")
                runtime = transformer.explain()["proj_version"]
                if minimum is not None and _version(runtime) < _version(minimum):
                    transformer.close()
                    reason = (
                        f"profile {profile['id']} needs PROJ {minimum} "
                        f"or newer for CUDA execution; runtime PROJ is {runtime}"
                    )
                    untested.add(reason)
                    self.skipTest(f"UNTESTED: {reason}")
                inputs = shape_corpus.build_inputs(
                    shape, ROWS, fingerprint=True, pyproj=self.pyproj, np=np
                )
                host_x, host_y, host_status = transformer.transform(
                    inputs["x"], inputs["y"], validity=inputs["valid"], return_status=True
                )
                execution = transformer.enqueue_device(
                    self.cp.asarray(inputs["x"]),
                    self.cp.asarray(inputs["y"]),
                    validity=self.cp.asarray(inputs["valid"]),
                )
                try:
                    device_x, device_y, device_status = execution.wait()[:3]
                    device_status = self.cp.asnumpy(device_status)
                    device_failed_x = np.isnan(self.cp.asnumpy(device_x))
                    device_failed_y = np.isnan(self.cp.asnumpy(device_y))
                finally:
                    execution.close()
                    transformer.close()
                mismatched = np.flatnonzero(host_status != device_status)
                self.assertEqual(
                    mismatched.size,
                    0,
                    f"first rows {mismatched[:4].tolist()}: "
                    f"x={inputs['x'][mismatched[:4]].tolist()} "
                    f"y={inputs['y'][mismatched[:4]].tolist()} "
                    f"host={host_status[mismatched[:4]].tolist()} "
                    f"device={device_status[mismatched[:4]].tolist()}",
                )
                np.testing.assert_array_equal(np.isnan(host_x), device_failed_x)
                np.testing.assert_array_equal(np.isnan(host_y), device_failed_y)
                compared += 1
        if compared == 0 and untested:
            reason = "; ".join(sorted(untested))
            if os.environ.get("CUGEO_PROJ_REQUIRE_CUDA_TESTS") == "1":
                self.fail(f"no rows were compared and CUDA validation is required: {reason}")
            self.skipTest(f"UNTESTED: {reason}")
        self.assertGreater(compared, 0)


if __name__ == "__main__":
    unittest.main()
