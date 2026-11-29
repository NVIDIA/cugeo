# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import subprocess
import sys
import tempfile
import unittest

import cugeo.raster
from cugeo.proj import errors as proj_errors

from python_tests.test_rpc import identity_rpc_values


class TestRpcGrid(unittest.TestCase):
    def test_direct_normalization_keeps_shared_errors_and_foreign_protocol(self):
        failure = proj_errors.ProjError("foreign CRS provider unavailable")

        class Foreign:
            calls = 0

            def to_wkt(self):
                self.calls += 1
                raise failure

        foreign = Foreign()
        with cugeo.raster.lowlevel.RpcModel.from_geotiff(identity_rpc_values()) as model:
            with self.assertRaises(proj_errors.ProjError) as caught:
                cugeo.raster.plan_rpc_grid(model, source_shape=(100, 100),
                                           destination_crs=foreign)
            self.assertIs(caught.exception, failure)
            self.assertEqual(foreign.calls, 1)
            with self.assertRaises(proj_errors.InvalidCrsError):
                cugeo.raster.plan_rpc_grid(model, source_shape=(100, 100),
                                           destination_crs='GEOGCRS["broken"]')

    def test_internal_projection_database_failure_retains_raster_code(self):
        source = """
import os
import sys
import cugeo.raster as raster
from cugeo.proj.errors import ProjError
from python_tests.test_rpc import identity_rpc_values

target = raster.CRS.from_epsg(32632)
with raster.lowlevel.RpcModel.from_geotiff(identity_rpc_values()) as model:
    os.environ.update(PROJ_DATA=sys.argv[1], PROJ_LIB=sys.argv[1])
    for destination in (target, None):
        try:
            raster.plan_rpc_grid(model, source_shape=(100, 100),
                                 destination_crs=destination, resolution=100)
        except raster.CugeoRasterError as failure:
            assert not isinstance(failure, raster.UnsupportedError), type(failure)
            assert failure.code == 4, failure.code
            assert isinstance(failure.__cause__, ProjError), type(failure.__cause__)
        else:
            raise AssertionError('unavailable database accepted')
"""
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run([sys.executable, "-c", source, directory],
                env=os.environ.copy(), capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_valid_unavailable_projection_retains_raster_failure_owner(self):
        target = cugeo.raster.CRS.from_user_input("+proj=aeqd +lat_0=20 +lon_0=10 +datum=WGS84 +type=crs")
        with cugeo.raster.lowlevel.RpcModel.from_geotiff(identity_rpc_values()) as model:
            with self.assertRaises(cugeo.raster.UnsupportedError) as caught:
                cugeo.raster.plan_rpc_grid(model, source_shape=(100, 100),
                    destination_crs=target.to_wkt("WKT2_2019"), resolution=.001)
        self.assertEqual(caught.exception.code, 2)

    def test_analytic_envelope_and_utm(self):
        with cugeo.raster.lowlevel.RpcModel.from_geotiff(identity_rpc_values()) as model:
            geographic = cugeo.raster.plan_rpc_grid(
                model, source_shape=(100, 100), destination_crs=4326,
                resolution=(0.001, 0.001), height_range=(0, 100),
            )
            self.assertEqual(geographic.crs.to_epsg(), 4326)
            self.assertLessEqual(geographic.transform.c, 9.95)
            self.assertGreaterEqual(geographic.transform.f, 20.05)
            self.assertGreaterEqual(geographic.shape[0], 100)
            self.assertGreaterEqual(geographic.shape[1], 100)
            self.assertEqual(geographic.height_range, (0.0, 100.0))
            projected = cugeo.raster.plan_rpc_grid(model, source_shape=(100, 100))
            self.assertEqual(projected.crs.to_epsg(), 32632)
            self.assertGreater(projected.resolution[0], 0)
            self.assertGreater(projected.resolution[1], 0)

    def test_inverse_failure_is_explicit(self):
        values = identity_rpc_values()
        values[53] = 0  # sample numerator loses its longitude dependence
        with cugeo.raster.lowlevel.RpcModel.from_geotiff(values) as model:
            with self.assertRaisesRegex(ValueError, "inverse RPC did not converge"):
                cugeo.raster.plan_rpc_grid(model, source_shape=(100, 100),
                                       destination_crs=4326, resolution=0.001)


if __name__ == "__main__":
    unittest.main()
