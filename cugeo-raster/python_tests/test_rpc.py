# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import struct
import tempfile
import unittest

import cugeo.raster


def identity_rpc_values():
    values = [0.0] * 92
    values[2] = 40.0
    values[3] = 50.0
    values[4] = 20.0
    values[5] = 10.0
    values[6] = 100.0
    values[7] = 200.0
    values[8] = 100.0
    values[9] = 0.2
    values[10] = 0.1
    values[11] = 500.0
    values[14] = 1.0
    values[32] = 1.0
    values[53] = 1.0
    values[72] = 1.0
    return values


def rpc_tiff_bytes():
    entry_count = 11
    rpc_offset = 8 + 2 + entry_count * 12 + 4
    pixel_offset = rpc_offset + 92 * 8

    def entry(tag, field_type, count, inline):
        return struct.pack("<HHI", tag, field_type, count) + inline

    def short(tag, value):
        return entry(tag, 3, 1, struct.pack("<H", value) + b"\0\0")

    def long(tag, value):
        return entry(tag, 4, 1, struct.pack("<I", value))

    entries = [
        long(256, 1),
        long(257, 1),
        short(258, 8),
        short(259, 1),
        short(262, 1),
        long(273, pixel_offset),
        short(277, 1),
        long(278, 1),
        long(279, 1),
        short(284, 1),
        entry(50844, 12, 92, struct.pack("<I", rpc_offset)),
    ]
    return (
        b"II"
        + struct.pack("<H", 42)
        + struct.pack("<I", 8)
        + struct.pack("<H", entry_count)
        + b"".join(entries)
        + struct.pack("<I", 0)
        + struct.pack("<92d", *identity_rpc_values())
        + b"\x07"
    )


class TestRpc(unittest.TestCase):
    def test_python_rpc_evaluation_and_validation(self):
        self.assertTrue(cugeo.raster.diagnostics.capabilities()["rpc00b"])
        with cugeo.raster.lowlevel.RpcModel.from_geotiff(identity_rpc_values()) as model:
            evaluation = model.ground_to_pixel(10.05, 20.1, 350.0)
            self.assertTrue(evaluation.success)
            self.assertEqual(evaluation.status, cugeo.raster.diagnostics.SensorResult.SUCCESS)
            self.assertAlmostEqual(evaluation.sample, 100.5)
            self.assertAlmostEqual(evaluation.line, 140.5)

            failed = model.evaluate(float("nan"), 20.0, 100.0)
            self.assertFalse(failed.success)
            self.assertEqual(
                failed.status, cugeo.raster.diagnostics.SensorResult.NUMERICAL_FAILURE
            )
            self.assertIsNone(failed.sample)
            self.assertIsNone(failed.line)

            explanation = model.explain()
            self.assertEqual(explanation["kind"], "rpc00b")
            self.assertEqual(explanation["coefficient_count"], 92)
            self.assertFalse(explanation["has_explicit_footprint"])
            self.assertEqual(explanation["output_coordinates"], "pixel-corner")

        with self.assertRaises(ValueError):
            cugeo.raster.lowlevel.RpcModel.from_geotiff([0.0] * 91)
        invalid = identity_rpc_values()
        invalid[52] = float("inf")
        with self.assertRaises(cugeo.raster.CugeoRasterError):
            cugeo.raster.lowlevel.RpcModel.from_geotiff(invalid)

    def test_native_rpc_metadata_convenience_owns_its_model(self):
        descriptor = None
        with tempfile.NamedTemporaryFile(suffix=".tif", delete=False) as temporary:
            temporary.write(rpc_tiff_bytes())
            path = temporary.name
        try:
            with cugeo.raster.lowlevel.RasterSource(path) as source:
                self.assertEqual(source.info["rpc"]["convention"], "RPC00B")
                descriptor = source.rpc_model()
                self.assertIsNotNone(descriptor)

            evaluation = descriptor.evaluate(10.05, 20.1, 350.0)
            self.assertEqual(evaluation.status, cugeo.raster.diagnostics.SensorResult.SUCCESS)
            self.assertAlmostEqual(evaluation.sample, 100.5)
            self.assertAlmostEqual(evaluation.line, 140.5)
        finally:
            if descriptor is not None:
                descriptor.close()
            os.unlink(path)


if __name__ == "__main__":
    unittest.main()
