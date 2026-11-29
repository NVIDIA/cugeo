# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from affine import Affine

import importlib
import unittest
from unittest import mock

import numpy as np

import cugeo.raster
from cugeo.raster import _facade
from python_tests.warp_nodata_oracle import cases, expected


EXPECTED = np.array(
    [
        [[809, 555, 335], [816, 554, 329], [815, 556, 341]],
        [[803, 555, 330], [801, 550, 331], [791, 543, 333]],
    ],
    dtype=np.uint16,
).transpose(2, 0, 1)


class CopyingArrayProvider:
    def __init__(self, array):
        self.array = array
        self.shape = array.shape
        self.dtype = array.dtype
        self.conversions = 0

    def __array__(self, dtype=None, copy=None):
        self.conversions += 1
        return np.array(self.array, dtype=dtype, copy=True)


class TestFriendlyOperations(unittest.TestCase):
    def test_warp_any_band_nodata_values_validity_and_status(self):
        for (
            name, source, source_validity, nodata, interpolation, transform, shape
        ) in cases():
            with self.subTest(name=name):
                warp_result = cugeo.raster.warp_affine(
                    source.transpose(2, 0, 1),
                    Affine.from_gdal(*transform),
                    destination_shape=(source.shape[2], *shape),
                    resampling=cugeo.raster.enums.Resampling[interpolation],
                    source_nodata=nodata,
                    source_validity=source_validity,
                    output_fill=999,
                    return_status=True,
                )
                values, validity, status = warp_result.data, warp_result.validity, warp_result.status
                oracle_values, oracle_validity, oracle_status = expected(
                    source, source_validity, nodata, interpolation, transform, shape
                )
                np.testing.assert_array_equal(values, oracle_values.transpose(2, 0, 1))
                np.testing.assert_array_equal(validity, oracle_validity)
                np.testing.assert_array_equal(status, oracle_status)

    def test_file_orthorectify_requires_vertical_reference_before_opening_inputs(self):
        out = np.full((2, 3), 91, dtype=np.uint8)
        arguments = {
            "out": out,
            "destination_transform": cugeo.raster.Affine(1, 0, 0, 0, 1, 0),
            "destination_crs": 4326,
        }
        with mock.patch.object(_facade, "_dataset_argument") as open_input:
            with self.assertRaisesRegex(TypeError, "terrain_vertical_reference"):
                cugeo.raster.orthorectify("image.tif", "dem.tif", **arguments)
            for reference in (None, "unknown", "orthometric", "navd88", ""):
                with self.subTest(reference=reference):
                    with self.assertRaises(TypeError if reference is None else ValueError):
                        cugeo.raster.orthorectify(
                            "image.tif", "dem.tif",
                            terrain_vertical_reference=reference, **arguments,
                        )
                    np.testing.assert_array_equal(out, 91)
            open_input.assert_not_called()
        np.testing.assert_array_equal(out, 91)

    def test_file_orthorectify_checks_vertical_datum_arguments_before_opening_inputs(self):
        out = np.full((2, 3), 91, dtype=np.uint8)
        arguments = {
            "out": out,
            "destination_transform": cugeo.raster.Affine(1, 0, 0, 0, 1, 0),
            "destination_crs": 6318,
        }
        with mock.patch.object(_facade, "_dataset_argument") as open_input:
            with self.assertRaisesRegex(ValueError, "terrain_grid_directory"):
                cugeo.raster.orthorectify(
                    "image.tif", "dem.tif",
                    terrain_vertical_reference="EPSG:6318+5703", **arguments,
                )
            for extra in (
                {"terrain_grid_directory": "grids"},
                {"terrain_coordinate_epoch": 2010.0},
            ):
                with self.subTest(extra=extra):
                    with self.assertRaisesRegex(ValueError, "orthometric"):
                        cugeo.raster.orthorectify(
                            "image.tif", "dem.tif",
                            terrain_vertical_reference="wgs84_ellipsoid",
                            **extra, **arguments,
                        )
            for reference in ("EPSG:6318", "EPSG:6318+", "6318+5703"):
                with self.subTest(reference=reference):
                    with self.assertRaises(cugeo.raster.UnsupportedError if reference == "EPSG:6318" else ValueError):
                        cugeo.raster.orthorectify(
                            "image.tif", "dem.tif",
                            terrain_vertical_reference=reference,
                            terrain_grid_directory="grids", **arguments,
                        )
            open_input.assert_not_called()
        self.assertEqual(
            _facade._terrain_vertical_crs("epsg:6318+5703"), cugeo.raster.CRS.from_user_input("EPSG:6318+5703")
        )
        np.testing.assert_array_equal(out, 91)

    def test_one_shot_plan_is_closed_when_execution_raises(self):
        class Plan:
            closed = False

            def warp_into(self, *_args, **_kwargs):
                raise RuntimeError("synthetic execution failure")

            def close(self):
                self.closed = True

        plan = Plan()
        with mock.patch.object(_facade._core, "AffineWarp", return_value=plan):
            with self.assertRaisesRegex(RuntimeError, "synthetic execution failure"):
                cugeo.raster.warp_affine(
                    np.ones((1, 1), dtype=np.uint8),
                    cugeo.raster.Affine(1, 0, 0, 0, 1, 0),
                )
        self.assertTrue(plan.closed)

    def test_warp_uses_the_native_plan_and_preserves_caller_output(self):
        backing = np.full((2, 3, 6), 65535, dtype=np.uint16)
        out = backing[:, :, ::2].transpose(2, 0, 1)
        warp_result = cugeo.raster.warp_affine(
            EXPECTED,
            cugeo.raster.Affine(1, 0, 0, 0, 1, 0),
            out=out,
            return_status=True,
            return_receipt=True,
        )
        result, validity, status, receipt = warp_result.data, warp_result.validity, warp_result.status, warp_result.receipt
        self.assertIs(result, out)
        np.testing.assert_array_equal(result, EXPECTED)
        np.testing.assert_array_equal(backing[:, :, 1::2], 65535)
        np.testing.assert_array_equal(validity, True)
        np.testing.assert_array_equal(status, 0)
        self.assertEqual(receipt.backend, "host-generic-strided")
        self.assertEqual(receipt.layout_conversion_bytes, 0)

    def test_warp_rejects_coercing_or_semantic_array_types_before_plan_creation(self):
        transform = cugeo.raster.Affine(1, 0, 0, 0, 1, 0)
        provider = CopyingArrayProvider(np.empty_like(EXPECTED))
        masked_source = np.ma.array(EXPECTED, mask=np.zeros_like(EXPECTED, dtype=bool))
        masked_out = np.ma.array(
            np.empty_like(EXPECTED), mask=np.zeros_like(EXPECTED, dtype=bool)
        )
        masked_validity = np.ma.array(
            np.ones(EXPECTED.shape[-2:], dtype=bool), mask=False
        )

        with mock.patch.object(_facade._core, "AffineWarp") as constructor:
            with self.assertRaisesRegex(
                TypeError, "out must be an exact NumPy ndarray"
            ):
                cugeo.raster.warp_affine(EXPECTED, transform, out=provider)
            with self.assertRaisesRegex(
                TypeError, "source must be an exact NumPy ndarray"
            ):
                cugeo.raster.warp_affine(masked_source, transform)
            with self.assertRaisesRegex(
                TypeError, "out must be an exact NumPy ndarray"
            ):
                cugeo.raster.warp_affine(EXPECTED, transform, out=masked_out)
            with self.assertRaisesRegex(
                TypeError, "source_validity must be an exact NumPy ndarray"
            ):
                cugeo.raster.warp_affine(
                    EXPECTED,
                    transform,
                    source_validity=masked_validity,
                )

        constructor.assert_not_called()
        self.assertEqual(provider.conversions, 0)

    def test_temporal_name_is_an_identity_preserving_plan_alias(self):
        self.assertIs(cugeo.raster.TemporalComposite, cugeo.raster.lowlevel.Composite)
        reducer = cugeo.raster.Reducer.first_valid(fill=0)
        try:
            with cugeo.raster.TemporalComposite(
                (1, 2), bands=1, dtype=np.uint16, reducer=reducer
            ) as plan:
                result = plan.compose(
                    ({"data": np.array([[3, 4]], dtype=np.uint16), "scene_id": 1},)
                )
            np.testing.assert_array_equal(result.data, [[3, 4]])
        finally:
            reducer.close()

    def test_advanced_namespaces_are_canonical(self):
        nvtiff = importlib.import_module("cugeo.raster.io.nvtiff")
        nvimagecodec = importlib.import_module("cugeo.raster.io.nvimagecodec")
        self.assertIs(cugeo.raster.cuda.CudaWarp, cugeo.raster._core.CudaWarp)
        self.assertFalse(hasattr(cugeo.raster, "CudaWarp"))
        self.assertFalse(hasattr(cugeo.raster, "prepare_cuda"))
        self.assertIs(nvtiff, cugeo.raster.io.nvtiff)
        self.assertIs(nvtiff.NvTiffExecution, cugeo.raster._core.NvTiffExecution)
        self.assertIs(nvtiff.NvTiffPrepared, cugeo.raster._core.NvTiffPrepared)
        self.assertIs(
            nvimagecodec.NvImageCodecExecution,
            cugeo.raster._core.NvImageCodecExecution,
        )
        self.assertEqual(
            set(nvtiff.__all__),
            {
                "configure_default_pool",
                "trim_default_pool",
                "shutdown_default_pool",
                "DeviceReadDestinationSpec",
                "DeviceReadExecution",
                "DeviceReadPlan",
                "DeviceReadPlanInfo",
                "DeviceReadPool",
                "DeviceReadPoolInfo",
                "DeviceReadPoolMember",
                "DeviceReadPoolPolicy",
                "DeviceReadPoolReceipt",
                "DeviceReadPrepareReceipt",
                "DeviceReadPrepared",
                "DeviceReadReceipt",
                "DeviceReadRequest",
                "DeviceReadRequestSpec",
                "DeviceReadResult",
                "DeviceReadStatus",
                "DeviceReadSubmissionError",
                "NvTiffExecution",
                "NvTiffPrepared",
                "plan_device_reads",
            },
        )
        self.assertEqual(
            set(nvimagecodec.__all__),
            {"NvImageCodecExecution"},
        )
        for forbidden in ("ReadBatch", "Allocator", "PreparedBatch"):
            self.assertFalse(hasattr(nvtiff, forbidden))
            self.assertFalse(hasattr(nvimagecodec, forbidden))

    def test_default_library_rejects_unbuilt_reprojection(self):
        available = cugeo.raster.diagnostics.capabilities()
        if not available["cugeo_proj"]:
            out = np.full_like(EXPECTED, 65535)
            with self.assertRaisesRegex(cugeo.raster.UnsupportedError, "cugeo-proj"):
                cugeo.raster.warp.reproject(
                    EXPECTED,
                    src_transform=cugeo.raster.Affine(1, 0, 0, 0, 1, 0),
                    src_crs=32631,
                    dst_transform=cugeo.raster.Affine(1, 0, 0, 0, 1, 0),
                    dst_crs=32631,
                    destination=out,
                )
            np.testing.assert_array_equal(out, 65535)


if __name__ == "__main__":
    unittest.main()
