# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier ordinary explicit-grid checks against GDAL/input-model fixtures."""

import enum
from cugeo.proj import errors as proj_errors
import json
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np
from affine import Affine
import cugeo.raster as raster
from cugeo.raster.warp import reproject, WarpResult


def policy_cases():
    packet = json.loads(
        (
            Path(__file__).resolve().parents[1] / "tests/data/sampling_policies.json"
        ).read_text()
    )
    if packet["gdal_release"] != "3.8.4" or not packet["cases"]:
        raise AssertionError("missing pinned GDAL sampling oracle")
    return packet["cases"]


class _CudaDescriptor:
    def __init__(self, strides=None):
        self.__cuda_array_interface__ = dict(
            shape=(2, 2, 3), typestr="<u2", data=(4096, False),
            strides=strides, version=3, stream=None,
        )


class OrdinaryAffineShape(unittest.TestCase):
    def test_cuda_descriptor_rejects_mask_instead_of_reading_underlying_pixels(self):
        source = _CudaDescriptor()
        source.__cuda_array_interface__["mask"] = _CudaDescriptor()
        with self.assertRaises(raster.UnsupportedError) as caught:
            raster.warp_affine(source, Affine.identity())
        self.assertIn("mask", str(caught.exception))

    def test_cuda_descriptor_shape_and_stride_preflight(self):
        for requested, error in (
            ((0, 3), ValueError), ((2,), ValueError),
            ((3, 2, 3), ValueError), ((2.0, 3), TypeError),
        ):
            with self.subTest(requested=requested), self.assertRaises(error):
                raster.warp_affine(_CudaDescriptor(), Affine.identity(), destination_shape=requested)
        for strides in ((12, 6, -2), (12, 0, 2)):
            with self.subTest(strides=strides), self.assertRaises(ValueError):
                raster.warp_affine(_CudaDescriptor(strides), Affine.identity())

    def test_mixed_residency_is_a_capability_gap(self):
        host = np.zeros((2, 2, 3), np.uint16)
        for source, out in ((host, _CudaDescriptor()), (_CudaDescriptor(), host)):
            with self.subTest(source=type(source)), self.assertRaises(raster.UnsupportedError) as caught:
                raster.warp_affine(source, Affine.identity(), out=out)
            self.assertIsNone(caught.exception.code)
        np.testing.assert_array_equal(host, 0)

    def test_memoryview_backing_facts_follow_the_retained_buffer(self):
        source_buffer, destination_buffer = bytearray(4096), bytearray(8192)
        source = np.frombuffer(memoryview(source_buffer)[100:200], np.uint16).reshape(10, 5)[:2, :3]
        destination = np.frombuffer(memoryview(destination_buffer)[80:200], np.uint16).reshape(12, 5)[:2, :3]
        source[:] = np.arange(6, dtype=np.uint16).reshape(2, 3)
        expected = source.copy()
        result = raster.warp_affine(source, Affine.identity(), out=destination,
                                    return_receipt=True)
        np.testing.assert_array_equal(result.data, expected)
        self.assertEqual(result.receipt.retained_source_bytes, len(source_buffer))
        self.assertEqual(result.receipt.retained_destination_bytes, len(destination_buffer))

    def test_explicit_channel_axis_must_match_supplied_output(self):
        for source_shape in ((2, 3), (1, 2, 3)):
            with self.subTest(source=source_shape):
                source = np.arange(1, 7, dtype=np.uint16).reshape(source_shape)
                out = np.full((2, 3), 241, np.uint16)
                with self.assertRaises(ValueError):
                    raster.warp_affine(
                        source, Affine.identity(), destination_shape=(1, 2, 3), out=out
                    )
                np.testing.assert_array_equal(out, np.full((2, 3), 241, np.uint16))

    def test_supplied_output_axes_and_spatial_requests(self):
        for bands in (1, 2):
            values = np.arange(1, bands * 6 + 1, dtype=np.uint16).reshape(bands, 2, 3)
            shapes = ((2, 3), (1, 2, 3)) if bands == 1 else ((bands, 2, 3),)
            for source_shape in shapes:
                for out_shape in shapes:
                    requests = (None, (2, 3))
                    if len(out_shape) == 3:
                        requests += (out_shape,)
                    for requested in requests:
                        for offset in (0, 1):
                            with self.subTest(
                                source=source_shape, out=out_shape,
                                requested=requested, offset=offset,
                            ):
                                source = values.reshape(source_shape)
                                out = np.full(out_shape, 241, np.uint16)
                                expected = np.full_like(values, 253)
                                expected[:, :, :3 - offset] = values[:, :, offset:]
                                result = raster.warp_affine(
                                    source, Affine.translation(offset, 0),
                                    destination_shape=requested, out=out, output_fill=253,
                                )
                                self.assertIs(result, out)
                                self.assertEqual(result.shape, out_shape)
                                np.testing.assert_array_equal(
                                    result, expected.reshape(out_shape)
                                )

    def test_allocated_output_retains_explicit_axes_and_resizes(self):
        values = np.arange(1, 7, dtype=np.uint16).reshape(2, 3)
        expected = np.array([[1, 2, 3, 253], [4, 5, 6, 253], [253] * 4], np.uint16)
        for source_shape in ((2, 3), (1, 2, 3)):
            for requested in ((3, 4), (1, 3, 4)):
                with self.subTest(source=source_shape, requested=requested):
                    result = raster.warp_affine(
                        values.reshape(source_shape), Affine.identity(),
                        destination_shape=requested, output_fill=253,
                    )
                    out_shape = (3, 4) if len(source_shape) == len(requested) == 2 else (1, 3, 4)
                    self.assertEqual(result.shape, out_shape)
                    self.assertEqual(result.dtype, values.dtype)
                    np.testing.assert_array_equal(result, expected.reshape(out_shape))

    def test_invalid_shapes_and_bands_leave_output_unchanged(self):
        source = np.arange(1, 7, dtype=np.uint16).reshape(2, 3)
        for requested, error in (
            ((0, 3), ValueError), ((-1, 2, 3), ValueError),
            ((2,), ValueError), ((1, 1, 2, 3), ValueError),
            ((2, 2, 3), ValueError), ((2, 4), ValueError),
            ((2.0, 3), TypeError),
        ):
            with self.subTest(requested=requested):
                out = np.full_like(source, 241)
                with self.assertRaises(error):
                    raster.warp_affine(
                        source, Affine.identity(), destination_shape=requested, out=out
                    )
                np.testing.assert_array_equal(out, np.full_like(source, 241))
        out = np.full((2, 3), 241, np.uint16)
        with self.assertRaises(ValueError):
            raster.warp_affine(np.stack([source] * 2), Affine.identity(), out=out)
        np.testing.assert_array_equal(out, np.full((2, 3), 241, np.uint16))

    def test_valid_dtype_conversion_is_a_capability_gap(self):
        source = np.arange(6, dtype=np.uint16).reshape(2, 3)
        out = np.full((2, 3), 241, np.float32)
        with self.assertRaises(raster.UnsupportedError) as caught:
            raster.warp_affine(source, Affine.identity(), out=out)
        self.assertIsNone(caught.exception.code)
        self.assertEqual(caught.exception.context["origin"], "binding")
        np.testing.assert_array_equal(out, np.full((2, 3), 241, np.float32))


@unittest.skipUnless(
    raster.diagnostics.capabilities().get("cugeo_proj"),
    "SKIP native EPSG support is not built",
)
class OrdinaryWarp(unittest.TestCase):
    def setUp(self):
        self.source = np.arange(1, 13, dtype=np.uint16).reshape(3, 4)
        self.output = np.full_like(self.source, 241)
        self.grid = Affine(10, 2, 499995, -3, -12, 420005)
        self.args = dict(
            src_transform=self.grid,
            dst_transform=self.grid,
            src_crs=32631,
            dst_crs="EPSG:32631",
        )

    def test_namespace_returns_and_hw_chw_identity(self):
        self.assertFalse(callable(raster.warp))
        self.assertFalse(hasattr(raster, "reproject"))
        self.assertTrue(callable(raster.warp.calculate_default_transform))
        for srank in (2, 3):
            for drank in (2, 3):
                source = self.source if srank == 2 else self.source.reshape(1, 3, 4)
                out = self.output if drank == 2 else self.output.reshape(1, 3, 4)
                for status in (False, True):
                    for receipt in (False, True):
                        with self.subTest(
                            source=srank,
                            destination=drank,
                            status=status,
                            receipt=receipt,
                        ):
                            result = reproject(
                                source,
                                out,
                                **self.args,
                                return_status=status,
                                return_receipt=receipt
                            )
                            if not (status or receipt):
                                data, transform = result
                            else:
                                self.assertIsInstance(result, WarpResult)
                                data, transform = result.data, result.transform
                                self.assertEqual(result.validity is not None, status)
                                self.assertEqual(result.receipt is not None, receipt)
                                if status:
                                    self.assertEqual(result.status.shape, (3, 4))
                                    self.assertEqual(
                                        result.validity.dtype, np.dtype(bool)
                                    )
                                    np.testing.assert_array_equal(result.status, 0)
                                    np.testing.assert_array_equal(result.validity, True)
                            self.assertIs(data, out)
                            self.assertEqual(transform, self.grid)
                            np.testing.assert_array_equal(
                                data.reshape(3, 4), self.source
                            )

    def test_sampling_policy_full_pixels_and_preservation(self):
        compared = 0
        for case in policy_cases():
            if case["policy"] != "all_bands" or not all(case["mask"]):
                continue
            source = (
                np.array(case["source"], dtype=case["dtype"])
                .reshape(case["source_shape"])
                .transpose(2, 0, 1)
            )
            h, w = source.shape[-2:]
            c, a, b, f, d, e = case["transform"]
            source_grid = Affine.from_gdal(
                *(case["source_grid"] or [0, 1, 0, h, 0, -1])
            )
            dest_grid = Affine.from_gdal(
                *(case["destination_grid"] or [c, a, b, h - f, -d, -e])
            )
            expected = (
                np.array(case["values"], dtype=case["dtype"])
                .reshape(*case["shape"], source.shape[0])
                .transpose(2, 0, 1)
            )
            statuses = np.array(case["status"], np.uint8).reshape(case["shape"])
            for initialize in (True, False):
                with self.subTest(case=case["name"], initialize=initialize):
                    backing = np.full(
                        (
                            source.shape[0],
                            case["shape"][0] + 2,
                            case["shape"][1] * 2 + 2,
                        ),
                        241,
                        dtype=source.dtype,
                    )
                    out = backing[:, 1:-1, 1:-1:2]
                    nodata = np.nan if case["nodata"] == "nan" else case["nodata"]
                    result = reproject(
                        source,
                        out,
                        src_transform=source_grid,
                        dst_transform=dest_grid,
                        src_crs=case.get("source_epsg", 32631),
                        dst_crs=4326 if case["reproject"] else 32631,
                        src_nodata=nodata,
                        dst_nodata=case["fill"],
                        resampling=raster.enums.Resampling[case["method"]],
                        init_dest_nodata=initialize,
                        return_status=True,
                        return_receipt=True,
                    )
                    self.assertIs(result.data, out)
                    wanted = expected.copy()
                    if not initialize:
                        wanted[:, statuses != 0] = 241
                    if source.dtype == np.float32:
                        np.testing.assert_allclose(
                            out, wanted, atol=1e-5, rtol=1e-6, equal_nan=True
                        )
                    else:
                        np.testing.assert_array_equal(out, wanted)
                    np.testing.assert_array_equal(result.status, statuses)
                    np.testing.assert_array_equal(result.validity, statuses == 0)
                    np.testing.assert_array_equal(backing[:, :, 0::2], 241)
                    np.testing.assert_array_equal(backing[:, (0, -1), :], 241)
                    self.assertEqual(result.receipt.host_to_device_transfer_bytes, 0)
                    self.assertEqual(result.receipt.device_to_host_transfer_bytes, 0)
                    compared += out.size
        self.assertGreater(compared, 0)

    def test_pixel_affine_hw_boolean_validity_can_be_reused(self):
        mask = np.array([[True, False, True, True]] * 3)
        first = raster.warp_affine(
            self.source,
            Affine.identity(),
            source_validity=mask,
            output_fill=253,
            return_status=True,
        )
        second = raster.warp_affine(
            first.data,
            Affine.identity(),
            source_validity=first.validity,
            output_fill=253,
            return_status=True,
        )
        wanted = self.source.copy()
        wanted[~mask] = 253
        np.testing.assert_array_equal(first.data, wanted)
        np.testing.assert_array_equal(second.data, wanted)
        np.testing.assert_array_equal(second.validity, mask)
        np.testing.assert_array_equal(second.status, np.where(mask, 0, 2))

    def test_supported_positive_stride_storage(self):
        expected = np.arange(1, 25, dtype=np.uint16).reshape(2, 3, 4)
        for permutation in ((0, 1, 2), (2, 0, 1), (1, 0, 2)):
            storage_shape = tuple(np.array([2, 5, 10])[np.argsort(permutation)])
            source_backing = np.full(storage_shape, 241, np.uint16)
            dest_backing = source_backing.copy()
            source = source_backing.transpose(permutation)[:, 1:4, 1:9:2]
            dest = dest_backing.transpose(permutation)[:, 1:4, 1:9:2]
            source[:] = expected
            result, _ = reproject(source, dest, **self.args)
            self.assertIs(result, dest)
            np.testing.assert_array_equal(result, expected)
            np.testing.assert_array_equal(
                dest_backing.transpose(permutation)[:, :, 0::2], 241
            )

    def test_invalid_inputs_and_native_epsg_validation(self):
        for code in (0, -1, 2**32, "EPSG:abc", "EPSG:"):
            with self.subTest(code=code), self.assertRaises(ValueError):
                reproject(self.source, self.output, **(self.args | dict(src_crs=code)))
        with self.assertRaises(proj_errors.InvalidCrsError):
            reproject(
                self.source,
                self.output,
                **(self.args | dict(src_crs=99999999, dst_crs=99999999))
            )
        for code in (4979, 7405):
            with self.subTest(code=code), self.assertRaises(raster.UnsupportedError) as caught:
                reproject(self.source, self.output, **(self.args | dict(src_crs=code, dst_crs=code)))
            self.assertEqual(caught.exception.code, 2)
        for changes in [dict(src_crs=None), dict(src_transform=None), dict(gcps=[])]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                reproject(self.source, self.output, **(self.args | changes))
        for changes in [
            dict(src_transform=tuple(self.grid)),
            dict(resampling=True),
            dict(resampling=1.0),
            dict(resampling=np.array(1)),
        ]:
            with self.subTest(changes=changes), self.assertRaises(TypeError):
                reproject(self.source, self.output, **(self.args | changes))
        for code in (-1, 15):
            with self.assertRaises(ValueError):
                reproject(self.source, self.output, **self.args, resampling=code)
        for nodata in (-1, 0.5, 65536):
            with self.assertRaises(raster.CugeoRasterError) as caught:
                reproject(self.source, self.output, **self.args, src_nodata=nodata)
            self.assertEqual(caught.exception.code, 1)
        np.testing.assert_array_equal(self.output, 241)

    def test_capability_refusals_preserve_output_and_crs_protocols(self):
        for crs in ("EPSG:4326+5703", "EPSG:4979"):
            with self.subTest(crs=crs), self.assertRaises(raster.UnsupportedError):
                reproject(self.source, self.output, **(self.args | dict(src_crs=crs)))
        with self.assertRaises(proj_errors.InvalidCrsError):
            reproject(self.source, self.output, **(self.args | dict(src_crs='GEOGCRS["x"]')))
        for method in range(2, 15):
            with self.assertRaises(raster.UnsupportedError) as caught:
                reproject(self.source, self.output, **self.args, resampling=method)
            self.assertEqual(caught.exception.code, 2)
        for options in [
            dict(masked=True),
            dict(src_alpha=1),
            dict(num_threads=2),
            dict(warp_mem_limit=1),
            dict(extra=True),
        ]:
            with self.subTest(options=options), self.assertRaises(
                raster.UnsupportedError
            ):
                reproject(self.source, self.output, **self.args, **options)
        with self.assertRaises(ValueError):
            reproject(self.source, **self.args)
        np.testing.assert_array_equal(self.output, 241)

    def test_foreign_integer_enum_and_explicit_zero(self):
        class Foreign(enum.IntEnum):
            another_name = 0

        source = np.array([[9, 4], [5, 6]], np.uint16)
        out = np.empty((2, 3), np.uint16)
        result, _ = reproject(
            source,
            out,
            src_transform=Affine(10, 0, 500000, 0, -10, 30),
            dst_transform=Affine(10, 0, 499990, 0, -10, 30),
            src_crs=32631,
            dst_crs=32631,
            src_nodata=9,
            dst_nodata=0,
            resampling=Foreign.another_name,
        )
        np.testing.assert_array_equal(result, [[0, 0, 4], [0, 5, 6]])

    def test_host_import_and_execution_without_cupy(self):
        script = """
import sys
class Block:
    def find_spec(self, name, path=None, target=None):
        if name == 'cupy' or name.startswith('cupy.'):
            raise AssertionError('host operation imported CuPy')
sys.meta_path.insert(0, Block())
import numpy as np
from affine import Affine
from cugeo.raster.warp import reproject
from cugeo.raster import warp_affine
s=np.arange(6,dtype=np.uint16).reshape(2,3);o=np.empty_like(s);a=Affine(10,0,500000,0,-10,30)
r,t=reproject(s,o,src_transform=a,dst_transform=a,src_crs=32631,dst_crs=32631)
assert r is o
np.testing.assert_array_equal(r,s)
r=warp_affine(s, Affine.identity())
assert type(r) is np.ndarray
np.testing.assert_array_equal(r,s)
"""
        subprocess.run([sys.executable, "-c", script], check=True)


if __name__ == "__main__":
    unittest.main()
