# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from cugeo.raster.windows import Window as _WindowValue

from affine import Affine

import pathlib
import re
import unittest
from unittest import mock

import numpy as np

import cugeo.raster
from cugeo.raster import _core, _facade
from cugeo.raster._ffi.errors import ErrorCode


class TestCpu(unittest.TestCase):
    def test_capabilities_and_affine_contract(self):
        report = cugeo.raster.diagnostics.capabilities()
        self.assertEqual(report["host_core"], "rust")
        self.assertNotIn("gdal", report)
        self.assertIsInstance(report["nvtiff"], bool)
        self.assertIsInstance(report["gds"], bool)
        warp = cugeo.raster.lowlevel.AffineWarp(
            (2, 2, 3),
            (2, 2, 3),
            np.uint16,
            Affine.from_gdal(*(0, 1, 0, 0, 0, 1)),
        )
        source = np.arange(12, dtype=np.uint16).reshape(2, 3, 2).transpose(2, 0, 1)
        output, valid, status, receipt = warp.warp(
            source, return_status=True, return_receipt=True
        )
        np.testing.assert_array_equal(output, source)
        np.testing.assert_array_equal(valid, True)
        np.testing.assert_array_equal(status, cugeo.raster.diagnostics.PixelStatus.VALID)
        self.assertIsInstance(receipt, cugeo.raster.diagnostics.ComputeReceipt)
        self.assertEqual(receipt.source_layout, "tightly-packed-bip")
        self.assertEqual(receipt.destination_layout, "tightly-packed-bsq")
        self.assertEqual(receipt.route, "bip-direct")
        self.assertEqual(receipt.backend, "host-generic-strided")
        self.assertEqual(receipt.output_bytes, source.nbytes)
        self.assertEqual(receipt.copy_bytes, 0)
        self.assertEqual(receipt.layout_conversion_bytes, 0)
        self.assertEqual(receipt.allocation_count, 1)
        self.assertEqual(receipt.allocated_bytes, status.nbytes)
        self.assertIsNotNone(receipt.execution_time_ns)
        self.assertEqual(warp.explain()["integer_rounding"], "ties-to-even")
        schedule = warp.tiles(preferred_shape=(2, 3), device_budget_bytes=1024)
        self.assertEqual(schedule["tile_size"], [3, 2])
        self.assertEqual(len(schedule["tiles"]), 1)

    def test_native_failures_carry_their_code_and_message(self):
        error = _core._error()
        error.message = b"native message"
        error.code = 2
        unsupported = _core._native_failure(2, error)
        self.assertIs(type(unsupported), _core.UnsupportedError)
        self.assertEqual((unsupported.code, str(unsupported)), (2, "native message"))
        error.code = 3
        limit = _core._native_failure(3, error)
        self.assertIs(type(limit), _core.CugeoRasterError)
        self.assertEqual(limit.code, 3)
        receipt = {"status": "failed"}
        error.code = 4
        built = _core._native_failure(
            4, error, lambda message: _core.OrthorectifyFileError(message, receipt)
        )
        self.assertIsInstance(built, _core.OrthorectifyFileError)
        self.assertEqual((built.code, str(built), built.receipt), (4, "native message", receipt))
        error.code = 3
        with self.assertRaises(_core.CugeoRasterError) as caught:
            _core._check(3, error)
        self.assertEqual(caught.exception.code, 3)
        self.assertIsNone(_core.CugeoRasterError("binding").code)

    def test_error_codes_mirror_the_native_enum(self):
        header = (
            pathlib.Path(__file__).resolve().parent.parent / "include/cugeo/raster/raster.h"
        ).read_text()
        body = re.search(
            r"typedef enum cugeo_raster_error_code \{(.*?)\} cugeo_raster_error_code;",
            header,
            re.DOTALL,
        )
        self.assertIsNotNone(body, "raster.h declares no cugeo_raster_error_code enum")
        native = {
            name: int(value)
            for name, value in re.findall(r"CUGEO_RASTER_(\w+)\s*=\s*(\d+)", body.group(1))
        }
        self.assertTrue(native, "cugeo_raster_error_code has no enumerators")
        self.assertEqual({code.name: code.value for code in ErrorCode}, native)

    def test_nvimagecodec_pixel_only_writer_is_not_public(self):
        self.assertFalse(hasattr(cugeo.raster.io.nvimagecodec, "write_device_tiff"))
        self.assertFalse(hasattr(cugeo.raster._core, "write_device_tiff"))

    def test_positive_strides_and_nodata(self):
        backing = np.arange(24, dtype=np.uint16).reshape(2, 6, 2)
        source = backing[:, ::2, :].transpose(2, 0, 1)
        destination_backing = np.empty_like(backing)
        destination = destination_backing[:, ::2, :].transpose(2, 0, 1)
        source[0, 0, 1] = 999
        warp = cugeo.raster.lowlevel.AffineWarp(
            source.shape,
            destination.shape,
            source.dtype,
            Affine.from_gdal(*(0, 1, 0, 0, 0, 1)),
            source_nodata=999,
            output_fill=65535,
        )
        _, valid, status, receipt = warp.warp_into(
            source, destination, return_status=True, return_receipt=True
        )
        self.assertFalse(valid[0, 1])
        self.assertEqual(status[0, 1], cugeo.raster.diagnostics.PixelStatus.SOURCE_NODATA)
        np.testing.assert_array_equal(destination[:, 0, 1], [65535, 65535])
        self.assertEqual(receipt.source_layout, "general-strided")
        self.assertEqual(receipt.destination_layout, "general-strided")
        self.assertEqual(receipt.route, "generic-direct")
        self.assertEqual(receipt.layout_conversion_bytes, 0)

    def test_native_raster_source_metadata_and_window_read(self):
        with cugeo.raster.lowlevel.RasterSource(
            "tests/data/sentinel2_bgr_10m_1001x1001.tif"
        ) as source:
            self.assertEqual(source.info["backend"], "native-tiff")
            self.assertEqual(
                (source.info["height"], source.info["width"], source.info["bands"]),
                (1001, 1001, 3),
            )
            self.assertEqual(source.info["dtype"], "uint16")
            self.assertEqual(source.info["epsg"], 32631)
            self.assertEqual(source.info["transform"], [590520, 10, 0, 5790630, 0, -10])
            plan = source.plan_read(_WindowValue(10, 20, 3, 2))
            self.assertEqual(plan["parser"], "native-tiff")
            self.assertEqual(plan["backend"], "native-tiff-uncompressed")
            self.assertEqual(plan["output_residency"], "host")
            self.assertTrue(plan["executable"])
            self.assertGreater(plan["selected_bytes"], 0)
            pixels = source.read(_WindowValue(10, 20, 3, 2))
            pixels_from_window = source.read(cugeo.raster.windows.Window(10, 20, 3, 2))
            padded = np.full((2, 6, 3), 65535, dtype=np.uint16)
            destination = padded[:, ::2, :].transpose(2, 0, 1)
            returned = source.read_into(destination, _WindowValue(10, 20, 3, 2))
            self.assertIs(returned, destination)
        np.testing.assert_array_equal(
            pixels,
            np.array([
                [[809, 555, 335], [816, 554, 329], [815, 556, 341]],
                [[803, 555, 330], [801, 550, 331], [791, 543, 333]],
            ]).transpose(2, 0, 1),
        )
        np.testing.assert_array_equal(destination, pixels)
        np.testing.assert_array_equal(pixels_from_window, pixels)
        np.testing.assert_array_equal(padded[:, 1::2, :], 65535)

    def test_native_raster_source_bounded_chunk_cache(self):
        path = "tests/data/sentinel2_bgr_10m_1001x1001.tif"
        with cugeo.raster.lowlevel.RasterSource(
            path, cache_bytes=8 * 1024 * 1024
        ) as source:
            self.assertEqual(source.info["chunk_cache"]["resident_bytes"], 0)
            expected = source.read(_WindowValue(10, 20, 3, 2))
            actual = source.read(_WindowValue(10, 20, 3, 2))
            info = source.refresh_info()
            self.assertGreater(info["chunk_cache"]["resident_bytes"], 0)
            self.assertGreater(info["chunk_cache"]["hits"], 0)
            plan = source.plan_read(_WindowValue(10, 20, 3, 2))
            self.assertGreater(plan["cached_selected_chunks"], 0)
            self.assertEqual(plan["temporary_bytes"], 0)
        np.testing.assert_array_equal(actual, expected)
        with self.assertRaises(ValueError):
            cugeo.raster.lowlevel.RasterSource(path, cache_bytes=-1)
        with self.assertRaises(TypeError):
            cugeo.raster.lowlevel.RasterSource(path, cache_bytes=1.5)

    def test_portable_compressed_tiff_read_and_positive_strides(self):
        oracle = np.fromfile(
            "tests/data/portable_tiff/oracle_u16_c3.bip", dtype="<u2"
        ).reshape(17, 19, 3)
        for name in (
            "lzw_strip_big_p2.tif",
            "lzw_tile_little_p2.tif",
            "deflate_strip_little_p1.tif",
            "deflate_tile_big_p1.tif",
        ):
            path = f"tests/data/portable_tiff/{name}"
            with cugeo.raster.lowlevel.RasterSource(path) as source:
                plan = source.plan_read(_WindowValue(13, 11, 6, 6))
                self.assertEqual(plan["backend"], "native-tiff-uncompressed")
                self.assertTrue(plan["executable"])
                self.assertEqual(plan["io_strategy"], "bounded-chunk-staging")
                backing = np.full((6, 12, 3), 65535, dtype=np.uint16)
                destination = backing[:, ::2, :].transpose(2, 0, 1)
                source.read_into(destination, _WindowValue(13, 11, 6, 6))
            np.testing.assert_array_equal(destination, oracle[11:17, 13:19].transpose(2, 0, 1))
            np.testing.assert_array_equal(backing[:, 1::2], 65535)

    def test_f1_required_portable_tiff_matrix_matches_independent_oracles(self):
        cases = (
            (
                "tiff-classic-le-strip-u8-c1-none.tif",
                0,
                (61, 73),
                np.uint8,
                "tiff-classic-le-strip-u8-c1-none.full.bip",
            ),
            (
                "tiff-classic-be-tile-u8-c3-lzw-p2.tif",
                0,
                (99, 131, 3),
                np.uint8,
                "tiff-classic-be-tile-u8-c3-lzw-p2.full.bip",
            ),
            (
                "tiff-classic-le-strip-u8-c4-deflate-p2.tif",
                0,
                (83, 97, 4),
                np.uint8,
                "tiff-classic-le-strip-u8-c4-deflate-p2.full.bip",
            ),
            (
                "tiff-classic-be-tile-u16-c1-none.tif",
                0,
                (101, 129),
                np.uint16,
                "tiff-classic-be-tile-u16-c1-none.full.bip",
            ),
            (
                "tiff-bigtiff-le-strip-u16-c3-lzw-p2-overview.tif",
                0,
                (103, 135, 3),
                np.uint16,
                "tiff-bigtiff-le-strip-u16-c3-lzw-p2-overview.full.bip",
            ),
            (
                "tiff-bigtiff-le-strip-u16-c3-lzw-p2-overview.tif",
                1,
                (52, 68, 3),
                np.uint16,
                "tiff-bigtiff-le-strip-u16-c3-lzw-p2-overview.overview.bip",
            ),
            (
                "tiff-classic-be-tile-u16-c4-deflate-p2.tif",
                0,
                (95, 127, 4),
                np.uint16,
                "tiff-classic-be-tile-u16-c4-deflate-p2.full.bip",
            ),
            (
                "tiff-classic-le-tile-f32-c1-deflate-p3.tif",
                0,
                (91, 133),
                np.float32,
                "tiff-classic-le-tile-f32-c1-deflate-p3.full.bip",
            ),
            (
                "tiff-classic-le-tile-u16-c3-separate-lzw-p2.tif",
                0,
                (105, 139, 3),
                np.uint16,
                "tiff-classic-le-tile-u16-c3-separate-lzw-p2.full.bip",
            ),
        )
        root = "tests/data/f1"
        for tiff, image, shape, dtype, oracle_name in cases:
            with self.subTest(tiff=tiff, image=image):
                oracle = np.fromfile(
                    f"{root}/oracles/{oracle_name}",
                    dtype=np.dtype(dtype).newbyteorder("<"),
                ).reshape(shape)
                with cugeo.raster.lowlevel.RasterSource(f"{root}/{tiff}") as source:
                    actual = source.read(image=image)
                self.assertEqual(actual.dtype, np.dtype(dtype))
                oracle = oracle[None, ...] if oracle.ndim == 2 else oracle.transpose(2, 0, 1)
                self.assertEqual(actual.shape, oracle.shape)
                self.assertEqual(
                    actual.tobytes(), oracle.astype(dtype, copy=False).tobytes()
                )

        oracle = np.fromfile(
            f"{root}/oracles/tiff-classic-le-tile-f32-c1-deflate-p3.full.bip",
            dtype="<f4",
        ).reshape(91, 133)
        with cugeo.raster.lowlevel.RasterSource(
            f"{root}/tiff-classic-le-tile-f32-c1-deflate-p3.tif"
        ) as source:
            backing = np.full((91, 266), np.float32(-12345.5), dtype=np.float32)
            destination = backing[:, ::2]
            source.read_into(destination)
        self.assertEqual(destination.tobytes(), oracle.astype(np.float32).tobytes())
        np.testing.assert_array_equal(backing[:, 1::2], np.float32(-12345.5))

    def test_shared_directory_tables_beyond_source_admission_return_resource_limit(self):
        import struct
        import tempfile

        directories, strips = 256, 4096
        ifd_size = 2 + 9 * 12 + 4
        offsets = 8 + directories * ifd_size
        counts = offsets + 4 * strips
        pixel = counts + 4 * strips
        tiff = bytearray(b"II*\0" + struct.pack("<I", 8))
        for index in range(directories):
            entries = ((256, 4, 1, 1), (257, 4, 1, strips), (258, 3, 1, 8), (259, 3, 1, 1),
                       (262, 3, 1, 1), (273, 4, strips, offsets), (277, 3, 1, 1),
                       (278, 4, 1, 1), (279, 4, strips, counts))
            tiff += struct.pack("<H", len(entries))
            for tag, kind, count, value in entries:
                tiff += struct.pack("<HHII", tag, kind, count, value)
            following = 8 + (index + 1) * ifd_size if index + 1 < directories else 0
            tiff += struct.pack("<I", following)
        tiff += struct.pack(f"<{strips}I", *([pixel] * strips))
        tiff += struct.pack(f"<{strips}I", *([1] * strips))
        tiff += b"\7"

        fixture = pathlib.Path("tests/data/jpeg2000/geojp2_u8_c1.jp2").read_bytes()
        length = struct.unpack(">I", fixture[77:81])[0]
        self.assertEqual(fixture[81:85], b"uuid")
        box = struct.pack(">I", 8 + 16 + len(tiff)) + b"uuid" + fixture[85:101] + tiff
        jp2 = fixture[:77] + box + fixture[77 + length:]

        with tempfile.TemporaryDirectory() as directory:
            for name, payload in (("shared.tif", tiff), ("shared.jp2", jp2)):
                path = pathlib.Path(directory) / name
                path.write_bytes(payload)
                with self.subTest(name=name):
                    with self.assertRaises(cugeo.raster.CugeoRasterError) as caught:
                        cugeo.raster.open(path)
                    self.assertEqual(caught.exception.code, ErrorCode.RESOURCE_LIMIT)
            with cugeo.raster.open("tests/data/jpeg2000/geojp2_u8_c1.jp2") as reader:
                self.assertIsNotNone(reader.transform)

    def test_out_of_grid_tile_fails(self):
        warp = cugeo.raster.lowlevel.AffineWarp(
            (1, 1), (1, 1), np.uint16, Affine.from_gdal(*(0, 1, 0, 0, 0, 1))
        )
        with self.assertRaises(cugeo.raster.CugeoRasterError):
            warp.warp_into(
                np.ones((1, 1), dtype=np.uint16),
                np.empty((1, 1), dtype=np.uint16),
                destination_origin=(1, 0),
            )

    def test_cugeo_proj_reprojection_and_coordinate_status(self):
        source = np.array([[42]], dtype=np.uint16)
        plan = cugeo.raster.lowlevel.Reproject(
            source.shape,
            (1, 1),
            source.dtype,
            source_transform=Affine.from_gdal(*(499995, 10, 0, -5, 0, 10)),
            destination_transform=Affine.from_gdal(*(2.9995, 0.001, 0, -0.0005, 0, 0.001)),
            source_crs=32631,
            destination_crs=4326,
            output_fill=65535,
        )
        output, valid, status = plan.warp(source, return_status=True)
        np.testing.assert_array_equal(output, [[42]])
        np.testing.assert_array_equal(valid, True)
        np.testing.assert_array_equal(
            status, cugeo.raster.diagnostics.PixelStatus.VALID
        )
        self.assertEqual(plan.explain()["coordinate_backend"], "cugeo_proj")
        self.assertEqual(plan.cuda_scratch_bytes((2, 3)), 198)
        one_shot = cugeo.raster.warp.reproject(
            source,
            src_transform=cugeo.raster.Affine(10, 0, 499995, 0, 10, -5),
            src_crs=32631,
            dst_transform=cugeo.raster.Affine(0.001, 0, 2.9995, 0, 0.001, -0.0005),
            dst_crs=4326,
            destination=np.empty_like(source),
        )[0]
        np.testing.assert_array_equal(one_shot, [[42]])
        caller_out = np.empty_like(source)
        returned = cugeo.raster.warp.reproject(
            source,
            src_transform=cugeo.raster.Affine(10, 0, 499995, 0, 10, -5),
            src_crs=32631,
            dst_transform=cugeo.raster.Affine(0.001, 0, 2.9995, 0, 0.001, -0.0005),
            dst_crs=4326,
            destination=caller_out,
        )[0]
        self.assertIs(returned, caller_out)
        np.testing.assert_array_equal(caller_out, [[42]])

        class CopyingArrayProvider:
            shape = source.shape
            dtype = source.dtype
            conversions = 0

            def __array__(self, dtype=None, copy=None):
                self.conversions += 1
                return np.array(source, dtype=dtype, copy=True)

        provider = CopyingArrayProvider()
        masked_source = np.ma.array(source, mask=False)
        masked_out = np.ma.array(np.empty_like(source), mask=False)
        arguments = {
            "src_transform": cugeo.raster.Affine(10, 0, 499995, 0, 10, -5),
            "src_crs": 32631,
            "dst_transform": cugeo.raster.Affine(0.001, 0, 2.9995, 0, 0.001, -0.0005),
            "dst_crs": 4326,
        }
        with mock.patch.object(_facade._core, "Reproject") as constructor:
            with self.assertRaisesRegex(
                TypeError, "source must be an exact NumPy ndarray"
            ):
                cugeo.raster.warp.reproject(
                    masked_source, destination=np.empty_like(source), **arguments
                )
            with self.assertRaisesRegex(
                TypeError, "destination must be an exact NumPy ndarray"
            ):
                cugeo.raster.warp.reproject(source, destination=masked_out, **arguments)
            with self.assertRaisesRegex(
                TypeError, "destination must be an exact NumPy ndarray"
            ):
                cugeo.raster.warp.reproject(source, destination=provider, **arguments)
        constructor.assert_not_called()
        self.assertEqual(provider.conversions, 0)

        from osgeo import gdal, osr
        gdal.UseExceptions()
        self.assertEqual(gdal.VersionInfo("RELEASE_NAME"), "3.8.4")
        geographic, projected = osr.SpatialReference(), osr.SpatialReference()
        geographic.ImportFromEPSG(4326)
        projected.ImportFromEPSG(32631)
        for reference in (geographic, projected):
            reference.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        oracle = osr.CoordinateTransformation(geographic, projected)
        for longitude, latitude in ((20, 0), (3, 100)):
            with self.subTest(longitude=longitude, latitude=latitude):
                try:
                    x, y, _ = oracle.TransformPoint(longitude, latitude)
                except RuntimeError:
                    self.assertNotEqual(gdal.GetLastErrorNo(), 0)
                    expected_status = cugeo.raster.diagnostics.PixelStatus.COORDINATE_FAILURE
                else:
                    self.assertTrue(np.isfinite((x, y)).all())
                    column, row = ((x - 499995) / 10, (y + 5) / 10)
                    self.assertFalse(0 <= column < 1 and 0 <= row < 1)
                    expected_status = cugeo.raster.diagnostics.PixelStatus.OUTSIDE_SOURCE
                rejected = cugeo.raster.lowlevel.Reproject(
                    source.shape, (1, 1), source.dtype,
                    source_transform=Affine.from_gdal(499995, 10, 0, -5, 0, 10),
                    destination_transform=Affine.from_gdal(
                        longitude - 0.0005, 0.001, 0, latitude - 0.0005, 0, 0.001),
                    source_crs=32631, destination_crs=4326, output_fill=65535,
                )
                try:
                    output, valid, status = rejected.warp(source, return_status=True)
                finally:
                    rejected.close()
                np.testing.assert_array_equal(output, [[65535]])
                np.testing.assert_array_equal(valid, False)
                np.testing.assert_array_equal(status, expected_status)



if __name__ == "__main__":
    unittest.main()
