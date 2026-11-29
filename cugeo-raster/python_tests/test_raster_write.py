# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import pathlib
import tempfile
import unittest

import numpy as np

import cugeo.raster


class TestRasterWrite(unittest.TestCase):
    def profile(self, width, height, *, compression="lzw", **options):
        rows_per_strip = options.pop("rows_per_strip", 2)
        return cugeo.raster.RasterWriteProfile(
            driver="GTiff",
            width=width,
            height=height,
            count=3,
            dtype="uint16",
            transform=cugeo.raster.Affine(10.0, 0.0, 500_000.0, 0.0, -10.0, 4_200_000.0),
            crs=cugeo.raster.CRS.from_epsg(32631),
            pixel_interpretation="area",
            nodata=0,
            colorinterp=("red", "green", "blue"),
            scales=(0.25, 0.5, None),
            offsets=(-10.0, 2.0, None),
            compression=compression,
            rows_per_strip=rows_per_strip,
            **options,
        )

    def test_context_writer_round_trip_and_receipt(self):
        height, width = 5, 7
        source = np.arange(height * width * 3, dtype=np.uint16).reshape(
            height, width, 3
        ).transpose(2, 0, 1)
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "result.tif"
            with cugeo.raster.open(path, "w", profile=self.profile(width, height)) as writer:
                writer.write(source)
            receipt = writer.receipt
            self.assertTrue(receipt.reopened)
            self.assertTrue(receipt.atomically_published)
            self.assertEqual(receipt.driver, "GTiff")
            self.assertEqual(receipt.backend, "portable-host")
            self.assertEqual(receipt.compression, "lzw")
            self.assertEqual(receipt.chunk_count, 3)
            self.assertEqual(receipt.logical_bytes, source.nbytes)
            self.assertEqual(receipt.host_to_device_bytes, 0)
            self.assertEqual(receipt.device_to_host_bytes, 0)
            self.assertGreater(receipt.codec_encode_ns, 0)
            self.assertGreater(receipt.encoded_write_ns, 0)
            self.assertGreater(receipt.container_assembly_ns, 0)
            self.assertGreater(receipt.file_sync_ns, 0)
            self.assertGreater(receipt.verification_ns, 0)
            self.assertGreater(receipt.publication_ns, 0)
            with cugeo.raster.open(path) as dataset:
                actual = dataset.read(out=np.empty_like(source))
                np.testing.assert_array_equal(actual, source)
                self.assertEqual(dataset.crs.to_epsg(), 32631)
                self.assertEqual(dataset.nodata, 0.0)
                bands = dataset.metadata.images[0].band_info
                self.assertEqual(bands[0].scale, 0.25)
                self.assertEqual(bands[0].offset, -10.0)

    def test_context_writer_accepts_padded_input(self):
        height, width = 19, 17
        padded = np.full((height, 23, 3), 65535, dtype=np.uint16)
        source = padded[:, :width, :].transpose(2, 0, 1)
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "tiled.tif"
            profile = self.profile(
                width,
                height,
                compression="deflate",
                rows_per_strip=None,
                block_shape=(16, 16),
                bigtiff="yes",
            )
            with cugeo.raster.open(path, "w", profile=profile) as destination:
                self.assertIsNone(destination.write(source))
                self.assertIsNone(destination.receipt)
                self.assertFalse(path.exists())
            receipt = destination.receipt
            self.assertEqual(receipt.container, "bigtiff")
            self.assertEqual(receipt.block_layout, "tiles")
            with cugeo.raster.open(path) as dataset:
                np.testing.assert_array_equal(dataset.read(out=np.empty_like(source)), source)

    def test_cog_writes_owned_nearest_overview_pyramid(self):
        height, width = 129, 257
        source = np.arange(height * width, dtype=np.uint16).reshape(1, height, width)
        profile = cugeo.raster.RasterWriteProfile(
            driver="COG",
            width=width,
            height=height,
            count=1,
            dtype="uint16",
            transform=cugeo.raster.Affine(2.0, 0.0, 400_000.0, 0.0, -2.0, 4_900_000.0),
            crs=cugeo.raster.CRS.from_epsg(32618),
            pixel_interpretation="area",
            nodata=0,
            colorinterp=("gray",),
            compression="lzw",
            block_shape=(64, 64),
            overview_factors=(2, 4, 8),
            overview_resampling=cugeo.raster.enums.Resampling.nearest,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "result.tif"
            with cugeo.raster.open(path, "w", profile=profile) as writer:
                writer.write(source)
            receipt = writer.receipt
            self.assertEqual(receipt.driver, "COG")
            self.assertEqual(receipt.overview_count, 3)
            self.assertEqual(receipt.overview_resampling, "nearest")
            with cugeo.raster.open(path) as dataset:
                self.assertEqual(
                    tuple(
                        image.index
                        for image in dataset.metadata.images
                        if image.role == "overview"
                    ),
                    (1, 2, 3),
                )
                for image, factor in ((1, 2), (2, 4), (3, 8)):
                    expected = source[0, ::factor, ::factor]
                    output = np.empty(expected.shape, dtype=np.uint16)
                    np.testing.assert_array_equal(
                        dataset.read(1, image=image, out=output),
                        expected,
                    )

    def test_cog_dtype_mismatch_preserves_writer_for_retry(self):
        source = np.arange(3 * 17 * 17, dtype=np.uint16).reshape(3, 17, 17)
        profile = dataclasses.replace(
            self.profile(17, 17, rows_per_strip=None, block_shape=(16, 16)),
            driver="COG", overview_factors=(2,),
            overview_resampling=cugeo.raster.enums.Resampling.nearest,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "retry.tif"
            path.write_bytes(b"prior destination")
            with cugeo.raster.open(path, "w", profile=profile) as writer:
                with self.assertRaises(cugeo.raster.UnsupportedError) as refused:
                    writer.write(source.astype(np.float32))
                self.assertEqual(refused.exception.code, 2)
                self.assertEqual(path.read_bytes(), b"prior destination")
                writer.write(source)
            with cugeo.raster.open(path) as dataset:
                np.testing.assert_array_equal(dataset.read(out=np.empty_like(source)), source)

    def test_failed_preflight_leaves_existing_target_unchanged(self):
        source = np.zeros((3, 2, 2), dtype=np.uint16)
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "existing.tif"
            path.write_bytes(b"keep-me")
            profile = self.profile(2, 2)
            with self.assertRaises(ValueError):
                with cugeo.raster.open(path, "w", profile=profile) as writer:
                    writer.write(source[:2])
            self.assertEqual(path.read_bytes(), b"keep-me")

    def test_jp2_profile_resolves_lossless_codec_and_rejects_tiff_options(self):
        profile = cugeo.raster.RasterWriteProfile(
            driver="nvJPEG2000",
            width=32,
            height=24,
            count=1,
            dtype="uint8",
            transform=cugeo.raster.Affine(
                10.0, 0.0, 590_590.0, 0.0, -10.0, 5_790_520.0
            ),
            crs=cugeo.raster.CRS.from_epsg(32631),
            pixel_interpretation="area",
            colorinterp=("gray",),
        )
        self.assertEqual(profile.compression, "auto")
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(cugeo.raster.UnsupportedError) as caught:
                cugeo.raster.open(pathlib.Path(directory) / "invalid.jp2", "w",
                                  profile=dataclasses.replace(profile, block_shape=(16, 16)))
            self.assertEqual(caught.exception.code, 2)

    def test_invalid_affine_preflight_preserves_existing_target(self):
        source = np.zeros((3, 2, 2), dtype=np.uint16)
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "existing.tif"
            path.write_bytes(b"keep-me")
            for transform in (cugeo.raster.Affine.scale(0, 1),
                              cugeo.raster.Affine.scale(float("nan")),
                              cugeo.raster.Affine.scale(float("inf"))):
                profile = dataclasses.replace(self.profile(2, 2), transform=transform)
                with self.assertRaises(ValueError) as caught:
                    with cugeo.raster.open(path, "w", profile=profile) as writer:
                        writer.write(source)
                self.assertEqual(caught.exception.code, 1)
                self.assertEqual(path.read_bytes(), b"keep-me")


if __name__ == "__main__":
    unittest.main()
