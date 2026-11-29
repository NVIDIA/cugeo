# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge metadata and on-demand production bindings against pinned GDAL samples."""

from affine import Affine
import os
from pathlib import Path
import unittest

import numpy as np
import cugeo.raster
from cugeo.raster import _core
from cugeo.raster.io.jpeg2000 import Jpeg2000Source, Jpeg2000RejectedError, Jpeg2000RejectionReason
from scripts.generate_jpeg2000_components import verify
from python_tests.image_storage import bip_fixture_empty, bip_fixture_full, bip_chw_empty, fixture_pixels

DIRECTORY = Path(__file__).resolve().parents[1] / "tests/data/jpeg2000_components"
RUN = os.environ.get("CUGEO_RASTER_RUN_COMPONENTS_GPU") == "1"


class ComponentMetadataTests(unittest.TestCase):
    def test_every_generated_source_is_inspectable_without_decoder_work(self):
        for fixture in verify(DIRECTORY):
            shape = fixture["structure"]
            with self.subTest(source=fixture["id"]), Jpeg2000Source(DIRECTORY / fixture["artifact"]["path"]) as source:
                self.assertEqual((source.info.width, source.info.height, source.info.components, source.info.precision),
                                 (shape["width"], shape["height"], shape["components"], shape["sample_bits"]))
                if not _core.capabilities()["nvjpeg2k"]:
                    with self.assertRaises(Jpeg2000RejectedError) as caught:
                        source.prepare_device(context=3, stream=4, max_compressed_bytes=1 << 20)
                    self.assertEqual(caught.exception.code, 2)
                    self.assertEqual(caught.exception.receipt.first_rejection, Jpeg2000RejectionReason.BACKEND_UNAVAILABLE)


@unittest.skipUnless(RUN, "requires admitted CUDA/nvJPEG2000 build")
class ComponentGpuTests(unittest.TestCase):
    def test_scalar_roi_batch_and_affine_keep_every_component(self):
        import cupy as cp
        from cugeo.raster.io.jpeg2000 import _current_cuda_context
        stream = cp.cuda.Stream(non_blocking=True)
        with stream:
            context = _current_cuda_context()
            for fixture in verify(DIRECTORY):
                shape = fixture["structure"]
                path = DIRECTORY / fixture["artifact"]["path"]
                expected = np.fromfile(DIRECTORY / fixture["oracle"]["pixels"]["path"], dtype=np.uint8).reshape(
                    shape["height"], shape["width"], shape["components"])
                with self.subTest(source=fixture["id"]), Jpeg2000Source(path) as source:
                    options = dict(context=context, stream=stream.ptr, max_compressed_bytes=1 << 20)
                    if os.environ.get("CUGEO_RASTER_COMPONENTS_OLD_SDK") == "1" and source.info.components == 9:
                        with self.assertRaises(Jpeg2000RejectedError) as caught:
                            source.prepare_device(**options)
                        self.assertEqual(caught.exception.code, 2)
                        self.assertEqual(caught.exception.receipt.first_rejection, Jpeg2000RejectionReason.BACKEND_REJECTED)
                        windows = ((3, 4, 13, 11),)
                        for layout in ("bip", "bsq"):
                            batch_shape = (1, 11, 13, 9) if layout == "bip" else (1, 9, 11, 13)
                            for submit in (False, True):
                                with self.subTest(layout=layout, submit=submit):
                                    batch = (bip_fixture_full((1, 11, 13, 9), 0xa5, cp.uint8) if layout == "bip"
                                             else cp.full((1, 9, 11, 13), 0xa5, dtype=cp.uint8))
                                    method = source.submit_many_device_into if submit else source.read_many_device_into
                                    with self.assertRaises(_core.CugeoRasterError) as rejected:
                                        method(batch, windows, **options)
                                    np.testing.assert_array_equal(batch.get(), 0xa5)
                                    self.assertEqual(rejected.exception.code, 2)
                        with self.assertRaises(_core.CugeoRasterError) as rejected:
                            source.prepare_affine_device(destination_shape=(11, 13),
                                destination_to_source=Affine.from_gdal(*(3, 1, 0, 4, 0, 1)), **options)
                        self.assertEqual(rejected.exception.code, 2)
                        with cugeo.raster.open(path) as dataset:
                            output = bip_fixture_full(expected.shape, 0xa5, cp.uint8)
                            with self.assertRaises(_core.CugeoRasterError) as rejected:
                                dataset.read(out=output,  stream=stream.ptr)
                            np.testing.assert_array_equal(output.get(), 0xa5)
                            self.assertEqual(rejected.exception.code, 2)
                        continue
                    with source.prepare_device(**options) as prepared:
                        for padding in (0, 13):
                            backing = cp.full((expected.shape[0], expected.shape[1] + padding, expected.shape[2]), 0xa5, dtype=cp.uint8)
                            output = backing[:, :expected.shape[1], :].transpose(2, 0, 1)
                            with prepared.read_device_into(output) as execution:
                                execution.wait()
                            self.assertEqual(output.shape, (expected.shape[2], *expected.shape[:2]))
                            self.assertEqual(output.strides[::2], (1, expected.shape[2]))
                            np.testing.assert_array_equal(fixture_pixels(output.get()), expected)
                            np.testing.assert_array_equal(backing[:, expected.shape[1]:].get(), 0xa5)
                    windows = ((3, 4, 13, 11), (3, 4, 13, 11), (0, 0, 13, 11))
                    batch = bip_fixture_empty((len(windows), 11, 13, expected.shape[2]), cp.uint8)
                    receipt = source.read_many_device_into(batch, tuple(_core.Window(*fields) for fields in windows),  **options)
                    self.assertFalse(receipt.fallback)
                    np.testing.assert_array_equal(fixture_pixels(batch.get()), np.stack([expected[y:y+h, x:x+w] for x, y, w, h in windows]))
                    with source.prepare_affine_device(destination_shape=(11, 13),
                            destination_to_source=Affine.from_gdal(3, 1, 0, 4, 0, 1), **options) as prepared:
                        scratch = bip_chw_empty(prepared.scratch_shape, cp.uint8)
                        output = bip_fixture_empty((11, 13, expected.shape[2]), cp.uint8)
                        status = cp.empty((11, 13), dtype=cp.uint8)
                        with prepared.enqueue(decode_scratch=scratch, destination=output, status=status) as execution:
                            execution.wait()
                        np.testing.assert_array_equal(fixture_pixels(output.get()), expected[4:15, 3:16])
                        np.testing.assert_array_equal(status.get(), 0)
