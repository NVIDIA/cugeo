# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand ordinary RPC CUDA pixel and completion qualification."""

import os
import unittest

import numpy as np

from python_tests import test_rpc_reproject as fixtures
from cugeo.raster.warp import reproject

try:
    import cupy as cp
except ImportError:
    cp = None


@unittest.skipUnless(cp is not None and os.environ.get("CUGEO_RASTER_RPC_CUDA_TESTS") == "1",
                     "on-demand ordinary RPC CUDA qualification")
class RpcReprojectCuda(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.RpcReproject()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)

    def test_independent_pixels_current_default_explicit_and_producers(self):
        fixture = self.fixture
        for stream in (None, 0, 1, 2, cp.cuda.Stream(non_blocking=True)):
            current = cp.cuda.Stream(non_blocking=True)
            producer = cp.cuda.Stream(non_blocking=True)
            with producer:
                source = cp.asarray(fixture.source)
            class Produced:
                @property
                def __cuda_array_interface__(self):
                    result = dict(source.__cuda_array_interface__)
                    result["stream"] = producer.ptr
                    return result
            with current:
                output = cp.empty(fixture.payload["shape"], dtype=cp.uint16)
                result = reproject(Produced(), output, rpcs=fixture.metadata,
                    src_crs=3857, dst_crs=4326, dst_transform=fixture.transform,
                    RPC_DEM=str(fixture.dem), stream=stream, return_status=True)
                self.assertIs(result.data, output)
                selected = current if stream is None else cp.cuda.ExternalStream(stream if isinstance(stream, int) else stream.ptr)
                selected.synchronize()
                np.testing.assert_array_equal(output.get(), fixture.payload["pixels"])
                np.testing.assert_array_equal(result.status.get(), fixture.payload["status"])
                np.testing.assert_array_equal(result.validity.get(), True)

    def test_constant_height_receipt_and_preserve(self):
        fixture = self.fixture
        stream = cp.cuda.Stream(non_blocking=True)
        with stream:
            source = cp.asarray(fixture.source).reshape(1, 128, 128)
            output = cp.empty(fixture.payload["shape"], dtype=cp.uint16)
            result = reproject(source, output, rpcs=fixture.metadata,
                src_crs=4326, dst_crs=4326, dst_transform=fixture.transform,
                RPC_HEIGHT=160, stream=stream, return_status=True, return_receipt=True)
            self.assertIsNotNone(result.receipt)
            np.testing.assert_array_equal(output.get(), fixture.payload["pixels"])
            source.fill(0)
            output.fill(61)
            result = reproject(source, output, rpcs=fixture.metadata,
                src_crs=4326, dst_crs=4326, dst_transform=fixture.transform,
                src_nodata=0, init_dest_nodata=False, stream=stream,
                return_status=True)
            stream.synchronize()
            np.testing.assert_array_equal(output.get(), 61)
            np.testing.assert_array_equal(result.status.get(), 2)
            np.testing.assert_array_equal(result.validity.get(), False)

    def test_native_file_band_device_windows(self):
        from pathlib import Path
        import cugeo.raster as raster
        fixture = self.fixture
        image = Path(fixture.directory.name) / "image.tif"
        image.write_bytes(bytes.fromhex(fixture.payload["image"]))
        with raster.open(image) as reader:
            for stream in (None, 0, 1, 2, cp.cuda.Stream(non_blocking=True)):
                current = cp.cuda.Stream(non_blocking=True)
                with current:
                    output = cp.empty(fixture.payload["shape"], dtype=cp.uint16)
                    result = reproject(raster.band(reader,1),output,rpcs=fixture.metadata,
                        dst_crs=4326,dst_transform=fixture.transform,RPC_DEM=str(fixture.dem),
                        preferred_shape=(2,3),stream=stream,return_status=True,return_receipt=True)
                    self.assertIs(result.data,output)
                    np.testing.assert_array_equal(output.get(),fixture.payload["pixels"])
                    np.testing.assert_array_equal(result.status.get(),fixture.payload["status"])
                    np.testing.assert_array_equal(result.validity.get(),True)
                    self.assertEqual(result.receipt.file["completed_pixels"],63)
                    self.assertGreater(result.receipt.file["wave_count"],1)
                    self.assertGreater(result.receipt.file["host_to_device_bytes"],0)
                    self.assertTrue(all(w["source"] != [0,0,128,128] for w in result.receipt.file["waves"]))
