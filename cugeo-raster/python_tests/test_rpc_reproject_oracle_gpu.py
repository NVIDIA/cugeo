# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand complete RPC device pixels and bounded native Band composition."""

from dataclasses import replace
import os
import unittest

import numpy as np

import cugeo.raster as raster
from cugeo.raster.warp import reproject
from python_tests.test_rpc_reproject_oracle import Corpus,compare,compare_windows

try:
    import cupy as cp
except ImportError:
    cp = None


@unittest.skipUnless(cp is not None and os.environ.get("CUGEO_RASTER_RPC_CUDA_TESTS")=="1",
                     "on-demand complete RPC CUDA warp corpus")
class RpcWarpDeviceOracle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.corpus = Corpus()
        cls.addClassCleanup(cls.corpus.close)

    def host(self,result):
        return replace(result,data=result.data.get(),status=result.status.get(),validity=result.validity.get())

    def test_complete_device_waves_under_a_real_storage_cap(self):
        case = max(self.corpus.payload["cases"],key=lambda c:np.prod(c["shape"]))
        options = self.corpus.options(case)
        options["dst_transform"] = raster.Affine.from_gdal(*case["grid"])
        with cp.cuda.Stream(non_blocking=True) as stream, raster.open(self.corpus.images[case["dtype"]]) as reader:
            source = raster.band(reader,[1,2,3])
            output = cp.empty(case["shape"],dtype=case["dtype"])
            whole = reproject(source,output,preferred_shape=case["shape"][-2:],stream=stream,return_receipt=True,**options)
            cap = whole.receipt.file["known_peak_bytes"]*3//4
            result = reproject(source,output,preferred_shape=case["shape"][-2:],stream=stream,
                               memory_budget_bytes=cap,return_receipt=True,**options)
            compare(self,self.host(result),case)
            compare_windows(self,result.receipt,case)
            self.assertGreater(result.receipt.file["split_count"],0)
            self.assertLessEqual(result.receipt.file["known_peak_bytes"],cap)
            print("RPC CUDA cap:",cap,"whole peak:",whole.receipt.file["known_peak_bytes"],
                  "bounded waves:",result.receipt.file["wave_count"])

    def test_complete_device_array_and_band_populations(self):
        count = 0
        stream = cp.cuda.Stream(non_blocking=True)
        with stream:
            sources = {dtype:cp.asarray(source) for dtype,source in self.corpus.sources.items()}
            for case in self.corpus.payload["cases"]:
                with self.subTest(dtype=case["dtype"],options=case["options"],grid=case["grid_kind"],method=case["method"]):
                    bands,height,width = case["shape"]
                    backing = cp.full((height*2,width*2,bands),71,dtype=case["dtype"])
                    output = backing[::2,::2,:].transpose(2,0,1)
                    result = reproject(sources[case["dtype"]],output,stream=stream,**self.corpus.options(case))
                    self.assertIs(result.data,output)
                    stream.synchronize()
                    compare(self,self.host(result),case)
                    np.testing.assert_array_equal(backing[1::2].get(),71)
                    np.testing.assert_array_equal(backing[::2,1::2].get(),71)
                    with raster.open(self.corpus.images[case["dtype"]]) as reader:
                        result = reproject(raster.band(reader,[1,2,3]),output,preferred_shape=(13,17),
                            stream=stream,return_receipt=True,**self.corpus.options(case))
                        compare(self,self.host(result),case)
                        compare_windows(self,result.receipt,case)
                        self.assertLessEqual(result.receipt.file["known_peak_bytes"],64*1024*1024)
                        self.assertEqual(result.receipt.file["completed_pixels"],height*width)
                        self.assertGreater(result.receipt.file["wave_count"],0)
                        self.assertIsNone(result.receipt.file["foreign_device_bytes"])
                        self.assertGreater(result.receipt.host_to_device_transfer_bytes,0)
                    count += 2*output.size
        self.assertGreater(count,0)
        print(f"RPC complete device array/Band oracle: {len(self.corpus.payload['cases'])} cases, {count} samples")

    def test_allocated_suggested_array_and_file_populations(self):
        count = 0
        stream = cp.cuda.Stream(non_blocking=True)
        with stream:
            sources = {dtype:cp.asarray(source) for dtype,source in self.corpus.sources.items()}
            for case in self.corpus.payload["cases"]:
                if case["grid_kind"] != "suggested":continue
                with self.subTest(dtype=case["dtype"],options=case["options"],method=case["method"]):
                    result = reproject(sources[case["dtype"]],stream=stream,**self.corpus.options(case))
                    stream.synchronize()
                    compare(self,self.host(result),case)
                    with raster.open(self.corpus.images[case["dtype"]]) as reader:
                        result = reproject(raster.band(reader,[1,2,3]),stream=stream,return_receipt=True,
                            preferred_shape=(13,17),**self.corpus.options(case))
                        compare(self,self.host(result),case)
                    count += 2*int(np.prod(case["shape"]))
        self.assertGreater(count,0)
        print(f"RPC allocated device array/file oracle: {count} samples")
