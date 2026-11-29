# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier complete RPC pixels, masks, grids and bounded file windows."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

import cugeo.raster as raster
from cugeo.raster import Affine
from cugeo.raster.warp import reproject
from scripts.generate_rpc_reproject import load_payload


class Corpus:
    def __init__(self):
        self.payload = load_payload()
        self.directory = tempfile.TemporaryDirectory()
        self.resources = {}
        for name,value in self.payload["resources"].items():
            path = Path(self.directory.name)/("us_nga_egm96_15.tif" if name == "GEOID" else name+".tif")
            path.write_bytes(bytes.fromhex(value));self.resources[name]=path
        self.resources["GRID_DIRECTORY"] = Path(self.directory.name)
        self.images,self.sources = {},{}
        for dtype,image in self.payload["images"].items():
            path = Path(self.directory.name)/(dtype+".tif")
            path.write_bytes(bytes.fromhex(image["tiff"]))
            self.images[dtype] = path
            self.sources[dtype] = np.asarray(image["pixels"],dtype=dtype)

    def close(self):
        self.directory.cleanup()

    def options(self,case):
        options = {k:str(self.resources[v[1:]]) if v.startswith("$") else v for k,v in case["options"].items()}
        options.update(rpcs=self.payload["metadata"],src_crs=3857,dst_crs=case["target"],
            src_nodata=0,resampling=case["method"],return_status=True)
        if case["grid_kind"] in ("explicit","fine"):
            options["dst_transform"] = Affine.from_gdal(*case["grid"])
        return options


def compare(test,result,case,*,pixels=None):
    expected = np.asarray(case["pixels"] if pixels is None else pixels,dtype=case["dtype"])
    test.assertEqual(result.data.shape,expected.shape)
    test.assertEqual(result.data.dtype,expected.dtype)
    if case["dtype"] == "float32" and case["method"] == 1:
        np.testing.assert_allclose(result.data,expected,atol=1e-5,rtol=1e-6)
    else:
        np.testing.assert_array_equal(result.data,expected)
    np.testing.assert_array_equal(result.status,case["status"])
    np.testing.assert_array_equal(result.validity,np.asarray(case["status"])==0)
    actual = result.transform.to_gdal()
    expected_grid = case["grid"]
    tolerance = 1e-10 if case["target"]=="EPSG:4326" else 1e-6
    np.testing.assert_allclose(actual,expected_grid,atol=tolerance,rtol=1e-12)
    height,width = expected.shape[-2:]
    for rows,columns,offset in ((height,width,.5),(height+1,width+1,0.)):
        yy,xx = np.indices((rows,columns),dtype=np.float64)+offset
        for base in (0,3):
            observed = actual[base]+actual[base+1]*xx+actual[base+2]*yy
            reference = expected_grid[base]+expected_grid[base+1]*xx+expected_grid[base+2]*yy
            np.testing.assert_allclose(observed,reference,atol=tolerance,rtol=1e-12)


def compare_windows(test, receipt, case):
    _,height,width = case["shape"]
    covered = np.zeros((height,width),dtype=np.uint8)
    waves = receipt.file["waves"]
    test.assertTrue(waves)
    contributors = 0
    for wave in waves:
        x,y,w,h = wave["destination"]
        covered[y:y+h,x:x+w] += 1
        points = [point for row in range(y,y+h) for col in range(x,x+w)
                  for point in case["footprints"][row*width+col]]
        contributors += len(points)
        if points:
            sx,sy,sw,sh = wave["source"]
            for px,py,weight in points:
                test.assertGreater(weight,0)
                test.assertTrue(sx <= px < sx+sw and sy <= py < sy+sh)
        else:
            test.assertIsNone(wave["source"])
    np.testing.assert_array_equal(covered,1)
    test.assertEqual(receipt.file["completed_pixels"],height*width)
    test.assertTrue(receipt.file["complete"])
    return contributors


class RpcWarpOracle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.corpus = Corpus()
        cls.addClassCleanup(cls.corpus.close)

    def test_complete_wave_splitting_under_a_real_storage_cap(self):
        case = max(self.corpus.payload["cases"],key=lambda c:np.prod(c["shape"]))
        options = self.corpus.options(case)
        options["dst_transform"] = Affine.from_gdal(*case["grid"])
        output = np.empty(case["shape"],dtype=case["dtype"])
        with raster.open(self.corpus.images[case["dtype"]]) as reader:
            source = raster.band(reader,[1,2,3])
            whole = reproject(source,output,preferred_shape=case["shape"][-2:],return_receipt=True,**options)
            cap = whole.receipt.file["known_peak_bytes"]//2
            result = reproject(source,output,preferred_shape=case["shape"][-2:],
                               memory_budget_bytes=cap,return_receipt=True,**options)
            compare(self,result,case)
            compare_windows(self,result.receipt,case)
            self.assertGreater(result.receipt.file["split_count"],0)
            self.assertLessEqual(result.receipt.file["known_peak_bytes"],cap)
            print("RPC host cap:",cap,"whole peak:",whole.receipt.file["known_peak_bytes"],
                  "bounded waves:",result.receipt.file["wave_count"])

    def test_all_array_pixels_status_grids_and_strides(self):
        count = 0
        for case in self.corpus.payload["cases"]:
            with self.subTest(dtype=case["dtype"],options=case["options"],grid=case["grid_kind"],method=case["method"]):
                bands,height,width = case["shape"]
                backing = np.full((height*2,width*2,bands),71,dtype=case["dtype"])
                output = backing[::2,::2,:].transpose(2,0,1)
                result = reproject(self.corpus.sources[case["dtype"]],output,**self.corpus.options(case))
                self.assertIs(result.data,output)
                compare(self,result,case)
                np.testing.assert_array_equal(backing[1::2],71)
                np.testing.assert_array_equal(backing[::2,1::2],71)
                count += output.size
        self.assertGreater(count,0)
        print(f"RPC array oracle: {len(self.corpus.payload['cases'])} cases, {count} samples")

    def test_all_band_pixels_bounded_partial_windows(self):
        count = 0
        for case in self.corpus.payload["cases"]:
            with self.subTest(dtype=case["dtype"],options=case["options"],grid=case["grid_kind"],method=case["method"]), raster.open(self.corpus.images[case["dtype"]]) as reader:
                output = np.empty(case["shape"],dtype=case["dtype"])
                result = reproject(raster.band(reader,[1,2,3]),output,preferred_shape=(13,17),return_receipt=True,**self.corpus.options(case))
                self.assertIs(result.data,output)
                compare(self,result,case)
                compare_windows(self,result.receipt,case)
                count += output.size
        self.assertGreater(count,0)
        print(f"RPC Band oracle: {len(self.corpus.payload['cases'])} cases, {count} samples")

    def test_allocated_suggested_arrays_and_band_selection(self):
        count = 0
        for case in self.corpus.payload["cases"]:
            if case["grid_kind"] != "suggested":continue
            with self.subTest(dtype=case["dtype"],options=case["options"],method=case["method"]):
                result = reproject(self.corpus.sources[case["dtype"]],**self.corpus.options(case))
                compare(self,result,case);count += result.data.size
        self.assertGreater(count,0)
        case = self.corpus.payload["cases"][0]
        with raster.open(self.corpus.images[case["dtype"]]) as reader:
            for indexes,expected in (([3,1,3],np.asarray(case["pixels"])[[2,0,2]]),(2,np.asarray(case["pixels"])[1])):
                output = np.empty(expected.shape,dtype=case["dtype"])
                result = reproject(raster.band(reader,indexes),output,**self.corpus.options(case))
                compare(self,result,case,pixels=expected)
        print(f"RPC allocated array oracle: {count} samples; ordered/repeated/scalar Band selections")
