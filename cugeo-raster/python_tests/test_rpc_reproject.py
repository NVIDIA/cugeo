# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier ordinary RPC pixels against independent GDAL 3.8.4 payloads."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from cugeo.raster import Affine
from cugeo.raster.warp import reproject
from cugeo.raster.errors import UnsupportedError, RasterIOError

DATA = Path(__file__).resolve().parents[1] / "tests/data"


def rational_pole_case():
    def coefficients(values):
        return " ".join(str(values.get(i,0)) for i in range(20))
    metadata = dict(LINE_NUM_COEFF=coefficients({2:1}),
                    LINE_DEN_COEFF=coefficients({0:1}),
                    SAMP_NUM_COEFF=coefficients({1:1,3:.25}),
                    SAMP_DEN_COEFF=coefficients({0:1,1:-2}))
    status = np.tile([0,0,5,1,1],(3,1)).astype(np.uint8)
    pixels = np.full((3,5),51,dtype=np.uint16)
    pixels[:,:2] = np.arange(3)[:,None]*139+np.array([0,97])
    return metadata,Affine(.5,0,-.75,0,1,-.5),pixels,status


def scattered_file_case(path):
    from fractions import Fraction
    from python_tests.test_nvcomp_deflate_gpu import _write_deflate_tiff
    side = 2048
    source = np.fromfunction(lambda y,x:(31*y+17*x)%65521,(side,side)).astype(np.uint16)
    _write_deflate_tiff(path,source,tile=16)
    def coefficients(values):
        return " ".join(str(values.get(i,0)) for i in range(20))
    metadata = dict(LINE_NUM_COEFF=coefficients({2:1,7:1000}),
        LINE_DEN_COEFF=coefficients({0:1}),SAMP_NUM_COEFF=coefficients({1:-1,11:1}),
        SAMP_DEN_COEFF=coefficients({0:1}),LINE_OFF="1024",SAMP_OFF="1024",SAMP_SCALE="1000")
    expected = []
    for i in range(65):
        longitude = Fraction(i-32,32)
        column = 1024+1000*(longitude**3-longitude)+Fraction(1,2)
        row = 1024+1000*longitude**2+Fraction(1,2)
        expected.append((31*(row.numerator//row.denominator)+17*(column.numerator//column.denominator))%65521)
    return metadata,Affine(1/32,0,-1-1/64,0,1,-.5),np.asarray([expected],dtype=np.uint16)


class RpcReproject(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.payload = json.loads((DATA / "rpc_pixels.json").read_text())["payload"]
        self.metadata = json.loads((DATA / "rpc_transforms.json").read_text())["payload"]["metadata"]
        self.dem = Path(self.directory.name) / "dem.tif"
        self.dem.write_bytes(bytes.fromhex(self.payload["dem"]))
        self.source = np.fromfunction(lambda y, x: (97*x + 139*y) % 65500, (128, 128)).astype(np.uint16)
        self.transform = Affine.from_gdal(*self.payload["transform"])

    def call(self, source, destination=None, **options):
        return reproject(source, destination, rpcs=self.metadata,
                         src_crs=4326, dst_crs=4326,
                         RPC_DEM=str(self.dem), **options)

    def test_supplied_pixels_status_strides_and_unrelated_wrapper_crs(self):
        for dtype in (np.uint8, np.uint16, np.float32):
            # UInt8 uses a different stored sample population; its independent
            # expected nearest values use the source's exact modular cast.
            expected = np.asarray(self.payload["pixels"]).astype(dtype)
            for chw in (False, True):
                source = self.source.astype(dtype)
                if chw:
                    source = source.reshape(1, 128, 128)
                backing = np.full((14, 18), 71, dtype=dtype)
                output = backing[::2, ::2]
                result = reproject(source, output, rpcs=self.metadata,
                    src_crs=3857, dst_crs=4326, dst_transform=self.transform,
                    RPC_DEM=str(self.dem), return_status=True)
                self.assertIs(result.data, output)
                self.assertEqual(result.transform, self.transform)
                np.testing.assert_array_equal(result.data, expected)
                np.testing.assert_array_equal(result.status, self.payload["status"])
                np.testing.assert_array_equal(result.validity, True)
                np.testing.assert_array_equal(backing[1::2], 71)
                np.testing.assert_array_equal(backing[::2, 1::2], 71)

    def test_no_dem_constant_height_matches_independent_dem_plane(self):
        output = np.empty(self.payload["shape"], dtype=np.uint16)
        result = reproject(self.source, output, rpcs=self.metadata,
            src_crs=4326, dst_crs=4326, dst_transform=self.transform,
            RPC_HEIGHT=160, return_status=True, return_receipt=True)
        np.testing.assert_array_equal(result.data, self.payload["pixels"])
        np.testing.assert_array_equal(result.status, self.payload["status"])
        self.assertIsNotNone(result.receipt)

    def test_coordinate_failure_and_unused_no_dem_scale(self):
        import cugeo.raster as raster
        image = Path(self.directory.name)/"image.tif"
        image.write_bytes(bytes.fromhex(self.payload["image"]))
        with raster.open(image) as reader:
            for source in (self.source,raster.band(reader,1)):
                for scale in (float("inf"),float("nan")):
                    output = np.empty(self.payload["shape"],dtype=np.uint16)
                    result = reproject(source,output,rpcs=self.metadata,src_crs=3857,
                        dst_crs=4326,dst_transform=self.transform,RPC_HEIGHT=160,
                        RPC_HEIGHT_SCALE=scale,return_status=True)
                    np.testing.assert_array_equal(result.data,self.payload["pixels"])
                    np.testing.assert_array_equal(result.status,0)
                for initialize in (False,True):
                    output = np.full((2,3),71,dtype=np.uint16)
                    result = reproject(source,output,rpcs=self.metadata,src_crs=4326,
                        dst_crs=32632,dst_transform=Affine(1,0,1e30,0,1,1e30),
                        dst_nodata=51,init_dest_nodata=initialize,return_status=True)
                    np.testing.assert_array_equal(result.data,51 if initialize else 71)
                    np.testing.assert_array_equal(result.status,3)
                    np.testing.assert_array_equal(result.validity,False)

    def test_direct_domain_defaults_rational_poles_and_failed_point_preserve(self):
        import cugeo.raster as raster
        metadata,grid,pixels,status = rational_pole_case()
        image = Path(self.directory.name)/"image.tif"
        image.write_bytes(bytes.fromhex(self.payload["image"]))
        with raster.open(image) as reader:
            for source in (self.source,raster.band(reader,1)):
                for initialize in (False,True):
                    output = np.full((3,5),51,dtype=np.uint16)
                    result = reproject(source,output,rpcs=metadata,src_crs=3857,dst_crs=4326,
                        dst_transform=grid,RPC_HEIGHT=2,RPC_HEIGHT_SCALE=-7,dst_nodata=51,
                        init_dest_nodata=initialize,return_status=True)
                    np.testing.assert_array_equal(result.data,pixels)
                    np.testing.assert_array_equal(result.status,status)
                    np.testing.assert_array_equal(result.validity,status==0)

    def test_native_decode_failure_keeps_exact_completed_prefix(self):
        import cugeo.raster as raster
        from python_tests.test_nvcomp_deflate_gpu import _write_deflate_tiff,_second_tile
        metadata,_,_,_ = rational_pole_case()
        metadata["SAMP_DEN_COEFF"] = metadata["LINE_DEN_COEFF"]
        pixels = np.fromfunction(lambda y,x:97*x+139*y,(16,32)).astype(np.uint16)
        path = Path(self.directory.name)/"partial.tif"
        _write_deflate_tiff(path,pixels,tile=16)
        corrupt = bytearray(path.read_bytes())
        offset,_,_,_ = _second_tile(corrupt)
        corrupt[offset] = 0
        path.write_bytes(corrupt)
        output = np.full_like(pixels,51)
        with self.assertRaises(raster.CugeoRasterError) as caught:
            reproject(path,output,rpcs=metadata,dst_crs=4326,
                dst_transform=Affine(1,0,-.5,0,1,-.5),preferred_shape=(16,16),return_receipt=True)
        self.assertEqual(caught.exception.code,4)
        np.testing.assert_array_equal(output[:,:16],pixels[:,:16])
        np.testing.assert_array_equal(output[:,16:],51)
        self.assertEqual(caught.exception.receipt["completed_pixels"],256)
        self.assertEqual(caught.exception.receipt["wave_count"],1)
        self.assertFalse(caught.exception.receipt["complete"])

    def test_scattered_file_footprints_fit_without_whole_source_pixels(self):
        path = Path(self.directory.name)/"scattered.tif"
        metadata,grid,expected = scattered_file_case(path)
        output = np.empty_like(expected)
        budget = 2 << 20
        result = reproject(path,output,rpcs=metadata,dst_crs=4326,dst_transform=grid,
            preferred_shape=expected.shape,memory_budget_bytes=budget,
            return_status=True,return_receipt=True)
        np.testing.assert_array_equal(result.data,expected)
        np.testing.assert_array_equal(result.status,0)
        np.testing.assert_array_equal(result.validity,True)
        # File wave/peak receipts: docs/python-api.md, file-backed reprojection.
        self.assertGreater(result.receipt.file["split_count"],0)
        self.assertGreater(result.receipt.file["wave_count"],1)
        self.assertEqual(result.receipt.file["completed_pixels"],expected.size)
        self.assertTrue(result.receipt.file["complete"])
        self.assertLessEqual(result.receipt.file["known_peak_bytes"],budget)
        self.assertLess(max(w["decoded_bytes"] for w in result.receipt.file["waves"]),2048*2048*2)

    def test_scattered_file_minimum_capacity_refuses_before_submission(self):
        # The owned-storage minimum depends on implementation; revisit if storage shrinks.
        from cugeo.raster.errors import ResourceLimitError
        path = Path(self.directory.name)/"scattered.tif"
        metadata,grid,expected = scattered_file_case(path)
        output = np.full_like(expected,197)
        with self.assertRaises(ResourceLimitError) as caught:
            reproject(path,output,rpcs=metadata,dst_crs=4326,dst_transform=grid,
                preferred_shape=expected.shape,memory_budget_bytes=600000,
                return_status=True,return_receipt=True)
        self.assertEqual(caught.exception.code,8)
        np.testing.assert_array_equal(output,197)
        # Partial-work receipt contract: docs/python-api.md, file-backed reprojection.
        self.assertEqual(caught.exception.receipt["submitted_pixels"],0)
        self.assertEqual(caught.exception.receipt["completed_pixels"],0)

    def test_tiled_destination_origin_and_nodata_preservation(self):
        expected = np.asarray(self.payload["pixels"], dtype=np.uint16)
        for y in range(0, expected.shape[0], 2):
            for x in range(0, expected.shape[1], 3):
                part = expected[y:y+2, x:x+3]
                output = np.empty_like(part)
                self.call(self.source, output,
                    dst_transform=self.transform @ Affine.translation(x, y))
                np.testing.assert_array_equal(output, part)
        output = np.full(expected.shape, 52, dtype=np.uint16)
        source = np.zeros_like(self.source)
        result = self.call(source, output, dst_transform=self.transform,
                          src_nodata=0, init_dest_nodata=False, return_status=True)
        np.testing.assert_array_equal(output, 52)
        np.testing.assert_array_equal(result.status, 2)
        np.testing.assert_array_equal(result.validity, False)

    def test_source_selection_and_required_wrapper_inputs(self):
        output = np.empty(self.payload["shape"], dtype=np.uint16)
        for extra in ({"src_transform": Affine.identity()}, {"gcps": []}, {"src_geoloc_array": []}):
            with self.assertRaises(ValueError):
                self.call(self.source, output, dst_transform=self.transform, **extra)
        with self.assertRaises(ValueError):
            reproject(self.source, output, rpcs=self.metadata,
                      dst_crs=4326, dst_transform=self.transform)
        with self.assertRaises(UnsupportedError) as caught:
            self.call(self.source, output, dst_transform=self.transform, SOURCE_EXTRA=2)
        self.assertEqual(caught.exception.code, 2)

    def test_missing_dem_is_call_failure_before_output_mutation(self):
        output = np.full(self.payload["shape"], 74, dtype=np.uint16)
        with self.assertRaises(RasterIOError) as caught:
            reproject(self.source, output, rpcs=self.metadata, src_crs=4326,
                      dst_crs=4326, dst_transform=self.transform,
                      RPC_DEM=str(Path(self.directory.name) / "absent.tif"))
        self.assertEqual(caught.exception.code, 4)
        np.testing.assert_array_equal(output, 74)

    def test_native_band_file_windows_and_budget_refusal(self):
        import cugeo.raster as raster
        from cugeo.raster.errors import ResourceLimitError
        image = Path(self.directory.name) / "image.tif"
        image.write_bytes(bytes.fromhex(self.payload["image"]))
        with raster.open(image) as reader:
            for source in (reader, raster.band(reader, 1), raster.band(reader, [1]), image):
                output = np.empty(self.payload["shape"], dtype=np.uint16)
                result = self.call(source, output, dst_transform=self.transform,
                    preferred_shape=(2, 3), return_status=True, return_receipt=True)
                self.assertIs(result.data, output)
                np.testing.assert_array_equal(output, self.payload["pixels"])
                np.testing.assert_array_equal(result.status, self.payload["status"])
                np.testing.assert_array_equal(result.validity, True)
                self.assertEqual(result.receipt.file["completed_pixels"], output.size)
                self.assertGreater(result.receipt.file["wave_count"], 1)
                self.assertEqual(len(result.receipt.file["waves"]), result.receipt.file["wave_count"])
                self.assertTrue(all(w["source"] != [0, 0, 128, 128] for w in result.receipt.file["waves"]))
            output = np.full(self.payload["shape"], 83, dtype=np.uint16)
            with self.assertRaises(ResourceLimitError) as caught:
                self.call(raster.band(reader, 1), output, dst_transform=self.transform,
                          memory_budget_bytes=1)
            self.assertEqual(caught.exception.code, 8)
            np.testing.assert_array_equal(output, 83)
