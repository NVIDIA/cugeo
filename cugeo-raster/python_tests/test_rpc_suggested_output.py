# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier RPC suggestion: complete independent GDAL 3.8.4 grids."""

import ctypes as ct
import json
from pathlib import Path
import tempfile
import unittest

from cugeo.raster import CugeoRasterError, UnsupportedError
from cugeo.raster.rpc import RPC
from cugeo.raster.transform import RPCTransformer
from cugeo.raster.warp import calculate_default_transform
from cugeo.raster._grid import _suggested_rpc_output
from cugeo.raster._crs import CRS
from cugeo.raster._ffi.errors import error_record
from cugeo.raster._ffi.structures import _Grid, _GridOverride
from python_tests import test_suggested_output
from scripts.generate_rpc_suggested_output import digest

FIXTURE = Path(__file__).resolve().parents[1]/"tests/data/rpc_suggested_output.json"


class RpcSuggestedOutput(unittest.TestCase):
    compare_grid = test_suggested_output.SuggestedOutput.compare_grid

    def setUp(self):
        corpus = json.loads(FIXTURE.read_text())
        self.assertEqual(corpus["sha256"], digest(corpus["payload"]))
        self.payload = corpus["payload"]
        self.assertTrue(self.payload["cases"])
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.dem = Path(self.temporary.name)/"dem.tif"
        self.dem.write_bytes(bytes.fromhex(self.payload["resources"]["DEM"]))

    def active(self, case):
        return {k:str(self.dem) if v == "$DEM" else v for k,v in case["options"].items()}

    def test_complete_grids_mapping_value_and_wrapper_source_crs(self):
        for case in self.payload["cases"]:
            extra = {}
            if case.get("resolution") is not None:
                extra["resolution"] = case["resolution"]
            if case.get("dimensions") is not None:
                extra.update(zip(("dst_width", "dst_height"), case["dimensions"]))
            forms = [case["metadata"]]
            if "LINE_OFF" in case["metadata"] and "MIN_LONG" not in case["metadata"]:
                forms.append(RPC.from_gdal(case["metadata"]))
            for metadata in forms:
                for source in (None, "EPSG:3857"):
                    with self.subTest(case=case["name"], form=type(metadata).__name__, source=source):
                        if "native_error" in case:
                            with self.assertRaises(UnsupportedError) as caught:
                                calculate_default_transform(source, case["target"], case["width"], case["height"], rpcs=metadata, **extra, **self.active(case))
                            self.assertEqual(caught.exception.code, case["native_error"])
                            continue
                        self.compare_grid(calculate_default_transform(source, case["target"],
                            case["width"], case["height"], rpcs=metadata, **extra, **self.active(case)), case)

    def test_retained_snapshot_for_ordinary_omitted_grid_planning(self):
        case = next(c for c in self.payload["cases"] if c["options"].get("RPC_DEM") and c["target"] == "EPSG:4326")
        metadata = dict(case["metadata"])
        with RPCTransformer(metadata, **self.active(case)) as owner:
            metadata.clear()
            self.dem.unlink()
            self.compare_grid(_suggested_rpc_output(owner, CRS.from_epsg(4326), case["width"], case["height"]), case)
            dimensions = (11,19)
            result = _suggested_rpc_output(owner, CRS.from_epsg(4326), case["width"], case["height"], destination_shape=dimensions)
            expected = list(case["expected"])
            expected[1] *= case["expected_width"]/19
            expected[5] *= case["expected_height"]/11
            self.compare_grid(result, dict(case, expected=expected,expected_width=19,expected_height=11))
            with self.assertRaises(ValueError):
                _suggested_rpc_output(owner, CRS.from_epsg(4326), 97, 63, resolution=.01, destination_shape=dimensions)
        with self.assertRaises(ValueError):
            _suggested_rpc_output(owner, CRS.from_epsg(4326), 97, 63)

    def test_invalid_forms_dimensions_and_overrides(self):
        metadata = self.payload["cases"][0]["metadata"]
        base = dict(src_crs=None,dst_crs=4326,width=97,height=63,rpcs=metadata)
        for changes in (dict(gcps=[]),dict(src_geoloc_array=[]),dict(left=0),dict(left=0,bottom=0,right=1,top=1),
                        dict(dst_crs=None),dict(width=0),dict(height=True),dict(dst_width=19),
                        dict(dst_width=19,dst_height=11,resolution=.01)):
            with self.subTest(changes=changes), self.assertRaises((ValueError,TypeError)):
                calculate_default_transform(**(base|changes))
        with self.assertRaises(CugeoRasterError) as caught:
            calculate_default_transform(**(base|dict(rpcs={})))
        self.assertEqual(caught.exception.code,1)
        with RPCTransformer(metadata) as owner, self.assertRaises(TypeError):
            calculate_default_transform(**(base|dict(rpcs=owner)))

    def test_capability_domains_failures_and_missing_terrain(self):
        metadata = self.payload["cases"][0]["metadata"]
        for options in ({"RPC_PIXEL_ERROR_THRESHOLD":"0"}, {"RPC_MAX_ITERATIONS":"1"},
                        {"RPC_FOOTPRINT":"POLYGON ((0 0,1 0,1 1,0 0))"}, {"SOURCE_EXTRA":"5"},
                        {"SRC_SRS":"EPSG:3857"}):
            with self.subTest(options=options), self.assertRaises(UnsupportedError) as caught:
                calculate_default_transform(None,4326,97,63,rpcs=metadata,**options)
            self.assertEqual(caught.exception.code,2)
        for changes,target in [({},3395), ({"LONG_OFF":"180"},4326), ({"LAT_OFF":"90"},4326),
                               ({"LONG_OFF":"99"},32631), ({"LONG_OFF":"361"},4326),
                               ({"SAMP_DEN_COEFF":"0 1 "+"0 "*18},4326)]:
            with self.subTest(changes=changes,target=target), self.assertRaises(UnsupportedError) as caught:
                calculate_default_transform(None,target,97,63,rpcs=metadata|changes)
            self.assertEqual(caught.exception.code,2)
        for options,code in [({"RPC_DEM":str(self.dem)+".missing"},4),
                             ({"RPC_DEM":str(self.dem)},2)]:
            domain = metadata if code == 4 else metadata|{"LONG_OFF":"12"}
            with self.subTest(options=options), self.assertRaises(CugeoRasterError) as caught:
                calculate_default_transform(None,4326,97,63,rpcs=domain,**options)
            self.assertEqual(caught.exception.code,code)

    def test_native_clears_output_and_preserves_call_errors(self):
        case = self.payload["cases"][0]
        with RPCTransformer(case["metadata"]) as owner:
            for handle,width,target,expected in [(owner._handle,0,b"EPSG:4326",1),
                    (None,97,b"EPSG:4326",1),(owner._handle,97,None,1),
                    (owner._handle,97,b"EPSG:3395",2)]:
                output = _Grid(ct.sizeof(_Grid),0,17,29,(ct.c_double*6)(*([7]*6)))
                request = _GridOverride(); request.abi_size=ct.sizeof(request)
                error = error_record()
                code = owner._library.cugeo_raster_rpc_suggested_output(handle,width,63,target,
                    ct.byref(request),ct.byref(output),ct.byref(error))
                self.assertEqual((code,error.code),(expected,expected))
                self.assertEqual((output.width,output.height,tuple(output.transform)),(0,0,(0,)*6))

    def test_planning_resource_errors_remain_call_level(self):
        metadata = self.payload["cases"][0]["metadata"]
        for options in (dict(resolution=5e-324),dict(dst_width=1<<63,dst_height=3)):
            with self.subTest(options=options), self.assertRaises(CugeoRasterError) as caught:
                calculate_default_transform(None,4326,97,63,rpcs=metadata,**options)
            self.assertEqual(caught.exception.code,8)

    def test_unused_nonfinite_dem_scale_and_nonconvergent_ieee_thresholds(self):
        case = self.payload["cases"][0]
        for value in ("nan","inf","-inf"):
            with self.subTest(scale=value):
                self.compare_grid(calculate_default_transform(None,case["target"],case["width"],case["height"],
                    rpcs=case["metadata"],RPC_HEIGHT_SCALE=value),case)
        for value in ("nan","-inf"):
            with self.subTest(threshold=value), self.assertRaises(UnsupportedError) as caught:
                calculate_default_transform(None,4326,97,63,rpcs=case["metadata"],RPC_PIXEL_ERROR_THRESHOLD=value)
            self.assertEqual(caught.exception.code,2)


if __name__ == "__main__":
    unittest.main()
