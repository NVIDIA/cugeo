# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier public suggestion against complete independent GDAL/Rasterio grids."""

import ctypes as ct
import inspect
import json
import math
from pathlib import Path
import unittest

import numpy as np

from cugeo.raster import Affine, CRS, CugeoRasterError, UnsupportedError
from cugeo.raster.warp import aligned_target, calculate_default_transform
from cugeo.raster._ffi.errors import check_result, error_record
from cugeo.raster._ffi.facade import library
from cugeo.raster._ffi.structures import _Grid, _GridOverride


FIXTURE = Path(__file__).resolve().parents[1]/"tests/data/suggested_output.json"


def options(case):
    result = {}
    if "resolution" in case:
        result["resolution"] = case["resolution"]
    if "dimensions" in case:
        result.update(zip(("dst_width", "dst_height"), case["dimensions"]))
    return result


def native_grid(case, definitions):
    source = _Grid(ct.sizeof(_Grid), 0, case["width"], case["height"],
                   (ct.c_double*6)(*case["planning_transform"]))
    output = _Grid()
    output.abi_size = ct.sizeof(_Grid)
    request = _GridOverride()
    request.abi_size = ct.sizeof(_GridOverride)
    error = error_record()
    check_result(library().cugeo_raster_suggested_output(
        ct.byref(source), 0, definitions[case["source"]].encode(),
        definitions[case["target"]].encode(), ct.byref(request),
        ct.byref(output), ct.byref(error)), error)
    return Affine.from_gdal(*output.transform), output.width, output.height


class SuggestedOutput(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = json.loads(FIXTURE.read_text())
        if not cls.fixture["cases"]:
            raise RuntimeError("zero independent grid comparisons")

    def compare_grid(self, actual, case):
        transform, width, height = actual
        self.assertIs(type(transform), Affine)
        self.assertIs(type(width), int)
        self.assertIs(type(height), int)
        self.assertEqual((width, height), (case["expected_width"], case["expected_height"]))
        coeff = np.array(transform.to_gdal())
        expected = np.array(case["expected"])
        self.assertTrue(np.all(np.isfinite(coeff)))
        np.testing.assert_array_less(np.abs(coeff-expected),
                                     case["atol"]+1e-12*np.abs(expected))
        for offset, rows, cols in ((0, height+1, width+1), (.5, height, width)):
            x = (np.arange(cols, dtype=np.float64)+offset)[None, :]
            for start in range(0, rows, 64):
                y = (np.arange(start, min(start+64, rows), dtype=np.float64)+offset)[:, None]
                for origin, col, row in ((0, 1, 2), (3, 4, 5)):
                    a = coeff[origin]+coeff[col]*x+coeff[row]*y
                    e = expected[origin]+expected[col]*x+expected[row]*y
                    self.assertTrue(np.all(np.abs(a-e) <= case["atol"]+1e-12*np.abs(e)),
                                    f"{case['name']} world axis {origin//3}, offset {offset}, row {start}")

    def test_complete_independent_grids(self):
        for case in self.fixture["cases"]:
            with self.subTest(case=case["name"]):
                if "planning_transform" in case:
                    actual = native_grid(case, self.fixture["crs"])
                else:
                    actual = calculate_default_transform(
                        self.fixture["crs"][case["source"]], self.fixture["crs"][case["target"]],
                        case["width"], case["height"], *case["bounds"], **options(case))
                self.compare_grid(actual, case)
                if "aligned" in case:
                    reference = {**case, **case["aligned"]}
                    self.compare_grid(aligned_target(*actual, case["aligned"]["resolution"]), reference)

    def test_signature_and_resolution_omission(self):
        self.assertEqual(str(inspect.signature(calculate_default_transform)),
            "(src_crs, dst_crs, width, height, left=None, bottom=None, right=None, top=None, "
            "gcps=None, rpcs=None, resolution=None, dst_width=None, dst_height=None, "
            "src_geoloc_array=None, *, context=None, stream=None, **kwargs)")
        case = next(c for c in self.fixture["cases"] if c["name"] == "unequal-dimensions")
        for res in (None, 0, 0.0, [], ()):
            with self.subTest(res=res):
                actual = calculate_default_transform(32631, 32631, 13, 7, *case["bounds"],
                    resolution=res, dst_width=9, dst_height=4)
                self.compare_grid(actual, case)
        with self.assertRaises(TypeError):
            calculate_default_transform(32631, 32631, 13)

    def test_canonical_full_definitions_and_source_lifetime(self):
        case = next(c for c in self.fixture["cases"] if c["name"] == "nonlinear-utm")
        class Foreign:
            calls = 0
            def to_wkt(self):
                self.calls += 1
                return CRS.from_epsg(4326).to_wkt()
        source = Foreign()
        actual = calculate_default_transform(source,
            {"proj": "utm", "zone": 31, "datum": "WGS84"}, case["width"], case["height"], *case["bounds"])
        self.assertEqual(source.calls, 1)
        del source
        self.compare_grid(actual, case)
        for case in self.fixture["cases"]:
            if "original_transform" in case:
                original = Affine.from_gdal(*case["original_transform"])
                before = tuple(original)
                calculate_default_transform(32631, 32631, case["width"], case["height"], *case["bounds"])
                self.assertEqual(tuple(original), before)

    def test_invalid_source_forms_and_overrides(self):
        base = dict(src_crs=32631, dst_crs=32631, width=13, height=7,
                    left=500000, bottom=0, right=500260, top=70)
        invalid = [dict(width=0), dict(width=True), dict(height=1.5), dict(left=None),
            dict(bottom=None), dict(gcps=[]), dict(rpcs={}), dict(src_geoloc_array=[]),
            dict(dst_width=4), dict(dst_height=4), dict(dst_width=0, dst_height=4),
            dict(dst_width=True, dst_height=4), dict(dst_width=9, dst_height=4, resolution=17)]
        for changes in invalid:
            with self.subTest(changes=changes), self.assertRaises((ValueError, TypeError)):
                calculate_default_transform(**(base|changes))
        for res in (-1, math.inf, math.nan, [0], [-1], [1, 0], [1, -1], [1, math.nan], [1, 2, -1]):
            with self.subTest(res=res), self.assertRaises(ValueError):
                calculate_default_transform(**base, resolution=res)
        for res in (True, "10", object(), ["10"], [True]):
            with self.subTest(res=res), self.assertRaises(TypeError):
                calculate_default_transform(**base, resolution=res)
        for values in ({}, dict(gcps=[],rpcs={}), dict(gcps=[],src_geoloc_array=[])):
            with self.subTest(values=values), self.assertRaises(ValueError):
                calculate_default_transform(32631, 32631, 13, 7, **values)

    def test_invalid_geolocation_form(self):
        with self.assertRaises(TypeError):
            calculate_default_transform(32631, 32631, 13, 7, src_geoloc_array=[])

    def test_valid_unsupported_forms(self):
        for form in (dict(gcps=[]),):
            with self.subTest(form=form), self.assertRaises(UnsupportedError) as caught:
                calculate_default_transform(32631, 32631, 13, 7, **form)
            self.assertEqual(caught.exception.code, 2)
        for options in (dict(resolution=[1, 2, 3]), dict(SAMPLE_GRID="YES")):
            with self.subTest(options=options), self.assertRaises(UnsupportedError) as caught:
                calculate_default_transform(32631, 32631, 13, 7, 500000, 0, 500260, 70, **options)
            self.assertEqual(caught.exception.code, 2)
        with self.assertRaises(UnsupportedError) as caught:
            calculate_default_transform(None, 32631, 13, 7, 500000, 0, 500260, 70)
        self.assertEqual(caught.exception.code, 2)
        for source in (None, 32631):
            with self.subTest(source=source), self.assertRaises(ValueError):
                calculate_default_transform(source, None, 13, 7, 500000, 0, 500260, 70)

    def test_invalid_native_grids_and_resources(self):
        for bounds in ((1, 0, 0, 1), (0, 1, 1, 0), (0, 0, 0, 1),
                       (0, 0, 1, math.inf), (0, 0, math.nan, 1), (0, 0, 1e-320, 1)):
            with self.subTest(bounds=bounds), self.assertRaises(CugeoRasterError) as caught:
                calculate_default_transform(32631, 32631, 7, 9, *bounds)
            self.assertEqual(caught.exception.code, 1)
        for bounds, options, code in [
            ((-1e308, 0, 1e308, 1), {}, 3),
            ((0, 0, 1e200, 1e200), {}, 3),
            ((0, 0, 90, 90), dict(resolution=5e-324), 8),
            ((0, 0, 90, 90), dict(dst_width=(1 << 63), dst_height=3), 8),
        ]:
            with self.subTest(bounds=bounds, options=options), self.assertRaises(CugeoRasterError) as caught:
                calculate_default_transform(32631, 32631, 7, 9, *bounds, **options)
            self.assertEqual(caught.exception.code, code)
        with self.assertRaises(CugeoRasterError) as caught:
            calculate_default_transform(32631, 32631, 1 << 32, 1, 0, 0, 1 << 32, 1)
        self.assertEqual(caught.exception.code, 8)
        with self.assertRaises(UnsupportedError) as caught:
            calculate_default_transform(32631, 32631, 7, 9, 0, 0, 1e-20, 90)
        self.assertEqual(caught.exception.code, 2)

    def test_domains_and_complete_meaning_refuse_whole_request(self):
        for source,target,bounds in [
            (4326,32631,(170,20,-170,30)), (4326,32631,(181,20,182,30)),
            (4326,32631,(0,89,1,91)), (4326,32631,(-88,-1,94,1)),
            (4326,32631,(90,0,96,1)), (4326,32631,(91,0,92,.1)),
            (32631,4326,(-1e12,-1e12,1e12,1e12)),
            (4326,3035,(-10,35,30,70)), (4326,4979,(0,0,1,1)),
            (4326,"+proj=utm +zone=31 +datum=NAD83 +type=crs",(0,35,6,40)),
        ]:
            with self.subTest(source=source,target=target,bounds=bounds), self.assertRaises(UnsupportedError) as caught:
                calculate_default_transform(source,target,7,9,*bounds)
            self.assertEqual(caught.exception.code, 2)

    def test_hidden_interior_pole_with_finite_independent_perimeter(self):
        case = self.fixture["hidden_pole"]
        left,bottom,right,top = case["bounds"]
        self.assertLess(left,case["pole"][0])
        self.assertLess(case["pole"][0],right)
        self.assertLess(bottom,case["pole"][1])
        self.assertLess(case["pole"][1],top)
        self.assertTrue(case["perimeter"])
        self.assertTrue(all(math.isfinite(v) for p in case["perimeter"] for v in p))
        with self.assertRaises(UnsupportedError) as caught:
            calculate_default_transform(self.fixture["crs"][case["source"]],
                self.fixture["crs"][case["target"]],10000,10000,*case["bounds"])
        self.assertEqual(caught.exception.code,2)

    def test_polar_identity_requires_closed_chart_certification(self):
        with self.assertRaises(UnsupportedError) as caught:
            calculate_default_transform(4326,4326,7,9,0,89,1,91)
        self.assertEqual(caught.exception.code,2)

    def test_finite_profiles_preserve_broader_bounds_and_coordinate_admission(self):
        from cugeo.raster.warp import transform_bounds
        for definition,bounds in [(3035,(4000000,3000000,4100000,3100000)),
                                  (4269,(-10,20,10,30)), (3395,(0,0,100,100)),
                                  (4087,(0,0,100,100))]:
            with self.subTest(definition=definition):
                with self.assertRaises(UnsupportedError) as caught:
                    calculate_default_transform(definition,definition,7,9,*bounds)
                self.assertEqual(caught.exception.code,2)
                self.assertEqual(transform_bounds(definition,definition,*bounds),bounds)
        for source,target,bounds in [(32631,32632,(400000,4000000,600000,6000000)),
                                     (3857,32631,(100000,4000000,600000,6000000)),
                                     (4269,4326,(-10,20,10,30))]:
            with self.subTest(source=source,target=target), self.assertRaises(UnsupportedError) as caught:
                calculate_default_transform(source,target,7,9,*bounds)
            self.assertEqual(caught.exception.code,2)
        for projected in (3395,4087):
            for source,target,bounds in ((4326,projected,(0,35,6,40)),
                                        (projected,4326,(0,0,100,100))):
                with self.subTest(source=source,target=target), self.assertRaises(UnsupportedError) as caught:
                    calculate_default_transform(source,target,7,9,*bounds)
                self.assertEqual(caught.exception.code,2)
        for projected in ("+proj=utm +zone=31 +datum=WGS84 +units=ft +type=crs",
                          "+proj=utm +zone=31 +datum=WGS84 +axis=neu +type=crs"):
            for source,target in ((32631,projected),(projected,32631)):
                with self.subTest(source=source,target=target), self.assertRaises(UnsupportedError) as caught:
                    calculate_default_transform(source,target,7,9,400000,4000000,600000,6000000)
                self.assertEqual(caught.exception.code,2)
        wkt=CRS.from_epsg(32631).to_wkt()
        for definition in (wkt.replace("500000", "500001"),wkt.replace("0.9996", "0.99961")):
            for source,target,bounds in ((definition,definition,(400000,4000000,600000,6000000)),
                                        (4326,definition,(0,35,6,40)),
                                        (definition,4326,(400000,4000000,600000,6000000))):
                with self.subTest(source=source,target=target), self.assertRaises(UnsupportedError) as caught:
                    calculate_default_transform(source,target,7,9,*bounds)
                self.assertEqual(caught.exception.code,2)

    def test_native_failure_codes_and_cleared_outputs(self):
        request = _GridOverride()
        request.abi_size = ct.sizeof(_GridOverride)
        error = error_record()
        for source, target, values, expected in [
            (None,b"EPSG:32631",(0,0,1,1),1),
            (b"malformed-crs",b"EPSG:32631",(0,0,1,1),1),
            (b"EPSG:4326",b"EPSG:32631",(-88,-1,94,1),2),
            (b"EPSG:32631",b"EPSG:32631",(-1e308,0,1e308,1),3),
        ]:
            with self.subTest(source=source,target=target,values=values):
                output = _Grid(ct.sizeof(_Grid),0,17,29,(ct.c_double*6)(*([7]*6)))
                code = library().cugeo_raster_calculate_default_transform(7,9,(ct.c_double*4)(*values),
                    source,target,ct.byref(request),ct.byref(output),ct.byref(error))
                self.assertEqual((code,error.code),(expected,expected))
                self.assertEqual((output.width,output.height,tuple(output.transform)),(0,0,(0,)*6))
        for kind, res, w, h in ((99,(0,0),0,0),(0,(1,0),0,0),(1,(1,1),1,0),
                                (1,(0,1),0,0),(2,(0,0),0,4),(2,(1,0),3,4)):
            with self.subTest(kind=kind,res=res,w=w,h=h):
                request = _GridOverride(ct.sizeof(_GridOverride),kind,(ct.c_double*2)(*res),w,h)
                output = _Grid(ct.sizeof(_Grid),0,17,29,(ct.c_double*6)(*([7]*6)))
                code = library().cugeo_raster_calculate_default_transform(7,9,(ct.c_double*4)(0,0,70,90),
                    b"EPSG:32631",b"EPSG:32631",ct.byref(request),ct.byref(output),ct.byref(error))
                self.assertEqual((code,error.code),(1,1))
                self.assertEqual((output.width,output.height,tuple(output.transform)),(0,0,(0,)*6))


if __name__ == "__main__":
    unittest.main()
