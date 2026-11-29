# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier creation metadata, checked by pinned independent GDAL reopening."""

import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np
import cugeo.raster as raster
from python_tests.test_raster_write_gpu import _rpc


def observe(path, domains):
    reference = os.environ.get("CUGEO_GDAL_REFERENCE_PYTHON")
    if not reference:
        raise AssertionError("CUGEO_GDAL_REFERENCE_PYTHON must name GDAL 3.8.4")
    code = r'''
import json,sys
from osgeo import gdal
gdal.UseExceptions()
gdal.SetConfigOption('GDAL_PAM_ENABLED','NO')
assert gdal.VersionInfo('RELEASE_NAME') == '3.8.4'
d = gdal.Open(sys.argv[1]); assert d is not None
scopes=json.loads(sys.argv[2]); result={}
for scope,names in scopes.items():
 target=d if int(scope)==0 else d.GetRasterBand(int(scope))
 result[scope]={name:target.GetMetadata(name) for name in names}
print(json.dumps(dict(domains=result, descriptions=[d.GetRasterBand(b).GetDescription() or None for b in range(1,d.RasterCount+1)],units=[d.GetRasterBand(b).GetUnitType() or None for b in range(1,d.RasterCount+1)],scales=[d.GetRasterBand(b).GetScale() for b in range(1,d.RasterCount+1)],offsets=[d.GetRasterBand(b).GetOffset() for b in range(1,d.RasterCount+1)],colors=[d.GetRasterBand(b).GetColorInterpretation() for b in range(1,d.RasterCount+1)],overviews=[[dict(description=b.GetOverview(i).GetDescription(),unit=b.GetOverview(i).GetUnitType(),metadata=b.GetOverview(i).GetMetadata(),scale=b.GetOverview(i).GetScale(),offset=b.GetOverview(i).GetOffset(),pixels=b.GetOverview(i).ReadAsArray().tolist()) for i in range(b.GetOverviewCount())] for b in [d.GetRasterBand(j) for j in range(1,d.RasterCount+1)]],pixels=d.ReadAsArray().tolist(), transform=d.GetGeoTransform(),crs=d.GetSpatialRef().GetAuthorityCode(None) if d.GetSpatialRef() else None)))
'''
    result = subprocess.run(["uv", "run", "--offline", "--no-project", "--python", reference,
                             "python", "-c", code, str(path), json.dumps(domains)],
                            text=True, capture_output=True, check=True)
    return json.loads(result.stdout)


class TestWriterMetadata(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "output.tif"

    def creation(self):
        return dict(driver="GTiff", width=7, height=5, count=2, dtype="uint16",
                    transform=raster.Affine(10, 0, 500000, 0, -10, 4200000),
                    crs=raster.CRS.from_epsg(32631), pixel_interpretation="point",
                    descriptions=["μ & <green> = a=b", ""], units=["m & s", None],
                    scales=[0.5, None], offsets=[1.25, None],
                    colorinterp=["gray", "undefined"], nodata=0, rpcs=raster.rpc.RPC._from_native(_rpc()),
                    metadata={0: {"": {"TITLE": "雪 & x=<a=b>", "EMPTY": "", "AREA_OR_POINT": "Point"},
                                  "custom": {"λ": "a=b=c & 'quoted'"},
                                  "xml:doc": '<?xml version="1.0"?><root note="a &amp; b">μ=a=b</root>'},
                              1: {"": {"BAND": "one"}},
                              2: {"custom": {"BAND": "two & λ"}, "xml:band": "<band>二</band>"}})

    def test_host_containers_detach_nested_creation_and_reopen_independently(self):
        pixels = (np.arange(70, dtype=np.uint16) * 3 + 7).reshape(2, 5, 7)
        for container in ("GTiff", "BigTIFF", "COG"):
            for full in (False, True):
                with self.subTest(container=container, full=full):
                    creation = self.creation()
                    if container == "BigTIFF": creation["bigtiff"] = "yes"
                    if container == "COG":
                        creation.update(driver="COG", block_shape=(16, 16), overview_factors=(2,), overview_resampling=raster.enums.Resampling.nearest)
                    writer = raster.open(self.path, "w", **creation)
                    creation["descriptions"][0] = "mutated"
                    creation["metadata"][0]["custom"]["λ"] = "mutated"
                    copied = writer.profile
                    copied["metadata"][2]["custom"]["BAND"] = "mutated"
                    self.assertEqual(writer.descriptions, ("μ & <green> = a=b", None))
                    if full:
                        source = pixels.copy()
                        writer.write(source)
                        source.fill(99)
                    writer.close()
                    self.assertTrue(writer.receipt.atomically_published)
                    expected = self.creation()
                    observed = observe(self.path, {str(scope): list(domains) for scope, domains in expected["metadata"].items()})
                    self.assertEqual(observed["pixels"], (pixels if full else np.zeros_like(pixels)).tolist())
                    self.assertEqual(observed["descriptions"], ["μ & <green> = a=b", None])
                    self.assertEqual(observed["units"], ["m & s", None])
                    self.assertEqual(observed["scales"], [0.5, None])
                    self.assertEqual(observed["offsets"], [1.25, None])
                    self.assertEqual(observed["colors"], [1, 0])
                    self.assertEqual(observed["transform"], [500000, 10, 0, 4200000, 0, -10])
                    self.assertEqual(observed["crs"], "32631")
                    with raster.open(self.path) as reader:
                        self.assertEqual(list(reader.descriptions), observed["descriptions"])
                        self.assertEqual(list(reader.units), observed["units"])
                        self.assertEqual(reader.metadata.georeference.rpcs, expected["rpcs"])
                        for scope, domains in expected["metadata"].items():
                            for name, value in domains.items():
                                reference = observed["domains"][str(scope)][name]
                                wanted = [value] if isinstance(value, str) else {k: v for k, v in value.items() if v}
                                self.assertEqual(reference, wanted)
                                native = {name: reference[0]} if isinstance(reference, list) else reference
                                self.assertEqual(reader.tags(scope, ns=name), native)
                    self.assertFalse(self.path.with_suffix(".tif.aux.xml").exists())

    def test_c_and_cpp_public_creation_reopen_independently(self):
        library = Path(os.environ["CUGEO_RASTER_LIBRARY"])
        root = Path(__file__).resolve().parents[1]
        for compiler, standard, suffix, description in (("cc", "c11", "c", "C band & a=b"), ("c++", "c++20", "cpp", "C++ band & a=b")):
            with self.subTest(language=suffix):
                binary = self.path.parent / ("writer-" + suffix)
                subprocess.run([compiler, "-std=" + standard, "-Wall", "-Wextra", "-Werror", "-I" + str(root / "include"), str(root / "tests" / ("writer_metadata." + suffix)), str(library), "-Wl,-rpath," + str(library.parent), "-o", str(binary)], check=True, capture_output=True)
                subprocess.run([str(binary), str(self.path)], check=True, capture_output=True)
                observed = observe(self.path, {})
                self.assertEqual(observed["descriptions"], [description])
                self.assertEqual(observed["units"], ["m/s"])
                self.assertEqual(observed["pixels"], np.zeros((5,7), np.uint16).tolist())
                if suffix == "c":
                    self.assertEqual(observe(self.path, {0:["custom"]})["domains"]["0"]["custom"], {"key":"C dataset & a=b"})

    def test_area_or_point_is_copied_explicitly_without_inventing_a_grid(self):
        for stored_grid in (False, True):
            creation = dict(driver="GTiff", width=7, height=5, count=1, dtype="uint16", metadata={0: {"": {"AREA_OR_POINT": "Point"}}})
            if stored_grid:
                creation.update(transform=raster.Affine(10,0,500000,0,-10,4200000), crs=raster.CRS.from_epsg(32631))
            with self.subTest(stored_grid=stored_grid):
                with raster.open(self.path, "w", **creation): pass
                observed = observe(self.path, {0: [""]})
                self.assertEqual(observed["domains"]["0"][""], {"AREA_OR_POINT": "Point"})
                with raster.open(self.path) as reader:
                    self.assertEqual(reader.tags()["AREA_OR_POINT"], "Point")
                    self.assertEqual(reader.metadata.georeference.transform is not None, stored_grid)

    def test_empty_area_or_point_is_absent_with_or_without_grid(self):
        for grid in (False, True):
            creation = dict(driver="GTiff", width=7, height=5, count=1, dtype="uint16",
                            metadata={0: {"": {"AREA_OR_POINT": ""}}})
            if grid:
                creation.update(transform=raster.Affine(10,0,500000,0,-10,4200000), crs=raster.CRS.from_epsg(32631))
            with self.subTest(grid=grid):
                with raster.open(self.path, "w", **creation): pass
                actual = observe(self.path, {0: [""]})
                control = self.path.parent / "reference.tif"
                code = """
import sys
from osgeo import gdal,osr
gdal.UseExceptions()
d=gdal.GetDriverByName('GTiff').Create(sys.argv[1],7,5,1,gdal.GDT_UInt16)
if sys.argv[2]=='True':
 s=osr.SpatialReference();s.ImportFromEPSG(32631);d.SetSpatialRef(s)
 d.SetGeoTransform((500000,10,0,4200000,0,-10))
d.SetMetadataItem('AREA_OR_POINT','');d=None
"""
                subprocess.run(["uv", "run", "--offline", "--no-project", "--python", os.environ["CUGEO_GDAL_REFERENCE_PYTHON"], "python", "-c", code, str(control), str(grid)], check=True, capture_output=True)
                expected = observe(control, {0: [""]})["domains"]["0"][""]
                self.assertEqual(actual["domains"]["0"][""], expected)
                with raster.open(self.path) as reader:
                    self.assertEqual(reader.tags(), expected)
                    self.assertEqual(reader.metadata.georeference.transform is not None, grid)

    def test_crlf_text_and_xml_reopen_without_line_end_changes(self):
        text = "first\r\nsecond\rthird\tend & a=b"
        xml = '<root note="a\t b\r\nc">first\r\nsecond&#13;third</root>'
        for driver in ("GTiff", "COG"):
            creation = dict(driver=driver, width=7, height=5, count=1, dtype="uint16", descriptions=[text], units=[text],
                            metadata={0: {"": {"KEY": text}, "xml:doc": xml, "ordinary": {"NODATA_VALUES": "5"}, "attr\t\r\n": {"key\t\r\n": text}}, 1: {"band": {"KEY": text}}})
            if driver == "COG": creation.update(block_shape=(16,16), overview_factors=(2,), overview_resampling=raster.enums.Resampling.nearest)
            with self.subTest(driver=driver):
                with raster.open(self.path, "w", **creation): pass
                actual = observe(self.path, {0:["", "xml:doc", "ordinary", "attr\t\r\n"], 1:["band"]})
                self.assertEqual(actual["descriptions"], [text])
                self.assertEqual(actual["units"], [text])
                self.assertEqual(actual["domains"]["0"][""], {"KEY": text})
                self.assertEqual(actual["domains"]["0"]["xml:doc"], [xml])
                self.assertEqual(actual["domains"]["1"]["band"], {"KEY": text})
                self.assertEqual(actual["domains"]["0"]["attr\t\r\n"], {"key\t\r\n": text})
                with raster.open(self.path) as reader:
                    self.assertEqual(reader.descriptions, (text,))
                    self.assertEqual(reader.units, (text,))
                    self.assertEqual(reader.tags(ns="xml:doc"), {"xml:doc": xml})
                    self.assertEqual(reader.tags(), {"KEY": text})
                    self.assertEqual(reader.tags(1, ns="band"), {"KEY": text})
                    self.assertEqual(reader.tags(ns="ordinary"), {"NODATA_VALUES": "5"})
                    self.assertEqual(reader.tags(ns="attr\t\r\n"), {"key\t\r\n": text})
        control = self.path.parent / "gdal-crlf.tif"
        code = """
import json,sys
from osgeo import gdal
gdal.UseExceptions()
text,xml=json.loads(sys.argv[2]);d=gdal.GetDriverByName('GTiff').Create(sys.argv[1],7,5,1,gdal.GDT_UInt16)
b=d.GetRasterBand(1);b.SetDescription(text);b.SetUnitType(text)
d.SetMetadataItem('KEY',text);d.SetMetadata([xml],'xml:doc');d=None
"""
        subprocess.run(["uv", "run", "--offline", "--no-project", "--python", os.environ["CUGEO_GDAL_REFERENCE_PYTHON"], "python", "-c", code, str(control), json.dumps([text,xml])], check=True, capture_output=True)
        with raster.open(control) as reader:
            self.assertEqual(reader.descriptions, (text,))
            self.assertEqual(reader.units, (text,))
            self.assertEqual(reader.tags(), {"KEY": text})
            self.assertEqual(reader.tags(ns="xml:doc"), {"xml:doc": xml})

    def test_cog_user_metadata_has_one_base_image_owner(self):
        marker = "base-only-catalog-payload"
        with raster.open(self.path, "w", driver="COG", width=32, height=24, count=1, dtype="uint16",
                         descriptions=["base-only-description"], units=["base-only-unit"], scales=[0.5], offsets=[1.25],
                         block_shape=(16,16), overview_factors=(2,4), overview_resampling=raster.enums.Resampling.nearest,
                         metadata={0: {"": {"KEY": marker}, "xml:doc": "<base-only-xml />"}}): pass
        actual = observe(self.path, {0:["", "xml:doc"]})
        self.assertEqual(actual["overviews"], [[dict(description="", unit="", metadata={}, scale=0.5, offset=1.25,
                                                 pixels=np.zeros((24//factor,32//factor), np.uint16).tolist()) for factor in (2,4)]])
        for value in (marker, "base-only-description", "base-only-unit", "base-only-xml"):
            self.assertEqual(self.path.read_bytes().count(value.encode()), 1)
        self.assertEqual(actual["pixels"], np.zeros((24,32),np.uint16).tolist())

    def test_typed_profile_detaches_nested_values_and_setters_refuse(self):
        values = self.creation()
        profile = raster.RasterWriteProfile(**values)
        values["metadata"][0]["custom"]["λ"] = "mutated"
        with raster.open(self.path, "w", profile=profile) as writer:
            for operation in (lambda: writer.update_tags(A="b"), lambda: writer.set_band_description(1, "x"),
                              lambda: writer.set_band_unit(1, "m"), lambda: setattr(writer, "descriptions", ["x", "y"]),
                              lambda: setattr(writer, "units", ["x", "y"]), lambda: setattr(writer, "scales", [1, 1]),
                              lambda: setattr(writer, "offsets", [0, 0]), lambda: setattr(writer, "colorinterp", ["gray", "undefined"])):
                with self.assertRaises(raster.UnsupportedError) as caught: operation()
                self.assertEqual(caught.exception.code, 2)
            self.assertEqual(writer.profile["metadata"][0]["custom"]["λ"], "a=b=c & 'quoted'")
        reference = observe(self.path, {0: ["custom"]})
        self.assertEqual(reference["domains"]["0"]["custom"], {"λ": "a=b=c & 'quoted'"})

    def test_structural_and_driver_refusals_preserve_old_destination(self):
        self.path.write_bytes(b"old destination")
        for extra in ({"metadata": {0: {"IMAGE_STRUCTURE": {"COMPRESSION": "JPEG"}}}},
                      *({"metadata": {0: {"": {key: "5"}}}} for key in ("NODATA_VALUES", "nodata_values", "NoData_Values")),
                      {"driver": "nvJPEG2000", "count": 1, "descriptions": ["band"]},
                      {"driver": "nvJPEG2000", "count": 1, "metadata": {1: {"custom": {"k": "v"}}}}):
            values = dict(driver="GTiff", width=7, height=5, count=1, dtype="uint16")
            values.update(extra)
            with self.subTest(extra=extra), self.assertRaises(raster.UnsupportedError) as caught:
                raster.open(self.path, "w", **values)
            self.assertEqual(caught.exception.code, 2)
            self.assertEqual(self.path.read_bytes(), b"old destination")
            self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_empty_text_and_domain_values_reopen_as_absent(self):
        with raster.open(self.path, "w", driver="GTiff", width=7, height=5, count=1, dtype="uint16",
                         descriptions=[""], units=[""], metadata={0: {"": {"EMPTY": ""}, "xml:empty": ""}}) as writer:
            self.assertEqual(writer.descriptions, (None,))
            self.assertEqual(writer.units, (None,))
        reference = observe(self.path, {0: ["", "xml:empty"]})
        self.assertEqual(reference["descriptions"], [None])
        self.assertEqual(reference["units"], [None])
        self.assertEqual(reference["domains"]["0"], {"": {}, "xml:empty": None})
        with raster.open(self.path) as reader:
            self.assertEqual(reader.descriptions, (None,))
            self.assertEqual(reader.units, (None,))
            self.assertEqual(reader.tags(), {})
            self.assertEqual(reader.tags(ns="xml:empty"), {})

    def test_metadata_conflicts_are_invalid_before_output(self):
        for extra in ({"descriptions": ["one", "two"]},
                      {"metadata": {1: {"": {"AREA_OR_POINT": "Point"}}}},
                      {"metadata": {0: {"xml:doc": {"key": "value"}}}},
                      {"descriptions": ["nul\0"]}):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                raster.open(self.path, "w", driver="GTiff", width=7, height=5, count=1, dtype="uint16", **extra)
            self.assertFalse(self.path.exists())


if __name__ == "__main__":
    unittest.main()
