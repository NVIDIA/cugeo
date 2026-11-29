# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier canonical CRS and native writer semantics against GDAL 3.8.4."""

import ctypes as ct
import gc
import weakref
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from osgeo import gdal, osr

import cugeo.proj
import cugeo.raster as raster
from cugeo.raster import _core
from cugeo.raster.crs import CRS
from cugeo.raster.io._writer import _marshal_creation
from cugeo.raster.io._abi import _typed_library
from cugeo.raster._ffi.structures import _WriterValue, _WriterOption, _WriterSessionOptions


from scripts.generate_crs_writer import geokeys


class CrsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if gdal.VersionInfo("RELEASE_NAME") != "3.8.4":
            raise AssertionError("CRS file oracle requires GDAL 3.8.4")
        gdal.UseExceptions()

    def profile(self, crs):
        return raster.RasterWriteProfile(
            driver="GTiff", width=4, height=3, count=1, dtype="uint16",
            transform=raster.Affine(1, 0, 0, 0, -1, 3), crs=crs,
            pixel_interpretation="area", colorinterp=("gray",),
        )

    def reference(self, path, definition):
        srs = osr.SpatialReference()
        srs.SetFromUserInput(definition)
        source = gdal.GetDriverByName("GTiff").Create(str(path), 4, 3, 1, gdal.GDT_UInt16)
        source.SetGeoTransform((0, 1, 0, 3, 0, -1))
        source.SetSpatialRef(srs)
        source.GetRasterBand(1).WriteArray(np.arange(12, dtype=np.uint16).reshape(3, 4))
        source = None
        return srs

    def test_submodule_identity_and_profile_interoperability(self):
        self.assertIs(CRS, raster.CRS)
        self.assertIs(CRS, cugeo.proj.CRS)
        self.assertEqual(raster.crs.__all__, ["CRS"])
        value = CRS.from_epsg(4326)
        self.assertEqual(self.profile(value).crs, raster.CRS.from_epsg(4326))

    def test_writer_keys_pixels_and_owned_canonical_metadata(self):
        self.assertIs(raster.CRS, cugeo.proj.CRS)
        pixels = np.arange(12, dtype=np.uint16).reshape(1, 3, 4)
        with tempfile.TemporaryDirectory() as directory:
            for definition in ("EPSG:6318", "EPSG:4326", "EPSG:32631", "OGC:CRS84"):
                with self.subTest(definition=definition):
                    path, reference = Path(directory) / "out.tif", Path(directory) / "reference.tif"
                    srs = self.reference(reference, definition)
                    value = raster.CRS.from_user_input(definition)
                    self.assertEqual(value.is_geographic, bool(srs.IsGeographic()))
                    self.assertEqual(value.is_projected, bool(srs.IsProjected()))
                    with raster.open(path, "w", profile=self.profile(value)) as writer:
                        writer.write(pixels)
                    expected_keys, actual_keys = geokeys(reference), geokeys(path)
                    for key in (1024, 2048, 3072):
                        self.assertEqual(actual_keys.get(key), expected_keys.get(key))
                    source = gdal.Open(str(path))
                    np.testing.assert_array_equal(source.ReadAsArray(), pixels[0])
                    self.assertEqual(source.GetGeoTransform(), (0, 1, 0, 3, 0, -1))
                    source = None
                    with raster.open(path) as dataset:
                        retained = dataset.crs
                    expected = raster.CRS.from_user_input("EPSG:4326" if definition == "OGC:CRS84" else definition)
                    self.assertEqual(retained, expected)
                    self.assertEqual(retained, raster.CRS.from_wkt(retained.to_wkt("WKT2_2019")))
                    with self.assertRaises(TypeError):
                        hash(retained)
        self.assertNotEqual(raster.CRS.from_epsg(4326), raster.CRS.from_string("OGC:CRS84"))

    def test_unrepresentable_meaning_never_publishes(self):
        reference = osr.SpatialReference()
        reference.ImportFromEPSG(4326)
        wkt = reference.ExportToWkt(["FORMAT=WKT2_2019"])
        self.assertIn('PRIMEM["Greenwich",0,', wkt)
        self.assertIn('6378137,298.257223563', wkt)
        definitions = (
            wkt.replace('PRIMEM["Greenwich",0,', 'PRIMEM["Greenwich",0.123,'),
            wkt.replace('6378137,298.257223563', '6378135,298.257223563'),
            "EPSG:4979", "EPSG:5703", "EPSG:7405",
            '+proj=longlat +ellps=clrk66 +towgs84=-8,160,176 +type=crs',
            '+proj=aeqd +lat_0=12.345 +lon_0=67.89 +ellps=GRS80 +units=ft +type=crs',
        )
        pixels = np.arange(12, dtype=np.uint16).reshape(1, 3, 4)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "out.tif"
            for definition in definitions:
                with self.subTest(definition=definition):
                    # Parsing succeeds independently of writer capability.
                    reference = osr.SpatialReference()
                    self.assertEqual(reference.SetFromUserInput(definition), 0)
                    profile = self.profile(definition)
                    path.write_bytes(b"existing destination")
                    with self.assertRaises(raster.UnsupportedError) as failure:
                        with raster.open(path, "w", profile=profile) as writer:
                            writer.write(pixels)
                    self.assertEqual(failure.exception.code, 2)
                    self.assertEqual(path.read_bytes(), b"existing destination")
                    self.assertEqual(list(Path(directory).iterdir()), [path])

    def test_invalid_native_definition_initializes_output(self):
        rows, owners = _marshal_creation([
            ("driver", "GTiff"), ("width", 4), ("height", 3), ("count", 1),
            ("dtype", "uint16"), ("transform", raster.Affine(1, 0, 0, 0, -1, 1)),
        ])
        invalid = (_WriterValue * 1)(_WriterValue(4, 0, 0, 0.0, b"EPSG:99999999"))
        creation = (_WriterOption * (len(rows) + 1))(
            *rows, _WriterOption(b"crs", invalid, 1))
        options = _WriterSessionOptions()
        options.abi_size = ct.sizeof(options)
        output = ct.c_void_p(1)
        error = _core._error()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.tif"
            code = _typed_library().cugeo_raster_writer_session_create(
                os.fsencode(path), None, creation, len(creation), ct.byref(options),
                ct.byref(output), ct.byref(error))
            self.assertEqual(code, 1)
            self.assertFalse(output.value)
            self.assertFalse(path.exists())
        _ = owners

    def test_unsupported_metadata_is_distinct_from_absence_and_pixels(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.tif"
            for definition in ("EPSG:4979", "EPSG:7405"):
                self.reference(path, definition)
                with raster.open(path) as source:
                    np.testing.assert_array_equal(source.read(out=np.empty((1, 3, 4), np.uint16)),
                                                  np.arange(12, dtype=np.uint16).reshape(1, 3, 4))
                    with self.assertRaises(raster.UnsupportedError) as failure:
                        _ = source.crs
                    self.assertEqual(failure.exception.code, 2)
                    self.assertIsNotNone(source.metadata)
            source = gdal.GetDriverByName("GTiff").Create(str(path), 4, 3, 1, gdal.GDT_UInt16)
            source = None
            with raster.open(path) as source:
                self.assertIsNone(source.crs)

    def test_operation_preserves_declared_axes_and_datum(self):
        source = np.arange(1, 13, dtype=np.uint16).reshape(3, 4)
        output = np.empty_like(source)
        crs84 = raster.CRS.from_user_input("OGC:CRS84")
        self.assertNotEqual(crs84, raster.CRS.from_epsg(4326))
        raster.warp.reproject(source, output, src_crs=crs84, dst_crs=4326,
            src_transform=raster.Affine.identity(), dst_transform=raster.Affine.identity())
        np.testing.assert_array_equal(output, source)
        output.fill(241)
        with self.assertRaises(raster.UnsupportedError) as failure:
            raster.warp.reproject(source, output,
                src_crs=raster.CRS.from_user_input("+proj=longlat +datum=potsdam +type=crs"),
                dst_crs=4326, src_transform=raster.Affine.identity(),
                dst_transform=raster.Affine.identity())
        self.assertEqual(failure.exception.code, 2)
        np.testing.assert_array_equal(output, 241)

    def test_selected_host_availability_errors_keep_native_codes(self):
        with tempfile.TemporaryDirectory() as directory:
            source = """
import ctypes as ct
import gc
import weakref
import numpy as np
import cugeo.raster as raster
from cugeo.raster import _core
from cugeo.raster.io._writer import _marshal_creation
from cugeo.raster.io._abi import _typed_library
from cugeo.raster._ffi.structures import _WriterValue, _WriterOption, _WriterSessionOptions
import os
try:
    rows, owners = _marshal_creation([
        ('driver','GTiff'),('width',1),('height',1),('count',1),('dtype','uint16'),
        ('transform',raster.Affine(1,0,0,0,-1,1)),
    ])
    crs = (_WriterValue * 1)(_WriterValue(4,0,0,0.0,b'EPSG:4326'))
    creation = (_WriterOption * (len(rows)+1))(*rows,_WriterOption(b'crs',crs,1))
    options = _WriterSessionOptions();options.abi_size=ct.sizeof(options)
    output, error = ct.c_void_p(1), _core._error()
    path = os.path.join(os.environ['PROJ_DATA'],'unpublished.tif')
    code = _typed_library().cugeo_raster_writer_session_create(os.fsencode(path),None,creation,len(creation),ct.byref(options),ct.byref(output),ct.byref(error))
    assert code == 4, (code, error.message)
    assert not output.value
    print('native-code', code)
except ImportError as error:
    print(type(error).__name__)
"""
            environment = dict(os.environ, PROJ_DATA=directory, PROJ_LIB=directory)
            completed = subprocess.run([sys.executable, "-c", source], env=environment,
                                       capture_output=True, text=True)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertIn("native-code 4", completed.stdout)
            environment["CUGEO_PROJ_LIBRARY"] = str(Path(directory) / "missing.so")
            completed = subprocess.run([sys.executable, "-c", source], env=environment,
                                       capture_output=True, text=True)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertIn("ImportError", completed.stdout)


    def test_unsupported_metadata_does_not_retain_callers_or_change_raw_sizes(self):
        from cugeo.raster.io._abi import _GeoreferenceV1, _typed_library
        class Token:
            pass
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "compound.tif"
            self.reference(path, "EPSG:7405")
            with raster.open(path) as reader:
                native = _GeoreferenceV1()
                native.abi_size = ct.sizeof(native)
                library = _typed_library()
                error = _core._error()
                handle = reader._source._source
                self.assertEqual(library.cugeo_raster_dataset_get_georeference_v1(
                    handle, ct.byref(native), ct.byref(error)), 0)
                required = ct.c_size_t(999)
                raw = ct.create_string_buffer(max(1, native.crs_text_bytes))
                self.assertEqual(library.cugeo_raster_dataset_get_crs_text_v1(
                    handle, raw, native.crs_text_bytes, ct.byref(required), ct.byref(error)), 0)
                self.assertEqual(required.value, native.crs_text_bytes)
                self.assertEqual(required.value, len(raw.value) + 1)
                definition = ct.create_string_buffer(b"dirty")
                self.assertEqual(library.cugeo_raster_dataset_get_crs_definition_v1(
                    handle, definition, len(definition), ct.byref(required), ct.byref(error)), 2)
                self.assertEqual((required.value, definition.value), (0, b""))
                def access():
                    token = Token()
                    retained = weakref.ref(token)
                    try:
                        _ = reader.crs
                    except raster.UnsupportedError as failure:
                        self.assertEqual(failure.code, 2)
                    else:
                        self.fail("unsupported CRS was admitted")
                    return retained
                for _ in range(3):
                    retained = access()
                    gc.collect()
                    self.assertIsNone(retained())
                expected = gdal.Open(str(path)).ReadAsArray()
                np.testing.assert_array_equal(reader.read(out=np.empty((1, 3, 4), np.uint16))[0], expected)
