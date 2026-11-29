# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier demanded file metadata; independent GDAL inputs and copied pixels."""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from affine import Affine
import numpy as np

import cugeo.raster as raster
from cugeo.raster.enums import Resampling
from cugeo.raster.warp import reproject


def assert_affine_crs_overlap(test, facts, source_crs, destination_crs):
    # docs/warp-contract.md: constructor peaks include live input; retained
    # constructor bytes exclude it. Created CRS owners and WKT transports
    # remain live throughout native preparation, including its transient peak.
    creation = facts['geometry_creation']
    native_peak = creation['known_peak_bytes'] - creation['retained_input_bytes']
    created = sum(value['retained_bytes'] for value in facts.get('crs_preparation', ()))
    transports = sum(crs.to_wkt_into(version='WKT2_2019')
                     for crs in (source_crs, destination_crs))
    test.assertGreaterEqual(facts['known_peak_bytes'], native_peak + created + transports)
    test.assertGreaterEqual(creation['retained_input_bytes'], created + transports)


class FileSource(unittest.TestCase):
    def test_registered_jpeg2000_reference_preserves_pixels_and_georeference(self):
        import hashlib
        import json

        fixture = Path(__file__).resolve().parents[1] / 'tests/data/sentinel2_bgr_10m_1001x1001.tif'
        directory = self.directory / 'registered-jpeg2000'
        subprocess.run([os.environ['CUGEO_GDAL_REFERENCE_PYTHON'],
            str(Path(__file__).with_name('geolocation_file_reference.py')),
            '--jpeg2000', str(fixture), str(directory)], check=True)
        record = json.loads((directory / 'reference.json').read_text())
        path = directory / 'source.jp2'
        self.assertEqual(hashlib.sha256(fixture.read_bytes()).hexdigest(), record['source_sha256'])
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), record['jpeg2000_sha256'])
        with raster.open(path) as reader:
            self.assertEqual((reader.count, reader.height, reader.width), tuple(record['shape']))
            self.assertEqual(reader.transform, Affine.from_gdal(*record['georeference']['transform']))
            self.assertEqual(reader.crs.to_epsg(), int(record['georeference']['epsg']))
            self.assertEqual(reader.nodatavals, tuple(band['nodata'] for band in record['band_metadata']))
            self.assertEqual(tuple(map(int, reader.colorinterp)),
                tuple(band['color'] for band in record['band_metadata']))
            self.assertEqual(tuple(sum(map(int, flags)) for flags in reader.mask_flag_enums),
                tuple(band['mask_flags'] for band in record['band_metadata']))

    def test_jpeg2000_typed_source_facts_rejection_and_restoration(self):
        import ctypes as ct
        import json
        from cugeo.raster._ffi.errors import error_record, check_result
        from cugeo.raster._ffi.facade import library
        from cugeo.raster._ffi.structures import _FileSource, _FileSourceFacts
        from cugeo.raster.io.jpeg2000 import Jpeg2000Source

        path = Path(__file__).resolve().parents[1] / 'tests/data/jpeg2000/geojp2_u16_c3.jp2'
        reference = subprocess.run([os.environ['CUGEO_GDAL_REFERENCE_PYTHON'], '-c', '''
from osgeo import gdal
import json,sys
assert gdal.VersionInfo('RELEASE_NAME')=='3.8.4'
d=gdal.Open(sys.argv[1]); assert d is not None
print(json.dumps(dict(width=d.RasterXSize,height=d.RasterYSize,bands=d.RasterCount,
                     dtype=gdal.GetDataTypeName(d.GetRasterBand(1).DataType))))
''', str(path)], text=True, capture_output=True, check=True)
        expected = json.loads(reference.stdout)
        self.assertEqual(expected['dtype'], 'UInt16')
        with Jpeg2000Source(path) as source:
            descriptor = _FileSource(ct.sizeof(_FileSource), 2, source._source)
            facts = _FileSourceFacts()
            error = error_record()
            query = library().cugeo_raster_file_source_get_facts
            for kind, handle, size, expected_code in (
                    (2, source._source, ct.sizeof(_FileSource), 0),
                    (0, source._source, ct.sizeof(_FileSource), 1),
                    (2, None, ct.sizeof(_FileSource), 1),
                    (2, source._source, 0, 1),
                    (2, source._source, ct.sizeof(_FileSource), 0)):
                with self.subTest(kind=kind, present=handle is not None, size=size):
                    descriptor.kind, descriptor.handle, descriptor.abi_size = kind, handle, size
                    facts.abi_size = ct.sizeof(facts)
                    code = query(ct.byref(descriptor), ct.byref(facts), None, 0, ct.byref(error))
                    self.assertEqual(code, expected_code)
                    if code == 0:
                        check_result(code, error)
                        self.assertEqual((facts.width, facts.height, facts.bands),
                            tuple(expected[key] for key in ('width', 'height', 'bands')))
                        self.assertEqual(facts.sample_type, 2)

    def test_file_facts_opaque_aliases_leave_both_codecs_usable(self):
        import ctypes as ct
        from cugeo.raster._ffi.errors import error_record, check_result
        from cugeo.raster._ffi.facade import library
        from cugeo.raster._ffi.structures import _FileSource, _FileSourceFacts, _Error
        from cugeo.raster.io.jpeg2000 import Jpeg2000Source
        from cugeo.raster.lowlevel import RasterSource

        jpeg = Path(__file__).resolve().parents[1] / 'tests/data/jpeg2000/geojp2_u16_c3.jp2'
        query = library().cugeo_raster_file_source_get_facts
        for kind, constructor, path in ((1, RasterSource, self.plain_path),
                                       (2, Jpeg2000Source, jpeg)):
            with constructor(path) as source, self.subTest(codec=kind):
                descriptor = _FileSource(ct.sizeof(_FileSource), kind, source._source)
                handle = int(source._source.value)
                original = ct.string_at(handle, ct.sizeof(ct.c_void_p))
                for role in ('output', 'error', 'crs'):
                    with self.subTest(role=role):
                        facts, error = _FileSourceFacts(), error_record()
                        facts.abi_size = ct.sizeof(facts)
                        facts.flags = 4 if role == 'crs' else 0
                        facts.budget_bytes = 8 << 20
                        out = ct.cast(handle, ct.POINTER(_FileSourceFacts)) if role == 'output' else ct.byref(facts)
                        err = ct.cast(handle, ct.POINTER(_Error)) if role == 'error' else ct.byref(error)
                        crs = ct.cast(handle, ct.POINTER(ct.c_char)) if role == 'crs' else None
                        before = bytes(facts), bytes(error)
                        self.assertEqual(query(ct.byref(descriptor), out, crs,
                            int(role == 'crs'), err), 1)
                        self.assertEqual(ct.string_at(handle, len(original)), original)
                        self.assertEqual((bytes(facts), bytes(error)), before)
                        check_result(query(ct.byref(descriptor), ct.byref(facts), None,
                            0, ct.byref(error)), error)
                        self.assertGreater(facts.width * facts.height * facts.bands, 0)
                for function in ('cugeo_raster_file_warp_create',
                                 'cugeo_raster_geolocation_file_warp_cuda'):
                    for role in ('output', 'error'):
                        with self.subTest(function=function, role=role):
                            slot, error = ct.c_void_p(0x5a5a), error_record()
                            out = ct.cast(handle, ct.POINTER(ct.c_void_p)) if role == 'output' else ct.byref(slot)
                            err = ct.cast(handle, ct.POINTER(_Error)) if role == 'error' else ct.byref(error)
                            error_before = bytes(error)
                            arguments = [None, ct.byref(descriptor), 0, None, 0, None]
                            if function.endswith('_cuda'):
                                arguments += [None, 0, 0, None, 0, None, 0]
                            self.assertEqual(getattr(library(), function)(*arguments, out, err), 1)
                            self.assertEqual(slot.value, 0x5a5a)
                            self.assertEqual(bytes(error), error_before)
                            self.assertEqual(ct.string_at(handle, len(original)), original)
                            facts = _FileSourceFacts()
                            facts.abi_size = ct.sizeof(facts)
                            check_result(query(ct.byref(descriptor), ct.byref(facts), None,
                                0, ct.byref(error)), error)
                            self.assertGreater(facts.width * facts.height * facts.bands, 0)

    @classmethod
    def setUpClass(cls):
        cls.directory = Path(tempfile.mkdtemp(prefix="file-source-metadata-"))
        cls.path = cls.directory / 'metadata-rich.tif'
        cls.plain_path = cls.directory / 'plain.tif'
        reference = os.environ.get('CUGEO_GDAL_REFERENCE_PYTHON')
        if not reference:
            raise RuntimeError('CUGEO_GDAL_REFERENCE_PYTHON is required')
        subprocess.run([reference, '-c', '''
from osgeo import gdal,osr
import sys
assert gdal.VersionInfo('RELEASE_NAME')=='3.8.4'
crs=osr.SpatialReference();crs.ImportFromEPSG(32631)
for page in range(3):
 d=gdal.GetDriverByName('GTiff').Create(sys.argv[1],32,16,3,gdal.GDT_UInt16,
     options=[] if page==0 else ['APPEND_SUBDATASET=YES'])
 assert d is not None
 d.SetGeoTransform((500000,2,0,7200000,0,-3));d.SetProjection(crs.ExportToWkt())
 for band in range(1,4):
  d.GetRasterBand(band).Fill(31+7*band+11*page)
  d.GetRasterBand(band).SetNoDataValue(65535)
 d.SetMetadata({f'entry{i}':str(page)+':'+('abcdefg'*4096) for i in range(4)},'TEST')
 d=None
d=gdal.Open(sys.argv[1]);assert len(d.GetSubDatasets())==3
assert len(d.GetMetadata('TEST'))==4
d=None
d=gdal.GetDriverByName('GTiff').Create(sys.argv[2],32,16,3,gdal.GDT_UInt16)
d.SetGeoTransform((500000,2,0,7200000,0,-3));d.SetProjection(crs.ExportToWkt())
for band in range(1,4):
 d.GetRasterBand(band).Fill(31+7*band)
d=None
''', str(cls.path), str(cls.plain_path)], check=True)

    def check_pixels(self, source, bands, *, destination_crs=32631, capacity=8 << 20):
        for method in (Resampling.nearest, Resampling.bilinear):
            backing = np.full((len(bands),4,9),197,np.uint16)
            out = backing[:,1:3,1:7:2]
            result = reproject(source,out,dst_crs=destination_crs,
                dst_transform=Affine(2,0,500000,0,-3,7200000),resampling=method,
                memory_budget_bytes=capacity,return_status=True,return_receipt=True)
            expected = np.full(backing.shape,197,np.uint16)
            for index,band in enumerate(bands):
                expected[index,1:3,1:7:2]=31+7*band
            np.testing.assert_array_equal(backing,expected)
            np.testing.assert_array_equal(result.status,np.zeros((2,3),np.uint8))
            np.testing.assert_array_equal(result.validity,np.ones((2,3),bool))
            self.assertTrue(result.receipt.file['complete'])
            self.assertEqual(result.receipt.file['completed_pixels'],6)
            self.assertLessEqual(result.receipt.file['known_peak_bytes'],capacity)
            if destination_crs != 32631:
                assert_affine_crs_overlap(self, result.receipt.file,
                    raster.CRS.from_epsg(32631), raster.CRS.from_user_input(destination_crs))

    def test_large_literal_crs_retains_transport_during_affine_preparation(self):
        base = raster.CRS.from_epsg(32631).to_wkt('WKT2_2019')
        for name in ('declared chart '+'a'*300000, '地理 café 🛰'*24000):
            with self.subTest(name_bytes=len(name.encode())):
                definition = base.replace('WGS 84 / UTM zone 31N', name, 1)
                self.check_pixels(self.plain_path, [1, 2, 3],
                    destination_crs=definition, capacity=32 << 20)

    def test_internal_path_avoids_eager_multi_image_catalog(self):
        from cugeo.raster.io import _reader
        with patch.object(_reader,'_metadata',wraps=_reader._metadata) as metadata:
            self.check_pixels(self.path,[1,2,3])
            self.assertEqual(metadata.call_count,0)

    def test_caller_reader_and_repeated_band_preserve_native_pixels(self):
        from cugeo.raster.io import _reader
        with raster.open(self.path) as reader:
            self.assertEqual(len(reader.metadata.images),3)
            with patch.object(_reader,'_metadata',wraps=_reader._metadata) as metadata:
                self.check_pixels(reader,[1,2,3])
                self.check_pixels(raster.band(reader,[3,1,3]),[3,1,3])
                self.assertEqual(metadata.call_count,0)

    def test_registered_pair_requires_its_source_chart(self):
        x=np.array([[0.,32.],[0.,32.]])
        y=np.array([[0.,0.],[16.,16.]])
        out=np.full((3,2,3),197,np.uint16)
        with self.assertRaises(ValueError):
            reproject(self.path,out,src_geoloc_array=(x,y),dst_crs=32631,
                dst_transform=Affine.identity(),memory_budget_bytes=8 << 20)
        np.testing.assert_array_equal(out,197)

    def test_source_preadmission_reports_output_without_mutation(self):
        from cugeo.raster._ffi.errors import ResourceLimitError

        backing=np.full((3,16,32),197,np.uint16)
        out=backing[:,:2,:3]
        with self.assertRaises(ResourceLimitError) as failure:
            reproject(self.path,out,dst_crs=32631,
                dst_transform=Affine.identity(),memory_budget_bytes=1,
                return_receipt=True)
        self.assertEqual(failure.exception.code,8)
        self.assertFalse(failure.exception.receipt['complete'])
        facts=failure.exception.receipt['source_admission']
        self.assertEqual(facts['retained_output_bytes'],backing.nbytes)
        self.assertGreater(facts['required_bytes'],facts['budget_bytes'])
        np.testing.assert_array_equal(backing,np.full(backing.shape,197,np.uint16))

    def test_registered_crs_transport_refuses_before_materialization(self):
        from cugeo.raster._crs import CRS
        from cugeo.raster._ffi.errors import ResourceLimitError

        base=CRS.from_epsg(32631).to_wkt('WKT2_2019')
        for name in ('declared chart '+'a'*300000,'地理 café 🛰'*24000):
            crs=CRS.from_wkt(base.replace('WGS 84 / UTM zone 31N',name,1))
            out=np.full((3,2,3),197,np.uint16)
            x=np.array([[0.,32.],[0.,32.]])
            y=np.array([[0.,0.],[16.,16.]])
            exported=[]
            original=CRS.to_wkt
            def observe(value,version=None):
                result=original(value,version)
                exported.append(len(result))
                return result
            with self.subTest(name_bytes=len(name.encode())), patch.object(CRS,'to_wkt',observe):
                with patch('cugeo.raster._crs.bytearray',wraps=bytearray,create=True) as growth:
                    with self.assertRaises(ResourceLimitError) as failure:
                        reproject(self.plain_path,out,src_geoloc_array=(x,y),src_crs=crs,
                            dst_crs=32631,dst_transform=Affine.identity(),memory_budget_bytes=200000)
                    self.assertEqual(failure.exception.code,8)
                    facts=failure.exception.receipt['crs_transport']
                    self.assertGreater(facts['required_bytes'],facts['capacity_bytes'])
                    self.assertEqual(facts['materialized_bytes'],0)
                    self.assertEqual(growth.call_count,0)
                self.assertEqual(exported,[])
            np.testing.assert_array_equal(out,np.full(out.shape,197,np.uint16))
            np.testing.assert_array_equal(x,[[0.,32.],[0.,32.]])
            np.testing.assert_array_equal(y,[[0.,0.],[16.,16.]])

    def test_crs_query_admits_overlap_before_buffer_writes(self):
        import ctypes as ct
        from cugeo.raster._ffi.errors import error_record, check_result
        from cugeo.raster._ffi.facade import library
        from cugeo.raster._ffi.structures import _FileSourceFacts
        from cugeo.raster._crs import CRS

        with raster.lowlevel.RasterSource(self.path,memory_budget_bytes=8 << 20) as source:
            facts=_FileSourceFacts()
            facts.abi_size=ct.sizeof(facts)
            facts.flags=4
            facts.budget_bytes=8 << 20
            facts.retained_input_bytes=512
            error=error_record()
            query=library().cugeo_raster_file_source_get_facts
            check_result(query(ct.byref(source._file_input()),ct.byref(facts),None,0,ct.byref(error)),error)
            required=facts.crs_bytes
            self.assertGreater(required,1)
            self.assertGreaterEqual(facts.query_peak_bytes,facts.retained_bytes+512+6*required)
            self.assertLessEqual(facts.query_peak_bytes,8 << 20)
            buffer=(ct.c_ubyte*(required+2))(*([197]*(required+2)))
            pointer=ct.cast(ct.byref(buffer,1),ct.c_void_p)
            facts.budget_bytes=facts.retained_bytes+512
            self.assertEqual(query(ct.byref(source._file_input()),ct.byref(facts),pointer,required,ct.byref(error)),8)
            self.assertEqual(bytes(buffer),bytes([197])*(required+2))
            facts.budget_bytes=8 << 20
            check_result(query(ct.byref(source._file_input()),ct.byref(facts),pointer,required,ct.byref(error)),error)
            self.assertEqual(buffer[0],197)
            self.assertEqual(buffer[-1],197)
            self.assertTrue(CRS.from_wkt(bytes(buffer[1:-1]).rstrip(b'\0').decode()).equals(32631))

    def test_raw_crs_normalization_refuses_before_request_growth(self):
        import json
        from cugeo.raster import CRS
        from cugeo.raster.geolocation import GeolocationGrid
        from cugeo.raster._ffi.errors import ResourceLimitError
        from cugeo.proj import _crs_preparation

        base=CRS.from_epsg(32631).to_wkt('WKT2_2019')
        x=np.array([[0.,32.],[0.,32.]])
        y=np.array([[0.,0.],[16.,16.]])
        for name in ('declared chart '+'a'*300000,'地理 café 🛰'*24000):
            canonical=CRS.from_wkt(base.replace('WGS 84 / UTM zone 31N',name,1))
            definition=canonical.to_wkt('WKT2_2019')
            mapping=canonical.to_dict(projjson=True)

            class Foreign:
                def __init__(self):
                    self.calls=0
                def to_wkt(self):
                    self.calls+=1
                    return definition

            with GeolocationGrid(x,y,source_shape=(16,32),crs=canonical,
                    steps=(32,16)) as grid:
                for kind in ('wkt','json','mapping','foreign'):
                    for registered in (False,True):
                        foreign=Foreign()
                        value={'wkt':definition,'json':json.dumps(mapping),
                            'mapping':mapping,'foreign':foreign}[kind]
                        out=np.full((3,2,3),197,np.uint16)
                        with self.subTest(kind=kind,registered=registered,name_bytes=len(name.encode())):
                            with patch.object(_crs_preparation,'bytearray',wraps=bytearray,create=True) as growth:
                                with self.assertRaises(ResourceLimitError) as failure:
                                    reproject(self.plain_path,out,
                                        src_geoloc_array=grid if registered else (x,y),src_crs=value,
                                        dst_crs=32631,dst_transform=Affine.identity(),memory_budget_bytes=200000)
                                self.assertEqual(failure.exception.code,8)
                                facts=failure.exception.receipt['crs_preparation']
                                self.assertIsNone(facts['known_peak_bytes'])
                                self.assertIsNone(facts['retained_bytes'])
                                self.assertGreater(facts['required_bytes'],facts['memory_budget_bytes'])
                                self.assertTrue(all(not call.args or call.args[0]<=200000
                                    for call in growth.call_args_list))
                            self.assertEqual(foreign.calls,int(kind=='foreign'))
                            np.testing.assert_array_equal(out,np.full(out.shape,197,np.uint16))
                            np.testing.assert_array_equal(x,[[0.,32.],[0.,32.]])
                            np.testing.assert_array_equal(y,[[0.,0.],[16.,16.]])
