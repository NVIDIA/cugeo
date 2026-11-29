# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier detached RPC values and native persistence against pinned oracles."""
import copy
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import cugeo.raster as raster
from cugeo.raster.rpc import RPC
from cugeo.raster.errors import RPCError, RasterIOError

ROOT = Path(__file__).resolve().parents[1]
ORACLE = ROOT / 'tests/data/rpc_values.json'


class RpcValues(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        subprocess.run([sys.executable, str(ROOT/'scripts/generate_rpc_values.py'), '--check'], check=True)
        cls.fixture = json.loads(ORACLE.read_text())
        cls.cases = cls.fixture['cases']
        if not cls.cases:
            raise RuntimeError('empty RPC oracle')
        cls.reference = {case['name']: case for case in cls.fixture['rasterio']['cases']}

    def test_fields_dict_gdal_and_independent_zero_policy(self):
        for case in self.cases:
            if case['supplied'] is None:
                continue
            with self.subTest(case=case['name']):
                value = RPC(**copy.deepcopy(case['supplied']))
                reference = self.reference[case['name']]
                self.assertEqual(value.to_dict(), reference['to_dict'])
                expected = dict(reference['to_gdal'])
                # rpc-contract.md corrects Rasterio's omission of known zero.
                for name in ('err_bias', 'err_rand'):
                    if case['supplied'][name] == 0:
                        expected[name.upper()] = '0.0'
                self.assertEqual(value.to_gdal(), expected)
                self.assertEqual(RPC.from_gdal(case['domain']).to_dict(), reference['from_gdal'])
                detached = value.to_dict()
                detached['line_num_coeff'][0] = 999
                self.assertEqual(value.line_num_coeff, case['supplied']['line_num_coeff'])
                self.assertEqual(RPC(*[case['supplied'][key] for key in (
                    'height_off', 'height_scale', 'lat_off', 'lat_scale', 'line_den_coeff',
                    'line_num_coeff', 'line_off', 'line_scale', 'long_off', 'long_scale',
                    'samp_den_coeff', 'samp_num_coeff', 'samp_off', 'samp_scale')]).err_bias, None)

    def test_converter_is_distinct_from_executable_admission(self):
        domain = dict(self.cases[0]['domain'])
        domain['LINE_OFF'] = '123.25 trailing words'
        domain['LINE_NUM_COEFF'] += ' invalid ignored tail'
        value = RPC.from_gdal(domain)
        self.assertEqual(value.line_off, 123.25)
        self.assertEqual(value.line_num_coeff, self.cases[0]['supplied']['line_num_coeff'])
        domain['LINE_DEN_COEFF'] = '0 0'
        domain['HEIGHT_SCALE'] = '0'
        value = RPC.from_gdal(domain)
        self.assertEqual(value.line_den_coeff, [0., 0.])
        self.assertEqual(value.height_scale, 0.)
        del domain['LAT_OFF']
        with self.assertRaises(KeyError):
            RPC.from_gdal(domain)
        domain['LAT_OFF'] = 'broken'
        with self.assertRaises(RPCError) as caught:
            RPC.from_gdal(domain)
        self.assertEqual(caught.exception.code, 1)
        with self.assertRaises(TypeError):
            RPC.from_gdal({'LAT_OFF': 0})

    def test_native_reader_matches_independent_tags_and_tag_order(self):
        with tempfile.TemporaryDirectory() as directory:
            for case in self.cases:
                with self.subTest(case=case['name']):
                    path = Path(directory)/'source.tif'
                    path.write_bytes(bytes.fromhex(case['tiff_hex']))
                    with raster.open(path) as reader:
                        value = reader.rpcs
                        self.assertEqual(reader.tags(ns='RPC'), case['tags'])
                        if case['tag_values'] is None:
                            self.assertIsNone(value)
                            self.assertFalse(reader.metadata.georeference.has_rpc)
                            continue
                        expected = copy.deepcopy(case['supplied'])
                        for name in ('err_bias', 'err_rand'):
                            if expected[name] is None:
                                expected[name] = -1.
                        self.assertEqual(value.to_dict(), expected)
                        if case['name'] == 'metadata_only':
                            with self.assertRaises(raster.UnsupportedError) as caught:
                                raster.lowlevel.RpcModel.from_geotiff(value)
                            self.assertEqual(caught.exception.code, 2)
                        self.assertEqual(value._native_values(), tuple(case['tag_values']))
                        snapshot = reader.metadata.georeference.rpcs
                        snapshot.line_num_coeff.reverse()
                        snapshot.err_bias = 999
                        self.assertEqual(reader.rpcs._native_values(), tuple(case['tag_values']))
                        self.assertNotIn('rpcs', reader.profile)
                    self.assertEqual(value._native_values(), tuple(case['tag_values']))

    def test_native_writer_snapshots_values_and_mapping(self):
        with tempfile.TemporaryDirectory() as directory:
            for case in self.cases:
                if case['supplied'] is None:
                    continue
                for form in ('value', 'mapping', 'profile'):
                    with self.subTest(case=case['name'], form=form):
                        path = Path(directory)/(case['name']+form+'.tif')
                        supplied = RPC(**copy.deepcopy(case['supplied'])) if form != 'mapping' else dict(case['domain'])
                        creation = dict(driver='GTiff', width=3, height=2, count=1, dtype='uint8', rpcs=supplied)
                        writer = raster.open(path, 'w', profile=raster.RasterWriteProfile(**creation)) if form == 'profile' else raster.open(path, 'w', **creation)
                        self.assertFalse(path.exists())
                        self.assertEqual(writer.tags(ns='RPC'), case['tags'])
                        self.assertEqual(writer.profile['rpcs']._native_values(), tuple(case['tag_values']))
                        if isinstance(supplied, RPC):
                            supplied.line_num_coeff[0] = 999
                            supplied.err_bias = 999
                        else:
                            supplied['LINE_NUM_COEFF'] = '999'
                        pixels = np.arange(6, dtype=np.uint8).reshape(1, 2, 3)
                        writer.write(pixels)
                        writer.close()
                        self.assertTrue(writer.receipt.atomically_published)
                        with raster.open(path) as reader:
                            self.assertEqual(reader.rpcs._native_values(), tuple(case['tag_values']))
                            self.assertEqual(reader.tags(ns='RPC'), case['tags'])
                            out = np.zeros_like(pixels)
                            reader.read(out=out)
                            np.testing.assert_array_equal(out, pixels)
                        reference = os.environ.get('CUGEO_RASTER_RPC_GDAL_PYTHON')
                        if reference:
                            source = "from osgeo import gdal; import sys,json; assert gdal.VersionInfo()=='3080400'; d=gdal.Open(sys.argv[1]); print(json.dumps(d.GetMetadata('RPC')))"
                            observed = json.loads(subprocess.check_output([reference, '-c', source, str(path)], text=True))
                            self.assertEqual(observed, case['tags'])

    def test_writer_mapping_extraction_retains_gdal_defaults_and_token_rules(self):
        with tempfile.TemporaryDirectory() as directory:
            for case in self.fixture['mapping_cases']:
                with self.subTest(case=case['name']):
                    path = Path(directory)/'mapping.tif'
                    with raster.open(path, 'w', driver='GTiff', width=3, height=2, count=1,
                                     dtype='uint8', rpcs=case['domain']) as writer:
                        self.assertEqual(writer.tags(ns='RPC'), case['tags'])
                    with raster.open(path) as reader:
                        self.assertEqual(reader.rpcs._native_values(), tuple(case['tag_values']))
                        self.assertEqual(reader.tags(ns='RPC'), case['tags'])

    def test_invalid_rpc_arguments_and_conflicting_authorities(self):
        value = RPC(**copy.deepcopy(self.cases[0]['supplied']))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'output.tif'
            creation = dict(driver='GTiff', width=3, height=2, count=1, dtype='uint8')
            with raster.open(path, 'w', rpcs=None, **creation):
                pass
            with raster.open(path) as reader:
                self.assertIsNone(reader.rpcs)
                self.assertEqual(reader.tags(ns='RPC'), {})
            path.unlink()
            value.lat_off = float("inf")
            with self.assertRaises(RPCError) as caught:
                raster.open(path, 'w', rpcs=value, **creation)
            self.assertEqual(caught.exception.code, 1)
            with self.assertRaises(TypeError):
                raster.open(path, 'w', rpcs=[0.]*92, **creation)
            with self.assertRaises(ValueError) as caught:
                raster.open(path, 'w', rpcs=RPC(**self.cases[0]['supplied']), metadata={0: {'RPC': self.cases[0]['domain']}}, **creation)
            self.assertEqual(caught.exception.code, 1)
            with self.assertRaises(raster.UnsupportedError) as caught:
                raster.open(path, 'w', metadata={0: {'RPC': self.cases[0]['domain']}}, **creation)
            self.assertEqual(caught.exception.code, 2)
            self.assertFalse(path.exists())

    def test_generated_converter_grammar(self):
        cases = self.fixture['converters']
        self.assertGreater(len(cases), 200)
        for case in cases:
            with self.subTest(field=case['field'], text=case['text']):
                domain = self.cases[0]['domain'] | {case['field']:case['text']}
                if 'error' in case:
                    with self.assertRaises(RPCError) as caught:
                        RPC.from_gdal(domain)
                    self.assertEqual(caught.exception.code, 1)
                else:
                    observed = getattr(RPC.from_gdal(domain), case['field'].lower())
                    expected = case['value']
                    def compare(actual, wanted):
                        if isinstance(wanted, dict) and 'float_bits' in wanted:
                            number = struct.unpack('<d',struct.pack('<Q',wanted['float_bits']))[0]
                            self.assertTrue(np.isnan(actual) if np.isnan(number) else actual == number)
                        elif isinstance(wanted,list):
                            self.assertEqual(len(actual),len(wanted))
                            for x,y in zip(actual,wanted):
                                compare(x,y)
                        else:
                            self.assertEqual(actual,wanted)
                    compare(observed,expected)

    def test_real_tiff_and_jp2_domains_values_hashes_and_lifetime(self):
        self.assertGreaterEqual(len(self.fixture['containers']), 12)
        with tempfile.TemporaryDirectory() as directory:
            for case in self.fixture['containers']:
                with self.subTest(case=case['name']):
                    data = bytes.fromhex(case['hex'])
                    self.assertEqual(hashlib.sha256(data).hexdigest(),case['sha256'])
                    path = Path(directory)/(case['name']+case['suffix'])
                    path.write_bytes(data)
                    with raster.open(path) as reader:
                        self.assertEqual(reader.tags(ns='RPC'), case['tags'])
                        info = reader.metadata
                        before = hash(info)
                        with raster.open(path) as independent:
                            self.assertIsNot(info, independent.metadata)
                            self.assertEqual(info, independent.metadata)
                            self.assertEqual(before, hash(independent.metadata))
                        ref = case['rasterio']
                        if 'error' in ref:
                            if ref['error'] == 'KeyError':
                                with self.assertRaises(KeyError):
                                    _ = reader.rpcs
                            else:
                                with self.assertRaises(RPCError) as caught:
                                    _ = reader.rpcs
                                self.assertEqual(caught.exception.code, 1)
                        elif ref['value'] is None:
                            self.assertIsNone(reader.rpcs)
                            self.assertFalse(info.georeference.has_rpc)
                        else:
                            value = reader.rpcs
                            # A native stored tag preserves binary doubles; GDAL's
                            # decimal domain rounds them to fifteen significant digits.
                            if case['name'] in ('tag_and_xml','writer_extras','jp2_geo'):
                                self.assertEqual(value._native_values(),tuple(self.cases[0]['tag_values']))
                            else:
                                self.assertEqual(value.to_dict(),ref['value'])
                            self.assertTrue(info.georeference.has_rpc)
                            if case['name'] == 'xml_short':
                                with self.assertRaises(raster.UnsupportedError) as caught:
                                    raster.lowlevel.RpcModel.from_geotiff(value)
                                self.assertEqual(caught.exception.code,2)
                            value.line_num_coeff.reverse()
                            value.err_bias = 999
                            self.assertEqual(hash(info), before)
                            self.assertNotEqual(info.georeference.rpcs.err_bias, 999)
                    self.assertEqual(hash(info),before)
                    if 'value' in ref and ref['value'] is not None:
                        self.assertNotEqual(info.georeference.rpcs.err_bias,999)

    def test_jp2_owned_box_and_geojp2_conflict(self):
        case = next(case for case in self.fixture['containers'] if case['name']=='jp2_geo')
        source = bytes.fromhex(case['hex'])
        uuid = bytes.fromhex('63755261737465729d7b47118a5e2101')
        with tempfile.TemporaryDirectory() as directory:
            for conflict in (False,True):
                values = list(self.cases[0]['tag_values'])
                if conflict:
                    values[2] += 1
                payload = b'CURASTR1'+struct.pack('<IIIIdII',1,1,1,0,0.,1,0)
                payload += struct.pack('<IIIIdId',1,0,0,0,0.,0,0.)
                payload += struct.pack('<92d',*values)
                box = struct.pack('>I4s',24+len(payload),b'uuid')+uuid+payload
                path=Path(directory)/'owned.jp2'
                path.write_bytes(source+box)
                if conflict:
                    with self.assertRaises(RasterIOError) as caught:
                        raster.open(path)
                    self.assertEqual(caught.exception.code,4)
                else:
                    with raster.open(path) as reader:
                        self.assertEqual(reader.rpcs._native_values(),tuple(values))
                        self.assertEqual(reader.tags(ns='RPC'),case['tags'])

    def test_malformed_storage_keeps_native_io_class(self):
        original = bytes.fromhex(self.cases[0]['tiff_hex'])
        offset = struct.unpack_from('<I', original, 4)[0]
        count = struct.unpack_from('<H', original, offset)[0]
        entries = [offset+2+index*12 for index in range(count)]
        rpc_entry = next(position for position in entries if struct.unpack_from('<H', original, position)[0] == 50844)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'malformed.tif'
            for field, kind, value in ((2, 'H', 3), (4, 'I', 91)):
                data = bytearray(original)
                struct.pack_into('<'+kind, data, rpc_entry+field, value)
                path.write_bytes(data)
                with self.assertRaises(RasterIOError) as caught:
                    raster.open(path)
                self.assertEqual(caught.exception.code, 4)

    @unittest.skipUnless(os.environ.get("CUGEO_RASTER_RPC_TEST_LOCALE"), "select an installed comma-decimal locale for the subprocess control")
    def test_numeric_locale_is_independent_and_preserved(self):
        source = r'''import locale,sys,json,struct,os
from pathlib import Path
import cugeo.raster as raster
fixture=json.loads(Path(sys.argv[1]).read_text())
case=fixture['cases'][0]
try: locale.setlocale(locale.LC_NUMERIC,os.environ['CUGEO_RASTER_RPC_TEST_LOCALE'])
except locale.Error: raise RuntimeError('de_DE.UTF-8 test locale is required')
before=locale.localeconv()['decimal_point']
assert before==','
path=Path(sys.argv[2])
with raster.open(path,'w',driver='GTiff',width=3,height=2,count=1,dtype='uint8',rpcs=case['domain']) as writer:
 assert writer.tags(ns='RPC')==case['tags']
with raster.open(path) as reader:
 assert reader.rpcs._native_values()==tuple(case['tag_values'])
 assert reader.tags(ns='RPC')==case['tags']
assert locale.localeconv()['decimal_point']==before
'''
        with tempfile.TemporaryDirectory() as directory:
            subprocess.run([sys.executable,'-c',source,str(ORACLE),str(Path(directory)/'locale.tif')],check=True)

    def test_metadata_path_does_not_load_cuda_or_reference_runtime(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'source.tif'
            path.write_bytes(bytes.fromhex(self.cases[0]['tiff_hex']))
            source = r'''
import sys
from pathlib import Path
import cugeo.raster as raster
from cugeo.raster.rpc import RPC
with raster.open(sys.argv[1]) as reader:
    value = RPC.from_gdal(reader.rpcs.to_gdal())
    assert reader.tags(ns='RPC')['ERR_BIAS'] == '0'
with raster.open(sys.argv[2], 'w', driver='GTiff', width=3, height=2, count=1, dtype='uint8', rpcs=value) as writer:
    assert writer.tags(ns='RPC')['ERR_RAND'] == '0'
assert value.err_bias == 0.
with raster.open(sys.argv[3]) as reader:
    assert reader.rpcs.err_bias == 0.
    assert reader.tags(ns='RPC')['ERR_BIAS'] == '0'
assert not {'cupy', 'rasterio', 'osgeo', 'cuda.bindings.driver'} & sys.modules.keys()
loaded = Path('/proc/self/maps').read_text()
assert not any(name in loaded for name in ('libcuda.so', 'libcudart.so')), loaded
'''
            jp2 = Path(directory)/'source.jp2'
            jp2.write_bytes(bytes.fromhex(next(case for case in self.fixture['containers'] if case['name']=='jp2_geo')['hex']))
            subprocess.run([sys.executable, '-c', source, str(path), str(Path(directory)/'out.tif'),str(jp2)], check=True)


if __name__ == '__main__':
    unittest.main()
