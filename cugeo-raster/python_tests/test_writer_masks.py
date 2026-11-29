# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier public mask semantics; independent reference reopen is on demand."""
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

import cugeo.raster as raster
from cugeo.raster.windows import Window


def pixels():
    y, x = np.indices((19, 37))
    return ((x * 3 + y * 7) % 256).astype(np.uint8).reshape(1, 19, 37)


def create(path, **options):
    return raster.open(path, 'w', driver='GTiff', width=37, height=19,
                       count=1, dtype='uint8', nodata=0, **options)


def reopen(test, path, expected, explicit=True):
    with raster.open(path) as reader:
        actual_pixels = np.full((1, 19, 37, 2), 93, dtype=np.uint8)
        reader.read(out=actual_pixels[..., 0])
        np.testing.assert_array_equal(actual_pixels[..., 0], pixels())
        test.assertTrue(np.all(actual_pixels[..., 1] == 93))
        actual = np.full((19, 37, 2), 93, dtype=np.uint8)
        reader.read_masks(1, out=actual[..., 0])
        np.testing.assert_array_equal(actual[..., 0], expected)
        test.assertTrue(np.all(actual[..., 1] == 93))
        test.assertEqual([flag.name for flag in reader.mask_flag_enums[0]],
                         ['per_dataset'] if explicit else ['nodata'])
    if os.environ.get('CUGEO_GDAL_REFERENCE_PYTHON'):
        program = '''
import json,sys
from osgeo import gdal
assert gdal.VersionInfo('RELEASE_NAME') == '3.8.4'
gdal.UseExceptions()
with gdal.Open(sys.argv[1]) as d:
 b=d.GetRasterBand(1);m=b.GetMaskBand()
 print(json.dumps({'pixels':b.ReadAsArray().tolist(),'mask':m.ReadAsArray().tolist(),
                   'flags':b.GetMaskFlags(),'nodata':b.GetNoDataValue(),
                   'bits':m.GetMetadataItem('NBITS','IMAGE_STRUCTURE')}))
'''
        run = subprocess.run(['uv', 'run', '--no-project', '--python',
                              os.environ['CUGEO_GDAL_REFERENCE_PYTHON'],
                              'python', '-c', program, str(path)],
                             capture_output=True, text=True, check=True)
        info = json.loads(run.stdout)
        np.testing.assert_array_equal(info['pixels'], pixels()[0])
        np.testing.assert_array_equal(info['mask'], expected)
        test.assertEqual(info['flags'], 2 if explicit else 8)
        test.assertEqual(info['nodata'], 0)
        if explicit:
            test.assertEqual(info['bits'], '1')
    if os.environ.get('CUGEO_RASTER_RASTERIO_PYTHON'):
        program = '''
import json,sys,rasterio
assert rasterio.__version__ == '1.4.4'
with rasterio.open(sys.argv[1]) as d:
 print(json.dumps({'pixels':d.read(1).tolist(),'mask':d.read_masks(1).tolist(),
                   'flags':[f.name for f in d.mask_flag_enums[0]],'nodata':d.nodata}))
'''
        run = subprocess.run(['uv', 'run', '--no-project', '--python',
                              os.environ['CUGEO_RASTER_RASTERIO_PYTHON'],
                              'python', '-c', program, str(path)],
                             capture_output=True, text=True, check=True)
        info = json.loads(run.stdout)
        np.testing.assert_array_equal(info['pixels'], pixels()[0])
        np.testing.assert_array_equal(info['mask'], expected)
        test.assertEqual(info['flags'], ['per_dataset'] if explicit else ['nodata'])
        test.assertEqual(info['nodata'], 0)


class WriterMasks(unittest.TestCase):
    def test_real_storage_encode_sync_and_mask_verification_faults_preserve_target(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            library = Path(tmp)/'fault.so'
            subprocess.run(['cc', '-shared', '-fPIC', '-O2', str(root/'tests/writer_masks/file_faults.c'),
                            '-ldl', '-o', str(library)], check=True, capture_output=True, text=True)
            program = '''
import os,sys
from pathlib import Path
import numpy as np
from python_tests.test_writer_masks import create,pixels
path=Path(sys.argv[1]);trigger=Path(os.environ['CUGEO_WRITER_TRIGGER'])
path.write_bytes(b'old destination')
writer=create(path)
writer.write(pixels())
if os.environ['CUGEO_WRITER_FAULT'] != 'stage':
 writer.write_mask(np.ones((19,37),dtype=np.uint8))
trigger.write_bytes(b'trigger')
try:
 if os.environ['CUGEO_WRITER_FAULT'] == 'stage': writer.write_mask(np.ones((19,37),dtype=np.uint8))
 else: writer.close()
except Exception as error:
 assert error.code == 4, (type(error),getattr(error,'code',None),str(error))
else: raise AssertionError('real injected fault did not fail')
for _ in range(2):
 try: writer.close()
 except Exception as error: assert error.code == 4
 else: raise AssertionError('terminal close retried or published')
assert path.read_bytes() == b'old destination'
if os.environ['CUGEO_WRITER_FAULT'] == 'mask-verify': assert trigger.read_text() == 'mask-corrupted'
if os.environ['CUGEO_WRITER_FAULT'] == 'publish': assert trigger.read_text() == 'rename-refused'
writer.abort()
'''
            for fault in ('stage', 'encode', 'sync', 'verify', 'mask-verify', 'publish'):
                with self.subTest(fault=fault):
                    env = dict(os.environ, LD_PRELOAD=str(library), CUGEO_WRITER_FAULT=fault,
                               CUGEO_WRITER_TRIGGER=str(Path(tmp)/f'trigger-{fault}'),
                               CUGEO_MASK_CORRUPT_SCRIPT=str(root/'tests/writer_masks/corrupt_mask.py'))
                    run = subprocess.run(['uv', 'run', '--no-project', '--python', sys.executable,
                                          'python', '-c', program, str(Path(tmp)/f'{fault}.tif')],
                                         capture_output=True, text=True, env=env)
                    self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

    def test_c11_and_cpp20_bool_byte_mask_calls_reopen_independently(self):
        root = Path(__file__).resolve().parents[1]
        from cugeo.raster.io._abi import _typed_library
        library = Path(_typed_library()._name)
        with tempfile.TemporaryDirectory() as tmp:
            for compiler, standard, suffix in (('cc', 'c11', 'c'), ('c++', 'c++20', 'cpp')):
                with self.subTest(compiler=compiler):
                    path = Path(tmp)/f'caller-{suffix}.tif'
                    binary = Path(tmp)/f'caller-{suffix}'
                    subprocess.run([compiler, f'-std={standard}', '-Wall', '-Wextra', '-Werror',
                                    '-I'+str(root/'include'), str(root/f'tests/writer_masks/public_api.{suffix}'),
                                    str(library), '-Wl,-rpath,'+str(library.parent), '-o', str(binary)],
                                   capture_output=True, text=True, check=True)
                    subprocess.run([str(binary), str(path)], capture_output=True, text=True, check=True)
                    expected = np.where(np.arange(37*19).reshape(19, 37) % 3 != 0, 255, 0).astype(np.uint8)
                    expected[-1, -1] = 255
                    reopen(self, path, expected)

    def test_hw_presentation_refusals_are_typed_and_recoverable(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'presentation.tif'
            path.write_bytes(b'old destination')
            with create(path) as writer:
                writer.write(pixels())
                for dtype in (np.bool_, np.uint8):
                    backing = np.full((2, 21, 41), 1, dtype=dtype)
                    before = backing.copy()
                    for count in (1, 2):
                        with self.subTest(dtype=dtype, bands=count):
                            with self.assertRaises(raster.UnsupportedError) as caught:
                                writer.write_mask(backing[:count, 1:20, 2:39])
                            self.assertEqual(caught.exception.code, 2)
                            self.assertFalse(writer.closed)
                            self.assertEqual(writer.budget.mask_disk_bytes, 0)
                            self.assertEqual(path.read_bytes(), b'old destination')
                            np.testing.assert_array_equal(backing, before)
                for scalar in (True, False, np.bool_(True), np.bool_(False)):
                    with self.subTest(scalar=scalar):
                        with self.assertRaises(raster.UnsupportedError) as caught:
                            writer.write_mask(scalar)
                        self.assertEqual(caught.exception.code, 2)
                with self.assertRaises(TypeError):
                    writer.write_mask(object())
                writer.write_mask(np.ones((19, 37), dtype=bool))
            reopen(self, path, np.full((19, 37), 255, dtype=np.uint8))

    def test_full_partial_order_and_strides_preserve_pixels(self):
        for tiled in (False, True):
            for big in ('no', 'yes'):
                with self.subTest(tiled=tiled, big=big), tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp)/'mask.tif'
                    options = dict(tiled=True, blockxsize=16, blockysize=16) if tiled else dict(blockysize=4)
                    expected = np.zeros((19, 37), dtype=np.uint8)
                    with create(path, bigtiff=big, **options) as writer:
                        writer.write(pixels())
                        for step, (x, y, width, height) in enumerate(((3, 2, 31, 13), (8, 7, 15, 12), (0, 0, 37, 19), (36, 18, 1, 1))):
                            model = np.arange(width*height).reshape(height, width)
                            values = (model % 3 != 0) if step % 2 else np.array([0, 1, 128, 255], dtype=np.uint8)[model % 4]
                            backing = np.full((height, width*2+3), 93, dtype=np.uint8)
                            backing[:, 1:1+width*2:2] = values
                            before = backing.copy()
                            source = backing[:, 1:1+width*2:2]
                            if step % 2:
                                source = values
                            self.assertIsNone(writer.write_mask(source, window=Window(x, y, width, height)))
                            np.testing.assert_array_equal(backing, before)
                            expected[y:y+height, x:x+width] = np.where(values != 0, 255, 0)
                            source[...] = 0
                        self.assertGreater(writer.budget.mask_disk_bytes, 0)
                        self.assertFalse(path.exists())
                    self.assertGreater(writer.receipt.mask_payload_bytes, 0)
                    self.assertGreater(writer.receipt.mask_chunk_count, 0)
                    self.assertEqual(writer.receipt.mask_device_to_host_bytes, 0)
                    reopen(self, path, expected)

    def test_compressed_pixel_ranges_survive_mask_contribution(self):
        for compression in ('lzw','deflate'):
            for tiled in (False,True):
                with self.subTest(compression=compression,tiled=tiled), tempfile.TemporaryDirectory() as tmp:
                    path=Path(tmp)/'compressed.tif'
                    layout=dict(tiled=True,blockxsize=16,blockysize=16) if tiled else dict(blockysize=4)
                    mask=(np.arange(37*19).reshape(19,37)%3!=0)
                    with create(path,compression=compression,**layout) as writer:
                        writer.write(pixels())
                        writer.write_mask(mask)
                    self.assertEqual(writer.receipt.compression,compression)
                    reopen(self,path,np.where(mask,255,0).astype(np.uint8))

    def test_first_partial_leaves_untouched_invalid(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'partial.tif'
            expected = np.zeros((19, 37), dtype=np.uint8)
            expected[2:15, 3:34] = 255
            with create(path) as writer:
                writer.write_mask(np.full((13, 31), 128, dtype=np.uint8), window=Window(3, 2, 31, 13))
                writer.write(pixels())
            reopen(self, path, expected)

    def test_refused_first_mask_has_no_storage_and_is_recoverable(self):
        with tempfile.TemporaryDirectory() as tmp:
            for invalid in (False, True):
                path = Path(tmp)/f'absence-{invalid}.tif'
                with create(path) as writer:
                    writer.write(pixels())
                    if invalid:
                        for mask, window, code in (
                            (np.ones((19, 37), dtype=np.uint16), None, 2),
                            (np.ones((19, 37), dtype=np.uint8), (-1, 0, 37, 19), 1),
                            (np.ones((19, 37), dtype=np.uint8), (0.5, 0, 36, 19), 2),
                            (np.ones((1, 1), dtype=np.uint8), None, 2),
                        ):
                            with self.subTest(code=code, window=window), self.assertRaises(Exception) as caught:
                                writer.write_mask(mask, window=None if window is None else Window(*window))
                            self.assertEqual(getattr(caught.exception, 'code', None), code)
                            self.assertEqual(writer.budget.mask_disk_bytes, 0)
                self.assertEqual(writer.receipt.mask_payload_bytes, 0)
                reopen(self, path, np.where(pixels()[0] != 0, 255, 0).astype(np.uint8), explicit=False)

    def test_dataset_mask_overrides_alpha_nodata_and_preserves_metadata(self):
        from python_tests.test_writer_metadata import observe
        y, x = np.indices((19, 37))
        data = np.stack(((x+y) % 256, (x*3+y) % 256, (x+y*7) % 256,
                         np.where((x+y) % 3 == 0, 0, 255))).astype(np.uint8)
        valid = (x*7+y*3) % 5 != 0
        expected_mask = np.where(valid, 255, 0).astype(np.uint8)
        creation = dict(driver='GTiff', width=37, height=19, count=4, dtype='uint8',
                        nodata=0, colorinterp=['red', 'green', 'blue', 'alpha'],
                        descriptions=['red band', None, 'blue band', 'alpha band'],
                        scales=[0.5, None, 2., None], offsets=[1.25, None, -2., None],
                        transform=raster.Affine(10, 0, 500000, 0, -10, 4200000),
                        crs=raster.CRS.from_epsg(32631),
                        metadata={0: {'custom': {'title': 'mask & pixels'}},
                                  2: {'': {'band': 'green'}}})
        with tempfile.TemporaryDirectory() as tmp:
            for tiled in (False, True):
                with self.subTest(tiled=tiled):
                    path = Path(tmp)/f'{tiled}.tif'
                    layout = dict(tiled=True, blockxsize=16, blockysize=16) if tiled else {}
                    with raster.open(path, 'w', **creation, interleave='pixel', **layout) as writer:
                        writer.write(data)
                        writer.write_mask(valid)
                    with raster.open(path) as reader:
                        out = np.empty_like(data)
                        reader.read(out=out)
                        np.testing.assert_array_equal(out, data)
                        for band in range(1, 5):
                            out_mask = np.empty((19,37), dtype=np.uint8)
                            reader.read_masks(band, out=out_mask)
                            np.testing.assert_array_equal(out_mask, expected_mask)
                        self.assertEqual([[f.name for f in flags] for flags in reader.mask_flag_enums],
                                         [['per_dataset']]*4)
                        self.assertEqual(reader.transform, creation['transform'])
                        self.assertEqual(reader.crs.to_epsg(), 32631)
                        self.assertEqual(reader.tags(ns='custom'), {'title': 'mask & pixels'})
                        self.assertEqual(reader.tags(2), {'band': 'green'})
                    info = observe(path, {'0':['custom'], '2':['']})
                    self.assertEqual(info['pixels'], data.tolist())
                    self.assertEqual(info['colors'], [3,4,5,6])
                    self.assertEqual(info['scales'], creation['scales'])
                    self.assertEqual(info['offsets'], creation['offsets'])
                    self.assertEqual(info['descriptions'], creation['descriptions'])
                    self.assertEqual(info['crs'], '32631')
                    self.assertEqual(info['domains']['0']['custom'], {'title':'mask & pixels'})
                    program = """
import json,sys,rasterio
assert rasterio.__version__ == '1.4.4'
with rasterio.open(sys.argv[1]) as d:
 print(json.dumps({'pixels':d.read().tolist(), 'masks':d.read_masks().tolist(),
                   'flags':[[f.name for f in flags] for flags in d.mask_flag_enums]}))
"""
                    run = subprocess.run(['uv','run','--no-project','--python',
                                          os.environ['CUGEO_RASTER_RASTERIO_PYTHON'], 'python', '-c', program, str(path)],
                                         capture_output=True, text=True, check=True)
                    info = json.loads(run.stdout)
                    self.assertEqual(info['pixels'], data.tolist())
                    self.assertEqual(info['masks'], [expected_mask.tolist()]*4)
                    self.assertEqual(info['flags'], [['per_dataset']]*4)

    def test_mask_only_close_preserves_uniform_unwritten_fill_in_every_band(self):
        with tempfile.TemporaryDirectory() as tmp:
            for tiled in (False, True):
                with self.subTest(tiled=tiled):
                    path=Path(tmp)/f'fill-{tiled}.tif'
                    layout=dict(tiled=True,blockxsize=16,blockysize=16) if tiled else dict(blockysize=4)
                    expected=np.zeros((19,37),dtype=np.uint8);expected[2:15,3:34]=255
                    with raster.open(path,'w',driver='GTiff',width=37,height=19,count=4,
                                     dtype='uint16',nodata=7,colorinterp=['red','green','blue','alpha'],
                                     **layout) as writer:
                        writer.write_mask(np.ones((13,31),dtype=bool),window=Window(3,2,31,13))
                        self.assertEqual(writer.budget.sample_disk_bytes,0)
                        self.assertGreater(writer.budget.mask_disk_bytes,0)
                    with raster.open(path) as reader:
                        data=np.empty((4,19,37),dtype=np.uint16);reader.read(out=data)
                        np.testing.assert_array_equal(data,np.full_like(data,7))
                        mask=np.empty((4,19,37),dtype=np.uint8);reader.read_masks(out=mask)
                        np.testing.assert_array_equal(mask,np.broadcast_to(expected,(4,19,37)))
                    program = """
import json,sys
if sys.argv[2]=='gdal':
 from osgeo import gdal
 assert gdal.VersionInfo('RELEASE_NAME')=='3.8.4'
 with gdal.Open(sys.argv[1]) as d:
  print(json.dumps({'pixels':[d.GetRasterBand(i).ReadAsArray().tolist() for i in range(1,5)],
                    'masks':[d.GetRasterBand(i).GetMaskBand().ReadAsArray().tolist() for i in range(1,5)],
                    'flags':[d.GetRasterBand(i).GetMaskFlags() for i in range(1,5)]}))
else:
 import rasterio
 assert rasterio.__version__=='1.4.4'
 with rasterio.open(sys.argv[1]) as d:
  print(json.dumps({'pixels':d.read().tolist(),'masks':d.read_masks().tolist(),
                    'flags':[2 if [f.name for f in flags]==['per_dataset'] else 0 for flags in d.mask_flag_enums]}))
"""
                    for engine,variable in (('gdal','CUGEO_GDAL_REFERENCE_PYTHON'),('rasterio','CUGEO_RASTER_RASTERIO_PYTHON')):
                        run=subprocess.run(['uv','run','--no-project','--python',os.environ[variable],
                                            'python','-c',program,str(path),engine],capture_output=True,text=True,check=True)
                        info=json.loads(run.stdout)
                        self.assertEqual(info['pixels'],np.full((4,19,37),7,dtype=np.uint16).tolist())
                        self.assertEqual(info['masks'],[expected.tolist()]*4)
                        self.assertEqual(info['flags'],[2]*4)

    def test_unsupported_masks_preserve_ordinary_cog_and_external_sidecars(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'ordinary-cog.tif'
            with raster.open(path, 'w', driver='COG', width=37, height=19, count=1,
                             dtype='uint8', nodata=0, block_shape=(16,16),
                             overview_resampling=raster.enums.Resampling.nearest, overview_factors=(2,)) as writer:
                writer.write(pixels())
                with self.assertRaises(Exception) as caught:
                    writer.write_mask(np.ones((19,37), dtype=bool))
                self.assertEqual(caught.exception.code, 2)
                self.assertEqual(writer.budget.mask_disk_bytes, 0)
            reopen(self, path, np.where(pixels()[0] != 0, 255, 0).astype(np.uint8), explicit=False)
            for suffix in ('.msk', '.MSK'):
                path = Path(tmp)/f'external{suffix}.tif'
                path.write_bytes(b'old destination')
                sidecar = Path(str(path)+suffix)
                sidecar.write_bytes(b'existing sidecar')
                with self.assertRaises(Exception) as caught:
                    create(path)
                self.assertEqual(caught.exception.code, 2)
                self.assertEqual(path.read_bytes(), b'old destination')
                self.assertEqual(sidecar.read_bytes(), b'existing sidecar')

    def test_abort_exception_and_finalizer_preserve_existing_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'old.tif'
            for mode in ('abort', 'exception', 'finalizer'):
                path.write_bytes(b'old destination')
                writer = create(path)
                writer.write_mask(np.ones((19, 37), dtype=bool))
                if mode == 'abort':
                    writer.abort()
                    with self.assertRaises(ValueError):
                        writer.close()
                elif mode == 'exception':
                    with self.assertRaisesRegex(RuntimeError, 'sentinel'):
                        with writer:
                            raise RuntimeError('sentinel')
                else:
                    del writer
                    gc.collect()
                self.assertEqual(path.read_bytes(), b'old destination')


if __name__ == '__main__':
    unittest.main()
