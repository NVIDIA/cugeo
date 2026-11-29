# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand public CuPy mask qualification through GPU admission."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np
import cugeo.raster as raster
from cugeo.raster.windows import Window
from python_tests.test_writer_masks import create, pixels, reopen


@unittest.skipUnless(os.environ.get('CUGEO_RASTER_RUN_WRITER_MASKS_CUDA') == '1',
                     'on-demand through tests/writer_masks/run_public_gpu.sh')
class PublicCudaMasks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        subprocess.run(['uv', 'run', '--no-project', 'python',
                        '../cugeo-geometry/tools/gpu_run', '--held'], check=True)
        import cugeo.proj as proj
        from cugeo.raster.io._abi import _typed_library
        from cugeo.proj._ffi.library import _lib as proj_library
        raster_root = Path(os.environ['CUGEO_RASTER_MASK_SOURCE_ROOT']).resolve()
        proj_root = Path(os.environ['CUGEO_PROJ_MASK_SOURCE_ROOT']).resolve()
        if not Path(raster.__file__).resolve().is_relative_to(raster_root):
            raise RuntimeError(f'foreign raster source: {raster.__file__}')
        if not Path(proj.__file__).resolve().is_relative_to(proj_root):
            raise RuntimeError(f'foreign PROJ source: {proj.__file__}')
        actual_raster = Path(_typed_library()._name).resolve()
        expected_raster = Path(os.environ['CUGEO_RASTER_LIBRARY']).resolve()
        if actual_raster != expected_raster:
            raise RuntimeError(f'foreign raster DSO: {actual_raster}')
        print(f'raster source={raster.__file__} DSO={actual_raster}', flush=True)
        actual_proj = Path(proj_library()._name).resolve()
        if actual_proj != Path(os.environ['CUGEO_PROJ_LIBRARY']).resolve():
            raise RuntimeError(f'foreign PROJ DSO: {actual_proj}')
        print(f'PROJ source={proj.__file__} DSO={actual_proj}', flush=True)
        try:
            import cupy
        except ImportError as error:
            raise unittest.SkipTest(f'CuPy runtime unavailable: {error}') from error
        cls.cp = cupy

    def test_native_mask_allocation_facts_reject_without_storage_or_publication(self):
        import ctypes as ct
        from cugeo.raster._ffi.errors import error_record
        from cugeo.raster.io._abi import _typed_library
        from cugeo.raster.io._writer import _native_device_write_source

        cp = self.cp
        stream = cp.cuda.Stream(non_blocking=True)
        values = np.array([0, 1, 128, 255], dtype=np.uint8)[
            np.arange(19*37).reshape(19, 37) % 4]
        with stream:
            backing = cp.full((21, 37), 93, dtype=cp.uint8)
            source = backing[1:20]
            source.set(values, stream=stream)
        stream.synchronize()
        before = cp.asnumpy(backing)
        native, interface = _native_device_write_source(source, _byte_plane=True)
        native.extent_bytes = source.nbytes
        library = _typed_library()
        base, capacity, device, available = ct.c_uint64(), ct.c_uint64(), ct.c_int32(), ct.c_uint64()
        error = error_record()
        self.assertEqual(library.cugeo_raster_writer_device_facts(
            source.data.ptr, ct.byref(base), ct.byref(capacity), ct.byref(device),
            ct.byref(available), ct.byref(error)), 0)
        self.assertGreater(capacity.value, source.nbytes)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'allocation.tif'
            path.write_bytes(b'old destination')
            writer = create(path)
            self.addCleanup(writer.abort)
            for declared, status in ((source.nbytes - 1, 3),
                                     (source.nbytes, 1), (capacity.value + 1, 1)):
                with self.subTest(declared=declared, capacity=capacity.value):
                    actual = library.cugeo_raster_writer_session_write_mask(
                        writer._handle, ct.byref(native), declared, None,
                        stream.ptr, ct.byref(error))
                    self.assertFalse(writer.closed)
                    self.assertEqual(writer.budget.mask_disk_bytes, 0)
                    self.assertEqual(path.read_bytes(), b'old destination')
                    np.testing.assert_array_equal(cp.asnumpy(backing), before)
                    self.assertEqual(actual, status)
            with stream:
                writer.write_mask(source, stream=stream)
                source.fill(0)
            del source, interface, backing
            writer.write(pixels())
            writer.close()
            reopen(self, path, np.where(values != 0, 255, 0))

    def test_bool_byte_masks_before_after_host_and_prepared_cuda_pixels(self):
        cp = self.cp
        stream = cp.cuda.Stream(non_blocking=True)
        for device_pixels in (False, True):
            for before in (False, True):
                for boolean in (False, True):
                    with self.subTest(device_pixels=device_pixels, before=before, boolean=boolean), tempfile.TemporaryDirectory() as tmp:
                        path = Path(tmp)/'public.tif'
                        expected = np.zeros((19, 37), dtype=np.uint8)
                        with create(path) as writer:
                            for stage in range(2):
                                if (stage == 0) == before:
                                    values = np.arange(37*19).reshape(19, 37) % 4
                                    values = values != 0 if boolean else np.array([0, 1, 128, 255], dtype=np.uint8)[values]
                                    with stream:
                                        source = cp.asarray(values)
                                        self.assertIsNone(writer.write_mask(source, stream=stream))
                                        source.fill(0)
                                    del source
                                    expected[:] = np.where(values != 0, 255, 0)
                                    host = np.arange(31*13, dtype=np.uint8).reshape(13, 31) % 3
                                    writer.write_mask(host, window=Window(3, 2, 31, 13))
                                    expected[2:15, 3:34] = np.where(host != 0, 255, 0)
                                elif device_pixels:
                                    with stream:
                                        source = cp.asarray(pixels())
                                        writer.write(source, stream=stream)
                                        source.fill(0)
                                    del source
                                else:
                                    writer.write(pixels())
                        self.assertEqual(writer.receipt.mask_device_to_host_bytes, 19*5)
                        self.assertGreater(writer.receipt.mask_completion_host_waits, 0)
                        self.assertGreater(writer.receipt.budget.mask_resource_control_peak_bytes, 0)
                        self.assertEqual(writer.receipt.budget.mask_pinned_capacity_bytes, 19*5)
                        self.assertEqual(writer.receipt.budget.mask_device_capacity_bytes, 19*5)
                        print(f'public mask packed_D2H={writer.receipt.mask_device_to_host_bytes} '
                              f'completion_waits={writer.receipt.mask_completion_host_waits} '
                              f'resource_waits={writer.receipt.mask_resource_host_waits} '
                              f'known_controls={writer.receipt.budget.mask_resource_control_peak_bytes} '
                              f'pinned_extent={writer.receipt.budget.mask_pinned_capacity_bytes} '
                              f'managed_device_limit={writer.receipt.budget.mask_device_capacity_bytes}', flush=True)
                        reopen(self, path, expected)

    def test_strided_prepared_pixels_keep_late_window_masks_and_packing_peaks(self):
        """Writer contracts retain packed-pixel peaks and independent ordered validity."""
        cp = self.cp
        stream = cp.cuda.Stream(non_blocking=True)
        expected_pixels = pixels()
        host_backing = np.full((1, 21, 77), 93, dtype=np.uint8)
        host_backing[:, 1:20, 1:75:2] = expected_pixels
        host_mask = np.array([0, 1, 128, 255], dtype=np.uint8)[
            np.arange(13 * 31).reshape(13, 31) % 4
        ]
        device_mask = np.arange(12 * 15).reshape(12, 15) % 3 != 0
        expected_mask = np.zeros((19, 37), dtype=np.uint8)
        expected_mask[2:15, 3:34] = np.where(host_mask != 0, 255, 0)
        expected_mask[7:19, 8:23] = np.where(device_mask, 255, 0)
        for tiled in (False, True):
            with self.subTest(tiled=tiled), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / 'strided-late-mask.tif'
                path.write_bytes(b'old destination')
                layout = dict(tiled=True, blockxsize=16, blockysize=16) if tiled else dict(blockysize=4)
                with create(path, **layout) as writer:
                    with stream:
                        backing = cp.asarray(host_backing)
                        source = backing[:, 1:20, 1:75:2]
                        backing_bytes = backing.data.mem.size
                        writer.write(source, stream=stream)
                        np.testing.assert_array_equal(cp.asnumpy(backing), host_backing)
                        source.fill(0)
                    del source, backing
                    self.assertEqual(path.read_bytes(), b'old destination')
                    writer.write_mask(host_mask, window=Window(3, 2, 31, 13))
                    with stream:
                        source = cp.asarray(device_mask)
                        writer.write_mask(source, window=Window(8, 7, 15, 12), stream=stream)
                        source.fill(False)
                    del source
                    self.assertEqual(path.read_bytes(), b'old destination')
                receipt = writer.receipt
                self.assertEqual(receipt.layout_conversion_bytes, expected_pixels.nbytes)
                self.assertEqual(receipt.device_to_device_bytes, expected_pixels.nbytes)
                self.assertEqual(receipt.budget.backend_device_peak_bytes, expected_pixels.nbytes)
                self.assertEqual(receipt.budget.backend_device_capacity_bytes, expected_pixels.nbytes)
                self.assertGreater(receipt.budget.backend_resource_control_peak_bytes, 0)
                self.assertGreaterEqual(receipt.budget.borrowed_device_backing_peak_bytes, backing_bytes)
                self.assertGreater(receipt.budget.mask_resource_control_peak_bytes, 0)
                self.assertEqual(receipt.mask_device_to_host_bytes,
                                 device_mask.shape[0] * ((device_mask.shape[1] + 7) // 8))
                reopen(self, path, expected_mask)

    def test_cuda_prepared_alpha_pixels_keep_grid_and_metadata_with_late_mask(self):
        from python_tests.test_writer_metadata import observe
        import json
        cp = self.cp
        stream = cp.cuda.Stream(non_blocking=True)
        y,x = np.indices((19,37))
        bip = np.stack(((x+y)%256,(x*3+y)%256,(x+y*7)%256,
                        np.where((x+y)%3==0,0,255)),axis=-1).astype(np.uint8)
        expected_pixels = bip.transpose(2,0,1)
        valid = (x*7+y*3)%5 != 0
        expected = np.where(valid,255,0).astype(np.uint8)
        creation = dict(driver='GTiff',width=37,height=19,count=4,dtype='uint8',nodata=0,
                        colorinterp=['red','green','blue','alpha'],
                        descriptions=['red band',None,'blue band','alpha band'],
                        scales=[0.5,None,2.,None],offsets=[1.25,None,-2.,None],
                        transform=raster.Affine(10,0,500000,0,-10,4200000),
                        crs=raster.CRS.from_epsg(32631),
                        metadata={0:{'custom':{'title':'mask & pixels'}}})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'alpha.tif'
            with raster.open(path,'w',**creation) as writer:
                with stream:
                    source=cp.asarray(bip).transpose(2,0,1)
                    writer.write(source,stream=stream)
                    source.fill(0)
                    mask=cp.asarray(valid)
                    writer.write_mask(mask,stream=stream)
                    mask.fill(False)
                del source,mask
            with raster.open(path) as reader:
                out=np.empty_like(expected_pixels);reader.read(out=out)
                np.testing.assert_array_equal(out,expected_pixels)
                out_mask=np.empty((4,19,37),dtype=np.uint8);reader.read_masks(out=out_mask)
                np.testing.assert_array_equal(out_mask,np.broadcast_to(expected,(4,19,37)))
                self.assertEqual([[f.name for f in flags] for flags in reader.mask_flag_enums],
                                 [['per_dataset']]*4)
                self.assertEqual(reader.transform,creation['transform'])
                self.assertEqual(reader.crs.to_epsg(),32631)
                self.assertEqual(reader.tags(ns='custom'),{'title':'mask & pixels'})
            info=observe(path,{'0':['custom']})
            self.assertEqual(info['pixels'],expected_pixels.tolist())
            self.assertEqual(info['colors'],[3,4,5,6])
            self.assertEqual(info['scales'],creation['scales'])
            self.assertEqual(info['offsets'],creation['offsets'])
            self.assertEqual(info['descriptions'],creation['descriptions'])
            self.assertEqual(info['crs'],'32631')
            program = """
import json,sys,rasterio
assert rasterio.__version__=='1.4.4'
with rasterio.open(sys.argv[1]) as d:
 print(json.dumps({'pixels':d.read().tolist(),'masks':d.read_masks().tolist(),
                   'flags':[[f.name for f in flags] for flags in d.mask_flag_enums]}))
"""
            run=subprocess.run(['uv','run','--no-project','--python',
                                os.environ['CUGEO_RASTER_RASTERIO_PYTHON'],'python','-c',program,str(path)],
                               capture_output=True,text=True,check=True)
            info=json.loads(run.stdout)
            self.assertEqual(info['pixels'],expected_pixels.tolist())
            self.assertEqual(info['masks'],[expected.tolist()]*4)
            self.assertEqual(info['flags'],[['per_dataset']]*4)

    def test_compressed_prepared_pixel_ranges_survive_late_gpu_masks(self):
        cp=self.cp
        stream=cp.cuda.Stream(non_blocking=True)
        for compression in ('lzw','deflate'):
            for tiled in (False,True):
                with self.subTest(compression=compression,tiled=tiled), tempfile.TemporaryDirectory() as tmp:
                    path=Path(tmp)/'compressed.tif'
                    layout=dict(tiled=True,blockxsize=16,blockysize=16) if tiled else dict(blockysize=4)
                    values=(np.arange(37*19).reshape(19,37)%3!=0)
                    with create(path,compression=compression,**layout) as writer:
                        with stream:
                            source=cp.asarray(pixels());writer.write(source,stream=stream);source.fill(0)
                            source=cp.asarray(values);writer.write_mask(source,stream=stream);source.fill(False)
                        del source
                    self.assertEqual(writer.receipt.compression,compression)
                    reopen(self,path,np.where(values,255,0).astype(np.uint8))

    def test_c11_cpp20_cuda_bool_full_backing_canaries_and_early_release(self):
        root = Path(__file__).resolve().parents[1]
        library = Path(os.environ['CUGEO_RASTER_LIBRARY'])
        cuda = Path(os.environ.get('CUDA_HOME', '/usr/local/cuda'))
        with tempfile.TemporaryDirectory() as tmp:
            for compiler, standard, suffix in (('cc','c11','c'), ('c++','c++20','cpp')):
                binary = Path(tmp)/f'caller-{suffix}'
                path = Path(tmp)/f'caller-{suffix}.tif'
                subprocess.run([compiler, f'-std={standard}', '-Wall','-Wextra','-Werror',
                                '-DCUGEO_MASK_CUDA', '-I'+str(root/'include'), '-I'+str(cuda/'include'),
                                str(root/f'tests/writer_masks/public_api.{suffix}'), str(library),
                                '-Wl,-rpath,'+str(library.parent), '-L'+str(cuda/'lib64'), '-lcudart',
                                '-o',str(binary)], capture_output=True,text=True,check=True)
                run = subprocess.run([str(binary),str(path)], capture_output=True,text=True)
                self.assertEqual(run.returncode,0,run.stdout+run.stderr)
                expected = np.where(np.arange(37*19).reshape(19,37)%3 != 0,255,0).astype(np.uint8)
                expected[-1,-1] = 255
                reopen(self,path,expected)

    def test_prepared_cuda_pixels_late_mask_verification_failure_preserves_target(self):
        import sys
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            library = Path(tmp)/'fault.so'
            subprocess.run(['cc','-shared','-fPIC','-O2',str(root/'tests/writer_masks/file_faults.c'),
                            '-ldl','-o',str(library)], capture_output=True,text=True,check=True)
            program = """
import os,sys
from pathlib import Path
import numpy as np,cupy as cp
from python_tests.test_writer_masks import create,pixels
path=Path(sys.argv[1]); path.write_bytes(b'old destination')
stream=cp.cuda.Stream(non_blocking=True)
writer=create(path)
with stream:
 source=cp.asarray(pixels());writer.write(source,stream=stream);source.fill(0)
 mask=cp.ones((19,37),dtype=cp.bool_);writer.write_mask(mask,stream=stream);mask.fill(False)
del source,mask
Path(os.environ['CUGEO_WRITER_TRIGGER']).write_bytes(b'trigger')
try: writer.close()
except Exception as error: assert error.code==4,(type(error),getattr(error,'code',None))
else: raise AssertionError('corrupted mask reached publication')
assert Path(os.environ['CUGEO_WRITER_TRIGGER']).read_text()=='mask-corrupted'
assert path.read_bytes()==b'old destination'
try: writer.close()
except Exception as error: assert error.code==4
else: raise AssertionError('failed prepared output retried publication')
writer.abort()
"""
            env = dict(os.environ, LD_PRELOAD=str(library), CUGEO_WRITER_FAULT='mask-verify',
                       CUGEO_WRITER_TRIGGER=str(Path(tmp)/'trigger'),
                       CUGEO_MASK_CORRUPT_SCRIPT=str(root/'tests/writer_masks/corrupt_mask.py'))
            run = subprocess.run(['uv','run','--no-project','--python',sys.executable,'python','-c',program,
                                  str(Path(tmp)/'prepared.tif')], capture_output=True,text=True,env=env)
            self.assertEqual(run.returncode,0,run.stdout+run.stderr)

    def test_prepared_cuda_mask_abort_exception_and_finalizer_preserve_target(self):
        import gc
        cp = self.cp
        stream = cp.cuda.Stream(non_blocking=True)
        with tempfile.TemporaryDirectory() as tmp:
            for mode in ('abort','exception','finalizer'):
                with self.subTest(mode=mode):
                    path = Path(tmp)/f'{mode}.tif'
                    path.write_bytes(b'old destination')
                    writer = create(path)
                    with stream:
                        source = cp.asarray(pixels())
                        writer.write(source,stream=stream)
                        source.fill(0)
                        source = cp.ones((19,37),dtype=cp.bool_)
                        writer.write_mask(source,stream=stream)
                        source.fill(False)
                    del source
                    if mode == 'abort':
                        writer.abort()
                    elif mode == 'exception':
                        with self.assertRaisesRegex(RuntimeError, 'sentinel'):
                            with writer: raise RuntimeError('sentinel')
                    else:
                        del writer
                        gc.collect()
                    self.assertEqual(path.read_bytes(),b'old destination')

    def test_jp2_mask_refusal_and_cuda_strided_refusal_are_recoverable(self):
        cp=self.cp
        stream=cp.cuda.Stream(non_blocking=True)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'mask.jp2';path.write_bytes(b'old destination')
            writer=raster.open(path,'w',driver='nvJPEG2000',width=37,height=19,count=1,dtype='uint8')
            with self.assertRaises(Exception) as caught:
                writer.write_mask(np.ones((19,37),dtype=bool))
            self.assertEqual(caught.exception.code,2)
            self.assertFalse(writer.closed)
            self.assertEqual(writer.budget.mask_disk_bytes,0)
            writer.abort()
            self.assertEqual(path.read_bytes(),b'old destination')
            path=Path(tmp)/'strided.tif'
            with create(path) as writer:
                writer.write(pixels())
                with stream:
                    backing=cp.ones((19,74),dtype=cp.uint8)
                    mask=backing[:,::2]
                    with self.assertRaises(Exception) as caught:
                        writer.write_mask(mask,stream=stream)
                    self.assertEqual(caught.exception.code,2)
                    self.assertEqual(writer.budget.mask_disk_bytes,0)
                    writer.write_mask(cp.ones((19,37),dtype=cp.bool_),stream=stream)
            reopen(self,path,np.full((19,37),255,dtype=np.uint8))

    def test_chw_mask_presentation_refuses_without_mutation(self):
        cp = self.cp
        stream = cp.cuda.Stream(non_blocking=True)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'presentation.tif'
            path.write_bytes(b'old destination')
            with create(path) as writer:
                writer.write(pixels())
                for dtype in (cp.bool_, cp.uint8):
                    with stream:
                        backing = cp.ones((2, 21, 41), dtype=dtype)
                        before = backing.copy()
                        for count in (1, 2):
                            with self.subTest(dtype=dtype, bands=count):
                                with self.assertRaises(raster.UnsupportedError) as caught:
                                    writer.write_mask(backing[:count, 1:20, 2:39], stream=stream)
                                self.assertEqual(caught.exception.code, 2)
                                self.assertEqual(writer.budget.mask_disk_bytes, 0)
                                self.assertFalse(writer.closed)
                                self.assertEqual(path.read_bytes(), b'old destination')
                                self.assertTrue(bool(cp.all(backing == before)))
                with stream:
                    writer.write_mask(cp.ones((19, 37), dtype=cp.bool_), stream=stream)
            reopen(self, path, np.full((19, 37), 255, dtype=np.uint8))

    def dependency_observer(self):
        import ctypes as ct
        observer=ct.CDLL(os.environ['CUGEO_RASTER_WRITER_MASK_WORKSPACE_OBSERVER'])
        observer.cugeo_test_writer_mask_gate_begin.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_void_p,ct.c_uint]
        observer.cugeo_test_writer_mask_gate_begin.restype=ct.c_int
        observer.cugeo_test_writer_mask_gate_end.argtypes=[]
        observer.cugeo_test_writer_mask_gate_end.restype=None
        observer.cugeo_test_writer_mask_not_ready_status.argtypes=[]
        observer.cugeo_test_writer_mask_not_ready_status.restype=ct.c_int
        observer.cudaStreamWaitEvent.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_uint]
        observer.cudaStreamWaitEvent.restype=ct.c_int
        return observer

    def test_dependency_observer_permits_query_event_and_consumer_stream_completion(self):
        import ctypes as ct
        cp=self.cp
        observer=self.dependency_observer()
        observer.cudaMemcpyAsync.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_size_t,ct.c_int,ct.c_void_p]
        observer.cudaMemcpyAsync.restype=ct.c_int
        observer.cudaEventRecord.argtypes=[ct.c_void_p,ct.c_void_p]
        observer.cudaEventRecord.restype=ct.c_int
        observer.cudaEventQuery.argtypes=[ct.c_void_p]
        observer.cudaEventQuery.restype=ct.c_int
        observer.cudaEventSynchronize.argtypes=[ct.c_void_p]
        observer.cudaEventSynchronize.restype=ct.c_int
        observer.cudaStreamSynchronize.argtypes=[ct.c_void_p]
        observer.cudaStreamSynchronize.restype=ct.c_int
        stream=cp.cuda.Stream(non_blocking=True)
        unrelated_stream=cp.cuda.Stream(non_blocking=True)
        with stream: source=cp.arange(95,dtype=cp.uint8)
        stream.synchronize()
        for strategy in ('query','event','stream'):
            with self.subTest(strategy=strategy):
                pinned=cp.cuda.alloc_pinned_memory(95)
                destination=np.frombuffer(pinned,dtype=np.uint8,count=95)
                destination.fill(93)
                event=cp.cuda.Event(disable_timing=True)
                unrelated=cp.cuda.Event(disable_timing=True)
                unrelated.record(unrelated_stream)
                self.assertEqual(observer.cugeo_test_writer_mask_gate_begin(0,stream.ptr,0,2),0)
                try:
                    self.assertEqual(observer.cudaMemcpyAsync(destination.ctypes.data,source.data.ptr,95,2,stream.ptr),0)
                    self.assertEqual(observer.cudaEventRecord(event.ptr,stream.ptr),0)
                    self.assertEqual(observer.cudaEventSynchronize(unrelated.ptr),0)
                    if strategy=='query':
                        status=observer.cudaEventQuery(event.ptr)
                        self.assertEqual(status,observer.cugeo_test_writer_mask_not_ready_status())
                        while status==observer.cugeo_test_writer_mask_not_ready_status():
                            status=observer.cudaEventQuery(event.ptr)
                        self.assertEqual(status,0)
                    elif strategy=='event':
                        self.assertEqual(observer.cudaEventSynchronize(event.ptr),0)
                    else:
                        self.assertEqual(observer.cudaStreamSynchronize(stream.ptr),0)
                finally:
                    observer.cugeo_test_writer_mask_gate_end()
                    stream.synchronize()
                np.testing.assert_array_equal(destination,np.arange(95,dtype=np.uint8))

    def test_real_pending_producer_join_controls_persisted_validity(self):
        cp=self.cp
        producer=cp.cuda.Stream(non_blocking=True)
        consumer=cp.cuda.Stream(non_blocking=True)
        observer=self.dependency_observer()
        with producer:
            source=cp.zeros((19,37),dtype=cp.bool_)
            source.fill(True)
            source.fill(False)
        producer.synchronize()
        ready=cp.cuda.Event()
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'pending-producer.tif'
            with create(path) as writer:
                self.assertEqual(observer.cugeo_test_writer_mask_gate_begin(producer.ptr,consumer.ptr,ready.ptr,1),0)
                try:
                    with producer:
                        source.fill(True)
                        ready.record()
                    def join_producer():
                        self.assertEqual(observer.cudaStreamWaitEvent(consumer.ptr,ready.ptr,0),0)
                        return consumer.ptr
                    published_stream=join_producer()
                    class Published:
                        def __init__(self):
                            self.owner=source
                            self.__cuda_array_interface__=dict(source.__cuda_array_interface__,stream=published_stream)
                    with consumer:
                        writer.write_mask(Published(),stream=consumer)
                finally:
                    observer.cugeo_test_writer_mask_gate_end()
                    producer.synchronize()
                writer.write(pixels())
            # The input began invalid and can become valid only after its producer gate.
            reopen(self,path,np.full((19,37),255,dtype=np.uint8))

    def test_pending_completion_event_precedes_source_release(self):
        cp=self.cp
        stream=cp.cuda.Stream(non_blocking=True)
        observer=self.dependency_observer()
        with stream:
            source=cp.ones((19,37),dtype=cp.bool_)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'pending-download.tif'
            with create(path) as writer:
                self.assertEqual(observer.cugeo_test_writer_mask_gate_begin(0,stream.ptr,0,2),0)
                try:
                    with stream: writer.write_mask(source,stream=stream)
                finally:
                    observer.cugeo_test_writer_mask_gate_end()
                with stream: source.fill(False)
                del source
                writer.write(pixels())
            reopen(self,path,np.full((19,37),255,dtype=np.uint8))

    def test_current_and_default_stream_mutations_join_real_producers(self):
        from python_tests.test_stream_arguments import Protocol
        cp = self.cp
        with tempfile.TemporaryDirectory() as tmp:
            values = (np.arange(37*19).reshape(19, 37) % 3 != 0)
            for selected in (None, 0, 1, 2, Protocol((0, 2))):
                producer = cp.cuda.Stream(non_blocking=True)
                consumer = cp.cuda.Stream(non_blocking=True)
                path = Path(tmp)/'joined.tif'
                with producer:
                    source = cp.asarray(values)
                    snapshot = dict(source.__cuda_array_interface__)

                class Published:
                    def __init__(self):
                        self.owner = source
                        self.__cuda_array_interface__ = snapshot

                with self.subTest(stream=selected), create(path) as writer:
                    with consumer:
                        writer.write_mask(Published(), stream=selected)
                    with producer:
                        source.fill(False)
                    writer.write(pixels())
                reopen(self, path, np.where(values, 255, 0).astype(np.uint8))


if __name__ == '__main__':
    import sys
    outcome = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(PublicCudaMasks))
    sys.exit(77 if outcome.skipped else (0 if outcome.wasSuccessful() else 1))
