# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand RPC execution causality, retention, resource and failure checks."""

import ctypes as ct
import gc
import hashlib
import os
import sys
from pathlib import Path
import threading
import unittest
from unittest.mock import patch
import weakref

import numpy as np
import cugeo.raster as raster
from cugeo.raster.warp import reproject
from python_tests import test_rpc_reproject as fixtures

try:
    import cupy as cp
except ImportError:
    cp = None


@unittest.skipUnless(cp is not None and os.environ.get("CUGEO_RASTER_RPC_CUDA_TESTS") == "1",
                     "on-demand RPC CUDA lifetime qualification")
class RpcWarpLifecycle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from cugeo.raster._ffi.facade import library
        library()
        from python_tests.product_origin import assert_raster_python_origin
        assert_raster_python_origin()
        maps=Path("/proc/self/maps").read_text().splitlines()
        for name,variable in (("libcugeo_raster.so","CUGEO_RASTER_LIBRARY"),
                              ("libcugeo_proj.so","CUGEO_PROJ_LIBRARY")):
            selected=Path(os.environ[variable]).resolve()
            actual={Path(line.split()[-1]).resolve() for line in maps if name in line}
            if actual!={selected}:
                raise AssertionError((name,selected,actual))
            print(name,selected,hashlib.sha256(selected.read_bytes()).hexdigest(),flush=True)

    def setUp(self):
        self.fixture = fixtures.RpcReproject()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.image = Path(self.fixture.directory.name)/"image.tif"
        self.image.write_bytes(bytes.fromhex(self.fixture.payload["image"]))

    def options(self):
        f = self.fixture
        return dict(rpcs=f.metadata,src_crs=4326,dst_crs=4326,
                    dst_transform=f.transform,RPC_HEIGHT=160,return_status=True)

    def test_direct_mapping_defaults_and_sensor_failure_pixels(self):
        metadata,grid,pixels,status = fixtures.rational_pole_case()
        with cp.cuda.Stream(non_blocking=True) as stream, raster.open(self.image) as reader:
            for source in (cp.asarray(self.fixture.source),raster.band(reader,1)):
                output = cp.full((3,5),51,dtype=cp.uint16)
                result = reproject(source,output,rpcs=metadata,src_crs=3857,dst_crs=4326,
                    dst_transform=grid,RPC_HEIGHT=2,RPC_HEIGHT_SCALE=-7,dst_nodata=51,
                    init_dest_nodata=False,return_status=True,return_receipt=True,stream=stream)
                np.testing.assert_array_equal(result.data.get(),pixels)
                np.testing.assert_array_equal(result.status.get(),status)
                np.testing.assert_array_equal(result.validity.get(),status==0)

    def test_coordinate_failure_and_unused_no_dem_scale(self):
        with cp.cuda.Stream(non_blocking=True) as stream, raster.open(self.image) as reader:
            for source in (cp.asarray(self.fixture.source),raster.band(reader,1)):
                for scale in (float("inf"),float("nan")):
                    output = cp.empty(self.fixture.payload["shape"],dtype=cp.uint16)
                    result = reproject(source,output,stream=stream,RPC_HEIGHT_SCALE=scale,
                                       return_receipt=True,**self.options())
                    np.testing.assert_array_equal(result.data.get(),self.fixture.payload["pixels"])
                    np.testing.assert_array_equal(result.status.get(),0)
                for initialize in (False,True):
                    output = cp.full((2,3),71,dtype=cp.uint16)
                    result = reproject(source,output,rpcs=self.fixture.metadata,src_crs=4326,
                        dst_crs=32632,dst_transform=raster.Affine(1,0,1e30,0,1,1e30),
                        dst_nodata=51,init_dest_nodata=initialize,stream=stream,
                        return_status=True,return_receipt=True)
                    np.testing.assert_array_equal(result.data.get(),51 if initialize else 71)
                    np.testing.assert_array_equal(result.status.get(),3)
                    np.testing.assert_array_equal(result.validity.get(),False)

    def test_scattered_native_file_uses_smaller_complete_waves(self):
        path = Path(self.fixture.directory.name)/"scattered.tif"
        metadata,grid,expected = fixtures.scattered_file_case(path)
        with cp.cuda.Stream(non_blocking=True) as stream:
            output = cp.empty(expected.shape,dtype=cp.uint16)
            budget = 2 << 20
            result = reproject(path,output,rpcs=metadata,dst_crs=4326,dst_transform=grid,
                preferred_shape=expected.shape,memory_budget_bytes=budget,stream=stream,
                return_status=True,return_receipt=True)
            np.testing.assert_array_equal(result.data.get(),expected)
            np.testing.assert_array_equal(result.status.get(),0)
            np.testing.assert_array_equal(result.validity.get(),True)
            # File wave/peak receipts: docs/python-api.md, file-backed reprojection.
            self.assertTrue(result.receipt.file["complete"])
            self.assertEqual(result.receipt.file["submitted_pixels"],expected.size)
            self.assertEqual(result.receipt.file["completed_pixels"],expected.size)
            self.assertGreater(result.receipt.file["wave_count"],1)
            self.assertGreater(result.receipt.file["split_count"],0)
            self.assertLessEqual(result.receipt.file["known_peak_bytes"],budget)
            self.assertLess(max(w["decoded_bytes"] for w in result.receipt.file["waves"]),2048*2048*2)

    def test_scattered_native_file_minimum_capacity_refuses_before_submission(self):
        # The owned-storage minimum depends on implementation; revisit if storage shrinks.
        path = Path(self.fixture.directory.name)/"scattered.tif"
        metadata,grid,expected = fixtures.scattered_file_case(path)
        with cp.cuda.Stream(non_blocking=True) as stream:
            output = cp.full(expected.shape,197,dtype=cp.uint16)
            with self.assertRaises(raster.errors.ResourceLimitError) as caught:
                reproject(path,output,rpcs=metadata,dst_crs=4326,dst_transform=grid,
                    preferred_shape=expected.shape,memory_budget_bytes=600000,stream=stream,
                    return_status=True,return_receipt=True)
            self.assertEqual(caught.exception.code,8)
            np.testing.assert_array_equal(output.get(),197)
            # Partial-work receipt contract: docs/python-api.md, file-backed reprojection.
            self.assertEqual(caught.exception.receipt["requested_pixels"],expected.size)
            self.assertEqual(caught.exception.receipt["submitted_pixels"],0)
            self.assertEqual(caught.exception.receipt["completed_pixels"],0)

    def test_native_decode_failure_preserves_completed_waves_and_drains(self):
        from python_tests.test_nvcomp_deflate_gpu import _write_deflate_tiff,_second_tile
        metadata,_,_,_ = fixtures.rational_pole_case()
        metadata["SAMP_DEN_COEFF"] = metadata["LINE_DEN_COEFF"]
        pixels = np.fromfunction(lambda y,x:97*x+139*y,(16,32)).astype(np.uint16)
        path = Path(self.fixture.directory.name)/"partial.tif"
        _write_deflate_tiff(path,pixels,tile=16)
        corrupt = bytearray(path.read_bytes())
        offset,_,_,_ = _second_tile(corrupt)
        corrupt[offset] = 0
        path.write_bytes(corrupt)
        with cp.cuda.Stream(non_blocking=True) as stream:
            output = cp.full(pixels.shape,51,dtype=cp.uint16)
            with self.assertRaises(raster.CugeoRasterError) as caught:
                reproject(path,output,rpcs=metadata,dst_crs=4326,
                    dst_transform=raster.Affine(1,0,-.5,0,1,-.5),preferred_shape=(16,16),
                    return_receipt=True,stream=stream)
            self.assertEqual(caught.exception.code,4)
            self.assertTrue(stream.done)
            np.testing.assert_array_equal(output[:,:16].get(),pixels[:,:16])
            np.testing.assert_array_equal(output[:,16:].get(),51)
            self.assertEqual(caught.exception.receipt["completed_pixels"],256)
            self.assertEqual(caught.exception.receipt["wave_count"],1)
            self.assertFalse(caught.exception.receipt["complete"])

    def test_native_file_early_close_retention_and_unused_validity_bits(self):
        from cugeo.raster import _core
        from cugeo.raster.transform import RPCTransformer
        from cugeo.raster._ffi import arrays,cuda_driver
        from cugeo.raster._ffi.errors import error_record,check_result
        from cugeo.raster._ffi.structures import _FileWarpOptions,_WarpIo,_Raster
        from cugeo.raster._ffi.facade import library
        f = self.fixture
        with cp.cuda.Stream(non_blocking=True) as stream, raster.open(self.image) as reader, \
             RPCTransformer(f.metadata,RPC_HEIGHT=160) as rpc:
            plan = _core.Reproject(f.source.shape,tuple(f.payload["shape"]),np.uint16,
                raster.Affine.identity(),f.transform,source_crs=4326,destination_crs=4326,_rpc=rpc)
            output = cp.empty(f.payload["shape"],dtype=cp.uint16)
            status,bits = cp.empty(output.size,dtype=cp.uint8),cp.full(8,128,dtype=cp.uint8)
            native,_ = arrays._cuda_interface(output,writable=True)
            pointer = lambda value:ct.cast(value.data.ptr,ct.POINTER(ct.c_uint8))
            io = _WarpIo(ct.sizeof(_WarpIo),0,_Raster(),native,None,0,pointer(bits),8,
                         pointer(status),status.size,0,0)
            options = _FileWarpOptions(ct.sizeof(_FileWarpOptions),1,1024*1024,3,2,1,1)
            owner,execution,error = ct.c_void_p(),ct.c_void_p(),error_record()
            lib = library()
            def checked(code):check_result(code,error)
            try:
                checked(lib.cugeo_raster_file_warp_create(plan._plan,ct.byref(reader._source._file_input()),0,
                    None,0,ct.byref(options),ct.byref(owner),ct.byref(error)))
                checked(lib.cugeo_raster_file_warp_cuda(owner,ct.byref(io),1,
                    output.data.mem.size+status.data.mem.size+bits.data.mem.size,stream.ptr,
                    ct.byref(execution),ct.byref(error)))
                checked(lib.cugeo_raster_file_warp_close(ct.byref(owner),ct.byref(error)))
                reader.close();plan.close();rpc.close()
                driver = cuda_driver.driver()
                context = cuda_driver.current_context(cuda_driver.driver)
                self.assertEqual(driver.cuCtxSetCurrent(ct.c_void_p()),0)
                try:
                    complete = ct.c_uint32()
                    self.assertEqual(lib.cugeo_raster_file_warp_execution_query(execution,
                        ct.byref(complete),ct.byref(error)),5)
                    checked(lib.cugeo_raster_file_warp_execution_close(ct.byref(execution),ct.byref(error)))
                    observed = ct.c_void_p()
                    self.assertEqual(driver.cuCtxGetCurrent(ct.byref(observed)),0)
                    self.assertFalse(observed.value)
                finally:
                    self.assertEqual(driver.cuCtxSetCurrent(ct.c_void_p(context)),0)
            finally:
                checked(lib.cugeo_raster_file_warp_execution_close(ct.byref(execution),ct.byref(error)))
                checked(lib.cugeo_raster_file_warp_close(ct.byref(owner),ct.byref(error)))
                plan.close()
            np.testing.assert_array_equal(output.get(),f.payload["pixels"])
            np.testing.assert_array_equal(status.get(),0)
            np.testing.assert_array_equal(bits.get(),255)

    def test_partial_publication_failure_drains_array_and_file(self):
        from cugeo.raster._ffi import arrays
        original = arrays.convert_validity
        with cp.cuda.Stream(non_blocking=True) as stream:
            source = cp.asarray(self.fixture.source)
            for file_source in (False, True):
                with self.subTest(file=file_source):
                    output = cp.full(self.fixture.payload["shape"],51,dtype=cp.uint16)
                    def fail(*args, **kwargs):
                        original(*args, **kwargs)
                        raise RuntimeError("injected RPC status publication failure")
                    with raster.open(self.image) as reader, patch.object(arrays,"convert_validity",fail):
                        with self.assertRaisesRegex(RuntimeError,"status publication failure"):
                            reproject(raster.band(reader,1) if file_source else source,output,
                                      stream=stream,**self.options())
                    self.assertTrue(stream.done)
                    np.testing.assert_array_equal(output.get(),self.fixture.payload["pixels"])

    def test_submitted_zero_and_tail_failures_drain_both_routes(self):
        from cugeo.raster import _core, _file_warp, _ordinary_compute
        from cugeo.raster._ffi import facade, cuda_driver
        from cugeo.raster._operations import reproject as operations
        from cugeo.raster.errors import CugeoRasterError
        from python_tests.cuda_stream_gate import StreamGate
        real=facade.library()
        for file_source in (False,True):
            for native in (False,True):
                for boundary in ("cudaMemsetAsync","cudaEventRecord"):
                    with self.subTest(file=file_source,boundary=boundary,native=native), cp.cuda.Stream(non_blocking=True) as stream:
                        source=cp.asarray(self.fixture.source)
                        output=cp.full(self.fixture.payload["shape"],71,dtype=cp.uint16)
                        failures,gates,submitted,early_release=[],[],[],[]
                        empty=cp.empty
                        def allocate(*args,**kwargs):
                            array=empty(*args,**kwargs)
                            def released():
                                if any(gate.opened_by!="selected-drain" for gate in gates):
                                    early_release.append(True)
                            weakref.finalize(array,released)
                            return array
                        class Provider:
                            def __getattr__(self,name):
                                function=getattr(real,name)
                                def call(*args):
                                    if name=="cudaStreamSynchronize" and int(args[0].value or 0)==stream.ptr:
                                        for gate in gates:
                                            if gate.claim():
                                                gate.opened_by="selected-drain"
                                                gate.open()
                                    code=function(*args)
                                    if name in ("cugeo_raster_reproject_cuda_enqueue","cugeo_raster_file_warp_cuda") and code==0:
                                        submitted.append(True)
                                    if name==boundary and code==0 and not failures and (boundary=="cudaMemsetAsync" or submitted):
                                        gates.append(StreamGate(real,cuda_driver.driver(),stream,
                                            context=cuda_driver.current_context(cuda_driver.driver),timeout=30))
                                        failures.append(name)
                                        return 1
                                    return code
                                return call if name in (boundary,"cudaStreamSynchronize","cugeo_raster_reproject_cuda_enqueue","cugeo_raster_file_warp_cuda") else function
                        provider=Provider()
                        try:
                            with patch.dict(sys.modules,{"cupy":None} if native else {}), \
                                 patch.object(cp,"empty",allocate), raster.open(self.image) as reader, \
                                 patch.object(_core,"_lib",return_value=provider), \
                                 patch.object(facade,"library",return_value=provider), \
                                 patch.object(_ordinary_compute,"library",return_value=provider), \
                                 patch.object(_file_warp,"_lib",return_value=provider), \
                                 patch.object(operations,"_lib",return_value=provider):
                                with self.assertRaises(CugeoRasterError) as failure:
                                    reproject(raster.band(reader,1) if file_source else source,output,
                                              stream=stream,return_receipt=True,**self.options())
                            self.assertIsNone(failure.exception.code)
                            self.assertTrue(failures,"provider failure boundary was not reached")
                            self.assertTrue(gates)
                            self.assertTrue(all(gate.opened_by=="selected-drain" for gate in gates),
                                            "failed submission did not drain the selected stream")
                            self.assertFalse(early_release,"allocation released before failed work completed")
                            self.assertTrue(stream.done)
                            np.testing.assert_array_equal(output.get(),
                                71 if boundary=="cudaMemsetAsync" else self.fixture.payload["pixels"])
                        finally:
                            for gate in gates:gate.close()

    def test_native_close_retry_preserves_primary_error_and_pixels(self):
        from cugeo.raster import _core, _file_warp
        from cugeo.raster._ffi import facade
        from cugeo.raster._operations import reproject as operations
        from cugeo.raster.errors import ResourceLimitError
        real = facade.library()
        for file_source in (False,True):
            with self.subTest(file=file_source), cp.cuda.Stream(non_blocking=True) as stream:
                source = cp.asarray(self.fixture.source)
                output = cp.empty(self.fixture.payload["shape"],dtype=cp.uint16)
                boundary = ("cugeo_raster_file_warp_execution_close" if file_source
                            else "cugeo_raster_reproject_execution_close_v1")
                failures = []
                class Provider:
                    def __getattr__(self,name):
                        function = getattr(real,name)
                        if name != boundary:
                            return function
                        def close(*args):
                            if not failures:
                                failures.append(name)
                                raise ResourceLimitError("injected close resource failure",code=8)
                            return function(*args)
                        return close
                provider = Provider()
                with raster.open(self.image) as reader, \
                     patch.object(_core,"_lib",return_value=provider), \
                     patch.object(facade,"library",return_value=provider), \
                     patch.object(_file_warp,"_lib",return_value=provider), \
                     patch.object(operations,"_lib",return_value=provider):
                    with self.assertRaises(ResourceLimitError) as failure:
                        reproject(raster.band(reader,1) if file_source else source,output,
                                  stream=stream,return_receipt=True,**self.options())
                self.assertEqual(failure.exception.code,8)
                self.assertTrue(failures,"native close failure boundary was not reached")
                self.assertTrue(stream.done)
                np.testing.assert_array_equal(output.get(),self.fixture.payload["pixels"])

    def test_retirement_publication_failure_drains_both_routes(self):
        start=threading.Thread.start
        for file_source in (False,True):
            with self.subTest(file=file_source), cp.cuda.Stream(non_blocking=True) as stream:
                source=cp.asarray(self.fixture.source)
                output=cp.full(self.fixture.payload["shape"],71,dtype=cp.uint16)
                def fail(job,*args,**kwargs):
                    if job.name == "cugeo-raster-retirement":
                        raise RuntimeError("injected retirement publication failure")
                    return start(job,*args,**kwargs)
                with raster.open(self.image) as reader, patch.object(threading.Thread,"start",fail):
                    with self.assertRaisesRegex(RuntimeError,"retirement publication failure"):
                        reproject(raster.band(reader,1) if file_source else source,output,
                                  stream=stream,**self.options())
                self.assertTrue(stream.done)
                np.testing.assert_array_equal(output.get(),self.fixture.payload["pixels"])

    def test_pending_tail_retains_complete_backings_and_reader_close(self):
        self._check_pending_tail(self.options(), self.fixture.payload["pixels"])

    def test_affine_pending_tail_retains_complete_backings_and_reader_close(self):
        height, width = self.fixture.payload["shape"]
        self._check_pending_tail(dict(src_crs=4326, dst_crs=4326,
            src_transform=raster.Affine.identity(),
            dst_transform=raster.Affine.translation(13,11), return_status=True),
            self.fixture.source[11:11+height,13:13+width])

    def _check_pending_tail(self, options, pixels):
        from cugeo.raster._ffi import arrays,cuda_driver
        from cugeo.raster._ffi.facade import library
        from python_tests.cuda_stream_gate import StreamGate
        original = arrays.convert_validity
        prior = set(threading.enumerate())
        for file_source in (False,True):
            with self.subTest(file=file_source), cp.cuda.Stream(non_blocking=True) as stream:
                source_backing = cp.empty((130,130),dtype=cp.uint16)
                source = source_backing[1:129,1:129]
                source[...] = cp.asarray(self.fixture.source)
                output_backing = cp.full((14,18),71,dtype=cp.uint16)
                output = output_backing[::2,::2]
                consumed = cp.empty_like(output)
                cp.add(output,1,out=consumed)
                # Initialize the converter before the gate isolates pending-work ownership.
                initialization_bits = cp.zeros((1,),dtype=cp.uint8)
                initialization_validity = cp.empty((1,1),dtype=cp.bool_)
                original(initialization_validity,initialization_bits,pack=False,
                    context=cuda_driver.current_context(cuda_driver.driver),stream=stream.ptr)
                stream.synchronize()
                np.testing.assert_array_equal(initialization_validity.get(),False)
                del initialization_bits,initialization_validity
                source_ref,output_ref = weakref.ref(source_backing),weakref.ref(output_backing)
                gates = []
                def gate_unpack(*args, **kwargs):
                    gates.append(StreamGate(library(),cuda_driver.driver(),stream,
                        context=cuda_driver.current_context(cuda_driver.driver),timeout=10))
                    return original(*args,**kwargs)
                reader = raster.open(self.image)
                try:
                    with patch.object(arrays,"convert_validity",gate_unpack):
                        result = reproject(raster.band(reader,1) if file_source else source,output,
                                           stream=stream,**options)
                    self.assertEqual(len(gates),1)
                    self.assertTrue(gates[0].claim(),"ordinary return waited for its validity tail")
                    reader.close()
                    cp.add(result.data,1,out=consumed)
                    status,validity = result.status,result.validity
                    del result,output,output_backing,source,source_backing
                    gc.collect()
                    self.assertIsNotNone(output_ref())
                    if not file_source:self.assertIsNotNone(source_ref())
                finally:
                    for gate in gates:gate.close()
                    reader.close()
                np.testing.assert_array_equal(consumed.get(),np.asarray(pixels)+1)
                np.testing.assert_array_equal(status.get(),0)
                np.testing.assert_array_equal(validity.get(),True)
        for job in set(threading.enumerate())-prior:
            if job.name == "cugeo-raster-retirement":job.join(timeout=10)
        gc.collect()
        self.assertIsNone(output_ref())

    def test_native_prepared_one_in_flight_close_and_context(self):
        from cugeo.raster import _core
        from cugeo.raster.transform import RPCTransformer
        from cugeo.raster._ffi import cuda_driver
        f = self.fixture
        with cp.cuda.Stream(non_blocking=True) as stream, RPCTransformer(f.metadata,RPC_HEIGHT=160) as rpc:
            plan = _core.Reproject(f.source.shape,tuple(f.payload["shape"]),np.uint16,
                raster.Affine.identity(),f.transform,source_crs=4326,destination_crs=4326,_rpc=rpc)
            prepared = plan.prepare_cuda()
            source,output = cp.asarray(f.source),cp.empty(f.payload["shape"],dtype=cp.uint16)
            status = cp.empty(output.size,dtype=cp.uint8)
            scratch = cp.empty(plan.cuda_scratch_bytes(),dtype=cp.uint8)
            execution = prepared.enqueue(source,output,status,scratch,stream=stream,producer_handoff=True)
            try:
                with self.assertRaises(raster.CugeoRasterError) as caught:
                    prepared.enqueue(source,output,status,scratch,stream=stream,producer_handoff=True)
                self.assertEqual(caught.exception.code,7)
                rpc.close();plan.close();prepared.close()
                driver = cuda_driver.driver()
                context = cuda_driver.current_context(cuda_driver.driver)
                self.assertEqual(driver.cuCtxSetCurrent(ct.c_void_p()),0)
                try:
                    with self.assertRaises(raster.CugeoRasterError) as caught:execution.query()
                    self.assertEqual(caught.exception.code,5)
                    execution.close()
                    observed = ct.c_void_p()
                    self.assertEqual(driver.cuCtxGetCurrent(ct.byref(observed)),0)
                    self.assertFalse(observed.value)
                finally:
                    self.assertEqual(driver.cuCtxSetCurrent(ct.c_void_p(context)),0)
            finally:
                execution.close();prepared.close();plan.close()
            np.testing.assert_array_equal(output.get(),f.payload["pixels"])
            np.testing.assert_array_equal(status.get(),0)

    def test_known_whole_output_backing_is_charged_before_mutation(self):
        with cp.cuda.Stream(non_blocking=True) as stream, raster.open(self.image) as reader:
            backing = cp.full((1024,1024),71,dtype=cp.uint16)
            output = backing[:7,:9]
            with self.assertRaises(raster.errors.ResourceLimitError) as caught:
                reproject(raster.band(reader,1),output,memory_budget_bytes=1024*1024,
                          stream=stream,**self.options())
            self.assertEqual(caught.exception.code,8)
            np.testing.assert_array_equal(backing.get(),71)

    def test_causal_producer_event_dependencies_and_negative_control(self):
        from cugeo.raster import _core
        from cugeo.raster import _file_warp
        from cugeo.raster._ffi import facade
        from cugeo.raster._operations import reproject as operations
        path = os.environ.get("CUGEO_RASTER_NVTIFF_ORDER_TRACE")
        if not path:self.fail("required native CUDA ordering observer is missing")
        observer,library = ct.CDLL(path),facade.library()
        observer.cugeo_test_nvtiff_writer_begin.argtypes = [ct.c_size_t,ct.c_size_t]
        observer.cugeo_test_nvtiff_writer_consume.argtypes = [ct.c_size_t]
        observer.cugeo_test_nvtiff_order_end.restype = ct.c_int
        class Observed:
            def __getattr__(self,name):
                if name in ("cudaEventRecord","cudaStreamWaitEvent","cudaEventDestroy"):
                    return getattr(observer,name)
                function = getattr(library,name)
                if name in ("cugeo_raster_reproject_cuda_enqueue","cugeo_raster_file_warp_cuda"):
                    def consume(*args):
                        observer.cugeo_test_nvtiff_writer_consume(args[4])
                        return function(*args)
                    return consume
                return function
        observed = Observed()
        class Produced:
            def __init__(self,array,producer):
                self.owner = array
                self.__cuda_array_interface__ = dict(array.__cuda_array_interface__,stream=producer.ptr)
        current = cp.cuda.Stream(non_blocking=True)
        for argument,selected in ((None,current),(0,cp.cuda.Stream.null),(1,cp.cuda.Stream.null),
                                  (2,cp.cuda.Stream.ptds),(current,current)):
            for file_source in (False,True):
                for omit in (False,True):
                    with self.subTest(stream=str(argument),file=file_source,omit=omit):
                        producer = cp.cuda.Stream(non_blocking=True)
                        with producer:
                            source = cp.asarray(self.fixture.source)
                            output = cp.full(self.fixture.payload["shape"],71,dtype=cp.uint16)
                            published = Produced(output if file_source else source,producer)
                        if omit:producer.synchronize()
                        observer.cugeo_test_nvtiff_writer_begin(producer.ptr,selected.ptr)
                        if omit:observer.cugeo_test_nvtiff_order_omit_next_wait()
                        try:
                            with raster.open(self.image) as reader, current, \
                                 patch.object(_core,"_lib",return_value=observed), \
                                 patch.object(facade,"library",return_value=observed), \
                                 patch.object(_file_warp,"_lib",return_value=observed), \
                                 patch.object(operations,"_lib",return_value=observed):
                                result = reproject(raster.band(reader,1) if file_source else published,
                                    published if file_source else output,stream=argument,return_receipt=True,
                                    **self.options())
                        finally:
                            ordered = observer.cugeo_test_nvtiff_order_end()
                        self.assertEqual(ordered,int(not omit))
                        np.testing.assert_array_equal(result.data.owner.get() if file_source else result.data.get(),
                                                      self.fixture.payload["pixels"])
