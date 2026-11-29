# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Nightly native row-aligned mask packing against NumPy's bit model."""

import ctypes as ct
import gc
import os
import threading
import unittest
import weakref

import numpy as np

from cugeo.raster import CugeoRasterError, UnsupportedError
from cugeo.raster.io import _masks_cuda as bridge


@unittest.skipUnless(os.environ.get('CUGEO_RASTER_RUN_MASKS_CUDA') == '1','CUDA masks qualification requires explicit enablement')
class MasksCudaPack(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global cp
        import cupy as cp
        cp.empty(1)
        cls.context=bridge.cuda_driver.current_context(bridge.cuda_driver.driver)

    def assert_code(self,code,call):
        with self.assertRaises(CugeoRasterError) as error:
            call()
        self.assertEqual(error.exception.code,code)

    def check_values(self,dtype):
        stream=cp.cuda.Stream(non_blocking=True)
        for width in (1,7,8,9,15,16,17,63,65,130):
            with self.subTest(dtype=dtype,width=width):
                raw=np.resize(np.asarray([0,1,128,255,0,128,1],dtype='uint8'),(5,width)).astype(dtype)
                expected=np.packbits(raw!=0,axis=1,bitorder='big')
                with stream:
                    source=cp.asarray(raw)
                    backing=cp.full((5,expected.shape[1]+4),93,dtype='uint8')
                    output=backing[:,1:-3]
                    job=bridge.pack(source,output,stream=stream,context=self.context,memory_budget_bytes=1<<24)
                job.wait()
                facts=job.explain()
                self.assertEqual(facts['operation'],5)
                self.assertEqual(facts['output_bytes'],expected.nbytes)
                self.assertEqual(facts['host_to_device_bytes'],0)
                self.assertEqual(facts['device_to_host_bytes'],0)
                required=facts['retained_device_bytes']+facts['retained_host_bytes']
                job.close()
                want=np.full(backing.shape,93,dtype='uint8');want[:,1:-3]=expected
                np.testing.assert_array_equal(cp.asnumpy(backing),want)
                np.testing.assert_array_equal(cp.asnumpy(source),raw)
                for budget,code in ((required-1,8),(required,None)):
                    with stream:
                        backing.fill(93)
                        if code:
                            self.assert_code(code,lambda:bridge.pack(source,output,stream=stream,context=self.context,memory_budget_bytes=budget))
                        else:
                            job=bridge.pack(source,output,stream=stream,context=self.context,memory_budget_bytes=budget)
                    if code:
                        stream.synchronize();np.testing.assert_array_equal(cp.asnumpy(backing),93)
                    else:
                        job.wait();job.close();np.testing.assert_array_equal(cp.asnumpy(backing),want)

    def test_uint8_nonzero_odd_rows_and_padding(self):
        self.check_values('uint8')

    def test_boolean_odd_rows_and_padding(self):
        self.check_values('bool')

    def test_boolean_descriptor_guards_and_existing_validity_conversion(self):
        from cugeo.raster._ffi.arrays import _cuda_interface, convert_validity
        class Foreign:
            def __init__(self, array, **metadata):
                self.owner = array
                self.__cuda_array_interface__ = dict(array.__cuda_array_interface__, **metadata)
        stream = cp.cuda.Stream(non_blocking=True)
        values = np.resize(np.array([True, False, True, True, False]), (3, 9))
        for producer in (cp.cuda.Stream.null, cp.cuda.Stream.ptds, cp.cuda.Stream(non_blocking=True)):
            with producer:
                source = cp.asarray(values)
            original = dict(source.__cuda_array_interface__)
            readonly = Foreign(source, data=(source.data.ptr, True))
            with self.assertRaises(CugeoRasterError):
                _cuda_interface(source, writable=False)
            out = cp.full((3, 2), 93, dtype='uint8')
            job = bridge.pack(readonly, out, stream=stream, context=self.context, memory_budget_bytes=1<<24)
            job.close()
            np.testing.assert_array_equal(cp.asnumpy(out), np.packbits(values, axis=1, bitorder='big'))
            self.assertEqual(source.__cuda_array_interface__, original)
        with stream:
            source = cp.asarray(values)
            bits = cp.full((values.size+7)//8, 0, dtype='uint8')
            convert_validity(Foreign(source, data=(source.data.ptr, True)), bits,
                             pack=True, context=self.context, stream=stream.ptr)
        stream.synchronize()
        np.testing.assert_array_equal(cp.asnumpy(bits), np.packbits(values.reshape(-1), bitorder='little'))
        with stream:
            backing = cp.zeros((3, 21), dtype='bool')
            destination = backing[:, 1:19:2]
            convert_validity(destination, Foreign(bits, data=(bits.data.ptr, True)),
                             pack=False, context=self.context, stream=stream.ptr)
        stream.synchronize()
        expected = np.zeros(backing.shape, dtype='bool'); expected[:, 1:19:2] = values
        np.testing.assert_array_equal(cp.asnumpy(backing), expected)
        with self.assertRaises(ValueError):
            convert_validity(Foreign(destination, data=(destination.data.ptr, True)), bits,
                             pack=False, context=self.context, stream=stream.ptr)
        for dtype in ("uint8", "uint16", "float32"):
            with self.assertRaises(TypeError):
                convert_validity(source.astype(dtype), bits, pack=True, context=self.context, stream=stream.ptr)
        np.testing.assert_array_equal(cp.asnumpy(source), values)
        np.testing.assert_array_equal(cp.asnumpy(bits), np.packbits(values.reshape(-1), bitorder="little"))
        with stream:
            refusal_source = cp.ones_like(source)
            refusal_bits = cp.zeros_like(bits)
            for pack in (True, False):
                for role in ("booleans", "bitmap"):
                    with self.subTest(pack=pack, role=role):
                        boolean_field = (Foreign(refusal_source, mask=refusal_source)
                                         if role == "booleans" else refusal_source)
                        bitmap = Foreign(refusal_bits, mask=refusal_bits) if role == "bitmap" else refusal_bits
                        with self.assertRaises(UnsupportedError):
                            convert_validity(boolean_field, bitmap, pack=pack,
                                             context=self.context, stream=stream.ptr)
        stream.synchronize()
        np.testing.assert_array_equal(cp.asnumpy(refusal_source), np.ones_like(values))
        np.testing.assert_array_equal(cp.asnumpy(refusal_bits), np.zeros(bits.shape, dtype="uint8"))
        output = cp.full((3, 2), 93, dtype='uint8')
        for bad in (Foreign(source, strides=(0, 1)), Foreign(source, strides=(-9, 1)),
                    Foreign(source, shape=(1, 3, 9)), Foreign(source, data=(0, False))):
            with self.assertRaises((ValueError, TypeError)):
                bridge.pack(bad, output, stream=stream, context=self.context, memory_budget_bytes=1<<24)
            np.testing.assert_array_equal(cp.asnumpy(output), 93)
        out_readonly = Foreign(output, data=(output.data.ptr, True))
        with self.assertRaises(ValueError):
            bridge.pack(source, out_readonly, stream=stream, context=self.context, memory_budget_bytes=1<<24)
        beyond = cp.lib.stride_tricks.as_strided(source, shape=(3, 9), strides=(source.data.mem.size * 2, 1))
        with self.assertRaises(ValueError):
            bridge.pack(beyond, output, stream=stream, context=self.context, memory_budget_bytes=1<<24)
        np.testing.assert_array_equal(cp.asnumpy(output), 93)

    def test_invalid_stream_shape_budget_and_extent(self):
        stream=cp.cuda.Stream(non_blocking=True)
        values=np.asarray([[0,1,128,255,0,128,1,255,128]]*3,dtype='uint8')
        source=cp.asarray(values)
        output=cp.full((3,2),93,dtype='uint8')
        def pack(**options):
            return bridge.pack(source,output,context=self.context,memory_budget_bytes=options.pop('budget',1<<24),**options)
        for selected in (0,1,2):
            with self.subTest(stream=selected):
                producer=cp.cuda.Stream.ptds if selected==2 else cp.cuda.Stream.null
                with producer:
                    admitted_source=cp.asarray(values)
                    backing=cp.full((3,6),93,dtype='uint8')
                    admitted_output=backing[:,1:-3]
                    job=bridge.pack(admitted_source,admitted_output,stream=selected,context=self.context,memory_budget_bytes=1<<24)
                try:
                    job.wait()
                finally:
                    job.close()
                expected=np.full(backing.shape,93,dtype='uint8')
                expected[:,1:-3]=np.packbits(values!=0,axis=1,bitorder='big')
                np.testing.assert_array_equal(cp.asnumpy(backing),expected)
                np.testing.assert_array_equal(cp.asnumpy(admitted_source),values)
        for selected in (-1,ct.c_size_t(-1).value+1):
            with self.assertRaises(ValueError):
                pack(stream=selected)
            np.testing.assert_array_equal(cp.asnumpy(output),93)
        self.assert_code(8,lambda:pack(stream=stream,budget=1))
        wrong=cp.full((3,3),93,dtype='uint8')
        self.assert_code(1,lambda:bridge.pack(source,wrong,stream=stream,context=self.context,memory_budget_bytes=1<<24))
        np.testing.assert_array_equal(cp.asnumpy(wrong),93)
        raw,_=bridge._descriptor(source,writable=False)
        destination,_=bridge._descriptor(output,writable=True)
        options=bridge._options(self.context,stream,[(source,raw),(output,destination)],1<<28)
        options.retained_device_bytes=1<<26
        def refuse(code):
            handle=ct.c_void_p();error=bridge._core._error()
            status=bridge._library().cugeo_raster_mask_cuda_pack(ct.byref(raw),ct.byref(destination),ct.byref(options),ct.byref(handle),ct.byref(error))
            self.assertEqual(status,code);self.assertIsNone(handle.value)
            np.testing.assert_array_equal(cp.asnumpy(output),93)
        raw.extent_bytes=1<<25
        refuse(3)
        raw.extent_bytes=source.nbytes
        raw.abi_size-=1
        refuse(1)
        raw.abi_size+=1
        raw.data=0
        refuse(3)
        raw.data=source.data.ptr
        raw.width=0
        refuse(1)
        raw.width=9
        raw.height=ct.c_size_t(-1).value
        raw.extent_bytes=ct.c_size_t(-1).value
        refuse(3)

    def test_unqualified_dtype_and_source_layout(self):
        stream=cp.cuda.Stream(non_blocking=True)
        source=cp.asarray([[0,1,128,255,0,128,1,255,128]]*3,dtype='uint8')
        output=cp.full((3,2),93,dtype='uint8')
        for dtype in ('uint16','float32'):
            other=source.astype(dtype)
            with self.assertRaises(bridge._core.UnsupportedError):
                bridge.pack(other,output,stream=stream,context=self.context,memory_budget_bytes=1<<24)
            np.testing.assert_array_equal(cp.asnumpy(output),93)
        strided=cp.zeros((3,18),dtype='uint8')[:,::2]
        self.assert_code(2,lambda:bridge.pack(strided,output,stream=stream,context=self.context,memory_budget_bytes=1<<24))
        np.testing.assert_array_equal(cp.asnumpy(output),93)
    def test_foreign_context_refuses_before_writes(self):
        stream=cp.cuda.Stream(non_blocking=True)
        source=cp.zeros((3,9),dtype='uint8')
        output=cp.full((3,2),93,dtype='uint8')
        raw,_=bridge._descriptor(source,writable=False)
        destination,_=bridge._descriptor(output,writable=True)
        options=bridge._options(self.context,stream,[(source,raw),(output,destination)],1<<24)
        driver=bridge.cuda_driver.driver()
        driver.cuCtxCreate_v2.argtypes=[ct.POINTER(ct.c_void_p),ct.c_uint,ct.c_int]
        driver.cuCtxCreate_v2.restype=ct.c_int
        driver.cuMemAlloc_v2.argtypes=[ct.POINTER(ct.c_uint64),ct.c_size_t]
        driver.cuMemAlloc_v2.restype=ct.c_int
        driver.cuMemFree_v2.argtypes=[ct.c_uint64]
        driver.cuMemFree_v2.restype=ct.c_int
        driver.cuCtxDestroy_v2.argtypes=[ct.c_void_p]
        driver.cuCtxDestroy_v2.restype=ct.c_int
        other,foreign=ct.c_void_p(),ct.c_uint64()
        self.assertEqual(driver.cuCtxCreate_v2(ct.byref(other),0,cp.cuda.runtime.getDevice()),0)
        try:
            self.assertEqual(driver.cuMemAlloc_v2(ct.byref(foreign),source.nbytes),0)
            self.assertEqual(driver.cuCtxSetCurrent(ct.c_void_p(self.context)),0)
            raw.data=foreign.value
            for context,code in ((self.context,1),(other.value,5)):
                options.context=context
                handle=ct.c_void_p();error=bridge._core._error()
                status=bridge._library().cugeo_raster_mask_cuda_pack(ct.byref(raw),ct.byref(destination),ct.byref(options),ct.byref(handle),ct.byref(error))
                self.assertEqual(status,code);self.assertIsNone(handle.value)
                np.testing.assert_array_equal(cp.asnumpy(output),93)
        finally:
            self.assertEqual(driver.cuCtxSetCurrent(other),0)
            if foreign.value:
                self.assertEqual(driver.cuMemFree_v2(foreign),0)
            self.assertEqual(driver.cuCtxDestroy_v2(other),0)
            self.assertEqual(driver.cuCtxSetCurrent(ct.c_void_p(self.context)),0)

    @unittest.skipUnless(os.environ.get('CUGEO_RASTER_JPEG2000_FAILURE_LIBRARY'),'requires the existing real CUDA failure boundary preload')
    def test_partial_submission_failure_drains_before_return(self):
        control=ct.CDLL(os.environ['CUGEO_RASTER_JPEG2000_FAILURE_LIBRARY'])
        control.cugeo_test_affine_record_failure.argtypes=[ct.c_size_t,ct.c_uint]
        control.cugeo_test_release_gather_gate.argtypes=[]
        control.cugeo_test_retained_events.restype=ct.c_size_t
        stream=cp.cuda.Stream(non_blocking=True)
        raw=np.resize(np.asarray([0,128,1,255,0],dtype='uint8'),(7,65))
        with stream:
            source=cp.asarray(raw)
            output=cp.full((7,9),93,dtype='uint8')
            warm=bridge.pack(source,output,stream=stream,context=self.context,memory_budget_bytes=1<<24)
        warm.close()
        control.cugeo_test_affine_record_failure(stream.ptr,1)
        controller=threading.Thread(target=control.cugeo_test_release_gather_gate)
        controller.start()
        try:
            self.assert_code(6,lambda:bridge.pack(source,output,stream=stream,context=self.context,memory_budget_bytes=1<<24))
            # A successful query after the error proves no caller-stream work remains.
            self.assertTrue(stream.done)
            self.assertEqual(control.cugeo_test_retained_events(),0)
            np.testing.assert_array_equal(cp.asnumpy(output),np.packbits(raw!=0,axis=1,bitorder='big'))
        finally:
            control.cugeo_test_affine_record_failure(0,0)
            controller.join(20)
        self.assertFalse(controller.is_alive(),'failure drain lost its independent controller')
        with stream:
            source.fill(0)
            retry=bridge.pack(source,output,stream=stream,context=self.context,memory_budget_bytes=1<<24)
        retry.close()
        np.testing.assert_array_equal(cp.asnumpy(output),0)

    def test_async_pool_backings_preserve_packed_bytes(self):
        pool=cp.cuda.MemoryAsyncPool()
        stream=cp.cuda.Stream(non_blocking=True)
        raw=np.resize(np.asarray([0,128,1,255,0],dtype='uint8'),(3,17))
        with cp.cuda.using_allocator(pool.malloc),stream:
            source=cp.asarray(raw)
            output=cp.empty((3,3),dtype='uint8')
            job=bridge.pack(source,output,stream=stream,context=self.context,memory_budget_bytes=1<<24)
        job.wait();job.close()
        np.testing.assert_array_equal(cp.asnumpy(output),np.packbits(raw!=0,axis=1,bitorder='big'))
        del source,output
        pool.free_all_blocks(stream=stream)

    def test_producer_joins_and_retained_arrays_until_completion(self):
        producer,consumer,output_producer=[cp.cuda.Stream(non_blocking=True) for _ in range(3)]
        class Foreign:
            def __init__(self,array,stream):
                self.owner=array
                self.__cuda_array_interface__=dict(array.__cuda_array_interface__,stream=stream.ptr)
        raw=np.resize(np.asarray([0,128,1,255,0],dtype='uint8'),(7,65))
        seed=cp.asarray(raw)
        source_array=cp.zeros(raw.shape,dtype='uint8')
        backing=cp.zeros((7,12),dtype='uint8')
        flags=cp.zeros(2,dtype='uint32')
        gate=cp.RawKernel('extern "C" __global__ void hold(unsigned *g) { while(atomicAdd(g,0u)==0u) {} }','hold')
        gate.compile()
        copy_seed=cp.ElementwiseKernel('uint8 seed','uint8 value','value = seed','mask_pack_seed_copy')
        copy_seed(seed,source_array)
        source_array.fill(0)
        backing.fill(93)
        second_flag=flags[1:]
        source=Foreign(source_array,producer)
        output=Foreign(backing[:,:9],output_producer)
        cp.cuda.get_current_stream().synchronize()
        warm=bridge.pack(source,output,stream=consumer,context=self.context,memory_budget_bytes=1<<24)
        warm.close()
        with producer:
            gate((1,),(1,),(flags,))
            copy_seed(seed,source_array)
        with output_producer:
            gate((1,),(1,),(second_flag,))
            backing.fill(93)
        source_ref,output_ref=weakref.ref(source),weakref.ref(output)
        job=None
        try:
            job=bridge.pack(source,output,stream=consumer,context=self.context,memory_budget_bytes=1<<24)
            del source,output,source_array
            gc.collect();self.assertIsNotNone(source_ref());self.assertIsNotNone(output_ref())
            self.assertFalse(job.query())
        finally:
            release=cp.cuda.Stream(non_blocking=True)
            cp.cuda.runtime.memsetAsync(flags.data.ptr,1,flags.nbytes,release.ptr)
            release.synchronize()
        self.assertIsNotNone(job)
        job.wait()
        np.testing.assert_array_equal(cp.asnumpy(backing[:,:9]),np.packbits(raw!=0,axis=1,bitorder='big'))
        np.testing.assert_array_equal(cp.asnumpy(backing[:,9:]),93)
        job.close();gc.collect();self.assertIsNone(source_ref());self.assertIsNone(output_ref())


if __name__=='__main__':
    unittest.main()
