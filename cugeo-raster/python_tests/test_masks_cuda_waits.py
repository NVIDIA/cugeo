# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand independent observation of native mask host-wait facts."""
from cugeo.raster.windows import Window as RasterWindow

import ctypes as ct
import gc
import os
from pathlib import Path
import unittest
import weakref

import numpy as np

from cugeo.raster import io, CugeoRasterError
from cugeo.raster.io import _masks_cuda as bridge

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(os.environ.get('CUGEO_RASTER_RUN_MASKS_CUDA') == '1', 'on-demand CUDA mask suite')
class MasksCudaWaitFacts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global cp
        import cupy as cp
        cls.observer = ct.CDLL(os.environ['CUGEO_RASTER_MASK_WAIT_OBSERVER'])
        cls.observer.cugeo_test_mask_wait_count.restype = ct.c_uint64
        cp.empty(1)
        cls.context = bridge.cuda_driver.current_context(bridge.cuda_driver.driver)
        cls.gate = cp.RawKernel('extern "C" __global__ void hold(unsigned *g) { while(atomicAdd(g,0u)==0u) {} }','hold')

    def begin(self):
        self.observer.cugeo_test_mask_wait_begin()

    def count(self):
        return self.observer.cugeo_test_mask_wait_count()

    def test_internal_storage_completion_waits_for_the_batch(self):
        import json
        from cugeo.raster import _read_geometry
        corpus = ROOT / 'tests/data/tiff_cuda_masks'
        cases = json.loads((corpus / 'oracles.json').read_text())['cases']
        boundary = ct.CDLL(os.environ['CUGEO_RASTER_NVTIFF_WINDOW_FAILURE_LIBRARY'])
        arm = boundary.cugeo_test_nvtiff_close_failure
        arm.argtypes, arm.restype = [ct.c_uint], None
        driver = bridge.cuda_driver.driver()
        waits = []
        for name in ('internal_uncompressed_lsb_single_strip', 'internal_uncompressed_c3'):
            case = cases[name]
            height, width = case['shape'][1:]
            expected = np.frombuffer(bytes.fromhex(case['band_masks_hex'][0]), 'uint8').reshape(height, width)
            stream = cp.cuda.Stream(non_blocking=True)
            with stream, io.open(corpus / (name + '.tif')) as reader:
                request = _read_geometry.request(RasterWindow(0, 0, width, height),
                    reader.metadata.images[0], None, boundless=False, fill_value=None)
                plan = bridge._MaskPlan(reader._source._source, 0, request,
                    indexes=(1,), memory_budget_bytes=1 << 24)
                backing = cp.full((height, width + 2), 93, dtype='uint8')
                output = backing[:, 1:-1]
                need = plan.storage_requirements(0, output,
                    retained_device_bytes=backing.data.mem.size, memory_budget_bytes=1 << 24)
                device = cp.empty(need.device_bytes, dtype='uint8')
                pinned = cp.cuda.alloc_pinned_memory(need.pinned_bytes)
                controls = bridge.storage_resource_host_bytes(1)
                resources = [bridge._preallocated_storage_resource(value, pinned=is_pinned,
                    context=self.context, device_ordinal=cp.cuda.runtime.getDevice(),
                    record_capacity=1, memory_budget_bytes=capacity + controls)
                    for value, is_pinned, capacity in ((device, False, device.data.mem.size),
                                                       (pinned, True, pinned.mem.size))]
                job = None
                try:
                    job = plan.enqueue_storage(0, output, device_resource=resources[0],
                        pinned_resource=resources[1], context=self.context, stream=stream,
                        memory_budget_bytes=1 << 24)
                    plan.close()
                    reader.close()
                    self.begin()
                    self.assertEqual(driver.cuCtxSetCurrent(None), 0)
                    try:
                        with self.assertRaises(CugeoRasterError) as caught:
                            job.wait()
                        self.assertEqual(caught.exception.code, 5)
                        self.assertEqual(self.count(), 0)
                    finally:
                        self.assertEqual(driver.cuCtxSetCurrent(ct.c_void_p(self.context)), 0)
                    retained = weakref.ref(output)
                    arm(1)
                    try:
                        with self.assertRaises(CugeoRasterError) as caught:
                            job.wait()
                        self.assertEqual(caught.exception.code, 6)
                        for resource in resources:
                            with self.assertRaises(CugeoRasterError) as caught:
                                resource.close()
                            self.assertEqual(caught.exception.code, 3)
                    finally:
                        arm(0)
                    del output
                    gc.collect()
                    self.assertIsNotNone(retained())
                    prior = job.explain()['host_waits']
                    self.begin()
                    job.wait()
                    observed = self.count()
                    self.assertGreater(observed, 0)
                    self.assertEqual(job.explain()['host_waits'], prior + observed)
                    job.wait()
                    self.assertEqual(self.count(), observed)
                    waits.append(observed)
                    np.testing.assert_array_equal(cp.asnumpy(retained()), expected)
                    np.testing.assert_array_equal(cp.asnumpy(backing[:, (0, -1)]), 93)
                finally:
                    arm(0)
                    if job is not None:
                        job.close()
                    for resource in resources:
                        resource.close()
                    plan.close()
                gc.collect()
                self.assertIsNone(retained())
        # Native mask storage completion covers the batch, independently of its block count.
        self.assertEqual(waits[0], waits[1])

    def test_close_fault_is_scoped_to_its_arming_host_thread(self):
        from concurrent.futures import ThreadPoolExecutor
        boundary = ct.CDLL(os.environ["CUGEO_RASTER_NVTIFF_WINDOW_FAILURE_LIBRARY"])
        arm = boundary.cugeo_test_nvtiff_close_failure
        arm.argtypes, arm.restype = [ct.c_uint], None
        destroy = boundary.cudaEventDestroy
        destroy.argtypes, destroy.restype = [ct.c_void_p], ct.c_int
        runtime = bridge._library()
        runtime.cudaEventCreateWithFlags.argtypes = [ct.POINTER(ct.c_void_p), ct.c_uint]
        runtime.cudaEventCreateWithFlags.restype = ct.c_int
        runtime.cudaEventRecord.argtypes = [ct.c_void_p, ct.c_void_p]
        runtime.cudaEventRecord.restype = ct.c_int
        runtime.cudaEventSynchronize.argtypes = [ct.c_void_p]
        runtime.cudaEventSynchronize.restype = ct.c_int
        context = bridge.cuda_driver.current_context(bridge.cuda_driver.driver, report_status=True)

        def create():
            event = ct.c_void_p()
            self.assertEqual(runtime.cudaEventCreateWithFlags(ct.byref(event), 2), 0)
            self.assertEqual(runtime.cudaEventRecord(event, None), 0)
            self.assertEqual(runtime.cudaEventSynchronize(event), 0)
            return event

        def worker(armed):
            with bridge.cuda_driver.CudaContext(context, bridge.cuda_driver.driver):
                current = bridge.cuda_driver.current_context(bridge.cuda_driver.driver, report_status=True)
                event = create()
                if armed:
                    arm(1)
                try:
                    status = destroy(event)
                finally:
                    if armed:
                        arm(0)
                if status == 0:
                    event = None
                elif armed:
                    self.assertEqual(destroy(event), 0)
                    event = None
                return current, status, event

        with ThreadPoolExecutor(max_workers=1) as executor:
            event, other = create(), None
            try:
                arm(1)
                worker_context, worker_status, other = executor.submit(worker, False).result(timeout=10)
                status = destroy(event)
                if status == 0:
                    event = None
            finally:
                arm(0)
                for retained in (event, other):
                    if retained is not None:
                        self.assertEqual(destroy(retained), 0)
            armed_context, armed_status, retained = executor.submit(worker, True).result(timeout=10)
        self.assertIsNone(retained)
        self.assertEqual((worker_context, armed_context), (context, context))
        self.assertEqual((status, armed_status), (1, 1))
        with self.subTest(context=context):
            self.assertEqual(worker_status, 0)

    def test_finish_query_wait_repeated_wait_and_context_error(self):
        source = cp.arange(8,dtype='uint16').reshape(2,2,2)
        output = cp.empty_like(source)
        job = bridge.finish_pixels(source,None,None,output,stream=0,context=self.context,memory_budget_bytes=1<<24)
        self.begin()
        job.query()
        self.assertEqual(self.count(),0)
        driver = bridge.cuda_driver.driver()
        self.assertEqual(driver.cuCtxSetCurrent(None),0)
        try:
            with self.assertRaises(CugeoRasterError) as caught:
                job.wait()
            self.assertEqual(caught.exception.code,5)
            self.assertEqual(self.count(),0)
            self.assertEqual(job.explain()['host_waits'],0)
        finally:
            self.assertEqual(driver.cuCtxSetCurrent(ct.c_void_p(self.context)),0)
        job.wait()
        observed = self.count()
        self.assertGreater(observed,0)
        self.assertEqual(job.explain()['host_waits'],observed)
        job.wait()
        job.close()
        self.assertEqual(self.count(),observed)
        np.testing.assert_array_equal(cp.asnumpy(output),np.arange(8,dtype='uint16').reshape(2,2,2))

    def test_pending_query_close_and_early_array_release(self):
        source = cp.arange(8,dtype='uint16').reshape(2,2,2)
        output = cp.empty_like(source)
        stream, release = cp.cuda.Stream(non_blocking=True), cp.cuda.Stream(non_blocking=True)
        with stream:
            flag = cp.zeros(1,dtype='uint32')
            self.gate((1,),(1,),(flag,))
        job = None
        try:
            job = bridge.finish_pixels(source,None,None,output,stream=stream,context=self.context,memory_budget_bytes=1<<24)
            self.begin()
            self.assertFalse(job.query())
            self.assertEqual(self.count(),0)
            self.assertEqual(job.explain()['host_waits'],0)
        finally:
            cp.cuda.runtime.memsetAsync(flag.data.ptr,1,flag.nbytes,release.ptr)
            release.synchronize()
        self.assertIsNotNone(job)
        retained = weakref.ref(output)
        del output
        gc.collect()
        self.assertIsNotNone(retained())
        self.begin()
        job.wait()
        self.assertEqual(job.explain()['host_waits'],self.count())
        np.testing.assert_array_equal(cp.asnumpy(retained()),np.arange(8,dtype='uint16').reshape(2,2,2))
        job.close()
        gc.collect()
        self.assertIsNone(retained())
        output = cp.empty_like(source)
        job = bridge.finish_pixels(source,None,None,output,stream=stream,context=self.context,memory_budget_bytes=1<<24)
        self.begin()
        job.close()
        self.assertGreater(self.count(),0)
        np.testing.assert_array_equal(cp.asnumpy(output),np.arange(8,dtype='uint16').reshape(2,2,2))

    def test_plain_supplied_arrays_return_with_pending_device_work(self):
        stream, release = cp.cuda.Stream(non_blocking=True), cp.cuda.Stream(non_blocking=True)
        for dataset in (False,True):
            reader = io.open(ROOT/'tests/data/tiff_cuda_masks/all_valid.tif')
            output = cp.empty((4,4) if dataset else (3,4,4),dtype='uint8')
            with stream:
                flag = cp.zeros(1,dtype='uint32')
                self.gate((1,),(1,),(flag,))
            try:
                method = reader.dataset_mask if dataset else reader.read_masks
                returned = method(out=output,stream=stream)
                self.assertIs(returned,output)
                self.assertFalse(stream.done)
            finally:
                cp.cuda.runtime.memsetAsync(flag.data.ptr,1,flag.nbytes,release.ptr)
                release.synchronize()
            reader.close()
            for job in reader._read_retirements:
                job.join()
            np.testing.assert_array_equal(cp.asnumpy(output),255)

    def test_all_valid_band_dataset_allocating_supplied_and_retirement(self):
        for dataset in (False,True):
            for supplied in (False,True):
                for receipt_requested in (False,True):
                    with self.subTest(dataset=dataset,supplied=supplied,receipt=receipt_requested):
                        reader = io.open(ROOT/'tests/data/tiff_cuda_masks/all_valid.tif')
                        output = cp.empty((4,4) if dataset else (3,4,4),dtype='uint8') if supplied else None
                        method = reader.dataset_mask if dataset else reader.read_masks
                        self.begin()
                        returned = method(out=output,return_receipt=receipt_requested)
                        if receipt_requested:
                            actual, receipt = returned
                            self.assertEqual(receipt.wait_count,self.count())
                            self.assertGreater(receipt.wait_count,0)
                        else:
                            actual = returned
                        if supplied:
                            self.assertIs(actual,output)
                        reader.close()
                        for job in reader._read_retirements:
                            job.join()
                        np.testing.assert_array_equal(cp.asnumpy(actual),255)


if __name__ == '__main__':
    unittest.main()
