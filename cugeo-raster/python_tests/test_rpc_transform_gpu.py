# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CUDA Float64 RPC batches against pinned independent points."""

import ctypes as ct
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
import weakref

import numpy as np
try:
    import cupy as cp
except ImportError:
    cp = None

from cugeo.raster.transform import RPCTransformer
from cugeo.raster.errors import CugeoRasterError, ResourceLimitError, UnsupportedError
from cugeo.raster._ffi.errors import error_record

DATA=Path(__file__).resolve().parents[1]/"tests/data/rpc_transforms.json"


class _Produced:
    def __init__(self, array, stream):
        self.array=array
        self.stream=stream

    @property
    def __cuda_array_interface__(self):
        interface=dict(self.array.__cuda_array_interface__)
        interface["stream"]=self.stream.ptr
        return interface


@unittest.skipUnless(os.environ.get("CUGEO_RASTER_RPC_CUDA_TESTS") == "1" and cp is not None, "on-demand RPC CUDA qualification")
class RpcDeviceTests(unittest.TestCase):
    transformer = staticmethod(RPCTransformer)
    cross_stream_retirement = False

    @staticmethod
    def expected_image_coordinates(columns, rows):
        return columns, rows

    def report_pending_window(self, observed):
        module=type(self).__module__.rsplit('.',1)[-1]
        identifier=f"{Path(__file__).parent.name}.{module}.{type(self).__qualname__}.{self._testMethodName}"
        print("\nRPC pending window: " + json.dumps({"test": identifier,
              "window": "observed" if observed else "unavailable"}), flush=True)

    @classmethod
    def setUpClass(cls):
        subprocess.run([sys.executable, str(DATA.parents[2]/"scripts/generate_rpc_transforms.py"), "--check"], check=True)
        cls.data=json.loads(DATA.read_text())["payload"]
        cls.directory=tempfile.TemporaryDirectory()
        cls.dem=Path(cls.directory.name)/"dem.tif"
        cls.dem.write_bytes(bytes.fromhex(cls.data["dem"]))
        cls.vertical_dem=Path(cls.directory.name)/"vertical-dem.tif"
        cls.vertical_dem.write_bytes(bytes.fromhex(cls.data["resources"]["dem_vertical"]))
        (Path(cls.directory.name)/"us_nga_egm96_15.tif").write_bytes(bytes.fromhex(cls.data["resources"]["geoid"]))
        cls.nonfinite_dem=Path(cls.directory.name)/"nonfinite-dem.tif"
        cls.nonfinite_dem.write_bytes(bytes.fromhex(cls.data["resources"]["dem_nonfinite"]))
        cls.projected_dem=Path(cls.directory.name)/"projected-dem.tif"
        cls.projected_dem.write_bytes(bytes.fromhex(cls.data["resources"]["dem_projected"]))
        cls.override_dem=Path(cls.directory.name)/"override-dem.tif"
        cls.override_dem.write_bytes(bytes.fromhex(cls.data["resources"]["dem_override"]))
        cls.paths={"$PROJECTED_DEM":str(cls.projected_dem),"$OVERRIDE_DEM":str(cls.override_dem),"$DEM":str(cls.dem),"$VERTICAL_DEM":str(cls.vertical_dem),"$GRID_DIRECTORY":cls.directory.name,"$NONFINITE_DEM":str(cls.nonfinite_dem)}
        for key,name in (("dem_global","global/dem.tif"),("geoid_global","global/us_nga_egm96_15.tif"),("dem_boost","boost.tif")):
            path=Path(cls.directory.name)/name;path.parent.mkdir(exist_ok=True)
            path.write_bytes(bytes.fromhex(cls.data["resources"][key]))
        cls.paths.update({"$GLOBAL_DEM":str(Path(cls.directory.name)/"global/dem.tif"),"$GLOBAL_GRID_DIRECTORY":str(Path(cls.directory.name)/"global"),"$BOOST_DEM":str(Path(cls.directory.name)/"boost.tif")})
        print("CUDA device", cp.cuda.runtime.getDeviceProperties(0)["name"],
              "runtime",cp.cuda.runtime.runtimeGetVersion(),"driver",cp.cuda.runtime.driverGetVersion())

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def test_reference_forward_streams_supplied_and_allocated_outputs(self):
        for stream in (None,0,1,2,cp.cuda.Stream(non_blocking=True)):
            current=cp.cuda.Stream(non_blocking=True)
            with current:
                for case in self.data["cases"]:
                    if case["direction"] != "forward":continue
                    with self.subTest(stream=str(stream),options=case["options"]):
                        options={k:self.paths.get(v,v) for k,v in case["options"].items()}
                        with self.transformer(case.get("metadata",self.data["metadata"]),**options) as owner:
                            producer=cp.cuda.Stream(non_blocking=True)
                            sources=tuple(cp.asarray(case[k],dtype=cp.float64) for k in ("x","y","z"))
                            ready=cp.cuda.Event();ready.record(current)
                            producer.wait_event(ready)
                            with producer:
                                x,y,z=(v.copy() for v in sources)
                            inputs=tuple(_Produced(v,producer) for v in (x,y,z))
                            out=cp.empty_like(x),cp.empty_like(x);status=cp.empty(x.size,dtype=cp.uint8)
                            a,b,s=owner.transform(*inputs,out=out,status=status,stream=stream)
                            self.assertIs(a,out[0]);self.assertIs(b,out[1]);self.assertIs(s,status)
                            cp.cuda.runtime.deviceSynchronize()
                            observed_a,observed_b,observed_s=(v.get() for v in (a,b,s))
                            for i,(ea,eb) in enumerate(zip(case["out_x"],case["out_y"])):
                                if ea is None:
                                    self.assertEqual(observed_s[i],case.get("expected_native_status",[3]*len(case["x"]))[i])
                                    self.assertTrue(np.isnan(observed_a[i]) and np.isnan(observed_b[i]))
                                else:
                                    self.assertEqual(observed_s[i],0)
                                    np.testing.assert_allclose([observed_a[i],observed_b[i]],[ea,eb],rtol=0,atol=self.data["tolerance_forward_pixels"])
                            allocated=owner.transform(*inputs,stream=stream)
                            cp.cuda.runtime.deviceSynchronize()
                            for actual,expected in zip(allocated,(observed_a,observed_b,observed_s)):
                                np.testing.assert_allclose(actual.get(),expected,rtol=0,atol=self.data["tolerance_forward_pixels"],equal_nan=True)

    def test_native_completion_mixed_status_limits_and_early_close(self):
        with self.transformer(self.data["metadata"],RPC_DEM=str(self.vertical_dem)) as owner:
            stream=cp.cuda.Stream(non_blocking=True)
            with stream:
                x=cp.asarray([10.,np.nan,np.inf],dtype=cp.float64)
                y=cp.full(3,20.,dtype=cp.float64);z=cp.zeros(3,dtype=cp.float64)
            out=cp.empty_like(x),cp.empty_like(x);status=cp.empty(3,dtype=cp.uint8)
            with self.assertRaises(ResourceLimitError) as caught:
                owner.transform(x,y,z,out=out,status=status,stream=stream,memory_budget_bytes=1)
            self.assertEqual(caught.exception.code,8)
            with self.assertRaises(UnsupportedError) as caught:
                owner.transform(x,y,z,direction="inverse",out=out,status=status,stream=stream)
            self.assertEqual(caught.exception.code,2)
            p=lambda v:ct.cast(v.data.ptr,ct.POINTER(ct.c_double))
            error=error_record();execution=ct.c_void_p()
            code=owner._library.cugeo_raster_rpc_transformer_cuda(owner._handle,0,3,p(x),p(y),p(z),p(out[0]),p(out[1]),ct.cast(status.data.ptr,ct.POINTER(ct.c_uint8)),stream.ptr,512*1024*1024,ct.byref(execution),ct.byref(error))
            self.assertEqual(code,0)
            def cleanup_pending(retained=(owner,x,y,z,*out,status,stream)):
                if execution.value:
                    failure=error_record()
                    self.assertEqual(owner._library.cugeo_raster_rpc_execution_wait(execution,ct.byref(failure)),0)
                    self.assertEqual(owner._library.cugeo_raster_rpc_execution_close(ct.byref(execution),ct.byref(failure)),0)
            self.addCleanup(cleanup_pending)
            saved=execution.value
            alias=error_record();ct.memset(ct.byref(alias),0xA5,ct.sizeof(alias));before=bytes(alias)
            self.assertEqual(owner._library.cugeo_raster_rpc_execution_query(execution,ct.cast(ct.byref(alias),ct.POINTER(ct.c_uint32)),ct.byref(alias)),1)
            self.assertEqual(bytes(alias),before)
            self.assertEqual(execution.value,saved)
            complete=ct.c_uint32()
            self.assertEqual(owner._library.cugeo_raster_rpc_execution_query(execution,ct.byref(complete),ct.byref(error)),0)
            owner.close()
            self.assertEqual(owner._library.cugeo_raster_rpc_execution_wait(execution,ct.byref(error)),0)
            from cugeo.raster._ffi import cuda_driver
            driver=cuda_driver.driver();previous=cuda_driver.current_context(cuda_driver.driver)
            self.assertEqual(driver.cuCtxSetCurrent(ct.c_void_p()),0)
            try:
                self.assertEqual(owner._library.cugeo_raster_rpc_execution_close(ct.byref(execution),ct.byref(error)),0)
                observed=ct.c_void_p()
                self.assertEqual(driver.cuCtxGetCurrent(ct.byref(observed)),0)
                self.assertFalse(observed.value)
            finally:
                self.assertEqual(driver.cuCtxSetCurrent(ct.c_void_p(previous)),0)
            self.assertFalse(execution.value)
            np.testing.assert_array_equal(status.get(),[0,1,1])
            self.assertTrue(np.isnan(out[0].get()[1:]).all())
        with self.transformer(self.data["metadata"]) as owner:
            empty=cp.empty(0,dtype=cp.float64)
            result=owner.transform(empty,empty,empty,stream=0)
            self.assertEqual(result[0].shape,(0,))
            cp.cuda.runtime.deviceSynchronize()

    def test_dem_transformer_survives_context_release_and_reuse(self):
        cp.cuda.runtime.free(0)
        from cugeo.raster._ffi import cuda_driver
        from python_tests.test_rpc_transform import RpcTransformTests
        driver=cuda_driver.driver();previous=cuda_driver.current_context(cuda_driver.driver)
        signatures={"cuCtxCreate_v2":([ct.POINTER(ct.c_void_p),ct.c_uint,ct.c_int]),
                    "cuCtxDestroy_v2":[ct.c_void_p],"cuMemAlloc_v2":[ct.POINTER(ct.c_uint64),ct.c_size_t],
                    "cuMemFree_v2":[ct.c_uint64],"cuMemcpyHtoD_v2":[ct.c_uint64,ct.c_void_p,ct.c_size_t],
                    "cuMemcpyDtoH_v2":[ct.c_void_p,ct.c_uint64,ct.c_size_t]}
        for name,args in signatures.items():
            getattr(driver,name).argtypes=args;getattr(driver,name).restype=ct.c_int
        rpc=RpcTransformTests.identity(self);rpc.samp_num_coeff[3]=1.
        with RPCTransformer(rpc,RPC_DEM=str(self.vertical_dem),RPC_HEIGHT=17,RPC_HEIGHT_SCALE=1.8) as owner:
            context=ct.c_void_p();allocations=[];execution=ct.c_void_p();error=error_record()
            values=[np.array(v,dtype=np.float64) for v in ([10.,10.05],[20.,20.01],[0.,3.])]
            self.assertEqual(driver.cuCtxCreate_v2(ct.byref(context),0,0),0)
            try:
                for size in (16,16,16,16,16,2):
                    pointer=ct.c_uint64();self.assertEqual(driver.cuMemAlloc_v2(ct.byref(pointer),size),0);allocations.append(pointer)
                for pointer,value in zip(allocations,values):
                    self.assertEqual(driver.cuMemcpyHtoD_v2(pointer,value.ctypes.data,value.nbytes),0)
                p=lambda pointer:ct.cast(pointer.value,ct.POINTER(ct.c_double))
                code=owner._library.cugeo_raster_rpc_transformer_cuda(owner._handle,0,2,
                    *(p(pointer) for pointer in allocations[:5]),ct.cast(allocations[5].value,ct.POINTER(ct.c_uint8)),0,64*1024*1024,ct.byref(execution),ct.byref(error))
                self.assertEqual(code,0)
                self.assertEqual(owner._library.cugeo_raster_rpc_execution_wait(execution,ct.byref(error)),0)
                observed=[np.empty(2,dtype=dtype) for dtype in (np.float64,np.float64,np.uint8)]
                for pointer,value in zip(allocations[3:],observed):
                    self.assertEqual(driver.cuMemcpyDtoH_v2(value.ctypes.data,pointer,value.nbytes),0)
                np.testing.assert_allclose(observed[:2],[[315.5,318.55],[20.5,20.51]],rtol=0,atol=1e-10)
                np.testing.assert_array_equal(observed[2],0)
            finally:
                if execution.value:
                    self.assertEqual(owner._library.cugeo_raster_rpc_execution_wait(execution,ct.byref(error)),0)
                    self.assertEqual(owner._library.cugeo_raster_rpc_execution_close(ct.byref(execution),ct.byref(error)),0)
                for pointer in allocations:self.assertEqual(driver.cuMemFree_v2(pointer),0)
                self.assertEqual(driver.cuCtxDestroy_v2(context),0)
                self.assertEqual(driver.cuCtxSetCurrent(ct.c_void_p(previous)),0)
            result=owner.transform(*(cp.asarray(v) for v in values),stream=0)
            cp.cuda.runtime.deviceSynchronize()
            np.testing.assert_allclose([result[0].get(),result[1].get()],[[315.5,318.55],[20.5,20.51]],rtol=0,atol=1e-10)
            np.testing.assert_array_equal(result[2].get(),0)

    def test_composed_pixels_whole_tiled_and_current_stream(self):
        import cugeo.raster as raster
        data=json.loads(DATA.with_name("rpc_pixels.json").read_text())["payload"]
        image=Path(self.directory.name)/"pixel-image.tif"
        dem=Path(self.directory.name)/"pixel-dem.tif"
        image.write_bytes(bytes.fromhex(data["image"]))
        dem.write_bytes(bytes.fromhex(data["dem"]))
        for tile in (tuple(data["shape"]),(2,3)):
            for argument in (None,0,1,2,cp.cuda.Stream(non_blocking=True)):
                current=cp.cuda.Stream(non_blocking=True)
                selected=current if argument is None else (cp.cuda.Stream.null if argument == 0 else cp.cuda.ExternalStream(1) if argument == 1 else cp.cuda.Stream.ptds if argument == 2 else argument)
                with self.subTest(tile=tile,stream=str(argument)),selected:
                    output=cp.empty(data["shape"],dtype=cp.uint16)
                    result=raster.orthorectify(image,dem,out=output,
                        destination_transform=raster.Affine.from_gdal(*data["transform"]),destination_crs=4326,
                        terrain_vertical_reference="wgs84_ellipsoid",resampling=raster.enums.Resampling.nearest,
                        terrain_resampling=raster.enums.Resampling.bilinear,preferred_shape=tile,minimum_shape=(1,1),
                        memory_budget_bytes=16*1024*1024,stream=argument,return_status=True,return_receipt=True)
                    self.assertIs(result.data,output)
                    np.testing.assert_array_equal(output.get(),data["pixels"])
                    np.testing.assert_array_equal(result.status,data["status"])
                    np.testing.assert_array_equal(result.validity,True)
                    self.assertFalse(result.receipt.fallback)

    def test_retirement_keeps_complete_backings_until_completion(self):
        from cugeo.raster._ffi import cuda_driver
        from python_tests.cuda_stream_gate import StreamGate
        prior=set(threading.enumerate())
        with self.transformer(self.data["metadata"]) as owner:
            producer=cp.cuda.Stream(non_blocking=True)
            with producer:
                x=cp.full(8192,10.,dtype=cp.float64);y=cp.full(8192,20.,dtype=cp.float64);z=cp.arange(8192,dtype=cp.float64)
                output=(cp.empty_like(x),cp.empty_like(y));status=cp.empty(x.size,dtype=cp.uint8)
                ready=cp.cuda.Event();ready.record(producer)
            ready.synchronize()
            consumer=cp.cuda.Stream(non_blocking=True) if self.cross_stream_retirement else producer
            inputs=tuple(_Produced(v,producer) for v in (x,y,z)) if self.cross_stream_retirement else (x,y,z)
            warmup=set(threading.enumerate())
            observed=tuple(cp.empty_like(v) for v in (*output,status))
            owner.transform(*inputs,out=output,status=status,stream=consumer)
            with consumer:
                for i in range(len(observed)):cp.copyto(observed[i],(*output,status)[i])
            consumer.synchronize()
            for job in set(threading.enumerate())-warmup:
                if job.name == "cugeo-raster-retirement":job.join()
            with producer:x.fill(-13.)
            producer.synchronize()
            pending=ct.c_void_p();error=error_record();dropped=False
            try:
                # CUDA calls may block for internal resources. Release cannot depend on enqueue returning.
                # https://docs.nvidia.com/cuda/archive/13.4.3/cuda-runtime-api/api-sync-behavior.html
                with StreamGate(owner._library,cuda_driver.driver(),producer,timeout=30) as gate:
                    with producer:x.fill(10.)
                    held=cp.cuda.Event();held.record(producer)
                    result=owner.transform(*inputs,out=output,status=status,stream=consumer)
                    complete=cp.cuda.Event();complete.record(consumer)
                    with consumer:
                        for i in range(len(observed)):cp.copyto(observed[i],result[i])
                    code=None
                    if not held.done:
                        pointer=lambda v:ct.cast(v.data.ptr,ct.POINTER(ct.c_double))
                        code=owner._library.cugeo_raster_rpc_transformer_cuda(owner._handle,0,x.size,
                            pointer(x),pointer(y),pointer(z),pointer(result[0]),pointer(result[1]),
                            ct.cast(result[2].data.ptr,ct.POINTER(ct.c_uint8)),consumer.ptr,512*1024*1024,
                            ct.byref(pending),ct.byref(error))
                    refused=not pending.value
                    references=[weakref.ref(v) for v in (x,y,z,*result)]
                    if refused:
                        del x,y,z,result,inputs,output,status
                        dropped=True
                    owner.close();gc.collect()
                    retained=all(v() is not None for v in references)
                    producer_pending,consumer_pending=not held.done,not complete.done
                    # Claim after calls that might block, while their release controller remains armed.
                    window=gate.claim()
            finally:
                producer.synchronize()
                consumer.synchronize()
                if pending.value:
                    self.assertEqual(owner._library.cugeo_raster_rpc_execution_wait(pending,ct.byref(error)),0)
                    self.assertEqual(owner._library.cugeo_raster_rpc_execution_close(ct.byref(pending),ct.byref(error)),0)
                for job in set(threading.enumerate())-prior:
                    if job.name == "cugeo-raster-retirement":job.join()
            if not dropped:del x,y,z,result,inputs,output,status
        gc.collect()
        self.assertTrue(all(v() is None for v in references))
        height=(np.arange(8192,dtype=np.float64)-100.)/500.
        expected=self.expected_image_coordinates(50.5+7*height,40.5+6*height)
        for actual,wanted in zip(observed[:2],expected):
            np.testing.assert_allclose(actual.get(),wanted,rtol=0,atol=self.data["tolerance_forward_pixels"])
        np.testing.assert_array_equal(observed[2].get(),0)
        if window:
            self.assertTrue(producer_pending)
            self.assertTrue(consumer_pending)
            self.assertEqual(code,7)
            self.assertTrue(refused)
            self.assertTrue(retained)
        self.report_pending_window(window)

    def constant_dem(self, size):
        import cugeo.raster as raster
        dem=Path(self.directory.name)/f"constant-dem-{size}.tif"
        with raster.open(dem,"w",driver="GTiff",width=size,height=size,count=1,dtype="float64",
                         crs=4326,transform=raster.Affine(.2/size,0,9.9,0,-.2/size,20.1)) as writer:
            writer.write(np.full((size,size),42.,dtype=np.float64),indexes=1)
        return dem

    def test_dem_snapshot_precedes_first_device_call(self):
        import cugeo.raster as raster
        from python_tests.test_rpc_transform import RpcTransformTests
        dem=self.constant_dem(32)
        rpc=RpcTransformTests.identity(self)
        rpc.samp_num_coeff[3]=2.
        rpc.samp_num_coeff[7]=.1
        inode=dem.stat().st_ino
        with RPCTransformer(rpc,RPC_DEM=str(dem),RPC_HEIGHT=17,RPC_HEIGHT_SCALE=1.8) as owner:
            changed=dem.with_name("changed-dem.tif")
            with raster.open(changed,"w",driver="GTiff",width=32,height=32,count=1,dtype="float64",
                             crs=4326,transform=raster.Affine(.2/32,0,9.9,0,-.2/32,20.1)) as writer:
                writer.write(np.full((32,32),-13.,dtype=np.float64),indexes=1)
            with dem.open("r+b") as destination:
                destination.write(changed.read_bytes())
                destination.truncate()
            self.assertEqual(dem.stat().st_ino,inode)
            inputs=tuple(cp.asarray(v,dtype=cp.float64) for v in ([10.,10.05],[20.,20.01],[0.,3.]))
            for selected in (None,0,cp.cuda.Stream(non_blocking=True)):
                with self.subTest(stream=str(selected)):
                    columns,rows,status=owner.transform(*inputs,stream=selected)
                    cp.cuda.runtime.deviceSynchronize()
                    np.testing.assert_allclose(columns.get(),np.array([10.,10.05])+.5
                        +.1*np.array([10.,10.05])**2+2*(np.array([0.,3.])+17+1.8*42),rtol=0,atol=1e-10)
                    np.testing.assert_allclose(rows.get(),[20.5,20.51],rtol=0,atol=1e-10)
                    np.testing.assert_array_equal(status.get(),0)
        with RPCTransformer(rpc,RPC_DEM=str(dem),RPC_HEIGHT=17,RPC_HEIGHT_SCALE=1.8) as replacement:
            columns,_,status=replacement.transform(*inputs,stream=0)
            np.testing.assert_allclose(columns.get(),np.array([10.,10.05])+.5
                +.1*np.array([10.,10.05])**2+2*(np.array([0.,3.])+17-1.8*13),rtol=0,atol=1e-10)
            np.testing.assert_array_equal(status.get(),0)

    def test_dem_upload_staging_counts_against_memory_budget(self):
        from cugeo.raster._ffi import cuda_driver
        from python_tests.test_rpc_transform import RpcTransformTests
        size=512
        dem=self.constant_dem(size)
        rpc=RpcTransformTests.identity(self);rpc.samp_num_coeff[3]=2.
        inputs=tuple(cp.asarray(v,dtype=cp.float64) for v in ([10.]*3,[20.]*3,[0.,3.,70.]))
        outputs=(cp.full(3,-999.,dtype=cp.float64),cp.full(3,-999.,dtype=cp.float64))
        status=cp.full(3,255,dtype=cp.uint8)
        driver=cuda_driver.driver()
        address_range=driver.cuMemGetAddressRange_v2
        address_range.argtypes=[ct.POINTER(ct.c_uint64),ct.POINTER(ct.c_size_t),ct.c_uint64]
        address_range.restype=ct.c_int
        allocations={}
        for array in (*inputs,*outputs,status):
            base=ct.c_uint64();extent=ct.c_size_t()
            self.assertEqual(address_range(ct.byref(base),ct.byref(extent),array.data.ptr),0)
            allocations[base.value]=extent.value
        retained=sum(allocations.values());nodes=size*size*8
        with RPCTransformer(rpc,RPC_DEM=str(dem),RPC_HEIGHT=17,RPC_HEIGHT_SCALE=1.8) as owner:
            # Retained nodes, pinned upload backing and device nodes coexist.
            with self.assertRaises(ResourceLimitError) as caught:
                owner.transform(*inputs,out=outputs,status=status,stream=0,
                                memory_budget_bytes=retained+nodes+1024*1024)
            self.assertEqual(caught.exception.code,8)
            for output in outputs:np.testing.assert_array_equal(output.get(),-999.)
            np.testing.assert_array_equal(status.get(),255)
            with self.assertRaises(ResourceLimitError) as caught:
                owner.transform(*inputs,out=outputs,status=status,stream=0,
                                memory_budget_bytes=retained+2*nodes+1024*1024)
            self.assertEqual(caught.exception.code,8)
            for output in outputs:np.testing.assert_array_equal(output.get(),-999.)
            np.testing.assert_array_equal(status.get(),255)
            result=owner.transform(*inputs,out=outputs,status=status,stream=0,
                                   memory_budget_bytes=retained+3*nodes+1024*1024)
            cp.cuda.runtime.deviceSynchronize()
            np.testing.assert_allclose(result[0].get(),10.5+2*(np.array([0.,3.,70.])+17+1.8*42),rtol=0,atol=1e-10)
            np.testing.assert_allclose(result[1].get(),20.5,rtol=0,atol=1e-10)
            np.testing.assert_array_equal(result[2].get(),0)

    def test_warmed_large_dem_enqueue_returns_before_producer_release(self):
        from cugeo.raster._ffi import cuda_driver
        from python_tests.cuda_stream_gate import StreamGate
        from python_tests.test_rpc_transform import RpcTransformTests
        prior=set(threading.enumerate())
        dem=self.constant_dem(2048)
        rpc=RpcTransformTests.identity(self)
        rpc.samp_num_coeff[3]=2.
        rpc.samp_num_coeff[7]=.1
        rpc.line_num_coeff[3]=.25
        owner=self.transformer(rpc,RPC_DEM=str(dem),RPC_HEIGHT=17,RPC_HEIGHT_SCALE=1.8)
        producer=cp.cuda.Stream(non_blocking=True)
        consumer=cp.cuda.Stream(non_blocking=True) if self.cross_stream_retirement else producer
        with producer:
            x=cp.full(3,10.,dtype=cp.float64);y=cp.full(3,20.,dtype=cp.float64)
            z=cp.asarray([0.,3.,70.],dtype=cp.float64)
        inputs=tuple(_Produced(v,producer) for v in (x,y,z)) if self.cross_stream_retirement else (x,y,z)
        warm=owner.transform(*inputs,stream=consumer);consumer.synchronize();del warm
        for job in set(threading.enumerate())-prior:
            if job.name == "cugeo-raster-retirement":job.join()
        with producer:x.fill(10.05)
        producer.synchronize()
        try:
            with StreamGate(owner._library,cuda_driver.driver(),producer,timeout=30) as gate:
                with producer:x.fill(10.)
                held=cp.cuda.Event();held.record(producer)
                result=owner.transform(*inputs,stream=consumer)
                complete=cp.cuda.Event();complete.record(consumer)
                references=[weakref.ref(v) for v in (x,y,z)]
                del x,y,z,inputs
                owner.close();gc.collect()
                retained=all(v() is not None for v in references)
                producer_pending,consumer_pending=not held.done,not complete.done
                window=gate.claim()
        finally:
            producer.synchronize();consumer.synchronize();owner.close()
            for job in set(threading.enumerate())-prior:
                if job.name == "cugeo-raster-retirement":job.join()
        gc.collect()
        self.assertTrue(all(v() is None for v in references))
        expected_z=np.array([0.,3.,70.])+17.+1.8*42.
        expected=self.expected_image_coordinates(20.5+2*expected_z,20.5+.25*expected_z)
        np.testing.assert_allclose(result[0].get(),expected[0],rtol=0,atol=1e-10)
        np.testing.assert_allclose(result[1].get(),expected[1],rtol=0,atol=1e-10)
        np.testing.assert_array_equal(result[2].get(),0)
        if window:
            self.assertTrue(producer_pending)
            self.assertTrue(consumer_pending)
            self.assertTrue(retained)
        self.report_pending_window(window)

    def _completed_retirement_profiles(self):
        from python_tests.test_rpc_transform import RpcTransformTests
        rpc=RpcTransformTests.identity(self);rpc.samp_num_coeff[3]=2.
        z=np.array([0.,3.,70.])
        profiles=[(f"constant-{size}",rpc,
                   dict(RPC_DEM=str(self.constant_dem(size)),RPC_HEIGHT=17,RPC_HEIGHT_SCALE=1.8),
                   (np.full(3,10.),np.full(3,20.),z),
                   (10.5+2*(z+17+1.8*42),np.full(3,20.5))) for size in (64,2048)]
        profiles.append(("no-dem",rpc,dict(RPC_HEIGHT=17,RPC_HEIGHT_SCALE=1.8),
                         (np.full(3,10.),np.full(3,20.),z),
                         (10.5+2*(z+17),np.full(3,20.5))))
        reference=json.loads(DATA.read_text())["payload"]
        for terrain in ("$PROJECTED_DEM","$VERTICAL_DEM"):
            case=next(case for case in reference["cases"] if case["direction"]=="forward"
                      and case["options"].get("RPC_DEM")==terrain)
            profiles.append((terrain,case.get("metadata",reference["metadata"]),
                             {k:self.paths.get(v,v) for k,v in case["options"].items()},
                             tuple(np.asarray(case[k],dtype=np.float64) for k in ("x","y","z")),
                             (np.asarray(case["out_x"]),np.asarray(case["out_y"]))))
        return profiles

    def _completed_retirement_case(self, relation, name, metadata, options, values, expected):
        from cugeo.raster._ffi import cuda_driver
        from python_tests.cuda_stream_gate import MappedWords, StreamGate
        runtime=ct.CDLL("libcudart.so.13");driver=cuda_driver.driver()
        with self.transformer(metadata,**options) as owner:
            s0=cp.cuda.Stream(non_blocking=True)
            s1=s0 if relation=="same" else cp.cuda.Stream(non_blocking=True)
            streams=(s0,s1)
            inputs=[];outputs=[];original=[]
            for stream in streams:
                with stream:
                    inputs.append(tuple(cp.asarray(v) for v in values))
                    original.append(cp.asarray(values[0]))
                    outputs.append((cp.empty(len(values[0]),dtype=cp.float64),
                                    cp.empty(len(values[0]),dtype=cp.float64),
                                    cp.empty(len(values[0]),dtype=cp.uint8)))
                    cp.copyto(inputs[-1][0],original[-1])
                    inputs[-1][0].fill(-13.)
            produced=[tuple(_Produced(v,stream) for v in source)
                      for source,stream in zip(inputs,streams)]
            first_done=cp.cuda.Event();next_done=cp.cuda.Event()
            first_done.record(s0);next_done.record(s1)
            for stream in streams:stream.synchronize()
            pointer=lambda v:ct.cast(v.data.ptr,ct.POINTER(ct.c_double))
            raw_inputs=tuple(pointer(v) for v in inputs[0])
            raw_outputs=tuple(pointer(v) for v in outputs[0][:2])
            raw_status=ct.cast(outputs[0][2].data.ptr,ct.POINTER(ct.c_uint8))
            error=error_record();probe=ct.c_void_p()
            def raw_submit():
                return owner._library.cugeo_raster_rpc_transformer_cuda(
                    owner._handle,0,len(values[0]),*raw_inputs,*raw_outputs,raw_status,
                    s0.ptr,512*1024*1024,ct.byref(probe),ct.byref(error))
            self.assertEqual(raw_submit(),0)
            self.assertEqual(owner._library.cugeo_raster_rpc_execution_close(
                ct.byref(probe),ct.byref(error)),0)
            state={"captured":False,"retirement":[],"second_returned":False,
                   "own_complete":False,"cause":[]}
            def snapshot(gate,reason):
                if not state["captured"]:cause="first-api-before-capture"
                elif state["second_returned"]:cause="late-claim"
                elif any(job.is_alive() for job in state["retirement"]):
                    cause="retirement-pending-unattributed"
                else:cause="retirement-done-second-call-pending"
                state["cause"].append((gate,reason,cause))
            first=second=None;gate_a=gate_b=None;retirement=[]
            pending_a=window_a=window_b=False;code=None
            words=MappedWords(driver,2)
            try:
                gate_a=StreamGate(runtime,driver,s0,timeout=30,words=words,index=0,
                                  before_open=lambda reason:snapshot("first",reason))
                with s0:cp.copyto(inputs[0][0],original[0])
                prior=set(threading.enumerate())
                first=owner.transform(*produced[0],out=outputs[0][:2],status=outputs[0][2],stream=s0)
                retirement=[job for job in set(threading.enumerate())-prior
                            if job.name=="cugeo-raster-retirement"]
                state["retirement"]=retirement;state["captured"]=True
                first_done.record(s0)
                pending_a=not first_done.done
                if pending_a:code=raw_submit()
                refused=code==7 and not probe.value
                s1.wait_event(first_done)
                gate_b=StreamGate(runtime,driver,s1,timeout=30,words=words,index=1,
                                  before_open=lambda reason:snapshot("second",reason))
                with s1:cp.copyto(inputs[1][0],original[1])
                retained=bool(retirement) and all(job.is_alive() for job in retirement)
                window_a=gate_a.claim()
                gate_a.open()
                second=owner.transform(*produced[1],out=outputs[1][:2],status=outputs[1][2],stream=s1)
                state["second_returned"]=True
                next_done.record(s1)
                for job in retirement:job.join()
                state["own_complete"]=first_done.done
                pending_b=not next_done.done
                window_b=gate_b.claim()
                gate_b.open()
            finally:
                words.close()
                for stream in streams:stream.synchronize()
                if probe.value:
                    self.assertEqual(owner._library.cugeo_raster_rpc_execution_close(
                        ct.byref(probe),ct.byref(error)),0)
                for job in retirement:job.join()
                print("RPC retirement diagnostic: "+json.dumps(dict(
                    profile=name,streams=relation,window_a=window_a,window_b=window_b,
                    cause=state["cause"],own_complete=state["own_complete"])),flush=True)
            for result in (first,second):
                self.assertIsNotNone(result)
                for actual,wanted in zip(result[:2],self.expected_image_coordinates(*expected)):
                    np.testing.assert_allclose(actual.get(),wanted,rtol=0,
                                               atol=self.data["tolerance_forward_pixels"])
                np.testing.assert_array_equal(result[2].get(),0)
            if window_a:
                self.assertTrue(pending_a)
                self.assertTrue(retained)
                self.assertTrue(refused,(code,probe.value))
            if window_b:
                self.assertTrue(state["own_complete"])
                self.assertTrue(pending_b)
                self.assertTrue(all(not job.is_alive() for job in retirement))
            return window_a and window_b

    def test_completed_dem_retirement_does_not_wait_for_next_producer(self):
        profiles=self._completed_retirement_profiles()
        windows=[]
        try:
            for relation in ("different","same"):
                for profile in profiles:
                    windows.append(False)
                    with self.subTest(profile=profile[0],streams=relation):
                        windows[-1]=self._completed_retirement_case(relation,*profile)
        finally:
            self.report_pending_window(len(windows)==2*len(profiles) and all(windows))

if __name__ == "__main__":unittest.main()
