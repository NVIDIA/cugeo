# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand public CUDA execution; independent exact geometry/image expectations."""

from fractions import Fraction as F
import gc
import ctypes as ct
import time
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import unittest
import weakref
from unittest.mock import patch

import numpy as np
from affine import Affine
from cugeo.raster.geolocation import GeolocationGrid
from cugeo.raster.warp import reproject, calculate_default_transform
from cugeo.raster.enums import Resampling
from cugeo.raster._ffi.errors import CugeoRasterError


def image_model(values, width, height, mode, *, scale=1, fill=233, preserve=False):
    """Exact input-derived roots X/scale,Y/scale and rational sampling weights."""
    bands, sh, sw = values.shape
    scale_x,scale_y=(scale,scale) if isinstance(scale,int) else scale
    result = np.full((bands, height, width), 197 if preserve else fill, dtype=values.dtype)
    status = np.ones((height, width), dtype=np.uint8)
    for row in range(height):
        for col in range(width):
            x, y = F(4 * col + 3, 4 * scale_x), F(4 * row + 3, 4 * scale_y)
            if not (0 <= x < sw and 0 <= y < sh):
                continue
            ix, iy = x.numerator // x.denominator, y.numerator // y.denominator
            if np.all(values[:, iy, ix] == 0):
                status[row, col] = 2
                continue
            status[row, col] = 0
            if mode == Resampling.nearest:
                result[:, row, col] = values[:, iy, ix]
                continue
            x, y = x - F(1, 2), y - F(1, 2)
            x0, y0 = x.numerator // x.denominator, y.numerator // y.denominator
            dx, dy = x - x0, y - y0
            contributors = []
            for xx, wx in ((x0, 1 - dx), (x0 + 1, dx)):
                for yy, wy in ((y0, 1 - dy), (y0 + 1, dy)):
                    if wx * wy and 0 <= xx < sw and 0 <= yy < sh and not np.all(values[:, yy, xx] == 0):
                        contributors.append((xx, yy, wx * wy))
            total = sum(w for _, _, w in contributors)
            if not total:
                raise AssertionError("independent sampler has no contributors")
            for band in range(bands):
                sample = sum(F(float(values[band, yy, xx])) * w for xx, yy, w in contributors) / total
                result[band, row, col] = float(sample) if values.dtype.kind == 'f' else round(sample)
    return result, status


def from_bits(bits):
    return np.array([struct.unpack('>d', bytes.fromhex(value))[0] for value in bits], dtype=np.float64)


class _CudaFixture:
    @classmethod
    def setUpClass(cls):
        driver=ct.CDLL('libcuda.so.1')
        driver.cuInit.argtypes=[ct.c_uint];driver.cuInit.restype=ct.c_int
        driver.cuDevicePrimaryCtxRetain.argtypes=[ct.POINTER(ct.c_void_p),ct.c_int]
        driver.cuDevicePrimaryCtxRetain.restype=ct.c_int
        driver.cuDevicePrimaryCtxRelease_v2.argtypes=[ct.c_int]
        driver.cuDevicePrimaryCtxRelease_v2.restype=ct.c_int
        driver.cuCtxSetCurrent.argtypes=[ct.c_void_p];driver.cuCtxSetCurrent.restype=ct.c_int
        context=ct.c_void_p()
        if driver.cuInit(0)!=0 or driver.cuDevicePrimaryCtxRetain(ct.byref(context),0)!=0:
            raise RuntimeError('cannot retain the caller primary context')
        def release():
            if driver.cuDevicePrimaryCtxRelease_v2(0)!=0:
                raise RuntimeError('cannot release the caller primary context')
        cls.addClassCleanup(release)
        if driver.cuCtxSetCurrent(context)!=0:
            raise RuntimeError('cannot select the caller primary context')
        import cupy as cp
        cls.cp = cp
        device=cp.cuda.runtime.getDevice()
        properties=cp.cuda.runtime.getDeviceProperties(device)
        print('Public CUDA identity:',json.dumps({
            'device':device,'name':properties['name'].decode(),
            'compute_capability':[properties['major'],properties['minor']],
            'multiprocessors':properties['multiProcessorCount'],
            'driver':cp.cuda.runtime.driverGetVersion(),'runtime':cp.cuda.runtime.runtimeGetVersion(),
        }),flush=True)



@unittest.skipUnless(os.environ.get("CUGEO_RASTER_RUN_GEOLOCATION_GPU") == "1", "SKIP on-demand public geolocation CUDA qualification")
class GeolocationCuda(_CudaFixture,unittest.TestCase):
    def test_translated_near_origin_images_match_independent_models(self):
        cp = self.cp
        directory = Path(__file__).parents[1]/'tests/data/geolocation_execution'
        manifest = json.loads((directory/'manifest.json').read_text())
        raw = (directory/'cases.json').read_bytes()
        import hashlib
        self.assertEqual(hashlib.sha256(raw).hexdigest(), manifest['sha256']['cases.json'])
        cases = json.loads(raw)
        self.assertEqual(len(cases), manifest['cases'])
        start = int(os.environ.get('CUGEO_GEOLOCATION_EXECUTION_START', '0'))
        end = int(os.environ.get('CUGEO_GEOLOCATION_EXECUTION_END', str(len(cases))))
        self.assertTrue(0 <= start < end <= len(cases))
        forms = [(pair, method, automatic) for pair in (True, False)
            for method in (Resampling.nearest, Resampling.bilinear)
            for automatic in (False, True)]
        form_start = int(os.environ.get('CUGEO_GEOLOCATION_EXECUTION_FORM_START', '0'))
        form_end = int(os.environ.get('CUGEO_GEOLOCATION_EXECUTION_FORM_END', str(len(forms))))
        self.assertTrue(0 <= form_start < form_end <= len(forms))
        selected_forms = set(forms[form_start:form_end])
        output_path = os.environ.get('CUGEO_GEOLOCATION_EXECUTION_OUTPUT')
        if output_path:
            Path(output_path).touch(exist_ok=False)
        pixels = statuses = 0
        seen = set()
        for case in cases[start:end]:
            decode = lambda axis: np.array([[struct.unpack('<d', bytes.fromhex(v))[0] for v in row] for row in case[axis]])
            x, y = decode('x'), decode('y')
            dx = cp.asarray(x)
            y_storage = cp.empty((2*y.shape[0], 3*y.shape[1]), dtype=cp.float64)
            dy = y_storage[::2, ::3]
            dy[:] = cp.asarray(y)
            values = np.asarray(case['image'], dtype=np.float32)
            source = cp.asarray(values)
            expected = case['expected']
            grid = expected['suggestion']
            transform = Affine.from_gdal(*(struct.unpack('<d', bytes.fromhex(v))[0] for v in grid['transform']))
            with GeolocationGrid(dx, dy, source_shape=case['source_shape'], crs=case['crs']) as registered:
                for geometry in ((dx, dy), registered):
                    for method in (Resampling.nearest, Resampling.bilinear):
                        target = np.asarray(expected['image_pixels' if method == Resampling.nearest else 'bilinear_pixels'], dtype=np.float32)
                        status = np.asarray(expected['image_status'], dtype=np.uint8)
                        for automatic in (False, True):
                            if (isinstance(geometry, tuple), method, automatic) not in selected_forms:
                                continue
                            kwargs = {}
                            if not automatic:
                                backing = cp.full((len(values), grid['height']+2, 2*grid['width']+3), 197, dtype=cp.float32)
                                out = backing[:, 1:-1, 1:2*grid['width']+1:2]
                                kwargs = dict(destination=out, dst_transform=transform)
                            result = reproject(source, src_geoloc_array=geometry, src_crs=case['crs'],
                                dst_crs=case['target_crs'], resampling=method, dst_nodata=233,
                                return_status=True, return_receipt=True, **kwargs)
                            if output_path:
                                with Path(output_path).open('a') as stream:
                                    stream.write(json.dumps(dict(case=case['name'], method=method.name,
                                        automatic=automatic, pair=isinstance(geometry,tuple), transform=tuple(result.transform),
                                        pixels=cp.asnumpy(result.data).tolist(), status=cp.asnumpy(result.status).tolist(),
                                        validity=cp.asnumpy(result.validity).tolist(), workspace_bytes=result.receipt.workspace_bytes,
                                        geometry_planning=result.receipt.geometry_planning))+'\n')
                            np.testing.assert_allclose(tuple(result.transform), tuple(transform), rtol=1e-12, atol=1e-9)
                            np.testing.assert_array_equal(cp.asnumpy(result.status), status)
                            np.testing.assert_array_equal(cp.asnumpy(result.validity), status == 0)
                            actual = cp.asnumpy(result.data)
                            if method == Resampling.nearest:
                                np.testing.assert_array_equal(actual, target)
                            else:
                                np.testing.assert_allclose(actual, target, rtol=0, atol=manifest['bilinear_tolerance'])
                                np.testing.assert_array_equal(actual[:, status != 0], target[:, status != 0])
                            if not automatic:
                                self.assertIs(result.data, out)
                                guard = np.full(backing.shape, 197, dtype=np.float32)
                                guard[:, 1:-1, 1:2*grid['width']+1:2] = actual
                                np.testing.assert_array_equal(cp.asnumpy(backing), guard)
                            pixels += actual.size
                            statuses += status.size
                            seen.add((case['name'], method.name, automatic, isinstance(geometry, tuple)))
            np.testing.assert_array_equal(cp.asnumpy(dx), x)
            np.testing.assert_array_equal(cp.asnumpy(dy), y)
            np.testing.assert_array_equal(cp.asnumpy(source), values)
            print('Near-origin image case:', case['name'], flush=True)
        self.assertEqual(seen, {(case['name'], method.name, automatic, pair)
            for case in cases[start:end] for pair, method, automatic in selected_forms})
        self.assertGreater(pixels, 0)
        self.assertGreater(statuses, 0)
        print(f'Independent near-origin image cases={end-start} pixels={pixels} statuses={statuses}', flush=True)

    def test_nonidentity_crs_operation_preserves_independent_samples(self):
        cp=self.cp
        source=cp.array([[[3,5],[7,11]]],dtype=cp.float32)
        x=np.array([[0.,2.],[0.,2.]])
        y=np.array([[0.,0.],[2.,2.]])
        longitude,latitude=.75,1.25
        east=6378137*math.radians(longitude)
        north=6378137*math.log(math.tan(math.pi/4+math.radians(latitude)/2))
        transform=Affine.translation(east-.5,north-.5)
        with GeolocationGrid(x,y,source_shape=(2,2),crs=4326,steps=(2.,2.)) as grid:
            for mode,expected in ((Resampling.nearest,7.),(Resampling.bilinear,6.875)):
                out=cp.empty((1,1,1),dtype=cp.float32)
                result=reproject(source,out,src_geoloc_array=grid,dst_crs=3857,
                                 dst_transform=transform,resampling=mode,return_status=True)
                self.assertEqual(int(cp.asnumpy(result.status)[0,0]),0)
                self.assertAlmostEqual(float(cp.asnumpy(out)[0,0,0]),expected,delta=5e-5)
        print('Public nonidentity CRS: two independent Mercator/rational image values',flush=True)

    def test_registered_pair_streams_strides_types_and_ordinary_policies(self):
        cp = self.cp
        compared = 0
        explicit = cp.cuda.Stream(non_blocking=True)
        for requested in (0, 1, 2, None, explicit):
            selected = explicit if requested is None else cp.cuda.ExternalStream(requested if isinstance(requested, int) else requested.ptr)
            with selected:
                for dtype in (np.uint8, np.uint16, np.float32):
                    values = np.array([[[5 + 47*b + 17*r + 3*c for c in range(5)] for r in range(4)] for b in range(2)], dtype=dtype)
                    values[0, 1, 1] = 0
                    values[:, 2, 3] = 0
                    source_base = cp.full((2, 6, 12), 241, dtype=dtype)
                    source = source_base[:, 1:5, 1:11:2]
                    source[:] = cp.asarray(values)
                    for kind in ('dense', 'separable', 'pair', 'pair-axes'):
                        x = np.array([[6.5, 3.5, .5]] * 2, dtype=np.float32)
                        y = np.array([[0.] * 3, [4.] * 3], dtype=np.float64)
                        if kind.startswith('pair'):
                            x = np.array([[0., 5.], [0., 5.]] if kind=='pair' else [[0.,5.]], dtype=np.float32)
                            y = cp.array([[0., 0.], [4., 4.]] if kind=='pair' else [[0.,4.]], dtype=np.float64)
                            grid, owned = (x, y), None
                        else:
                            if kind == 'separable':
                                x, y = cp.asarray(x[0]), y[:, 0].copy()
                            owned = GeolocationGrid(x, y, source_shape=(4, 5), crs=32631, offsets=(8., -2.), steps=(-3., 4.),
                                                    convention='center', separable=kind == 'separable')
                            grid = owned
                        try:
                            for mode in (Resampling.nearest, Resampling.bilinear):
                                for preserve in (False, True):
                                    backing = cp.full((2, 8, 17), 197, dtype=dtype)
                                    out = backing[:, 1:7, 1:15:2]
                                    result = reproject(source, out, src_geoloc_array=grid,
                                        src_crs=32631 if kind.startswith('pair') else None, dst_crs=32631,
                                        dst_transform=Affine.translation(.25, .25), src_nodata=0, dst_nodata=233,
                                        resampling=mode, init_dest_nodata=not preserve, stream=requested,
                                        return_status=True, return_receipt=True)
                                    expected, status = image_model(values, 7, 6, mode, scale=2 if kind == 'pair' else (2,1) if kind=='pair-axes' else 1, preserve=preserve)
                                    guard = np.full(backing.shape, 197, dtype=dtype)
                                    guard[:, 1:7, 1:15:2] = expected
                                    self.assertIs(result.data, out)
                                    if dtype == np.float32:
                                        np.testing.assert_allclose(cp.asnumpy(backing), guard, rtol=0, atol=2e-5)
                                    else:
                                        np.testing.assert_array_equal(cp.asnumpy(backing), guard)
                                    np.testing.assert_array_equal(cp.asnumpy(result.status), status)
                                    np.testing.assert_array_equal(cp.asnumpy(result.validity), status == 0)
                                    self.assertGreater(result.receipt.workspace_bytes, 0)
                                    self.assertIsNone(result.receipt.geometry_planning)
                                    self.assertGreater(result.receipt.device_to_host_transfer_bytes, 0)
                                    compared += expected.size
                        finally:
                            if owned is not None:
                                owned.close()
        self.assertGreater(compared, 0)
        print('Public registered/pair analytic image comparisons:', compared, flush=True)

    def test_singleton_nearfold_and_exact_raw_bit_interior_node(self):
        cp = self.cp
        d = F(1, 2**27)
        nodes = ((F(1), F(0)), (F(-1), F(3)), (F(1,2), 3*d), (F(-1,2), 3*(1+d)))
        query = -d, F(3,2) + 6*d
        roots = ((F(1,2)+d, F(1)), (F(1,2)-d, F(3)))
        for u, v in roots:
            weights = ((1-u)*(1-v), u*(1-v), (1-u)*v, u*v)
            self.assertEqual(tuple(sum(weights[n]*nodes[n][axis] for n in range(4)) for axis in range(2)), query)
        self.assertTrue(0 <= roots[0][0] < 2 and 0 <= roots[0][1] < 2)
        self.assertGreaterEqual(roots[1][1], 2)
        x = np.array([float(p[0]) for p in nodes], dtype=np.float32).reshape(2,2)
        y = cp.array([float(p[1]) for p in nodes], dtype=np.float64).reshape(2,2)
        values = cp.array([[[0.,0.],[100.,100.]]], dtype=cp.float32)
        with GeolocationGrid(x,y,source_shape=(2,2),crs=4326) as grid:
            for mode, expected in ((Resampling.nearest,100.),(Resampling.bilinear,50.)):
                out = cp.full((1,1,1),-9,dtype=cp.float32)
                result = reproject(values,out,src_geoloc_array=grid,dst_crs=4326,
                    dst_transform=Affine.translation(float(query[0])-.5,float(query[1])-.5),resampling=mode,return_status=True)
                self.assertEqual(float(out.item()),expected)
                self.assertEqual(int(result.status.item()),0)
        x = from_bits(['4028516872b020c5','402856872b020c4a','40285ba5e353f7cf','4028516872b020c5','402856872b020c4b','40285ba5e353f7ce','4028516872b020c4','402856872b020c4a','40285ba5e353f7cf']).reshape(3,3)
        y = from_bits(['4046c5604189374c','4046c5604189374c','4046c5604189374c','4046c4189374bc6b','4046c4189bd8383b','4046c418a43bb40c','4046c2d0e5604189','4046c2d0f627392a','4046c2d106ee30ca']).reshape(3,3)
        r,c = np.indices((40,40),dtype=np.float32)
        source = cp.asarray((r*r+3*c+r*c/4)[None])
        # The query is the actual interior node; registration gives 10*(1+1/2)
        # on each source axis. The asymmetric polynomial image has exact dyadic samples.
        with GeolocationGrid(cp.asarray(x),y,source_shape=(40,40),crs=4326,steps=(10.,10.),convention='center') as grid:
            for mode, expected in ((Resampling.nearest,326.25),(Resampling.bilinear,306.5625)):
                out = cp.empty((1,1,1),dtype=cp.float32)
                result = reproject(source,out,src_geoloc_array=grid,dst_crs=4326,
                    dst_transform=Affine.translation(x[1,1]-.5,y[1,1]-.5),resampling=mode,return_status=True)
                self.assertEqual(float(out.item()),expected)
                self.assertEqual(int(result.status.item()),0)
        print('Public singleton samples: nearfold100/50; exact node326.25/306.5625',flush=True)

    def test_holes_nonfinite_overlap_and_continuum_have_distinct_statuses(self):
        cp=self.cp
        cases = [
            ('hole',np.full((2,2),-999.),np.array([[0.,0.],[1.,1.]]),-999.,1,(.5,.5)),
            ('nonfinite',np.array([[0.,1.],[0.,1.]]),np.array([[0.,0.],[1.,np.nan]]),None,3,(.5,.5)),
            ('overlap',np.array([[0.,1.]]*3),np.array([[0.,0.],[1.,1.],[0.,0.]]),None,3,(.5,.5)),
            ('continuum',np.zeros((2,2)),np.array([[0.,0.],[1.,1.]]),None,3,(0.,.5)),
        ]
        for name,x,y,nodata,expected,query in cases:
            with self.subTest(name=name), GeolocationGrid(x,cp.asarray(y),source_shape=x.shape,crs=4326,x_nodata=nodata) as grid:
                source=cp.arange(x.size,dtype=cp.float32).reshape((1,*x.shape))
                for mode in (Resampling.nearest,Resampling.bilinear):
                    out=cp.full((1,1,1),-33,dtype=cp.float32)
                    result=reproject(source,out,src_geoloc_array=grid,dst_crs=4326,
                        dst_transform=Affine.translation(query[0]-.5,query[1]-.5),resampling=mode,dst_nodata=11,return_status=True)
                    self.assertEqual(int(result.status.item()),expected)
                    self.assertEqual(float(out.item()),11.)
                    self.assertFalse(bool(result.validity.item()))

    def test_prepared_owner_release_tiled_capacity_inflight_and_reuse(self):
        cp=self.cp
        x=np.array([[0.,5.],[0.,5.]],dtype=np.float64)
        y=cp.array([[0.,0.],[4.,4.]],dtype=np.float32)
        refs=weakref.ref(x),weakref.ref(y)
        grid=GeolocationGrid(x,y,source_shape=(4,5),crs=32631,steps=(5.,4.))
        prepared=grid.prepare((2,6,7),np.float32,Affine.translation(.25,.25),destination_crs=32631,
                              maximum_pixels=4,nodata_policy=1,source_nodata=0)
        grid.close();del grid,x,y;gc.collect()
        self.assertTrue(all(ref() is not None for ref in refs))
        values=np.array([[[5+47*b+17*r+3*c for c in range(5)] for r in range(4)] for b in range(2)],dtype=np.float32)
        source=cp.asarray(values)
        status=cp.full((4,),255,dtype=cp.uint8)
        out=cp.full((2,2,2),197,dtype=cp.float32)
        expected,_=image_model(values,7,6,Resampling.nearest,fill=0)
        for origin in ((2,1),(4,3)):
            execution=prepared.enqueue(source,out,status,destination_origin=origin,producer_handoff=True)
            with self.assertRaises(CugeoRasterError) as failure:
                prepared.enqueue(source,out,status,destination_origin=origin,producer_handoff=True)
            self.assertEqual(failure.exception.code,1)
            execution.wait();execution.close()
            np.testing.assert_array_equal(cp.asnumpy(out),expected[:,origin[1]:origin[1]+2,origin[0]:origin[0]+2])
        with self.assertRaises(CugeoRasterError) as failure:
            prepared.enqueue(source,cp.empty((2,2,3),dtype=cp.float32),cp.empty((6,),dtype=cp.uint8),producer_handoff=True)
        self.assertEqual(failure.exception.code,8)
        execution=prepared.enqueue(source,out,status,destination_origin=(2,1),producer_handoff=True)
        prepared.close();del prepared;gc.collect()
        self.assertTrue(all(ref() is not None for ref in refs))
        execution.wait();execution.close();del execution;gc.collect()
        self.assertTrue(all(ref() is None for ref in refs))
        np.testing.assert_array_equal(cp.asnumpy(out),expected[:,1:3,2:4])

    def test_public_preflight_and_hw_tuple_identity(self):
        cp=self.cp
        x=np.array([[0.,1.],[0.,1.]],dtype=np.float64)
        y=np.array([[0.,0.],[1.,1.]],dtype=np.float32)
        source=cp.array([[3,5],[7,11]],dtype=cp.uint16)
        out=cp.full((2,2),197,dtype=cp.uint16)
        with GeolocationGrid(x,y,source_shape=(2,2),crs=4326) as grid:
            base=dict(src_geoloc_array=grid,dst_crs=4326,dst_transform=Affine.identity())
            for extra in (dict(src_transform=Affine.identity()),dict(gcps=[]),dict(rpcs={}),dict(src_crs=3857)):
                with self.subTest(extra=extra),self.assertRaises(ValueError):
                    reproject(source,out,**(base|extra))
                np.testing.assert_array_equal(cp.asnumpy(out),197)
            with self.assertRaises(ValueError):
                reproject(source,out,src_geoloc_array=grid,dst_crs=4326,dst_resolution=1)
            with self.assertRaises(CugeoRasterError) as failure:
                grid.prepare((2,2),np.uint16,Affine.identity(),destination_crs=4326,workspace_budget_bytes=1)
            self.assertEqual(failure.exception.code,8)
            result=reproject(source,out,**base,dst_resolution=object())
            self.assertIs(result[0],out)
            self.assertEqual(result[1],Affine.identity())
            np.testing.assert_array_equal(cp.asnumpy(out),[[3,5],[7,11]])

    def test_caller_owned_cuda_without_cupy_uses_explicit_stream(self):
        from contextlib import ExitStack,closing
        from unittest.mock import patch
        with patch.object(sys,'path',[*sys.path,str(Path(__file__).resolve().parents[1])]):
            from python_tests.test_reproject_cuda_runtime import _CudaArray,_CudaRuntime
        values=np.array([[3,5],[7,11]],dtype=np.uint16)
        with ExitStack() as stack:
            runtime=stack.enter_context(closing(_CudaRuntime()))
            source=stack.enter_context(closing(_CudaArray(runtime,values.shape,values.dtype,source=values)))
            output=stack.enter_context(closing(_CudaArray(runtime,values.shape,values.dtype)))
            grid=stack.enter_context(GeolocationGrid(np.array([[0.,1.],[0.,1.]]),
                np.array([[0.,0.],[1.,1.]]),source_shape=(2,2),crs=4326))
            with patch.dict(sys.modules,{'cupy':None}):
                options=dict(src_geoloc_array=grid,dst_crs=4326,dst_transform=Affine.identity())
                with self.assertRaises(CugeoRasterError) as failure:
                    reproject(source,output,**options)
                self.assertEqual(failure.exception.code,2)
                result=reproject(source,output,**options,stream=runtime.ptr,return_receipt=True)
                self.assertIs(result.data,output)
                np.testing.assert_array_equal(output.get(),values)
        print('Public no-CuPy caller-owned CUDA: four exact values and explicit-stream refusal',flush=True)

    def test_producer_event_orders_borrowed_device_geometry(self):
        cp=self.cp
        observer=os.environ.get("CUGEO_RASTER_GEOLOCATION_ORDER_OBSERVER")
        if not observer:
            raise RuntimeError("registered geolocation ordering observer is required")
        trace=ct.CDLL(observer)
        trace.cugeo_geolocation_trace_configure.argtypes=[ct.c_size_t,ct.c_size_t]
        trace.cugeo_geolocation_trace_configure.restype=None
        trace.cugeo_geolocation_trace_expect_event.argtypes=[ct.c_size_t]
        trace.cugeo_geolocation_trace_expect_event.restype=None
        trace.cugeo_geolocation_trace_wait.argtypes=[ct.c_size_t]
        trace.cugeo_geolocation_trace_wait.restype=ct.c_int
        trace.cugeo_geolocation_trace_produce.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_size_t,ct.c_size_t]
        trace.cugeo_geolocation_trace_produce.restype=ct.c_int
        for name in ('block','entered','forced','observed'):
            function=getattr(trace,'cugeo_geolocation_trace_'+name)
            function.argtypes=[];function.restype=ct.c_uint
        for name in ('release','disable'):
            function=getattr(trace,'cugeo_geolocation_trace_'+name)
            function.argtypes=[];function.restype=None
        producer=cp.cuda.Stream(non_blocking=True)
        consumer=cp.cuda.Stream(non_blocking=True)
        class Produced:
            def __init__(self,value):self.value=value
            @property
            def __cuda_array_interface__(self):
                return self.value.__cuda_array_interface__ | {'stream':producer.ptr}
        with consumer:
            source=cp.array([[[3,5],[7,11]]],dtype=cp.float32)
            out=cp.empty((1,1,1),dtype=cp.float32)
            status=cp.empty((1,),dtype=cp.uint8)
            with producer:
                xgood=cp.array([[0.,2.],[0.,2.]],dtype=cp.float64)
            y=cp.array([[0.,0.],[2.,2.]],dtype=cp.float64)
            # Warm the full inverse/sampler and producer handoff on separate
            # geometry, before the controlled fields' declared production.
            with GeolocationGrid(Produced(xgood),y,source_shape=(2,2),crs=4326,steps=(2.,2.)) as warm:
                prepared=warm.prepare((1,1,1),np.float32,Affine.translation(.5,.5),destination_crs=4326,stream=consumer)
                execution=prepared.enqueue(source,out,status,stream=consumer,producer_handoff=True)
                execution.wait();execution.close();prepared.close()
            x=cp.full((2,2),10.,dtype=cp.float64)
            x[:,1]=12.
            grid=GeolocationGrid(Produced(x),y,source_shape=(2,2),crs=4326,steps=(2.,2.))
            prepared=grid.prepare((1,1,1),np.float32,Affine.translation(.5,.5),destination_crs=4326,stream=consumer)
            consumer.synchronize()
            self.assertEqual(trace.cugeo_geolocation_trace_produce(x.data.ptr,xgood.data.ptr,x.nbytes,producer.ptr),0)
            producer.synchronize()
            x.fill(10.)
            x[:,1]=12.
            consumer.synchronize()
            unrelated=cp.cuda.Event()
            unrelated.record(consumer)
            unrelated.synchronize()
            trace.cugeo_geolocation_trace_configure(producer.ptr,consumer.ptr)
            execution=None
            try:
                if trace.cugeo_geolocation_trace_block()!=0:
                    raise RuntimeError("CUDA producer host-function gate failed")
                deadline=time.monotonic()+10
                while not trace.cugeo_geolocation_trace_entered():
                    if time.monotonic()>deadline:
                        raise RuntimeError("producer gate was not entered")
                    time.sleep(.001)
                self.assertEqual(trace.cugeo_geolocation_trace_produce(x.data.ptr,xgood.data.ptr,x.nbytes,producer.ptr),0)
                from cugeo.raster._ffi.cuda_driver import RecordedCudaEvent
                record=RecordedCudaEvent.__init__
                def capture(event,context,stream,library):
                    record(event,context,stream,library)
                    if stream==producer.ptr:
                        trace.cugeo_geolocation_trace_expect_event(event.ptr.value)
                        self.assertEqual(trace.cugeo_geolocation_trace_wait(unrelated.ptr),0)
                        self.assertEqual(trace.cugeo_geolocation_trace_observed(),0)
                with patch.object(RecordedCudaEvent,'__init__',capture):
                    execution=prepared.enqueue(source,out,status,stream=consumer,producer_handoff=True)
                execution.wait()
                sampled=np.empty((1,),dtype=np.float32)
                observed_status=np.empty((1,),dtype=np.uint8)
                cp.cuda.runtime.memcpyAsync(sampled.ctypes.data,out.data.ptr,4,2,consumer.ptr)
                cp.cuda.runtime.memcpyAsync(observed_status.ctypes.data,status.data.ptr,1,2,consumer.ptr)
                consumer.synchronize()
                self.assertNotEqual(trace.cugeo_geolocation_trace_observed(),0)
                self.assertEqual(trace.cugeo_geolocation_trace_forced(),0)
                self.assertEqual(float(sampled[0]),11.)
                self.assertEqual(int(observed_status[0]),0)
            finally:
                trace.cugeo_geolocation_trace_release()
                producer.synchronize()
                if execution is not None:execution.close()
                prepared.close();grid.close()
                trace.cugeo_geolocation_trace_disable()
        print('Public borrowed-device producer: real event dependency and exact sample11',flush=True)

    def test_endpoint_planning_and_auto_pair_pixels_match_gdal(self):
        cp=self.cp
        root=Path(__file__).parents[1]
        cases=json.loads((root/'tests/data/geolocation_planning/cases.json').read_text())
        selected=[c for c in cases if c['name'].startswith(('near-origin-', 'degree-tiepoints-', 'translated-'))]
        self.assertTrue(selected)
        components=pixels=0
        decode=lambda values:np.array([[struct.unpack('<d',bytes.fromhex(v))[0] for v in row] for row in values])
        for case in selected:
            x,y=decode(case['x']),decode(case['y'])
            expected=case['expected']['suggestion']
            self.assertTrue(expected and expected['usable'])
            target=Affine.from_gdal(*(struct.unpack('<d',bytes.fromhex(v))[0] for v in expected['transform']))
            with GeolocationGrid(cp.asarray(x),y,source_shape=case['source_shape'],crs=case['crs'],
                    offsets=case['offsets'],steps=case['steps'],convention='center' if case['center'] else 'corner',
                    separable=case['separable']) as grid:
                (transform,w,h),receipt=grid.suggested_output(case.get('target_crs',case['crs']),return_receipt=True)
                self.assertEqual((w,h),(expected['width'],expected['height']))
                self.assertTrue(all(math.isfinite(v) for v in transform))
                np.testing.assert_allclose(tuple(transform),tuple(target),rtol=1e-12,atol=1e-9)
                self.assertGreater(receipt['host_coordinate_rows'],0)
                components+=6
            if 'image' not in case:
                continue
            dx,dy=cp.asarray(x),cp.asarray(y)
            source=cp.asarray(np.array(case['image'],dtype=np.float32))
            pair=(dx,dy)
            with GeolocationGrid.from_pair(dx,dy,source_shape=case['source_shape'],crs=case['crs']) as grid:
                for form in (pair,grid):
                    result=reproject(source,src_crs=case['crs'],dst_crs=case['crs'],src_geoloc_array=form,
                                     resampling=Resampling.nearest,dst_nodata=233,return_status=True,return_receipt=True)
                    self.assertEqual(result.data.shape,(len(case['image']),expected['height'],expected['width']))
                    np.testing.assert_allclose(tuple(result.transform),tuple(target),rtol=1e-12,atol=1e-9)
                    observed=cp.asnumpy(result.data)
                    np.testing.assert_array_equal(observed,np.array(case['expected']['image_pixels'],dtype=np.float32))
                    np.testing.assert_array_equal(cp.asnumpy(result.status),case['expected']['image_status'])
                    pixels+=observed.size
        self.assertGreater(components,0)
        self.assertGreater(pixels,0)
        print(f'Public endpoint planning: {components} independent grid components, {pixels} GDAL nearest image values',flush=True)

    def test_automatic_planning_and_allocation_retain_reference_grid(self):
        cp=self.cp
        data=json.loads((Path(__file__).parents[1]/'tests/data/geolocation_planning/cases.json').read_text())
        case=next(case for case in data if case['name']=='dense-13x7')
        # These nodes are the independently specified 13x7 plane, not an inverse
        # roundtrip. The generated GDAL output retains its unequal border steps.
        rr,cc=np.indices((7,13),dtype=np.float64)
        x=500000+20*cc
        y=70-10*rr
        expected=case['expected']['suggestion']
        transform=Affine.from_gdal(*(struct.unpack('<d',bytes.fromhex(v))[0] for v in expected['transform']))
        values=np.array([5+17*r+3*c for r in range(7) for c in range(13)],dtype=np.float32).reshape(1,7,13)
        with GeolocationGrid(cp.asarray(x),y.astype(np.float32),source_shape=(7,13),crs=32631) as grid:
            actual=calculate_default_transform(None,32631,13,7,src_geoloc_array=grid)
            self.assertEqual(actual[1:],(14,4))
            np.testing.assert_allclose(tuple(actual[0]),tuple(transform),rtol=0,atol=1e-10)
            for mode in (Resampling.nearest,Resampling.bilinear):
                result=reproject(cp.asarray(values if mode==Resampling.nearest else values[0]),src_geoloc_array=grid,dst_crs=32631,resampling=mode,return_receipt=True,return_status=True)
                self.assertEqual(result.data.shape,(1,4,14))
                np.testing.assert_allclose(tuple(result.transform),tuple(transform),rtol=0,atol=1e-10)
                facts=result.receipt.geometry_planning
                self.assertGreater(facts['forward_rows'],0)
                self.assertGreater(facts['inverse_rows'],0)
                self.assertGreater(facts['host_coordinate_calls'],0)
                self.assertGreater(result.receipt.host_to_device_transfer_bytes,facts['host_to_device_bytes'])
                pixels=cp.asnumpy(result.data)
                reference_python=os.environ.get("CUGEO_GDAL_REFERENCE_PYTHON")
                if not reference_python:
                    raise RuntimeError("pinned GDAL3.8.4 reference interpreter is required")
                root=Path(__file__).parents[1]
                requests=[]
                for row in range(4):
                    for col in range(14):
                        wx,wy=transform*(col+.5,row+.5)
                        requests.append(dict(dtype="F32",shape=[7,13,1],pixels=values.reshape(-1).tolist(),
                            source_transform=[500000,20,0,70,0,-10],source_crs="EPSG:32631",
                            destination_shape=[1,1],destination_transform=[wx-10,20,0,wy+5,0,-10],destination_crs="EPSG:32631",
                            interpolation="Nearest" if mode==Resampling.nearest else "Bilinear"))
                # The shared sampler evaluates point footprints. Equal source
                # and target pixel sizes prevent GDAL warp's additional coarse
                # downsampling filter from changing this independent oracle.
                reference=subprocess.run(["uv","run","--project",str(root),"--offline","--no-sync",reference_python,str(root/"tests/geolocation_cuda_reference.py")],
                    input=json.dumps(requests),text=True,capture_output=True,cwd=root,check=True)
                answers=json.loads(reference.stdout)
                self.assertEqual(len(answers),56)
                self.assertTrue(all(len(answer["pixels"])==1 for answer in answers))
                np.testing.assert_allclose(pixels,np.array([answer["pixels"][0] for answer in answers],dtype=np.float32).reshape(pixels.shape),rtol=0,atol=2e-5)
                model=np.empty_like(pixels)
                for row in range(4):
                    for col in range(14):
                        wx,wy=transform*(col+.5,row+.5)
                        sx,sy=(wx-500000)/20,(70-wy)/10
                        if mode==Resampling.nearest:
                            model[0,row,col]=values[0,int(sy//1),int(sx//1)]
                        else:
                            # A linear image remains linear away from clamped
                            # physical edges; compute finite contributors there.
                            x0,y0=int((sx-.5)//1),int((sy-.5)//1)
                            dx,dy=sx-.5-x0,sy-.5-y0
                            terms=[(values[0,y,x],wx*wy) for x,wx in ((x0,1-dx),(x0+1,dx)) for y,wy in ((y0,1-dy),(y0+1,dy)) if 0<=x<13 and 0<=y<7 and wx*wy!=0]
                            model[0,row,col]=sum(v*w for v,w in terms)/sum(w for _,w in terms)
                np.testing.assert_allclose(pixels,model,rtol=0,atol=2e-5)
                np.testing.assert_array_equal(cp.asnumpy(result.status),np.zeros((4,14),dtype=np.uint8))
        print('Public automatic planning: 14x4 GDAL grid,112 independently modeled image values',flush=True)



@unittest.skipUnless(os.environ.get("CUGEO_RASTER_RUN_GEOLOCATION_GPU") == "1", "SKIP on-demand planning resource checks")
class GeolocationPlanningScale(_CudaFixture,unittest.TestCase):
    def test_multiwave_planning_reserves_parallel_arithmetic(self):
        cp=self.cp
        observer=os.environ.get('CUGEO_RASTER_GEOLOCATION_ORDER_OBSERVER')
        if not observer:
            raise RuntimeError('registered geolocation ordering observer is required')
        trace=ct.CDLL(observer)
        trace.cugeo_geolocation_trace_seed_begin.argtypes=[ct.c_size_t]
        trace.cugeo_geolocation_trace_seed_begin.restype=ct.c_int
        trace.cugeo_geolocation_trace_seed_end.argtypes=[]
        trace.cugeo_geolocation_trace_seed_end.restype=None
        for name in ('entered','later','forced'):
            function=getattr(trace,'cugeo_geolocation_trace_seed_'+name)
            function.argtypes=[];function.restype=ct.c_uint
        root=Path(__file__).parents[1]
        reference=os.environ.get('CUGEO_RASTER_RASTERIO_PYTHON')
        if not reference:
            raise RuntimeError('pinned planning reference interpreter is required')
        comparisons=0
        for height,width in ((16,16),(12,32)):
            j,i=np.indices((height,width),dtype=np.float64)
            x,y=500000+20*i+i*j/32,70-10*j+i*j/64
            answer=subprocess.run(['uv','run','--project',str(root),'--offline','--no-sync',reference,
                                   str(root/'scripts/generate_geolocation_planning.py'),'--scale',str(height),str(width)],
                                  check=True,text=True,capture_output=True)
            expected=json.loads(answer.stdout)
            import hashlib
            self.assertEqual(hashlib.sha256(x.tobytes()+y.tobytes()).hexdigest(),expected['node_sha256'])
            target=expected['suggestion']
            self.assertTrue(target and target['usable'])
            transform=Affine.from_gdal(*(struct.unpack('<d',bytes.fromhex(v))[0] for v in target['transform']))
            dx,dy=cp.asarray(x),cp.asarray(y)
            with GeolocationGrid.from_pair(dx,dy,source_shape=(height,width),crs=32631) as grid:
                (at,aw,ah),automatic=grid.suggested_output(32631,return_receipt=True)
                self.assertEqual((aw,ah),(target['width'],target['height']))
                np.testing.assert_allclose(tuple(at),tuple(transform),rtol=1e-12,atol=1e-9)
                self.assertGreater(automatic['workers'],1)
                per_worker=(automatic['workspace_bytes']+automatic['workers']-1)//automatic['workers']
                construction=automatic['peak_allocated_bytes']-automatic['allocated_bytes']
                self.assertGreater(construction,0)
                budget=(automatic['allocated_bytes']-automatic['workspace_bytes']+
                        2*per_worker+construction//2)
                # Bounded seed waves share one stream batch: a held replay is
                # released by later submission, never by a host feedback wait.
                self.assertEqual(trace.cugeo_geolocation_trace_seed_begin(cp.cuda.get_current_stream().ptr),0)
                try:
                    (observed,w,h),receipt=grid.suggested_output(32631,workspace_budget_bytes=budget,return_receipt=True)
                    self.assertTrue(trace.cugeo_geolocation_trace_seed_entered())
                    self.assertTrue(trace.cugeo_geolocation_trace_seed_later())
                    self.assertFalse(trace.cugeo_geolocation_trace_seed_forced())
                finally:
                    trace.cugeo_geolocation_trace_seed_end()
            self.assertEqual((w,h),(target['width'],target['height']))
            np.testing.assert_allclose(tuple(observed),tuple(transform),rtol=1e-12,atol=1e-9)
            for shape,shift in (((h,w),.5),((h+1,w+1),0.)):
                rows,columns=np.indices(shape,dtype=np.float64)
                expected_world=np.array(transform*(columns+shift,rows+shift))
                actual_world=np.array(observed*(columns+shift,rows+shift))
                self.assertTrue(np.isfinite(actual_world).all())
                np.testing.assert_allclose(actual_world,expected_world,rtol=1e-12,atol=1e-9)
                comparisons+=actual_world.size
            # The resource contract retains parallel arithmetic when multiple
            # worker arenas and the minimum ordered sample wave fit the budget.
            print('Public multi-wave planning:',height,width,'budget',budget,json.dumps(receipt),flush=True)
            self.assertGreater(receipt['seed_sort_calls'],1)
            self.assertGreater(receipt['workers'],1)
            self.assertLessEqual(receipt['peak_allocated_bytes']-receipt['retained_coordinate_bytes'],budget)
            np.testing.assert_array_equal(cp.asnumpy(dx),x)
            np.testing.assert_array_equal(cp.asnumpy(dy),y)
            comparisons+=6
        self.assertGreater(comparisons,0)
        print(f'Public multi-wave planning: {comparisons} independent grid components',flush=True)

    def test_automatic_and_bounded_public_plans_match_gdal(self):
        cp=self.cp
        root=Path(__file__).parents[1]
        reference=os.environ.get('CUGEO_RASTER_RASTERIO_PYTHON')
        if not reference:
            raise RuntimeError('pinned planning reference interpreter is required')
        components=0
        for size in (384,512):
            j,i=np.indices((size,size),dtype=np.float64)
            x,y=500000+20*i+i*j/32,70-10*j+i*j/64
            answer=subprocess.run(['uv','run','--project',str(root),'--offline','--no-sync',reference,
                                   str(root/'scripts/generate_geolocation_planning.py'),'--scale',str(size),str(size)],
                                  check=True,text=True,capture_output=True)
            expected=json.loads(answer.stdout)
            import hashlib
            self.assertEqual(hashlib.sha256(x.tobytes()+y.tobytes()).hexdigest(),expected['node_sha256'])
            self.assertTrue(expected['forward'])
            target=expected['suggestion']
            transform=Affine.from_gdal(*(struct.unpack('<d',bytes.fromhex(v))[0] for v in target['transform']))
            dx,dy=cp.asarray(x),cp.asarray(y)
            with GeolocationGrid.from_pair(dx,dy,source_shape=(size,size),crs=32631) as grid:
                for budget in (0,8<<30):
                    (observed,w,h),receipt=grid.suggested_output(32631,workspace_budget_bytes=budget,return_receipt=True)
                    self.assertEqual((w,h),(target['width'],target['height']))
                    np.testing.assert_allclose(tuple(observed),tuple(transform),rtol=1e-12,atol=1e-9)
                    self.assertGreater(receipt['host_coordinate_rows'],0)
                    self.assertGreaterEqual(receipt['peak_allocated_bytes'],receipt['allocated_bytes'])
                    self.assertGreaterEqual(receipt['seed_construction_peak_bytes'],receipt['seed_bytes'])
                    if receipt['seed_bytes']:
                        self.assertGreater(receipt['seed_sort_calls'],0)
                        self.assertGreater(receipt['seed_wave_samples'],0)
                    if budget:
                        self.assertLessEqual(receipt['peak_allocated_bytes']-receipt['retained_coordinate_bytes'],budget)
                    components+=6
                with self.assertRaises(CugeoRasterError) as error:
                    grid.suggested_output(32631,workspace_budget_bytes=1)
                self.assertEqual(error.exception.code,8)
            np.testing.assert_array_equal(cp.asnumpy(dx),x)
            np.testing.assert_array_equal(cp.asnumpy(dy),y)
        self.assertGreater(components,0)
        print(f'Public planning resources: {components} independent grid components; auto, explicit budget and refusal',flush=True)

if __name__=='__main__':
    unittest.main()
