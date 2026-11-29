# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Merge-tier public specialist checks against independent generated expectations."""
import ctypes as ct
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest

import numpy as np

from cugeo.raster.lowlevel import RpcModel, RpcUncertaintyStatus, RpcUncertaintyCause
from cugeo.raster.errors import CugeoRasterError, UnsupportedError
from cugeo.raster._ffi.library import _lib
from cugeo.raster._ffi.errors import error_record
from cugeo.raster._ffi.structures import _RpcUncertaintyOptions


def load_data():
    root=Path(__file__).resolve().parents[1]
    path=Path(os.environ.get('CUGEO_RASTER_RPC_UNCERTAINTY_FIXTURE',root/'tests/data/rpc_uncertainty.json'))
    document=json.loads(path.read_text());data=document['payload']
    raw=json.dumps(data,sort_keys=True,separators=(',',':')).encode()
    if hashlib.sha256(raw).hexdigest()!=document['payload_sha256']:raise AssertionError('uncertainty oracle payload hash mismatch')
    if hashlib.sha256((root/'scripts/generate_rpc_uncertainty.py').read_bytes()).hexdigest()!=document['generator_sha256']:raise AssertionError('uncertainty oracle generator differs')
    if hashlib.sha256((root/'scripts/rpc_uncertainty_equations.py').read_bytes()).hexdigest()!=document['equations_sha256']:raise AssertionError('uncertainty oracle equations differ')
    if not data['cases'] or not data['reference_controls'] or not data['ce90_controls']:raise AssertionError('empty independent uncertainty selection')
    return data


def options(data,case=None):
    return dict(frame_anchor=(case or {}).get('frame_anchor',data['frame_anchor']),observation_epoch=data['observation_epoch'],step_metres=data['step_metres'])


def compare_input_covariance(test,actual,case,data):
    bounds=np.array(case['propagation_envelope']['covariance'])
    expected=np.array(case['expected'][26:35]);tol=data['tolerance']
    arithmetic=tol['covariance_atol']+tol['covariance_rtol']*np.abs(expected)
    test.assertTrue(np.all(np.isfinite(actual)) and np.all(actual>=bounds[:,0]-arithmetic) and np.all(actual<=bounds[:,1]+arithmetic),case['name']+' input-based covariance enclosure')
    test.assertEqual(actual[8],case['noise'][40],case['name']+' Up constraint variance')


def compare(test,result,case,data,row=0,propagated=None):
    actual=result.values[row];status=result.statuses[row]
    test.assertEqual(status.tolist(),case['statuses'],case['name'])
    if status[0]!=0:return
    expected=np.array(case['expected']);tol=data['tolerance']
    np.testing.assert_allclose(actual[:2],expected[:2],rtol=0,atol=tol['pixels_atol'],err_msg=case['name'])
    correction=case['correction']
    row_scale=np.array([abs(correction[4])+abs(correction[5]),abs(correction[1])+abs(correction[2])])
    partial_atol=tol['partials_atol']*np.tile(np.repeat(row_scale,3),2)
    for i in range(4):
        start=2+3*i
        np.testing.assert_allclose(actual[start:start+3],expected[start:start+3],rtol=tol['partials_rtol'],atol=tol['partials_atol']*row_scale[i%2],err_msg=case['name'])
    np.testing.assert_allclose(actual[14:26],expected[14:26],rtol=0,atol=tol['pixels_atol'],err_msg=case['name'])
    constants=[14,15,16,17,20,23,24,25]
    np.testing.assert_array_equal(actual[constants],expected[constants],err_msg=case['name'])
    tangent=np.array(case['analytic_partials'])
    stencil_error=np.abs(expected[2:14]-tangent)
    test.assertTrue(np.all(np.abs(actual[2:14]-tangent)<=stencil_error+partial_atol+tol['partials_rtol']*np.abs(expected[2:14])),case['name']+' analytic tangent plus independent stencil error')
    if status[1]==0:
        if propagated is None:
            from scripts.rpc_uncertainty_equations import covariance_matrix
            matrix=covariance_matrix(list(map(Fraction,actual[8:14])),
                list(map(Fraction,actual[14:26])),list(map(Fraction,case['noise'])))
            propagated=None if matrix is None else [float(value) for row in matrix for value in row]
        test.assertIsNotNone(propagated,case['name']+' nonsingular reported linearization')
        compare_input_covariance(test,actual[26:35],case,data)
        target=np.array(propagated)
        np.testing.assert_allclose(actual[26:35],target[:9],rtol=tol['covariance_rtol'],atol=tol['covariance_atol'],err_msg=case['name'])
        np.testing.assert_allclose(actual[35:37],expected[35:37],rtol=tol['summary_rtol'],atol=tol['summary_atol'],err_msg=case['name']+' input-based confidence summaries')
        if len(target)>9:np.testing.assert_allclose(actual[35:37],target[9:],rtol=tol['summary_rtol'],atol=tol['summary_atol'],err_msg=case['name']+' conditional confidence summaries')


class RpcUncertaintyHost(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.data=load_data()

    def test_masked_device_points_are_capability_refusals(self):
        class Field:
            def __init__(self, **metadata):
                self.__cuda_array_interface__ = dict(
                    shape=(1, 3), typestr="<f8", data=(4096, False),
                    version=3, stream=None, **metadata)

        boolean_mask = Field()
        boolean_mask.__cuda_array_interface__.update(typestr="|b1", data=(8192, True))
        with RpcModel(self.data['values']) as owner:
            for mask in (False, {}, boolean_mask):
                with self.subTest(mask=type(mask).__name__):
                    with self.assertRaises(UnsupportedError) as caught:
                        owner.uncertainty(Field(mask=mask), stream=0, **options(self.data))
                    self.assertIs(type(caught.exception), UnsupportedError)

    def test_device_array_mask_admission_preserves_descriptors(self):
        from cugeo.raster._rpc_uncertainty import _array
        class Field:
            pass

        fields = (((1, 3), "float64", False), ((1, 41), "float64", False),
                  ((1,), "uint8", False), ((1, 37), "float64", True),
                  ((1, 3), "uint32", True))
        for shape, dtype, writable in fields:
            field = Field()
            descriptor = dict(shape=shape, typestr=np.dtype(dtype).str,
                              data=(4096, False), version=3, stream=None)
            boolean_mask = Field()
            boolean_mask.__cuda_array_interface__ = dict(
                shape=shape, typestr="|b1", data=(8192, True), version=3)
            for mask in (False, {}, boolean_mask):
                field.__cuda_array_interface__ = dict(descriptor, mask=mask)
                with self.subTest(shape=shape, dtype=dtype, mask=type(mask).__name__):
                    with self.assertRaises(UnsupportedError) as caught:
                        _array(field, shape, dtype, True, writable)
                    self.assertIs(type(caught.exception), UnsupportedError)
            for metadata in ({}, {"mask": None}):
                field.__cuda_array_interface__ = dict(descriptor, **metadata)
                pointer, interface = _array(field, shape, dtype, True, writable)
                self.assertEqual(pointer, 4096)
                self.assertIs(interface, field.__cuda_array_interface__)
            field.__cuda_array_interface__ = dict(descriptor, version=1)
            with self.assertRaises(TypeError):
                _array(field, shape, dtype, True, writable)

    def test_input_and_conditional_oracles_reject_corruption(self):
        tolerance=self.data['tolerance'];controls=0
        for case in self.data['cases']:
            if case['statuses']!=[0,0,0]:continue
            expected=np.array(case['expected'])
            result=SimpleNamespace(values=expected[None,:].copy(),statuses=np.array([case['statuses']]))
            compare(self,result,case,self.data)
            bounds=np.array(case['propagation_envelope']['covariance'])
            arithmetic=tolerance['covariance_atol']+tolerance['covariance_rtol']*np.abs(expected[26:35])
            for field in range(9):
                changed=expected[26+field]+16*arithmetic[field]
                if changed>=bounds[field,1]:continue
                result.values[0,26+field]=changed
                compare_input_covariance(self,result.values[0,26:35],case,self.data)
                with self.assertRaises(AssertionError):compare(self,result,case,self.data)
                result.values[0,26+field]=expected[26+field]
                controls+=1
            outside=expected[26:35].copy()
            outside[0]=bounds[0,1]+16*arithmetic[0]
            with self.assertRaises(AssertionError):compare_input_covariance(self,outside,case,self.data)
        self.assertGreater(controls,0,'no conditional corruption inside the independent input enclosure')

    def test_all_independent_payloads_and_supplied_identity(self):
        for case in self.data['cases']:
            for supplied in (False,True):
                with self.subTest(case=case['name'],point=case['point'],supplied=supplied), RpcModel(case.get('values',self.data['values']),correction=case['correction']) as owner:
                    out=np.full((1,37),-99.) if supplied else None
                    statuses=np.full((1,3),99,dtype=np.uint32) if supplied else None
                    result=owner.uncertainty(np.array([case['ecef']]),np.array([case['noise']]),np.array([case['known']],dtype=np.uint8),out=out,statuses=statuses,**options(self.data,case))
                    self.assertTrue(result.query());self.assertIs(result.wait(),result)
                    if supplied:self.assertIs(result.values,out);self.assertIs(result.statuses,statuses)
                    compare(self,result,case,self.data)
                    self.assertEqual(result.sensor_partials.shape,(1,2,6))
                    self.assertEqual(result.ground_partials_ecef.shape,(1,2,3))
                    self.assertEqual(result.ground_partials_enu.shape,(1,2,3))
                    self.assertEqual(result.covariance_enu.shape,(1,3,3))

    def test_mixed_batches_empty_and_owner_close(self):
        cases=self.data['cases'][:10]
        owner=RpcModel(self.data['values'],correction=cases[0]['correction'])
        try:
            result=owner.uncertainty(np.array([x['ecef'] for x in cases]),np.array([x['noise'] for x in cases]),np.array([x['known'] for x in cases],dtype=np.uint8),**options(self.data))
            empty=owner.uncertainty(np.empty((0,3)),**options(self.data))
            self.assertEqual(empty.values.shape,(0,37));self.assertEqual(empty.statuses.shape,(0,3))
        finally:owner.close()
        for i,case in enumerate(cases):compare(self,result,case,self.data,i)

    def test_unknown_zero_nonfinite_and_geometry_statuses(self):
        case=self.data['cases'][0]
        with RpcModel(self.data['values'],correction=case['correction']) as owner:
            p=np.array([case['ecef']])
            unknown=owner.uncertainty(p,**options(self.data))
            declared=np.full(1,7,dtype=np.uint8)
            missing=owner.uncertainty(p,known=declared,**options(self.data))
            zero=owner.uncertainty(p,np.zeros((1,41)),**options(self.data))
            np.testing.assert_array_equal(unknown.statuses,[[0,RpcUncertaintyStatus.UNKNOWN,RpcUncertaintyCause.MISSING_UNCERTAINTY]])
            np.testing.assert_array_equal(missing.statuses,unknown.statuses)
            np.testing.assert_array_equal(declared,[7])
            with self.assertRaises(ValueError):owner.uncertainty(p,known=np.zeros(2,dtype=np.uint8),**options(self.data))
            np.testing.assert_array_equal(zero.statuses,[[0,0,0]])
            np.testing.assert_array_equal(zero.values[:,26:],0)
            q=np.array([case['noise']]);q[0,0]=np.nan
            invalid=owner.uncertainty(p,q,**options(self.data))
            np.testing.assert_array_equal(invalid.statuses,[[0,2,6]])
            points=np.array([case['ecef'],[np.nan,0,0],[0,0,6378137],[1,1,1]],dtype=np.float64)
            result=owner.uncertainty(points,np.tile(case['noise'],(4,1)),**options(self.data))
            np.testing.assert_array_equal(result.statuses,[[0,0,0],[7,7,5],[3,3,7],[5,5,4]])

    def test_preflight_layout_capacity_and_options(self):
        case=self.data['cases'][0];p=np.array([case['ecef']]);q=np.array([case['noise']])
        with RpcModel(self.data['values']) as owner:
            out=np.full((1,37),123.);status=np.full((1,3),77,dtype=np.uint32)
            for key,value in [('step_metres',0.),('observation_epoch',np.nan),('frame_anchor',(0,91,0))]:
                request=options(self.data);request[key]=value
                with self.subTest(key=key),self.assertRaises(CugeoRasterError):owner.uncertainty(p,q,out=out,statuses=status,**request)
                np.testing.assert_array_equal(out,123.);np.testing.assert_array_equal(status,77)
            with self.assertRaises(UnsupportedError):owner.uncertainty(np.zeros((1,6))[:,::2],q,**options(self.data))
            with self.assertRaises(ValueError):owner.uncertainty(p.astype('float32'),q,**options(self.data))
            request=_RpcUncertaintyOptions(ct.sizeof(_RpcUncertaintyOptions),0,(ct.c_double*3)(*self.data['frame_anchor']),2026.,.125)
            known=np.full(1,7,dtype=np.uint8);error=error_record()
            pointer=lambda a,t:a.ctypes.data_as(ct.POINTER(t))
            code=_lib().cugeo_raster_sensor_model_uncertainty_host(owner._model,ct.byref(request),1,pointer(p,ct.c_double),pointer(q,ct.c_double),pointer(known,ct.c_uint8),pointer(out,ct.c_double),36,pointer(status,ct.c_uint32),3,ct.byref(error))
            self.assertEqual(code,3)
            np.testing.assert_array_equal(out,123.);np.testing.assert_array_equal(status,77)

    def test_no_runtime_reference_or_python_solver(self):
        code='''
import builtins, numpy as np
original=builtins.__import__
def guarded(name,*args,**kwargs):
    if name.split('.')[0] in ('scipy','rpc_model','rasterio','osgeo','pyproj'): raise ImportError('reference runtime forbidden')
    return original(name,*args,**kwargs)
builtins.__import__=guarded
from cugeo.raster.lowlevel import RpcModel
def forbidden(*args,**kwargs): raise AssertionError('Python solver called')
np.linalg.inv=np.linalg.solve=np.linalg.eig=np.linalg.eigh=forbidden
v=[0.]*92;v[7:12]=[1.]*5;v[14]=v[32]=v[53]=v[72]=1.
with RpcModel(v) as model:
    result=model.uncertainty(np.array([[6378137.,0.,0.]]),np.zeros((1,41)),frame_anchor=(0,0,0),observation_epoch=2026.,step_metres=.125)
    assert result.statuses.tolist()==[[0,0,0]]
'''
        completed=subprocess.run([sys.executable,'-c',code],capture_output=True,text=True)
        self.assertEqual(completed.returncode,0,completed.stdout+completed.stderr)


if __name__=='__main__':unittest.main()
