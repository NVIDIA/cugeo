# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""On-demand real-device specialist payload, stream and ownership qualification."""
import ctypes as ct
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
import unittest
import weakref
from unittest import mock

import numpy as np

if os.environ.get('CUGEO_RASTER_RPC_UNCERTAINTY_CUDA')=='1':
    import cupy as cp
else:
    cp=None

from cugeo.raster.lowlevel import RpcModel
from cugeo.raster.errors import CugeoRasterError, ResourceLimitError, UnsupportedError
from python_tests.test_rpc_uncertainty import load_data, options, compare, compare_input_covariance

_measurements={}
_lifetime={}

def compare_cuda(test,result,case,data,row=0):
    from scripts.rpc_uncertainty_equations import covariance
    propagated=covariance(result.values[row,:26],case['noise']) if case['statuses'][1]==0 else None
    compare(test,result,case,data,row,propagated=propagated)
    if propagated is not None:
        actual=result.values[row];expected=np.array(case['expected']);tol=data['tolerance']
        difference=actual[26:35]-expected[26:35]
        bounds=np.array(case['propagation_envelope']['covariance'])
        radius=np.where(difference>=0,bounds[:,1]-expected[26:35],expected[26:35]-bounds[:,0])+tol['covariance_atol']+tol['covariance_rtol']*np.abs(expected[26:35])
        scale=np.max(np.abs(expected[26:35]))
        norm=np.max(np.sum(np.abs((difference/scale).reshape(3,3)),axis=1)) if scale else 0.
        reference_norm=np.max(np.sum(np.abs((expected[26:35]/scale).reshape(3,3)),axis=1)) if scale else 1.
        metrics=dict(covariance_max_absolute_error=float(np.max(np.abs(difference))),covariance_relative_infinity_error=float(norm/reference_norm),input_enclosure_fraction=float(np.max(np.abs(difference)/radius)),le90_absolute_error=float(abs(actual[35]-expected[35])),ce90_absolute_error=float(abs(actual[36]-expected[36])))
        key=json.dumps([case['name'],case['point'],case['correction']])
        record=_measurements.setdefault(key,dict(case=case['name'],point=case['point'],correction=case['correction'],comparisons=0,**{k:0. for k in metrics}))
        record['comparisons']+=1
        for name,value in metrics.items():record[name]=max(record[name],value)


class Produced:
    def __init__(self,array,stream):self.array,self.stream=array,stream
    @property
    def __cuda_array_interface__(self):
        interface=dict(self.array.__cuda_array_interface__)
        interface['stream']=self.stream.ptr if self.stream.ptr else 1
        return interface


@unittest.skipUnless(os.environ.get('CUGEO_RASTER_RPC_UNCERTAINTY_CUDA')=='1','on-demand RPC uncertainty CUDA')
class RpcUncertaintyCuda(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=load_data()
        properties=cp.cuda.runtime.getDeviceProperties(cp.cuda.runtime.getDevice())
        print('RPC uncertainty device',properties['name'],'compute',properties['major'],properties['minor'],
              'runtime',cp.cuda.runtime.runtimeGetVersion(),'driver',cp.cuda.runtime.driverGetVersion())

    @classmethod
    def tearDownClass(cls):
        if directory:=os.environ.get('CUGEO_RASTER_UNCERTAINTY_EVIDENCE_DIR'):
            Path(directory,'measurements.json').write_text(json.dumps(list(_measurements.values()),indent=2)+'\n')
            Path(directory,'lifetime.json').write_text(json.dumps(_lifetime,indent=2)+'\n')
        print('RPC uncertainty lifetime',json.dumps(_lifetime),flush=True)
        if os.environ.get('CUGEO_RASTER_UNCERTAINTY_SANITIZER')!='1':
            for record in _lifetime.values():
                if record['pending_state']!='demonstrated':
                    raise AssertionError('causal pending-state qualification incomplete; permitted blocking submission released by guard')

    def test_complete_independent_payloads_streams_and_caller_outputs(self):
        for argument in (None,0,1,2,cp.cuda.Stream(non_blocking=True)):
            current=cp.cuda.Stream(non_blocking=True)
            with current:
                for case in self.data['cases']:
                    producer=cp.cuda.Stream(non_blocking=True)
                    with producer:
                        p=cp.asarray([case['ecef']],dtype=cp.float64)
                        q=cp.asarray([case['noise']],dtype=cp.float64)
                        known=cp.full(1,case['known'],dtype=cp.uint8)
                        p=p.copy();q=q.copy();known=known.copy()
                    with self.subTest(case=case['name'],stream=str(argument)),RpcModel(case.get('values',self.data['values']),correction=case['correction']) as owner:
                        for supplied in (False,True):
                            out=cp.full(39,-123.,dtype=cp.float64) if supplied else None
                            status=cp.full(5,77,dtype=cp.uint32) if supplied else None
                            values=out[1:38].reshape(1,37) if supplied else None
                            statuses=status[1:4].reshape(1,3) if supplied else None
                            result=owner.uncertainty(Produced(p,producer),Produced(q,producer),Produced(known,producer),out=values,statuses=statuses,stream=argument,**options(self.data,case))
                            result.wait()
                            if supplied:
                                self.assertIs(result.values,values);self.assertIs(result.statuses,statuses)
                                np.testing.assert_array_equal(out.get()[[0,38]],-123.)
                                np.testing.assert_array_equal(status.get()[[0,4]],77)
                            observed=SimpleNamespace(values=result.values.get(),statuses=result.statuses.get())
                            compare_cuda(self,observed,case,self.data)

    def test_input_and_conditional_oracles_reject_causal_mutations(self):
        from scripts.rpc_uncertainty_equations import covariance
        tolerance=self.data['tolerance'];control=None
        for case in self.data['cases']:
            if case['statuses']!=[0,0,0]:continue
            with RpcModel(case.get('values',self.data['values']),correction=case['correction']) as owner:
                result=owner.uncertainty(cp.asarray([case['ecef']],dtype=cp.float64),cp.asarray([case['noise']],dtype=cp.float64),**options(self.data,case));result.wait()
                observed=SimpleNamespace(values=result.values.get(),statuses=result.statuses.get())
            compare_cuda(self,observed,case,self.data)
            for field in range(8,14):
                row=(field-8)//3;slopes=case['correction'][4:6] if row==0 else case['correction'][1:3]
                error=tolerance['partials_atol']*sum(map(abs,slopes))+tolerance['partials_rtol']*abs(case['expected'][field])
                for sign in (-1,1):
                    changed=observed.values.copy()
                    changed[0,field]=case['expected'][field]+sign*.875*error
                    propagated=np.array(covariance(changed[0,:26],case['noise']))
                    budget=tolerance['covariance_atol']+tolerance['covariance_rtol']*np.abs(observed.values[0,26:35])
                    if np.any(np.abs(propagated[:9]-observed.values[0,26:35])>8*budget):
                        control=(case,observed,changed,propagated,field,error);break
                if control is not None:break
            if control is not None:break
        self.assertIsNotNone(control,'no derivative perturbation exercised covariance amplification')
        case,observed,changed,propagated,field,error=control
        self.assertLess(abs(changed[0,field]-case['expected'][field]),error)
        with self.assertRaises(AssertionError):
            compare(self,SimpleNamespace(values=changed,statuses=observed.statuses),case,self.data,propagated=propagated)
        wrong=observed.values[0,26:35].copy()
        upper=case['propagation_envelope']['covariance'][0][1]
        arithmetic=tolerance['covariance_atol']+tolerance['covariance_rtol']*abs(case['expected'][26])
        wrong[0]=upper+16*arithmetic
        with self.assertRaises(AssertionError):compare_input_covariance(self,wrong,case,self.data)

    def test_mixed_empty_and_early_sensor_close(self):
        cases=[case for case in self.data['cases'] if 'values' not in case and case['correction']==self.data['cases'][0]['correction']]
        cases=cases*3+cases[:5];stream=cp.cuda.Stream(non_blocking=True)
        with stream:
            p=cp.asarray([x['ecef'] for x in cases],dtype=cp.float64)
            q=cp.asarray([x['noise'] for x in cases],dtype=cp.float64)
            known=cp.asarray([x['known'] for x in cases],dtype=cp.uint8)
            owner=RpcModel(self.data['values'],correction=cases[0]['correction'])
            result=owner.uncertainty(p,q,known,stream=stream,**options(self.data))
            tiled_values=cp.empty((len(cases),37),dtype=cp.float64)
            tiled_statuses=cp.empty((len(cases),3),dtype=cp.uint32)
            tiles=[]
            for start in range(0,len(cases),17):
                end=min(start+17,len(cases))
                tiles.append(owner.uncertainty(p[start:end],q[start:end],known[start:end],out=tiled_values[start:end],statuses=tiled_statuses[start:end],stream=stream,**options(self.data)))
            owner.close();del owner,p,q,known
            result.wait()
            observed=SimpleNamespace(values=result.values.get(),statuses=result.statuses.get())
            for i,case in enumerate(cases):compare_cuda(self,observed,case,self.data,i)
            for tile in tiles:tile.wait()
            observed=SimpleNamespace(values=tiled_values.get(),statuses=tiled_statuses.get())
            for i,case in enumerate(cases):compare_cuda(self,observed,case,self.data,i)
            with RpcModel(self.data['values']) as owner:
                empty=owner.uncertainty(cp.empty((0,3),dtype=cp.float64),stream=stream,**options(self.data))
                empty.wait();self.assertEqual(empty.values.shape,(0,37));self.assertEqual(empty.statuses.shape,(0,3))

    def test_mixed_point_covariance_and_linearization_failures(self):
        case=self.data['cases'][0];stream=cp.cuda.Stream(non_blocking=True)
        with stream,RpcModel(self.data['values'],correction=case['correction']) as owner:
            p=cp.asarray([case['ecef'],[np.nan,0,0],[0,0,6378137],[1,1,1],case['ecef'],case['ecef'],case['ecef']],dtype=cp.float64)
            q=cp.tile(cp.asarray(case['noise'],dtype=cp.float64),(len(p),1))
            known=cp.full(len(p),7,dtype=cp.uint8);known[4]=8;known[6]=6
            q[5,0]=np.nan;q[6,0]=np.nan
            result=owner.uncertainty(p,q,known,stream=stream,**options(self.data));result.wait()
            np.testing.assert_array_equal(result.statuses.get(),[[0,0,0],[7,7,5],[3,3,7],[5,5,4],[0,2,6],[0,2,6],[0,1,8]])
            compare_cuda(self,SimpleNamespace(values=result.values.get(),statuses=result.statuses.get()),case,self.data)
            declared=cp.full(1,7,dtype=cp.uint8)
            missing=owner.uncertainty(p[:1],known=declared,stream=stream,**options(self.data));missing.wait()
            np.testing.assert_array_equal(missing.statuses.get(),[[0,1,8]])
            np.testing.assert_array_equal(declared.get(),[7])
            request=options(self.data);request['step_metres']=np.nextafter(0.,1.)
            tiny=owner.uncertainty(p[:1],q[:1],stream=stream,**request);tiny.wait()
            np.testing.assert_array_equal(tiny.statuses.get(),[[4,4,2]])
            with self.assertRaises(ValueError):owner.uncertainty(p[:1].astype(cp.float32),q[:1],stream=stream,**options(self.data))

    def test_no_runtime_reference_or_python_solver(self):
        program='''
import builtins, numpy as np, cupy as cp
original=builtins.__import__
def guarded(name,*args,**kwargs):
    if name.split('.')[0] in ('scipy','rpc_model','rasterio','osgeo','pyproj'): raise ImportError('reference runtime forbidden')
    return original(name,*args,**kwargs)
builtins.__import__=guarded
def forbidden(*args,**kwargs): raise AssertionError('Python solver called')
np.linalg.inv=np.linalg.solve=np.linalg.eig=np.linalg.eigh=forbidden
from cugeo.raster.lowlevel import RpcModel
v=[0.]*92;v[:2]=[-1.,-1.];v[7:12]=[1.]*5;v[14]=v[32]=v[53]=v[72]=1.
stream=cp.cuda.Stream(non_blocking=True)
with stream,RpcModel(v) as model:
    result=model.uncertainty(cp.array([[6378137.,0.,0.]],dtype=cp.float64),cp.zeros((1,41),dtype=cp.float64),frame_anchor=(0,0,0),observation_epoch=2026.,step_metres=.125,stream=stream)
    result.wait()
    assert result.statuses.get().tolist()==[[0,0,0]]
    assert (result.values.get()[0,26:]==0).all()
'''
        root=Path(__file__).resolve().parents[1]
        completed=subprocess.run(['uv','run','--offline','--no-sync','--project',str(root),sys.executable,'-c',program],capture_output=True,text=True)
        self.assertEqual(completed.returncode,0,completed.stdout+completed.stderr)

    def test_capacity_backings_layout_and_context_preflight(self):
        case=self.data['cases'][0];stream=cp.cuda.Stream(non_blocking=True)
        with stream,RpcModel(self.data['values'],correction=case['correction']) as owner:
            backing=cp.empty(1024*1024,dtype=cp.float64)
            points=backing[:3].reshape(1,3);points[:]=cp.asarray([case['ecef']])
            q=cp.asarray([case['noise']],dtype=cp.float64)
            out=cp.full((1,37),123.,dtype=cp.float64);statuses=cp.full((1,3),77,dtype=cp.uint32)
            with self.assertRaises(ResourceLimitError) as failure:
                owner.uncertainty(points,q,out=out,statuses=statuses,stream=stream,memory_budget_bytes=1024*1024,**options(self.data))
            self.assertEqual(failure.exception.code,8)
            np.testing.assert_array_equal(out.get(),123.);np.testing.assert_array_equal(statuses.get(),77)
            with self.assertRaises(UnsupportedError):owner.uncertainty(cp.zeros((1,6))[:,::2],q,stream=stream,**options(self.data))
            with self.assertRaises(ValueError):owner.uncertainty(points,q,context=1,stream=stream,**options(self.data))
            result=owner.uncertainty(points,q,out=out,statuses=statuses,stream=stream,**options(self.data));result.wait()
            compare_cuda(self,SimpleNamespace(values=out.get(),statuses=statuses.get()),case,self.data)

    def test_partial_submission_failure_drains_and_recovers(self):
        path=os.environ.get('CUGEO_RASTER_UNCERTAINTY_FAILURE_LIBRARY')
        if not path:raise RuntimeError('missing selected native CUDA failure boundary')
        hook=ct.CDLL(path);hook.rpc_uncertainty_fail_next_record.argtypes=[];hook.rpc_uncertainty_fail_next_record.restype=None
        hook.rpc_uncertainty_record_failure_fired.argtypes=[];hook.rpc_uncertainty_record_failure_fired.restype=ct.c_int
        case=self.data['cases'][0];stream=cp.cuda.Stream(non_blocking=True)
        with stream,RpcModel(self.data['values'],correction=case['correction']) as owner:
            p=cp.asarray([case['ecef']],dtype=cp.float64);q=cp.asarray([case['noise']],dtype=cp.float64)
            out=cp.empty((1,37),dtype=cp.float64);statuses=cp.empty((1,3),dtype=cp.uint32)
            hook.rpc_uncertainty_fail_next_record()
            with self.assertRaises(CugeoRasterError) as failure:owner.uncertainty(p,q,out=out,statuses=statuses,stream=stream,**options(self.data))
            self.assertEqual(failure.exception.code,6)
            self.assertNotEqual(hook.rpc_uncertainty_record_failure_fired(),0)
            stream.synchronize()
            result=owner.uncertainty(p,q,out=out,statuses=statuses,stream=stream,**options(self.data));result.wait()
            compare_cuda(self,SimpleNamespace(values=out.get(),statuses=statuses.get()),case,self.data)

    def test_retirement_publication_failure_drains(self):
        case=self.data['cases'][0];stream=cp.cuda.Stream(non_blocking=True)
        with stream,RpcModel(self.data['values'],correction=case['correction']) as owner:
            p=cp.asarray([case['ecef']],dtype=cp.float64);q=cp.asarray([case['noise']],dtype=cp.float64)
            owner.uncertainty(p,q,stream=stream,**options(self.data)).wait()
            with mock.patch('cugeo.raster._ffi.retirement.threading.Thread.start',side_effect=RuntimeError('publication boundary')):
                with self.assertRaises(RuntimeError):owner.uncertainty(p,q,stream=stream,**options(self.data))
            stream.synchronize()
            result=owner.uncertainty(p,q,stream=stream,**options(self.data));result.wait()
            compare_cuda(self,SimpleNamespace(values=result.values.get(),statuses=result.statuses.get()),case,self.data)

    def _retained(self,strict_collection):
        case=self.data['cases'][0];stream=cp.cuda.Stream(non_blocking=True)
        cases=[item for item in self.data['cases'] if item.get('values',self.data['values'])==self.data['values']
               and item['correction']==case['correction'] and item['ecef']==case['ecef']
               and item.get('frame_anchor',self.data['frame_anchor'])==self.data['frame_anchor']]
        self.assertTrue(cases)
        count=len(cases)
        record=dict(pending_state='not_demonstrated',guard_opened=False,rows=count,payload_checked=False,release_checked=False,query_seconds=[])
        _lifetime['dropped' if strict_collection else 'held']=record
        class Context:
            def __init__(self,ptr):self.ptr=ptr
        from cugeo.raster._ffi import cuda_driver
        with stream:
            context=Context(cuda_driver.current_context(cuda_driver.driver))
            p=cp.asarray([item['ecef'] for item in cases],dtype=cp.float64);q=cp.asarray([item['noise'] for item in cases],dtype=cp.float64)
            owner=RpcModel(self.data['values'],correction=case['correction'])
            known=cp.asarray([item['known'] for item in cases],dtype=cp.uint8);out=cp.empty((count,37),dtype=cp.float64);statuses=cp.empty((count,3),dtype=cp.uint32)
            warm=owner.uncertainty(p,q,known,out=out,statuses=statuses,stream=stream,context=context,**options(self.data));warm.wait();warm._execution.close();del warm
            gate=cp.RawKernel('''extern "C" __global__ void uncertainty_gate(unsigned long long address,
                const double *source_points, const double *source_noise, double *points,
                double *noise, unsigned long long count) {
                volatile unsigned int *flag=(volatile unsigned int *)address;
                while(*flag==0u) { __nanosleep(100); }
                for(unsigned long long i=0;i<count*3;++i) points[i]=source_points[i];
                for(unsigned long long i=0;i<count*41;++i) noise[i]=source_noise[i];
            }''','uncertainty_gate')
            host=cp.cuda.runtime.hostAlloc(4,2);flag=ct.c_uint32.from_address(host);flag.value=1
            runtime=ct.CDLL('libcudart.so.13')
            runtime.cudaHostGetDevicePointer.argtypes=[ct.POINTER(ct.c_void_p),ct.c_void_p,ct.c_uint]
            runtime.cudaHostGetDevicePointer.restype=ct.c_int
            device=ct.c_void_p()
            self.assertEqual(runtime.cudaHostGetDevicePointer(ct.byref(device),ct.c_void_p(host),0),0)
            good_p=p.copy();good_q=q.copy()
            gate((1,),(1,),(np.uint64(device.value),good_p,good_q,p,q,np.uint64(count)),stream=stream);stream.synchronize()
            p.fill(np.nan);q.fill(np.nan);out.fill(np.nan);statuses.fill(0xffffffff);stream.synchronize()
            producer=cp.cuda.Stream(non_blocking=True)
            submitted=threading.Event();guard_lock=threading.Lock()
            phase='producer'
            def unblock():
                if not submitted.wait(30.):
                    with guard_lock:
                        if not submitted.is_set():
                            record['guard_opened']=True
                            record['guard_phase']=phase
                            flag.value=1
            def pending_query(execution):
                start=time.monotonic()
                complete=execution.query()
                elapsed=time.monotonic()-start
                record['query_seconds'].append(elapsed)
                self.assertFalse(complete,'producer gate is still closed')
            flag.value=0
            worker=threading.Thread(target=unblock);worker.start()
            try:
                gate((1,),(1,),(np.uint64(device.value),good_p,good_q,p,q,np.uint64(count)),stream=producer)
                refs=[weakref.ref(x) for x in (owner,p,q,known,out,statuses,context,producer)]
                released=[threading.Event() for _ in refs]
                for ref,event in zip(refs,released):weakref.finalize(ref(),event.set)
                phase='submission'
                result=owner.uncertainty(Produced(p,producer),Produced(q,producer),Produced(known,producer),out=out,statuses=statuses,stream=stream,context=context,**options(self.data))
                with guard_lock:
                    submitted.set()
                    causal=not record['guard_opened']
                worker.join()
                if causal:pending_query(result)
                del owner,p,q,known,out,statuses,context,producer
                gc.collect()
                if causal:
                    retained=all(ref() is not None for ref in refs)
                    pending_query(result)
                    self.assertTrue(retained)
                if strict_collection:
                    pending=weakref.ref(result._execution)
                    del result
                    gc.collect()
                    if causal:
                        retained=all(ref() is not None for ref in refs)
                        execution=pending()
                        self.assertIsNotNone(execution,'no retained execution observed after result release')
                        pending_query(execution)
                        del execution
                        self.assertTrue(retained)
                if causal:record['pending_state']='demonstrated'
                flag.value=1
                if strict_collection:
                    for event in released:self.assertTrue(event.wait(30))
                    self.assertTrue(all(ref() is None for ref in refs))
                    record['release_checked']=True
                else:
                    result.wait()
                    observed=SimpleNamespace(values=result.values.get(),statuses=result.statuses.get())
                    for row,item in enumerate(cases):compare_cuda(self,observed,item,self.data,row)
                    record['payload_checked']=True
                    result._execution.close()
            finally:
                with guard_lock:
                    submitted.set();flag.value=1
                worker.join();stream.synchronize();cp.cuda.runtime.freeHost(host)

    def test_retained_inputs_outputs_and_context_owner(self):self._retained(False)

    def test_completed_retirement_releases_owners(self):self._retained(True)


if __name__=='__main__':unittest.main()
