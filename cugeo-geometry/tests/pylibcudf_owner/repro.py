# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Observe real Arrow producer wrapper allocations through complete public-root cleanup."""
if not __debug__:
    raise RuntimeError('allocation qualification requires Python assertions enabled')

import argparse
import ctypes as c
import gc
import hashlib
import importlib.metadata as metadata
import inspect
import json
from pathlib import Path
import sys
import cupy as cp
import cudf
import pylibcudf as plc
from cuda.bindings import runtime
from bridge import bridge

HERE=Path(__file__).resolve().parent
args=argparse.ArgumentParser();args.add_argument('--loops',type=int,choices=[8,24],required=True);args.add_argument('--expect',choices=['zero','stock-leak'],default='zero');args.add_argument('--output',type=Path,required=True);options=args.parse_args();n=options.loops
assert 1<=n<=32
trace=c.CDLL(str(HERE/'liballocwatch.so'))
trace.owner_trace_begin.restype=c.c_int
trace.owner_trace_watch.argtypes=[c.c_size_t];trace.owner_trace_watch.restype=c.c_int
trace.owner_trace_read.argtypes=[c.c_int,c.POINTER(c.c_size_t),c.POINTER(c.c_size_t),c.POINTER(c.c_uint64),c.POINTER(c.c_uint64)];trace.owner_trace_read.restype=c.c_int
trace.owner_trace_status.restype=c.c_int
trace.owner_trace_control_new.argtypes=[c.c_size_t];trace.owner_trace_control_new.restype=c.c_void_p
trace.owner_trace_control_delete.argtypes=[c.c_void_p];trace.owner_trace_control_delete.restype=None

class ArrowArray(c.Structure):
    _fields_=[('length',c.c_int64),('null_count',c.c_int64),('offset',c.c_int64),('n_buffers',c.c_int64),('n_children',c.c_int64),('buffers',c.c_void_p),('children',c.c_void_p),('dictionary',c.c_void_p),('release',c.c_void_p),('private_data',c.c_void_p)]
class ArrowDeviceArray(c.Structure):
    _fields_=[('array',ArrowArray),('device_id',c.c_int64),('device_type',c.c_int32),('sync_event',c.c_void_p),('reserved',c.c_int64*3)]
assert c.sizeof(ArrowArray)==80 and c.sizeof(ArrowDeviceArray)==128
get_pointer=c.pythonapi.PyCapsule_GetPointer
get_pointer.argtypes=[c.py_object,c.c_char_p];get_pointer.restype=c.c_void_p

def watch(address):
    i=trace.owner_trace_watch(address)
    if i < 0:
        print('OBSERVER_ERROR', hex(address), i, file=sys.stderr, flush=True)
        raise SystemExit(70)
    return i

def record(i):
    address=c.c_size_t();size=c.c_size_t();allocated=c.c_uint64();freed=c.c_uint64()
    status=trace.owner_trace_read(i,c.byref(address),c.byref(size),c.byref(allocated),c.byref(freed))
    assert status==0,('tracer error',status)
    return dict(address=hex(address.value),bytes=size.value,allocated=allocated.value,freed=freed.value)

producer=json.loads((HERE/'manifest.json').read_text())
assert metadata.version('pylibcudf-cu13') in [producer['version'].split('+')[0],producer['version']]
producer_root = Path(plc.__file__).parent
producer_commit = (producer_root / 'GIT_COMMIT').read_text().strip()
assert producer_commit == producer['source_commit']
values=cp.arange(8,dtype=cp.int64)
frame=cudf.DataFrame({'id':cudf.Series(values,copy=False)})
cp.cuda.get_current_stream().synchronize()

for _ in range(4):
    table,meta=frame.to_pylibcudf()
    schema,raw=table.__arrow_c_device_array__()
    safe=bridge.wrap_device(raw)
    del table,meta,schema,raw,safe
    gc.collect()
assert bridge.counters()==(4,4,4,4,0),bridge.counters()
assert trace.owner_trace_begin()==0
controls=[]
for size in [88,128,4096]:
    pointer=trace.owner_trace_control_new(size)
    i=watch(pointer)
    before=record(i)
    assert before['bytes']==size and before['freed']==0
    trace.owner_trace_control_delete(pointer)
    after=record(i)
    assert after['freed']>after['allocated']>0
    controls.append({'before_delete':before,'after_delete':after})

observations=[]
for index in range(n):
    table,meta=frame.to_pylibcudf()
    family = 'table' if index % 8 < 4 else 'column'
    producer = table if family == 'table' else table.columns()[0]
    baseline=sys.getrefcount(producer)
    schema,raw=producer.__arrow_c_device_array__()
    assert sys.getrefcount(producer)==baseline+1
    root_address=get_pointer(raw,b'arrow_device_array')
    public_root=ArrowDeviceArray.from_address(root_address)
    opaque_address=public_root.array.private_data
    assert opaque_address and public_root.array.release
    root_id=watch(root_address);owner_id=watch(opaque_address)
    root_alloc=record(root_id);owner_alloc=record(owner_id)
    assert root_alloc['bytes']==128 and owner_alloc['freed']==0
    expected_children = 1 if family == 'table' else 0
    assert public_root.array.n_children == expected_children
    # The private address is an opaque watch key only; its layout is never read.
    del public_root
    mode = index % 4
    if mode == 0:
        bridge.observe_unconsumed(raw)
    else:
        safe=bridge.wrap_device(raw)
    before=bridge.counters()
    child_before=bridge.stats()[4]
    del raw
    gc.collect()
    assert record(root_id)['freed']>root_alloc['allocated'],'real capsule root delete was not observed'
    if mode == 2:
        safe.release(thread=True)
        safe.release(thread=True)
    elif mode == 3:
        try:
            raise ValueError('consumer rejects the exported schema')
        except ValueError:
            safe.release()
    if mode != 0:
        del safe
    del schema
    gc.collect()
    status,=runtime.cudaDeviceSynchronize();assert int(status)==0
    after=bridge.counters()
    assert tuple(after[i]-before[i] for i in range(5))==(0,1,int(mode != 0),1,0),('upstream GIL callback did not execute exactly once',before,after)
    assert bridge.stats()[4]-child_before == expected_children
    assert sys.getrefcount(producer)==baseline,'upstream producer reference did not return to baseline'
    del producer,table,meta
    observations.append({'producer':family,'cleanup_mode': ['unconsumed-drop','abandon', 'foreign-thread', 'consumer-failure'][mode], 'public_children':expected_children,'root_watch':root_id,'owner_watch':owner_id,'root_at_allocation':root_alloc,'owner_at_allocation':owner_alloc,'callback_before':before,'callback_after':after})

del frame,values
gc.collect()
cp.cuda.get_current_stream().synchronize()
status,=runtime.cudaDeviceSynchronize();assert int(status)==0
gc.collect()
assert trace.owner_trace_status()==0
for item in observations:
    item['root_after_full_cleanup']=record(item['root_watch'])
    item['owner_after_full_cleanup']=record(item['owner_watch'])
assert all(item['root_after_full_cleanup']['freed']>0 for item in observations)
outstanding=[item['owner_after_full_cleanup'] for item in observations if item['owner_after_full_cleanup']['freed']==0]
assert len({item['address'] for item in outstanding})==len(outstanding)
assert bridge.counters()==(n+4,n+4,n-n//4+4,n+4,0)
paths=sorted({line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines() if any(s in line for s in ['/libcudf.so','/librmm.so','/libcudart.so','/table.abi3.so','/column.abi3.so','liballocwatch.so','libownerbridge.so','libstdc++.so'])})
result={'loops':n,'warmup':4,'controls':controls,'observations':observations,'outstanding_owner_count':len(outstanding),'outstanding_owner_bytes':sum(item['bytes'] for item in outstanding),'callback_counters':bridge.counters(),'bridge_stats':bridge.stats(),'packages':{name:metadata.version(name) for name in ['cudf-cu13','pylibcudf-cu13','rmm-cu13','libcudf-cu13','librmm-cu13']},'producer_git_commit':producer_commit,'producer_version':(producer_root / 'VERSION').read_text().strip(),'producer_interop_sha256':hashlib.sha256((producer_root / 'libcudf/interop.pxd').read_bytes()).hexdigest(),'signatures':[str(inspect.signature(cudf.DataFrame.to_pylibcudf)),str(inspect.signature(plc.Table.__arrow_c_device_array__)),str(inspect.signature(plc.Column.__arrow_c_device_array__))],'mappings':[{'path':p,'sha256':hashlib.sha256(Path(p).read_bytes()).hexdigest()} for p in paths]}
options.output.write_text(json.dumps(result,indent=2))
print('CONTROLS',json.dumps(controls),flush=True)
print('OBSERVED',json.dumps({'loops':n,'owner_sizes':[item['bytes'] for item in outstanding],'outstanding_count':len(outstanding),'outstanding_bytes':result['outstanding_owner_bytes'],'roots_freed':n,'callback_counters':bridge.counters()}),flush=True)
expected = n if options.expect == 'stock-leak' else 0
assert len(outstanding)==expected, ('outstanding wrapper allocations',len(outstanding),'expected',expected)
assert bridge.stats()[6] == (n+4 if options.expect == 'stock-leak' else 0), bridge.stats()
assert all(item['owner_at_allocation']['bytes']==88 for item in observations)
assert bridge.stats()[4]==n//2+4, ('parent must release each public child once',bridge.stats())
print('PASS allocation identity, public roots, parent children, Python refs and GIL-held release', options.expect, flush=True)
