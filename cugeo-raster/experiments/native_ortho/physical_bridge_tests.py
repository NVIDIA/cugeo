# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand shared-context bridge failure/recovery controls on a full native band.

The input directory must contain a separately reference-qualified raw physical
run. Failures are classified by private ABI codes, never diagnostic text.
"""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import shutil

import cupy as cp
import numpy as np
from cupy_test_cleanup import release_cupy_pools
from physical_bridge import Consumer, Session


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--library',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    assert not a.output.exists()
    a.output.mkdir(parents=True)
    run=json.loads((a.run/'PHYSICAL-RUN.json').read_text())
    check=json.loads((a.run/'PHYSICAL-CHECK.json').read_text())
    assert run['passed'] and check['passed'] and len(run['jobs'])==1
    jobs=run['jobs']
    os.environ['CUGEO_RASTER_LIBRARY']=str(a.library)
    os.environ.update(CUGEO_SESSION_JOBS=jobs[0]['directory'],CUGEO_SESSION_SOURCES=jobs[0]['source'],
                      CUGEO_SESSION_EPOCHS='1',CUGEO_SESSION_WARMUPS='0',CUGEO_SESSION_VERIFY_SOURCE='0')
    for key in ('CUGEO_SESSION_READY_FD','CUGEO_SESSION_EXPORT_FD'):
        os.environ.pop(key,None)
    stream=cp.cuda.Stream(non_blocking=True)
    event=cp.cuda.Event(disable_timing=True)
    event.record(stream)
    session=Session(a.library)
    context=session.context()
    driver=session.driver
    driver.cuCtxSetCurrent.argtypes=[ct.c_void_p]
    driver.cuCtxSetCurrent.restype=ct.c_int
    records=[]
    def call(name,callback,expected,ctx=context):
        root=a.output/name
        os.environ['CUGEO_SESSION_ROOT']=str(root)
        error=(ct.c_uint8*2048)()
        actual=session.entry(ctx,event.ptr,callback,None,error,len(error))
        assert actual==expected,(name,actual,expected,bytes(error))
        assert session.context()==context,'caller context lost on return'
        assert not (root/'session.json').exists(),'failed operation exported a success receipt'
        if expected in (1,2,5,6):
            assert not (root/'epoch-0').exists(),'failed/cancelled callback exported full outputs'
        records.append(dict(control=name,expected=expected,actual=actual))
    @Consumer
    def accept(views,count,native_stream,user):
        return 0 if count==1 and native_stream!=0 else 9
    call('null-context',accept,2,0)
    call('different-context',accept,2,context+1)
    call('missing-consumer',Consumer(),2)
    large=a.output/'large-destination'
    shutil.copytree(jobs[0]['directory'],large)
    meta=np.load(large/'session-meta.npy')
    meta[4:6]=[2**30,2**20]
    np.save(large/'session-meta.npy',meta,allow_pickle=False)
    os.environ['CUGEO_SESSION_JOBS']=str(large)
    call('capacity-preflight',accept,4)
    os.environ['CUGEO_SESSION_JOBS']=jobs[0]['directory']
    @Consumer
    def cancel(*args):return 1
    call('cancel',cancel,1)
    @Consumer
    def reject(*args):return 9
    call('consumer-failure',reject,5)
    @Consumer
    def drift(*args):
        return 0 if driver.cuCtxSetCurrent(None)==0 else 9
    call('context-drift',drift,2)
    @Consumer
    def reenter(*args):
        error=(ct.c_uint8*128)()
        actual=session.entry(context,event.ptr,accept,None,error,len(error))
        if actual!=6:return 9
        records.append(dict(control='reentrant-entry',expected=6,actual=actual))
        return 1
    call('reentrant-outer-cancel',reenter,1)
    os.environ['CUGEO_SESSION_JOBS']=str(a.output/'missing-input')
    call('input-panic',accept,3)
    os.environ['CUGEO_SESSION_JOBS']=jobs[0]['directory']
    broken=a.output/'export-failure'
    broken.mkdir();(broken/'epoch-0').write_bytes(b'not a directory')
    call('export-failure',accept,3)
    positive=a.output/'restored-positive'
    os.environ['CUGEO_SESSION_ROOT']=str(positive)
    observed=[]
    result=session.invoke(event,lambda:observed.append(True),jobs)
    assert observed==[True] and result['completion']['jobs']==1
    assert json.loads((positive/'session.json').read_text())['complete']
    baseline=a.run/'epoch-0/job-000'
    restored=positive/'epoch-0/job-000'
    sums=[]
    for mode in ('nearest','bilinear'):
        pixels=np.load(restored/(mode+'.npy'),mmap_mode='r')
        status=np.load(restored/(mode+'-status.npy'),mmap_mode='r')
        bits=np.load(restored/(mode+'-validity.npy'))
        for suffix in ('.npy','-status.npy'):
            assert np.array_equal(np.load(restored/(mode+suffix),mmap_mode='r'),np.load(baseline/(mode+suffix),mmap_mode='r'))
        assert np.array_equal(np.unpackbits(bits,bitorder='little')[:pixels.size],
                              np.unpackbits(np.load(baseline/(mode+'-validity.npy')),bitorder='little')[:pixels.size])
        sums.extend((int(pixels.view(np.uint32).sum(dtype=np.uint64)),int(status.sum(dtype=np.uint64)),
                     int(np.unpackbits(bits,bitorder='little')[:pixels.size].sum(dtype=np.uint64))))
    assert result['downstream_digests']==[sums]
    records.append(dict(control='restored-positive',expected=0,actual=0))
    (a.output/'BRIDGE-CONTROLS.json').write_text(json.dumps(dict(passed=True,controls=records,
        context=context,pid=os.getpid(),classification='private ABI invalid/cancel/consumer/reentry/native failure controls; not numerical capability cases'),indent=2)+'\n')
    print('bridge controls pass',len(records),flush=True)


if __name__=='__main__':
    main()
    release_cupy_pools()
