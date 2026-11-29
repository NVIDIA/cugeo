# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private blocking Rust session on the caller's CUDA primary context.

Borrowed output views exist only during the completion callback. A CuPy consumer
queues on the provided native stream and retains only its independently owned
GPU digests. Rust drains that stream before export or releasing any output.
"""
import ctypes as ct
from pathlib import Path

import cupy as cp
import numpy as np
from cupyx.profiler import time_range
from cugeo.raster import _core


class ResultView(ct.Structure):
    _fields_ = [('width',ct.c_size_t),('height',ct.c_size_t),
                ('pixels',ct.c_void_p*2),('status',ct.c_void_p*2),('validity',ct.c_void_p*2)]


Consumer = ct.CFUNCTYPE(ct.c_int,ct.POINTER(ResultView),ct.c_size_t,ct.c_size_t,ct.c_void_p)


class NativeFailure(RuntimeError):
    def __init__(self,code,detail):
        self.code=code
        super().__init__(f'private native session code {code}: {detail}')


class Session:
    def __init__(self,path):
        self.library=_core._lib()
        if Path(self.library._name).resolve()!=Path(path).resolve():
            raise ValueError('geoid and session must use the same local cuGeo DSO')
        assert ct.sizeof(ResultView)==64
        self.entry=self.library.cugeo_local_ortho_session
        self.entry.argtypes=[ct.c_size_t,ct.c_size_t,Consumer,ct.c_void_p,ct.POINTER(ct.c_uint8),ct.c_size_t]
        self.entry.restype=ct.c_int
        self.driver=ct.CDLL('libcuda.so.1')
        self.driver.cuCtxGetCurrent.argtypes=[ct.POINTER(ct.c_void_p)]
        self.driver.cuCtxGetCurrent.restype=ct.c_int
        self.digests=[]
        self.callback_error=None

    def context(self):
        value=ct.c_void_p()
        if self.driver.cuCtxGetCurrent(ct.byref(value))!=0 or not value.value:
            raise RuntimeError('current CUDA primary context required')
        return value.value

    def invoke(self,producer,complete,jobs,cancel=False):
        self.digests=[]
        self.callback_error=None
        callbacks=[]
        owner=object()
        def array(pointer,shape,dtype):
            if not pointer:
                raise ValueError('null resident output')
            size=int(np.prod(shape))*np.dtype(dtype).itemsize
            memory=cp.cuda.UnownedMemory(pointer,size,owner)
            return cp.ndarray(shape,dtype=dtype,memptr=cp.cuda.MemoryPointer(memory,0))
        @Consumer
        def consume(views,count,stream,user):
            try:
                if count!=len(jobs) or callbacks:
                    raise ValueError('unexpected resident batch')
                callbacks.append(dict(context=self.context(),stream=stream,jobs=count))
                complete()
                if cancel:
                    return 1
                with time_range("downstream GPU consumer; outside processing"), cp.cuda.ExternalStream(stream):
                    for i,job in enumerate(jobs):
                        view=views[i];d=job['packet']['destination']
                        if (view.height,view.width)!=(d['height'],d['width']):
                            raise ValueError('resident output shape mismatch')
                        n=view.height*view.width
                        sums=[]
                        for mode in range(2):
                            pixels=array(view.pixels[mode],(view.height,view.width),cp.float32)
                            status=array(view.status[mode],(view.height,view.width),cp.uint8)
                            validity=array(view.validity[mode],((n+7)//8,),cp.uint8)
                            sums.extend((cp.sum(pixels.view(cp.uint32),dtype=cp.uint64),
                                         cp.sum(status,dtype=cp.uint64),
                                         cp.sum(cp.unpackbits(validity,bitorder='little')[:n],dtype=cp.uint64)))
                        self.digests.append(cp.stack(sums))
                return 0
            except BaseException as error:
                self.callback_error=f'{type(error).__name__}: {error}'
                return 5
        error=(ct.c_uint8*2048)()
        context=self.context()
        result=self.entry(context,producer.ptr,consume,None,error,len(error))
        detail=bytes(error).split(b'\0',1)[0].decode(errors='replace')
        if result:
            raise NativeFailure(result,self.callback_error or detail)
        if self.context()!=context or len(callbacks)!=1:
            raise RuntimeError('shared context/completion mismatch')
        return dict(context=context,completion=callbacks[0],downstream_digests=[cp.asnumpy(v).tolist() for v in self.digests],
                    downstream_d2h_bytes=48*len(jobs),same_geoid_library_handle=self.library._handle)
