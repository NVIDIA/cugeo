# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand callable API tests with independent affine and interpolation models.

Run in the isolated CuPy environment through GPU admission. No sensor product,
physical module or codec input is used. --mutate-expected proves fail-closed
comparison. A separate fault DSO can test failure after inverse submission.
Release-slot assertions check the consumed-handle contract in warp.h.
"""
import argparse
import ctypes as ct
import gc
import json
from pathlib import Path
import weakref

import cupy as cp
import numpy as np
from cupy_test_cleanup import release_cupy_pools
import warp
from warp import Destination, RegisteredGeolocationGrid, WarpPlane, WarpSession, WarpError


def sample(source, x, y, mode, nodata, fill):
    h,w = source.shape
    if not (0 <= x < w and 0 <= y < h):
        return fill,1
    def valid(i,j):
        return nodata is None or not (np.isnan(source[i,j]) if np.isnan(nodata) else source[i,j]==nodata)
    if not valid(int(np.floor(y)),int(np.floor(x))):
        return fill,2
    if mode=='nearest' or min(h,w)==1:
        neighbors=[(int(np.floor(y)),int(np.floor(x)),1.)]
    else:
        x,y=np.clip(x-.5,0,w-1),np.clip(y-.5,0,h-1)
        ix,iy=int(np.floor(x)),int(np.floor(y))
        neighbors=[(min(iy+dy,h-1),min(ix+dx,w-1),wx*wy) for dx,wx in ((0,1-(x-ix)),(1,x-ix)) for dy,wy in ((0,1-(y-iy)),(1,y-iy)) if wx*wy!=0]
    neighbors=[(i,j,weight) for i,j,weight in neighbors if valid(i,j)]
    weight=sum(weight for _,_,weight in neighbors)
    if not weight:
        return fill,2
    return np.float32(sum(float(source[i,j])*w for i,j,w in neighbors)/weight),0


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('library','inverse-library','helper-library','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--fault-inverse',type=Path)
    p.add_argument('--close-interposer',type=Path)
    p.add_argument('--decoded-only',action='store_true')
    p.add_argument('--mutate-expected',action='store_true')
    a=p.parse_args()
    stream=cp.cuda.Stream(non_blocking=True)
    options=dict(library=a.library,inverse_library=a.inverse_library,helper_library=a.helper_library,stream=stream)
    checks=[]
    def reject(label, code, action):
        try:
            action()
        except WarpError as e:
            assert e.code==code,(label,e.code)
            checks.append(label)
        else:
            raise AssertionError(label+' accepted')
    def lattice(shape,step=(2.,2.),offset=(0.,0.),convention='pixel_corner',device=False):
        h,w=shape
        c=.5 if convention=='pixel_center' else 0.
        gh,gw=4,5
        sx=offset[0]+step[0]*(np.arange(gw)+c)
        sy=offset[1]+step[1]*(np.arange(gh)+c)
        x,y=np.meshgrid(sx,sy)
        if device:
            x,y=cp.asarray(x),cp.asarray(y)
        return RegisteredGeolocationGrid(x,y,shape,offset,step,convention=convention)
    source=(np.arange(35,dtype=np.float32).reshape(5,7)-17)*1.5
    with stream:
        image=cp.asarray(source)
        with WarpSession(**options) as session:
            for convention in ('pixel_center','pixel_corner'):
                for step,offset in (((2.,2.),(0.,0.)),((-2.,-2.),(8.,6.))):
                    grid=lattice(source.shape,step,offset,convention,device=True)
                    for transform in ((0.,1.,0.,0.,0.,1.),(-.75,1.,0.,-.25,0.,1.),(1.,.5,.25,0.,.25,.5),(-1.,1.,0.,-1.,0.,1.),(-.5,1.,0.,-.5,0.,1.)):
                        d=Destination(9,7,transform,'EPSG:4326')
                        for nodata in (None,0.,-3.):
                            result=session.warp_geolocation(image,grid,destination=d,source_nodata=nodata,fill=-123.)
                            for mode,plane in result.planes.items():
                                expected=np.empty((d.height,d.width),np.float32)
                                status=np.empty(expected.shape,np.uint8)
                                for i,j in np.ndindex(expected.shape):
                                    x=transform[0]+transform[1]*(j+.5)+transform[2]*(i+.5)
                                    y=transform[3]+transform[4]*(j+.5)+transform[5]*(i+.5)
                                    expected[i,j],status[i,j]=sample(source,x,y,mode,nodata,-123.)
                                if a.mutate_expected:
                                    expected[1,1]+=1
                                np.testing.assert_array_equal(plane.pixels.get(stream=stream),expected)
                                np.testing.assert_array_equal(plane.status.get(stream=stream),status)
                                bits=np.unpackbits(plane.validity.get(stream=stream),bitorder='little')[:expected.size].reshape(expected.shape)
                                np.testing.assert_array_equal(bits,status==0)
                            checks.append('affine/'+str((convention,step,transform,nodata)))
            d=Destination(7,5,(0.,1.,0.,0.,0.,1.),'EPSG:4326')
            grid=lattice(source.shape)
            prepared=session.prepare_grid(grid)
            grid.longitude[:]=999.
            del grid
            gc.collect()
            output={m:WarpPlane.empty(d) for m in ('nearest','bilinear')}
            for plane in output.values():
                plane.validity.fill(255)
            for k in range(3):
                src=cp.asarray(source+k)
                ref=weakref.ref(src)
                result=session.warp_geolocation(src,prepared,destination=d,out=output)
                assert result['nearest'].pixels is output['nearest'].pixels
                del src
                gc.collect()
                assert ref() is None
                for plane in output.values():
                    np.testing.assert_array_equal(plane.pixels.get(stream=stream),source+k)
                    assert int(plane.validity.get(stream=stream)[-1]) & 0b11111000 == 0b11111000
            checks.append('immutable prepared snapshot/caller output reuse/multiple bands/input release/tail bits')
            producer=cp.cuda.Stream(non_blocking=True)
            with producer:
                produced=cp.asarray(source+11)
                pg=lattice(source.shape,device=True)
                event=cp.cuda.Event(disable_timing=True)
                event.record(producer)
            result=session.warp_geolocation(produced,pg,destination=d,producer_event=event)
            del produced,pg,event
            gc.collect()
            np.testing.assert_array_equal(result['nearest'].pixels.get(stream=stream),source+11)
            checks.append('explicit producer event for source and device grid')
            for h,w in ((1,7),(5,1)):
                small=source[:h,:w].copy()
                r=session.warp_geolocation(cp.asarray(small),lattice((h,w)),destination=Destination(w,h,(0.,1.,0.,0.,0.,1.),'EPSG:4326'))
                np.testing.assert_array_equal(r['bilinear'].pixels.get(stream=stream),small)
                checks.append('singleton source axis '+str((h,w)))
            nan=source.copy();nan[2,3]=np.nan
            r=session.warp_geolocation(cp.asarray(nan),lattice(source.shape),destination=d,source_nodata=np.nan,fill=np.nan)
            for plane in r.planes.values():
                np.testing.assert_array_equal(plane.pixels.get(stream=stream),nan)
                assert plane.status.get(stream=stream)[2,3]==2
            checks.append('NaN nodata/fill and zero-weight contributor')
            hole=np.array([[10.,20.],[30.,0.]],np.float32)
            # The valid weights sum to 15/16 and weighted DN to 15, giving 16 DN.
            for x,y,expected,status in ((.75,.75,16.,0),(1.25,1.25,-123.,2)):
                destination=Destination(1,1,(x-.5,1.,0.,y-.5,0.,1.),'EPSG:4326')
                r=session.warp_geolocation(cp.asarray(hole),lattice(hole.shape),
                    destination=destination,resampling='bilinear',source_nodata=0.,fill=-123.)
                assert r['bilinear'].pixels.get(stream=stream).item()==expected
                assert r['bilinear'].status.get(stream=stream).item()==status
                assert r['bilinear'].validity.get(stream=stream).item() & 1 == (status==0)
                checks.append('bilinear hole '+str((x,y)))
            e=2.**-52
            # Exact source X is 1/(1+e)+e/2 < 1; only column zero is valid.
            boundary=RegisteredGeolocationGrid(np.array([[0.,1.+e],[0.,1.+e]]),
                np.array([[0.,0.],[1.,1.]]),(2,2),(e/2.,0.),(1.,1.),convention='pixel_corner')
            r=session.warp_geolocation(cp.asarray(np.array([[10.,0.],[10.,0.]],np.float32)),
                boundary,destination=Destination(1,1,(.5,1.,0.,0.,0.,1.),'EPSG:4326'),
                resampling='bilinear',source_nodata=0.,fill=-123.)
            assert r['bilinear'].pixels.get(stream=stream).item()==10.
            assert r['bilinear'].status.get(stream=stream).item()==0
            assert r['bilinear'].validity.get(stream=stream).item() & 1 == 1
            checks.append('bilinear mapped pixel below exact integer')
            one=Destination(1,1,(-.5,1.,0.,-.5,0.,1.),'EPSG:4326')
            zeros=np.zeros((2,2),np.float64)
            for x,y,nodata,status,label in ((zeros,zeros,None,3,'continuum'),(np.full((2,2),np.nan),zeros,None,3,'unmarked nonfinite'),(np.full((2,2),-999.),zeros,-999.,1,'explicit hole')):
                g=RegisteredGeolocationGrid(x,y,source.shape,(0.,0.),(7.,5.),convention='pixel_corner',x_nodata=nodata)
                r=session.warp_geolocation(image,g,destination=one,fill=-77.)
                for plane in r.planes.values():
                    assert plane.status.get(stream=stream).item()==status
                    assert plane.pixels.get(stream=stream).item()==-77.
                checks.append(label)
            for x,y,q,label in ((np.array([[0.,0.],[0.,1.]]),np.array([[0.,1.],[1.,2.]]),(.1875,1.),'two isolated folded roots'),
                    (np.array([[0.,1.,0.],[0.,1.,0.]]),np.array([[0.,0.,0.],[1.,1.,1.]]),(.5,.5),'distinct overlapping cells')):
                g=RegisteredGeolocationGrid(x,y,source.shape,(0.,0.),(1.,1.),convention='pixel_corner')
                query=Destination(1,1,(q[0]-.5,1.,0.,q[1]-.5,0.,1.),'EPSG:4326')
                r=session.warp_geolocation(image,g,destination=query,fill=-77.)
                for plane in r.planes.values():
                    assert plane.status.get(stream=stream).item()==3
                    assert plane.pixels.get(stream=stream).item()==-77.
                checks.append(label)
            reject('source dtype',7,lambda:session.warp_geolocation(image.astype(cp.uint16),prepared,destination=d))
            reject('source strides',7,lambda:session.warp_geolocation(image[:,::-1],prepared,destination=d))
            reject('source shape',2,lambda:session.warp_geolocation(image[:4],prepared,destination=d))
            reject('mask unsupported',7,lambda:session.warp_geolocation(image,prepared,destination=d,source_mask=cp.ones((5,7),cp.uint8)))
            reject('resampler unsupported',7,lambda:session.warp_geolocation(image,prepared,destination=d,resampling='cubic'))
            reject('infinite fill',2,lambda:session.warp_geolocation(image,prepared,destination=d,fill=np.inf))
            reject('infinite nodata',2,lambda:session.warp_geolocation(image,prepared,destination=d,source_nodata=-np.inf))
            reject('singular affine',2,lambda:session.warp_geolocation(image,prepared,destination=Destination(7,5,(0.,1.,1.,0.,1.,1.),'EPSG:4326')))
            reject('source output alias',2,lambda:session.warp_geolocation(image,prepared,destination=d,resampling='nearest',out={'nearest':WarpPlane(image,cp.empty((5,7),cp.uint8),cp.zeros(5,cp.uint8))}))
            reject('strided output',7,lambda:session.warp_geolocation(image,prepared,destination=d,resampling='nearest',out={'nearest':WarpPlane(cp.empty((5,14),cp.float32)[:,::2],cp.empty((5,7),cp.uint8),cp.zeros(5,cp.uint8))}))
            reject('missing JP2 or unavailable codec',7 if a.decoded_only else 3,lambda:session.warp_geolocation('/tmp/no-such-local-warp.jp2',prepared,destination=d))
            r=session.warp_geolocation(image,prepared,destination=d)
            np.testing.assert_array_equal(r['nearest'].pixels.get(stream=stream),source)
            checks.append('reuse after failed preparation')
            raw=warp._Grid();raw.size=ct.sizeof(raw);raw.width=raw.height=2;raw.source_width=7;raw.source_height=5;raw.epsg=4326;raw.step[:]=[1.,1.]
            values=np.zeros((2,2),np.float64);raw.longitude=raw.latitude=values.ctypes.data;raw.longitude_bytes=raw.latitude_bytes=8
            target=ct.c_void_p()
            grid_receipt=warp._GridReceipt();grid_receipt.size=ct.sizeof(grid_receipt)
            reject('native bounded host grid extent',2,lambda:session._call('grid',session.handle,ct.byref(raw),ct.byref(target),ct.byref(grid_receipt)))
            assert not target.value
            raw.size-=1
            reject('native ABI size',2,lambda:session._call('grid',session.handle,ct.byref(raw),ct.byref(target),ct.byref(grid_receipt)))
            request=warp._Request();request.size=ct.sizeof(request)
            request.source_width,request.source_height=7,5
            request.width,request.height=7,5
            request.epsg,request.modes=4326,1
            request.transform[:]=[0.,1.,0.,0.,0.,1.]
            request.source=warp._Buffer(image.data.ptr,image.nbytes-1)
            receipt=warp._Receipt();receipt.size=ct.sizeof(receipt)
            reject('native source extent',2,lambda:session._call('run',session.handle,prepared.handle,ct.byref(request),ct.byref(receipt)))
            request.source.bytes=image.nbytes
            plane=WarpPlane.empty(d)
            request.output[0]=warp._Plane(*(warp._Buffer(v.data.ptr,v.nbytes) for v in (plane.pixels,plane.status,plane.validity)))
            host_source=np.empty(source.shape,np.float32)
            request.source=warp._Buffer(host_source.ctypes.data,host_source.nbytes)
            reject('native host source pointer',2,lambda:session._call('run',session.handle,prepared.handle,ct.byref(request),ct.byref(receipt)))
            request.source=warp._Buffer(image.data.ptr,image.nbytes)
            for field,host in (('pixels',host_source),('status',np.empty(source.shape,np.uint8)),('validity',np.empty(5,np.uint8))):
                original=getattr(request.output[0],field)
                original=warp._Buffer(original.pointer,original.bytes)
                setattr(request.output[0],field,warp._Buffer(host.ctypes.data,host.nbytes))
                reject('native host '+field+' pointer',2,lambda:session._call('run',session.handle,prepared.handle,ct.byref(request),ct.byref(receipt)))
                setattr(request.output[0],field,original)
            for buffer,label in ((request.source,'source'),(request.output[0].pixels,'pixels'),
                    (request.output[0].status,'status'),(request.output[0].validity,'validity')):
                original=buffer.pointer
                buffer.pointer=0
                reject('native null '+label,2,lambda:session._call('run',session.handle,prepared.handle,ct.byref(request),ct.byref(receipt)))
                if label in ('source','pixels'):
                    buffer.pointer=original+1
                    reject('native misaligned '+label,2,lambda:session._call('run',session.handle,prepared.handle,ct.byref(request),ct.byref(receipt)))
                buffer.pointer=original
            request.source.pointer=2**64-4
            reject('native source address overflow',2,lambda:session._call('run',session.handle,prepared.handle,ct.byref(request),ct.byref(receipt)))
            request.source.pointer=image.data.ptr
            driver=ct.CDLL('libcuda.so.1')
            driver.cuCtxCreate_v2.argtypes=[ct.POINTER(ct.c_void_p),ct.c_uint,ct.c_int]
            driver.cuMemAlloc_v2.argtypes=[ct.POINTER(ct.c_uint64),ct.c_size_t]
            driver.cuMemFree_v2.argtypes=[ct.c_uint64]
            driver.cuCtxDestroy_v2.argtypes=[ct.c_void_p]
            foreign=ct.c_void_p()
            foreign_pointer=ct.c_uint64()
            assert driver.cuCtxCreate_v2(ct.byref(foreign),0,cp.cuda.Device().id)==0
            try:
                assert driver.cuMemAlloc_v2(ct.byref(foreign_pointer),image.nbytes)==0
                cp.cuda.driver.ctxSetCurrent(session.context)
                for buffer,label in ((request.source,'source'),(request.output[0].pixels,'pixels'),
                        (request.output[0].status,'status'),(request.output[0].validity,'validity')):
                    original=buffer.pointer
                    buffer.pointer=foreign_pointer.value
                    reject('native foreign context '+label,2,lambda:session._call('run',session.handle,prepared.handle,ct.byref(request),ct.byref(receipt)))
                    buffer.pointer=original
            finally:
                cp.cuda.driver.ctxSetCurrent(foreign.value)
                if foreign_pointer.value:
                    assert driver.cuMemFree_v2(foreign_pointer)==0
                assert driver.cuCtxDestroy_v2(foreign)==0
                cp.cuda.driver.ctxSetCurrent(session.context)
            backings=[cp.full(source.size+2,-999.,cp.float32),cp.full(source.size+2,-999.,cp.float32),
                cp.full(source.size+2,255,cp.uint8),cp.full(7,255,cp.uint8)]
            interior_source=backings[0][1:-1].reshape(source.shape)
            interior_source[:]=image
            interior=WarpPlane(backings[1][1:-1].reshape(source.shape),backings[2][1:-1].reshape(source.shape),backings[3][1:-1])
            r=session.warp_geolocation(interior_source,prepared,destination=d,resampling='nearest',out={'nearest':interior})
            assert r['nearest'] is interior
            # WARP.md requires caller-owned validity tail bits to stay unchanged.
            for backing,expected in zip(backings,(np.r_[-999.,source.ravel(),-999.],np.r_[-999.,source.ravel(),-999.],
                    np.r_[255,np.zeros(source.size,np.uint8),255],np.full(7,255,np.uint8))):
                np.testing.assert_array_equal(backing.get(stream=stream),expected)
            checks.append('interior source and output pointers/full backings/tail bits/caller identity')
            request.output[0].pixels.bytes-=1
            reject('native destination extent',2,lambda:session._call('run',session.handle,prepared.handle,ct.byref(request),ct.byref(receipt)))
            request.output[0].pixels.bytes=2**63
            reject('native declared allocation extent',2,lambda:session._call('run',session.handle,prepared.handle,ct.byref(request),ct.byref(receipt)))
            reject('invalid event type',2,lambda:session.warp_geolocation(image,prepared,destination=d,producer_event=17))
            context=cp.cuda.driver.ctxGetCurrent()
            cp.cuda.driver.ctxSetCurrent(0)
            try:
                reject('current context drift',2,lambda:session.warp_geolocation(image,prepared,destination=d))
            finally:
                cp.cuda.driver.ctxSetCurrent(context)
            class ReentrantModes(tuple):
                def __iter__(self):
                    reject('reentrant session busy',6,lambda:session.warp_geolocation(image,prepared,destination=d))
                    return super().__iter__()
            r=session.warp_geolocation(image,prepared,destination=d,resampling=ReentrantModes(('nearest',)))
            np.testing.assert_array_equal(r['nearest'].pixels.get(stream=stream),source)
        del session,prepared
        gc.collect()
        np.testing.assert_array_equal(r['nearest'].pixels.get(stream=stream),source)
        checks.append('durable results after session close')
        reject('default stream',2,lambda:WarpSession(**dict(options,stream=cp.cuda.Stream.null)))
        reject('missing inverse DSO',7,lambda:WarpSession(**dict(options,inverse_library='/tmp/absent-local-inverse.so')))
        reject('zero dimensions',2,lambda:Destination(0,5,(0.,1.,0.,0.,0.,1.),'EPSG:4326'))
        reject('extent overflow',2,lambda:Destination(2**62,5,(0.,1.,0.,0.,0.,1.),'EPSG:4326'))
        reject('bad CRS',2,lambda:Destination(7,5,(0.,1.,0.,0.,0.,1.),'bad'))
        reject('unsupported grid CRS',7,lambda:RegisteredGeolocationGrid(values,values,(5,7),(0.,0.),(1.,1.),crs='EPSG:3857'))
        reject('zero step',2,lambda:RegisteredGeolocationGrid(values,values,(5,7),(0.,0.),(0.,1.)))
        reject('grid dtype',7,lambda:RegisteredGeolocationGrid(values.astype(np.float32),values,(5,7),(0.,0.),(1.,1.)))
        reject('grid stride',7,lambda:RegisteredGeolocationGrid(values[:,::-1],values,(5,7),(0.,0.),(1.,1.)))
        if a.fault_inverse:
            with WarpSession(**dict(options,inverse_library=a.fault_inverse)) as broken:
                reject('partial inverse submission drains and fails',3,lambda:broken.warp_geolocation(image,lattice(source.shape),destination=d))
            with WarpSession(**options) as restored:
                r=restored.warp_geolocation(image,lattice(source.shape),destination=d)
                np.testing.assert_array_equal(r['nearest'].pixels.get(stream=stream),source)
            checks.append('positive restored after native partial failure')
        if a.close_interposer:
            interposer=ct.CDLL(str(a.close_interposer))
            control=interposer.cugeo_test_close_failure
            control.argtypes=[ct.c_int];control.restype=None
            closing=WarpSession(**options)
            closing_grid=closing.prepare_grid(lattice(source.shape))
            context=cp.cuda.driver.ctxGetCurrent()
            cp.cuda.driver.ctxSetCurrent(0)
            try:
                reject('grid close precondition retains slot',2,closing_grid.close)
                assert closing_grid.handle.value
            finally:
                cp.cuda.driver.ctxSetCurrent(context)
            closing_grid.close()
            assert not closing_grid.handle.value
            control(1)
            try:
                reject('post-consumption cleanup error',3,closing.close)
                assert not closing.handle.value
            finally:
                control(0)
            closing.close()
            checks.append('consumed close slot makes retry safe')
    skips=[]
    if not a.fault_inverse:skips.append('partial inverse submission fault DSO')
    if not a.close_interposer:skips.append('post-consumption close cleanup error interposer')
    if a.decoded_only:
        assert 'nvjpeg' not in Path('/proc/self/maps').read_text().lower()
        checks.append('no codec library loaded')
    a.output.write_text(json.dumps(dict(passed=True,tier='on demand',checks=checks,count=len(checks),skips=skips),indent=2)+'\n')
    print('PASS',len(checks),'callable API cases')


if __name__=='__main__':
    main()
    release_cupy_pools()
