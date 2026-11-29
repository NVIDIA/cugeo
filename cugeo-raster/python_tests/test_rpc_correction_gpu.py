# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand actual CUDA corrections, pixels and retained completion owners."""

from fractions import Fraction
import json
import os
import unittest

import numpy as np
try:
    import cupy as cp
except ImportError:
    cp=None

from cugeo.raster.lowlevel import CorrectedRPCTransformer
from python_tests.test_rpc_correction import load_data,make_plan
from python_tests import test_rpc_transform_gpu as point_tests

_Produced=point_tests._Produced

CORRECTION=(.25,1.25,.125,-.5,-.25,.75)


@unittest.skipUnless(os.environ.get("CUGEO_RASTER_RPC_CUDA_TESTS") == "1" and cp is not None,"on-demand corrected RPC CUDA qualification")
class CorrectedRpcDeviceTests(point_tests.RpcDeviceTests):
    cross_stream_retirement = True

    @staticmethod
    def expected_image_coordinates(columns, rows):
        a,b,c,d,e,f=CORRECTION
        line,sample=rows-.5,columns-.5
        return d+e*line+f*sample+.5,a+b*line+c*sample+.5

    @staticmethod
    def transformer(metadata,**options):
        return CorrectedRPCTransformer(metadata,CORRECTION,**options)

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.corrected=load_data()
        a,b,c,d,e,f=map(Fraction,CORRECTION)
        for case in cls.data["cases"]:
            if case["direction"] != "forward":continue
            for i,(x,y) in enumerate(zip(case["out_x"],case["out_y"])):
                if x is None:continue
                line,sample=Fraction(y)-Fraction(1,2),Fraction(x)-Fraction(1,2)
                case["out_x"][i]=float(d+e*line+f*sample+Fraction(1,2))
                case["out_y"][i]=float(a+b*line+c*sample+Fraction(1,2))

    def test_independent_corrections_coordinate_matrix(self):
        data=self.corrected
        ground=np.asarray(data["points"]).T
        h,w=data["shape"];gt=data["transform"]
        x,y=np.meshgrid(gt[0]+gt[1]*(np.arange(w)+.5),gt[3]+gt[5]*(np.arange(h)+.5))
        z=100+2*(x-10)-3*(y-20)
        ground=np.concatenate((ground,np.stack((x.ravel(),y.ravel(),z.ravel()))),axis=1)
        for argument in (None,0,1,2,cp.cuda.Stream(non_blocking=True)):
            current=cp.cuda.Stream(non_blocking=True)
            with current:
                producer=cp.cuda.Stream(non_blocking=True)
                with producer:inputs=tuple(cp.asarray(v,dtype=cp.float64) for v in ground)
                produced=tuple(_Produced(v,producer) for v in inputs)
                for case in data["cases"]:
                    expected=np.concatenate((np.asarray(case["expected"]),np.asarray(case["coordinates"]).reshape(-1,2)))
                    with self.subTest(correction=case["correction"],stream=str(argument)), CorrectedRPCTransformer(data["metadata"],case["correction"]) as owner:
                        for supplied in (False,True):
                            output=(cp.empty(ground.shape[1],dtype=cp.float64),cp.empty(ground.shape[1],dtype=cp.float64)) if supplied else None
                            status=cp.empty(ground.shape[1],dtype=cp.uint8) if supplied else None
                            a,b,s=owner.transform(*produced,out=output,status=status,stream=argument)
                            # Completion is observed on every selected execution stream before reads.
                            selected=current if argument is None else cp.cuda.Stream.null if argument==0 else cp.cuda.ExternalStream(1) if argument==1 else cp.cuda.Stream.ptds if argument==2 else argument
                            selected.synchronize()
                            if supplied:self.assertIs(a,output[0]);self.assertIs(b,output[1]);self.assertIs(s,status)
                            np.testing.assert_allclose(np.stack((a.get(),b.get()),axis=1),expected,rtol=0,atol=1e-10)
                            np.testing.assert_array_equal(s.get(),0)
                with CorrectedRPCTransformer(data["metadata"],(0,float("1.7976931348623157e308"),0,0,0,1)) as owner:
                    a,b,s=owner.transform(*produced,stream=current)
                    current.synchronize()
                    np.testing.assert_array_equal(s.get(),1)
                    self.assertTrue(np.isnan(a.get()).all());self.assertTrue(np.isnan(b.get()).all())
                with CorrectedRPCTransformer(data["metadata"]) as owner:
                    with self.assertRaises(ValueError):owner.transform(*tuple(_Produced(v,cp.cuda.Stream.null) for v in inputs),stream=current)
                domain=dict(data["metadata"])
                domain["LINE_DEN_COEFF"]="1 -1 "+"0 "*18
                with CorrectedRPCTransformer(domain,(0,0,0,0,0,0),RPC_DEM_MISSING_VALUE=123) as owner:
                    x=cp.asarray([10.,10.25],dtype=cp.float64)
                    y=cp.full(2,20.,dtype=cp.float64);z=cp.full(2,100.,dtype=cp.float64)
                    a,b,s=owner.transform(x,y,z,stream=current)
                    current.synchronize()
                    np.testing.assert_array_equal(s.get(),[0,1])
                    self.assertEqual(float(a.get()[0]),.5)
                    self.assertTrue(np.isnan(a.get()[1]) and np.isnan(b.get()[1]))

    def test_pixel_failures_are_typed_before_fill(self):
        data=self.corrected;h,w=data["shape"]
        stream=cp.cuda.Stream(non_blocking=True)
        with stream:
            for parameters,nonfinite_dem,expected in (((0,np.finfo(float).max,0,0,0,1),False,5),(CORRECTION,True,4)):
                sensor,terrain,plan=make_plan(data,{"correction":parameters})
                try:
                    with plan.prepare_cuda() as prepared:
                        tile=(0,0,w,h);layout=prepared.scratch_layout(tile)
                        scratch=cp.empty(layout["bytes"],dtype=cp.uint8);status=cp.empty(h*w,dtype=cp.uint8)
                        dem=cp.full(np.shape(data["dem"]),np.nan,dtype=cp.float64) if nonfinite_dem else cp.asarray(data["dem"],dtype=cp.float64)
                        output=cp.empty((h,w),dtype=cp.uint16)
                        with prepared.plan_geometry(dem,tile=tile,scratch=scratch,status=status,stream=stream) as geometry:
                            geometry.wait()
                            self.assertIsNone(geometry.source_window)
                            with geometry.sample(None,output,stream=stream) as execution:
                                execution.wait()
                                np.testing.assert_array_equal(output.get(),65535)
                                np.testing.assert_array_equal(status.get(),expected)
                finally:plan.close();terrain.close();sensor.close()

    def _foreign_producer_refusal(self, phase):
        data=self.corrected;h,w=data["shape"]
        stream=cp.cuda.Stream(non_blocking=True)
        with stream:
            sensor,terrain,plan=make_plan(data,data["cases"][1])
            try:
                with plan.prepare_cuda() as prepared:
                    tile=(0,0,w,h);layout=prepared.scratch_layout(tile)
                    scratch=cp.full(layout["bytes"],123,dtype=cp.uint8)
                    status=cp.full(h*w,77,dtype=cp.uint8)
                    dem=cp.asarray(data["dem"],dtype=cp.float64)
                    output=cp.full((h,w),999,dtype=cp.uint16)
                    geometry=None
                    try:
                        if phase=="sample":
                            geometry=prepared.plan_geometry(dem,tile=tile,scratch=scratch,status=status,stream=stream)
                            geometry.wait()
                            sx,sy,sw,sh=geometry.source_window
                        stream.synchronize()
                        before_status=status.get();before_scratch=scratch.get();before_output=output.get()
                        for producer in (cp.cuda.Stream.null,cp.cuda.Stream.ptds,cp.cuda.Stream(non_blocking=True)):
                            published=cp.cuda.ExternalStream(1) if producer.ptr==0 else producer
                            with producer:
                                foreign=cp.asarray(data["dem"],dtype=cp.float64) if phase=="geometry" else cp.asarray(np.asarray(data["source"],dtype=np.uint16)[sy:sy+sh,sx:sx+sw])
                            producer.synchronize()
                            borrowed=_Produced(foreign,published)
                            with self.subTest(phase=phase,producer=published.ptr):
                                try:
                                    result=prepared.plan_geometry(borrowed,tile=tile,scratch=scratch,status=status,stream=stream) if phase=="geometry" else geometry.sample(borrowed,output,stream=stream)
                                except ValueError as error:
                                    self.assertIn("terrain" if phase=="geometry" else "source",str(error))
                                else:
                                    result.close()
                                    self.fail("foreign producer admitted")
                                np.testing.assert_array_equal(status.get(),before_status)
                                np.testing.assert_array_equal(scratch.get(),before_scratch)
                                np.testing.assert_array_equal(output.get(),before_output)
                    finally:
                        if geometry is not None:geometry.close()
            finally:plan.close();terrain.close();sensor.close()

    def test_geometry_refuses_foreign_producers_before_submission(self):
        self._foreign_producer_refusal("geometry")

    def test_sampling_refuses_foreign_producers_before_submission(self):
        self._foreign_producer_refusal("sample")

    def test_composed_pixels_whole_tiled_and_current_stream(self):
        data=self.corrected
        h,w=data["shape"]
        for argument in (None,0,1,2,cp.cuda.Stream(non_blocking=True)):
            current=cp.cuda.Stream(non_blocking=True)
            with current:
                producer=cp.cuda.Stream(non_blocking=True)
                with producer:
                    image=cp.asarray(data["source"],dtype=cp.uint16)
                    dem=cp.asarray(data["dem"],dtype=cp.float64)
                ready=cp.cuda.Event();ready.record(producer)
                selected=current if argument is None else cp.cuda.Stream.null if argument in (0,1) else cp.cuda.Stream.ptds if argument==2 else argument
                selected.wait_event(ready)
                published=cp.cuda.ExternalStream(1) if selected.ptr==0 else selected
                image,dem=_Produced(image,published),_Produced(dem,published)
                for case in data["cases"]:
                    sensor,terrain,plan=make_plan(data,case)
                    try:
                        with plan.prepare_cuda() as prepared:
                            for tw,th in ((w,h),(3,2)):
                                for y in range(0,h,th):
                                    for x in range(0,w,tw):
                                        tile=(x,y,min(tw,w-x),min(th,h-y));_,_,ww,hh=tile
                                        layout=prepared.scratch_layout(tile)
                                        with selected:
                                            scratch=_Produced(cp.empty(layout["bytes"],dtype=cp.uint8),published)
                                            status=_Produced(cp.empty(ww*hh,dtype=cp.uint8),published)
                                            validity=_Produced(cp.full((ww*hh+7)//8,255,dtype=cp.uint8),published)
                                            output=_Produced(cp.empty((hh,ww),dtype=cp.uint16),published)
                                        with prepared.plan_geometry(dem,tile=tile,scratch=scratch,status=status,stream=argument) as geometry:
                                            geometry.wait()
                                            if geometry.source_window is not None:
                                                sx,sy,sw,sh=geometry.source_window
                                                source=_Produced(image.array[sy:sy+sh,sx:sx+sw],published)
                                                origin=(sx,sy)
                                            else:source=None;origin=None
                                            with geometry.sample(source,output,source_origin=origin,destination_validity=validity,stream=argument) as execution:
                                                geometry.close()
                                                del scratch
                                                result=execution.wait()
                                                self.assertIs(result.data,output)
                                                np.testing.assert_array_equal(output.array.get(),np.asarray(case["pixels"])[y:y+hh,x:x+ww])
                                                expected=np.asarray(case["status"])[y:y+hh,x:x+ww]
                                                np.testing.assert_array_equal(status.array.get().reshape(hh,ww),expected)
                                                np.testing.assert_array_equal(np.unpackbits(validity.array.get(),bitorder="little",count=ww*hh).reshape(hh,ww),expected==0)
                                                if ww*hh%8:self.assertEqual(int(validity.array.get()[-1])>>(ww*hh%8),255>>(ww*hh%8))
                    finally:plan.close();terrain.close();sensor.close()


if __name__ == "__main__":unittest.main()
