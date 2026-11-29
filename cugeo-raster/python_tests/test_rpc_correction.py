# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier corrected geometry from independent exact input equations."""

import ctypes as ct
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import cugeo.raster as raster
from cugeo.raster.lowlevel import CorrectedRPCTransformer, RpcModel, Terrain, Orthorectify
from cugeo.raster.rpc import RPC
from cugeo.raster.transform import RPCTransformer
from cugeo.raster.errors import CugeoRasterError, RPCError, UnsupportedError
from cugeo.raster._ffi.errors import error_record

DATA=Path(__file__).resolve().parents[1]/"tests/data/rpc_corrections.json"


def load_data():
    subprocess.run([sys.executable,str(DATA.parents[2]/"scripts/generate_rpc_corrections.py"),"--check"],check=True)
    return json.loads(DATA.read_text())["payload"]


def make_plan(data,case):
    sensor=RpcModel(data["values"],correction=case["correction"])
    terrain=Terrain(shape=np.shape(data["dem"]),transform=raster.Affine.from_gdal(*data["dem_transform"]),
                    crs=4326,dtype="float64",resampling=raster.enums.Resampling.bilinear)
    plan=Orthorectify(sensor,terrain,source_shape=np.shape(data["source"]),destination_shape=data["shape"],
                     dtype="uint16",destination_transform=raster.Affine.from_gdal(*data["transform"]),
                     destination_crs=4326,resampling=raster.enums.Resampling.nearest,source_nodata=0,output_fill=65535)
    return sensor,terrain,plan


class CorrectedRpcTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.data=load_data()

    def test_points_inverse_shapes_status_and_identity(self):
        xyz=np.asarray(self.data["points"]).T
        for case in self.data["cases"]:
            with self.subTest(correction=case["correction"]), CorrectedRPCTransformer(self.data["metadata"],case["correction"],RPC_PIXEL_ERROR_THRESHOLD=1e-10,RPC_MAX_ITERATIONS=100) as owner:
                rows,cols=owner.rowcol(*xyz,op=lambda v:v)
                expected=np.asarray(case["expected"])
                np.testing.assert_allclose(np.stack((cols,rows),axis=1),expected,rtol=0,atol=1e-10)
                np.testing.assert_array_equal(owner.rowcol(*xyz),np.floor(expected.T[::-1]).astype(np.int64))
                scalar=owner.rowcol(*xyz[:,0],op=lambda v:v)
                np.testing.assert_allclose(scalar,expected[0,::-1],rtol=0,atol=1e-10)
                self.assertEqual(owner.rowcol([],0)[0].shape,(0,))
                if case["inverse"]:
                    np.testing.assert_allclose(owner.xy(expected[:,1],expected[:,0],xyz[2],offset="ul"),xyz[:2],rtol=0,atol=1e-9)
                else:
                    for rows,cols in ((expected[:,1],expected[:,0]),([],[])):
                        with self.assertRaises(UnsupportedError) as caught:owner.xy(rows,cols,offset="ul")
                        self.assertEqual(caught.exception.code,2)
            self.assertTrue(owner.closed)
            owner.close()
            with self.assertRaises(ValueError):owner.rowcol(10,20)
        with CorrectedRPCTransformer(self.data["metadata"]) as corrected, RPCTransformer(self.data["metadata"]) as plain:
            np.testing.assert_array_equal(corrected.rowcol(*xyz,op=lambda v:v),plain.rowcol(*xyz,op=lambda v:v))
        with CorrectedRPCTransformer(self.data["metadata"],(0,1e-320,0,0,0,1)) as owner:
            owner.rowcol(10,20)
            with self.assertRaises(UnsupportedError) as caught:owner.xy(0,0)
            self.assertEqual(caught.exception.code,2)

    def test_metadata_serialization_and_finite_admission(self):
        value=RPC._from_native(self.data["values"])
        for case in self.data["cases"]:
            with RpcModel(value,correction=case["correction"]) as model:
                self.assertEqual(model.explain()["image_correction"],case["correction"])
                if case["correction"] == [0,1,0,0,0,1]:
                    self.assertEqual(model.geotiff_values,tuple(self.data["values"]))
                else:
                    with self.assertRaises(UnsupportedError) as caught:model.geotiff_values
                    self.assertEqual(caught.exception.code,2)
                    required=ct.c_size_t(999);error=error_record();buffer=(ct.c_double*92)(*([123.]*92))
                    from cugeo.raster._ffi.library import _lib
                    code=_lib().cugeo_raster_sensor_model_rpc_values(model._model,buffer,92,ct.byref(required),ct.byref(error))
                    self.assertEqual(code,2);self.assertEqual(required.value,0)
                    self.assertEqual(list(buffer),[123.]*92)
                for ground,expected in zip(self.data["points"],case["expected"]):
                    observed=model.evaluate(*ground)
                    self.assertEqual(observed.status,0)
                    np.testing.assert_allclose((observed.sample,observed.line),expected,rtol=0,atol=1e-10)
        self.assertEqual(value.to_dict(),RPC._from_native(self.data["values"]).to_dict())
        for invalid in (np.nan,np.inf,-np.inf):
            for i in range(6):
                params=[0.,1.,0.,0.,0.,1.];params[i]=invalid
                for create in (lambda:CorrectedRPCTransformer(value,params),lambda:RpcModel(value,correction=params)):
                    with self.assertRaises(RPCError) as caught:create()
                    self.assertEqual(caught.exception.code,1)
        with self.assertRaises(ValueError):CorrectedRPCTransformer(value,[1,2])

    def test_numerical_failure_is_not_fill_or_callback_success(self):
        value=RPC._from_native(self.data["values"])
        with CorrectedRPCTransformer(value,(0,sys.float_info.max,0,0,0,1)) as owner:
            with self.assertRaises(CugeoRasterError) as caught:
                owner.rowcol(10,20,op=lambda v:self.fail("failed coordinate reached callback"))
            self.assertIsNone(caught.exception.code)
            self.assertEqual(caught.exception.context["failures"],[{"position":0,"cause":"numerical","status":1}])
        value.line_den_coeff=[1.,-1.]+[0.]*18
        with CorrectedRPCTransformer(value,(0,0,0,0,0,0),RPC_DEM_MISSING_VALUE=1) as owner:
            with self.assertRaises(CugeoRasterError) as caught:owner.rowcol([10,10.25],20)
            self.assertIsNone(caught.exception.code)
            self.assertEqual(caught.exception.context["failures"][0]["position"],1)
            self.assertEqual(caught.exception.context["failures"][0]["status"],1)

    def test_stopping_residual_in_corrected_image_pixels(self):
        from fractions import Fraction
        from scripts.generate_rpc_corrections import model,image
        for correction in ((0,1e6,2e5,0,-3e5,7e5),(0,.001,.0002,0,-.0003,.0007)):
            truth=(Fraction(161,16),Fraction(319,16),Fraction(130))
            target=image(model(),truth,tuple(map(Fraction,correction)))
            with CorrectedRPCTransformer(self.data["metadata"],correction) as owner:
                actual=owner.xy(float(target[1]),float(target[0]),float(truth[2]),offset="ul")
            observed=image(model(),(*map(Fraction,actual),truth[2]),tuple(map(Fraction,correction)))
            self.assertLess(max(abs(float(a-b)) for a,b in zip(observed,target)),.1)

    def test_corrected_inverse_shared_dem_height_options(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"plane.tif"
            dem=np.asarray(self.data["dem"],dtype=np.float64)
            with raster.open(path,"w",driver="GTiff",width=dem.shape[1],height=dem.shape[0],count=1,dtype="float64",
                             transform=raster.Affine.from_gdal(*self.data["dem_transform"]),crs=4326) as writer:
                writer.write(dem,indexes=1)
            xyz=np.asarray(self.data["points"]).T
            z=xyz[2]-13-.25*(100+2*(xyz[0]-10)-3*(xyz[1]-20))
            for case in self.data["cases"]:
                expected=np.asarray(case["expected"])
                with CorrectedRPCTransformer(self.data["metadata"],case["correction"],RPC_DEM=path,RPC_HEIGHT=13,
                         RPC_HEIGHT_SCALE=.25,RPC_DEMINTERPOLATION="bilinear",RPC_PIXEL_ERROR_THRESHOLD=1e-10,RPC_MAX_ITERATIONS=100) as owner:
                    np.testing.assert_allclose(owner.rowcol(*xyz[:2],z,op=lambda v:v),expected.T[::-1],rtol=0,atol=1e-10)
                    if case["inverse"]:
                        np.testing.assert_allclose(owner.xy(expected[:,1],expected[:,0],z,offset="ul"),xyz[:2],rtol=0,atol=1e-9)

    def test_inverse_success_requires_corrected_residual_before_raw_corner_rounding(self):
        values=[0.]*92
        values[:12]=[-1,-1,1e-20,1e-20,0,0,0,1,1,1,1,1]
        values[14]=values[32]=values[53]=values[72]=1.
        with CorrectedRPCTransformer(RPC._from_native(values),(0,1e20,0,0,0,1e20)) as owner:
            np.testing.assert_array_equal(owner.rowcol(0,0,op=lambda v:v),(1.5,1.5))
            try:ground=owner.xy(0,0)
            except CugeoRasterError as error:
                self.assertIsNone(error.code)
                self.assertEqual(error.context["failures"][0]["status"],2)
            else:
                self.assertLess(max(abs((coordinate+1e-20)*1e20) for coordinate in ground),.1)

    @unittest.skipUnless(raster.diagnostics.capabilities().get("orthorect_host"),"orthorectification feature required")
    def test_host_corrected_warp_pixels_whole_and_tiles(self):
        source=np.asarray(self.data["source"],dtype=np.uint16);dem=np.asarray(self.data["dem"],dtype=np.float64)
        for case in self.data["cases"]:
            sensor,terrain,plan=make_plan(self.data,case)
            try:
                whole=plan.warp(source,dem,return_status=True)
                np.testing.assert_array_equal(whole.data,case["pixels"])
                np.testing.assert_array_equal(whole.status,case["status"])
                np.testing.assert_array_equal(whole.validity,np.asarray(case["status"])==0)
                h,w=self.data["shape"]
                for y in range(0,h,2):
                    for x in range(0,w,3):
                        tile=(x,y,min(3,w-x),min(2,h-y));xx,yy,ww,hh=tile
                        with plan.plan_geometry(dem,tile=tile) as geometry:
                            destination=np.full((hh,ww),99,dtype=np.uint16)
                            bits=np.full((ww*hh+7)//8,255,dtype=np.uint8)
                            if geometry.source_window is not None:
                                sx,sy,sw,sh=geometry.source_window
                                result=geometry.sample(source[sy:sy+sh,sx:sx+sw],destination,destination_validity=bits)
                            else:result=geometry.sample(None,destination,destination_validity=bits)
                            self.assertIs(result.data,destination)
                            np.testing.assert_array_equal(result.data,np.asarray(case["pixels"])[yy:yy+hh,xx:xx+ww])
                            np.testing.assert_array_equal(result.status,np.asarray(case["status"])[yy:yy+hh,xx:xx+ww])
                            if ww*hh%8:self.assertEqual(int(bits[-1])>>(ww*hh%8),255>>(ww*hh%8))
            finally:plan.close();terrain.close();sensor.close()

    @unittest.skipUnless(raster.diagnostics.capabilities().get("orthorect_host"),"orthorectification feature required")
    def test_corrected_pixel_numerical_and_terrain_status_survive_fill(self):
        for parameters,nonfinite_dem,status in (((0,sys.float_info.max,0,0,0,1),False,5),((.25,1.25,.125,-.5,-.25,.75),True,4)):
            sensor,terrain,plan=make_plan(self.data,{"correction":parameters})
            dem=np.full(np.shape(self.data["dem"]),np.nan) if nonfinite_dem else np.asarray(self.data["dem"])
            try:
                result=plan.warp(np.asarray(self.data["source"],dtype=np.uint16),dem,return_status=True)
                np.testing.assert_array_equal(result.data,65535)
                np.testing.assert_array_equal(result.status,status)
                np.testing.assert_array_equal(result.validity,False)
            finally:plan.close();terrain.close();sensor.close()


if __name__ == "__main__":unittest.main()
