# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier point coordinates against pinned GDAL and independent affine RPCs."""

import ctypes as ct
import json
import math
import os
from pathlib import Path
import subprocess
import struct
import sys
import tempfile
import unittest

import numpy as np
import cugeo.raster as raster
from cugeo.raster import transform
from cugeo.raster.enums import TransformMethod
from cugeo.raster.errors import CugeoRasterError, UnsupportedError
from cugeo.raster.rpc import RPC
from cugeo.raster._ffi.errors import error_record

DATA = Path(__file__).resolve().parents[1]/"tests/data/rpc_transforms.json"


class RpcTransformTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        subprocess.run([sys.executable, str(DATA.parents[2]/"scripts/generate_rpc_transforms.py"), "--check"], check=True)

    def setUp(self):
        self.data = json.loads(DATA.read_text())["payload"]
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.dem = Path(self.directory.name)/"dem.tif"
        self.dem.write_bytes(bytes.fromhex(self.data["dem"]))
        self.vertical_dem = Path(self.directory.name)/"vertical-dem.tif"
        self.vertical_dem.write_bytes(bytes.fromhex(self.data["resources"]["dem_vertical"]))
        (Path(self.directory.name)/"us_nga_egm96_15.tif").write_bytes(bytes.fromhex(self.data["resources"]["geoid"]))
        self.nonfinite_dem=Path(self.directory.name)/"nonfinite-dem.tif"
        self.nonfinite_dem.write_bytes(bytes.fromhex(self.data["resources"]["dem_nonfinite"]))
        self.projected_dem=Path(self.directory.name)/"projected-dem.tif"
        self.projected_dem.write_bytes(bytes.fromhex(self.data["resources"]["dem_projected"]))
        self.override_dem=Path(self.directory.name)/"override-dem.tif"
        self.override_dem.write_bytes(bytes.fromhex(self.data["resources"]["dem_override"]))
        self.paths={"$PROJECTED_DEM":str(self.projected_dem),"$OVERRIDE_DEM":str(self.override_dem),"$DEM":str(self.dem),"$VERTICAL_DEM":str(self.vertical_dem),"$GRID_DIRECTORY":self.directory.name,"$NONFINITE_DEM":str(self.nonfinite_dem)}
        for key,name in (("dem_global","global/dem.tif"),("geoid_global","global/us_nga_egm96_15.tif"),("dem_boost","boost.tif")):
            path=Path(self.directory.name)/name;path.parent.mkdir(exist_ok=True)
            path.write_bytes(bytes.fromhex(self.data["resources"][key]))
        self.paths.update({"$GLOBAL_DEM":str(Path(self.directory.name)/"global/dem.tif"),"$GLOBAL_GRID_DIRECTORY":str(Path(self.directory.name)/"global"),"$BOOST_DEM":str(Path(self.directory.name)/"boost.tif")})

    def test_masked_device_inputs_are_capability_refusals(self):
        from cugeo.raster.lowlevel import CorrectedRPCTransformer

        class Field:
            def __init__(self, **metadata):
                self.__cuda_array_interface__ = dict(
                    shape=(2,), typestr="<f8", data=(4096, False),
                    version=3, stream=None, **metadata)

        boolean_mask = Field()
        boolean_mask.__cuda_array_interface__.update(typestr="|b1", data=(8192, True))
        for constructor in (transform.RPCTransformer, CorrectedRPCTransformer):
            with constructor(self.identity()) as owner:
                for axis in range(3):
                    for mask in (False, {}, boolean_mask):
                        fields = [Field(), Field(), Field()]
                        fields[axis] = Field(mask=mask)
                        with self.subTest(owner=constructor.__name__, axis=axis,
                                          mask=type(mask).__name__):
                            with self.assertRaises(UnsupportedError) as caught:
                                owner.transform(*fields, stream=0)
                            self.assertIs(type(caught.exception), UnsupportedError)

    def test_device_vector_mask_admission_preserves_descriptors(self):
        from cugeo.raster._rpc_cuda import _vector
        class Field:
            pass

        for dtype, writable in (("float64", False), ("float64", True), ("uint8", True)):
            field = Field()
            descriptor = dict(shape=(2,), typestr=np.dtype(dtype).str,
                              data=(4096, False), version=3, stream=None)
            boolean_mask = Field()
            boolean_mask.__cuda_array_interface__ = dict(
                shape=(2,), typestr="|b1", data=(8192, True), version=3)
            for mask in (False, {}, boolean_mask):
                field.__cuda_array_interface__ = dict(descriptor, mask=mask)
                with self.subTest(dtype=dtype, writable=writable, mask=type(mask).__name__):
                    with self.assertRaises(UnsupportedError) as caught:
                        _vector(field, dtype, writable)
                    self.assertIs(type(caught.exception), UnsupportedError)
            for metadata in ({}, {"mask": None}):
                field.__cuda_array_interface__ = dict(descriptor, **metadata)
                pointer, count, interface = _vector(field, dtype, writable)
                self.assertEqual((pointer, count), (4096, 2))
                self.assertIs(interface, field.__cuda_array_interface__)
            field.__cuda_array_interface__ = dict(descriptor, version=1)
            with self.assertRaises(TypeError):
                _vector(field, dtype, writable)

    def test_native_error_aliases_leave_controls_untouched(self):
        with transform.RPCTransformer(self.identity()) as owner:
            library=owner._library
            error=error_record();slot=ct.cast(ct.byref(error),ct.POINTER(ct.c_void_p))
            complete=ct.cast(ct.byref(error),ct.POINTER(ct.c_uint32))
            x=ct.cast(ct.byref(error),ct.POINTER(ct.c_double))
            values=(ct.c_double*2)(0,0);a=(ct.c_double*2)();b=(ct.c_double*2)();status=(ct.c_uint8*2)()
            controls=[
                ("create",lambda:library.cugeo_raster_rpc_transformer_create(b"invalid",b"[]",0,0,None,slot,ct.byref(error))),
                ("cuda",lambda:library.cugeo_raster_rpc_transformer_cuda(None,0,0,None,None,None,None,None,None,0,1,slot,ct.byref(error))),
                ("query",lambda:library.cugeo_raster_rpc_execution_query(None,complete,ct.byref(error))),
                ("host",lambda:library.cugeo_raster_rpc_transformer_host(owner._handle,0,0,2,x,values,values,a,b,status,ct.byref(error)))]
            for name,call in controls:
                with self.subTest(control=name):
                    ct.memset(ct.byref(error),0xA5,ct.sizeof(error));before=bytes(error)
                    self.assertEqual(call(),1)
                    self.assertEqual(bytes(error),before)

    def test_native_constructor_rejects_correction_and_text_control_aliases(self):
        from cugeo.raster._ffi.library import _lib
        library = _lib()
        correction = (ct.c_double * 6)(2, 1, 0, 0, 0, 1)
        metadata = ct.create_string_buffer(b"[]", 64)
        options = ct.create_string_buffer(b"[]", 64)
        error = error_record()
        output = ct.c_void_p()
        cases = (
            (correction, metadata, options, ct.cast(correction, ct.POINTER(ct.c_void_p)), ct.byref(error)),
            (error, metadata, options, ct.byref(output), ct.byref(error)),
            (metadata, metadata, options, ct.cast(metadata, ct.POINTER(ct.c_void_p)), ct.byref(error)),
            (options, metadata, options, ct.cast(options, ct.POINTER(ct.c_void_p)), ct.byref(error)),
        )
        for backing, model, settings, slot, failure in cases:
            with self.subTest(backing=type(backing).__name__):
                before = bytes(backing)
                pointer = ct.cast(ct.byref(error) if backing is error else correction, ct.POINTER(ct.c_double))
                self.assertEqual(library.cugeo_raster_rpc_transformer_create(model, settings, 0, 1, pointer, slot, failure), 1)
                self.assertEqual(bytes(backing), before)

    def test_native_preparation_and_inverse_policy_are_independent(self):
        grid=self.data["dem_transform"]
        ground=(grid[0]+grid[1],grid[3]+grid[5])
        domain=self.identity().to_gdal()
        domain.update(LAT_OFF=str(ground[1]),LINE_OFF=str(ground[1]),
                      LONG_OFF=str(ground[0]),SAMP_OFF=str(ground[0]))
        metadata=json.dumps(list(domain.items())).encode()
        with transform.RPCTransformer(self.identity()) as selected:
            library=selected._library
            options=json.dumps([["RPC_DEM",str(self.dem)]]).encode()
            for policy in (0,1):
                for preparation in (0,1):
                    for correction in (None,(ct.c_double*6)(2,1,0,-3,0,1)):
                        with self.subTest(policy=policy,preparation=preparation,corrected=correction is not None):
                            owner=ct.c_void_p();error=error_record()
                            self.assertEqual(library.cugeo_raster_rpc_transformer_create(
                                metadata,options,policy,preparation,correction,ct.byref(owner),ct.byref(error)),0)
                            try:
                                x=(ct.c_double*1)(ground[0]);y=(ct.c_double*1)(ground[1]);z=(ct.c_double*1)(3.)
                                a=(ct.c_double*1)();b=(ct.c_double*1)();status=(ct.c_uint8*1)(255)
                                self.assertEqual(library.cugeo_raster_rpc_transformer_host(
                                    owner,0,policy,1,x,y,z,a,b,status,ct.byref(error)),0)
                                expected=[ground[0]+.5,ground[1]+.5] if correction is None else [ground[0]-2.5,ground[1]+2.5]
                                np.testing.assert_allclose([a[0],b[0]],expected,rtol=0,atol=1e-12)
                                self.assertEqual(status[0],0)
                                self.assertEqual(library.cugeo_raster_rpc_transformer_host(
                                    owner,1,policy,1,a,b,z,x,y,status,ct.byref(error)),0)
                                np.testing.assert_allclose([x[0],y[0]],ground,rtol=0,atol=1e-12)
                                self.assertEqual(status[0],0)
                            finally:
                                self.assertEqual(library.cugeo_raster_rpc_transformer_close(ct.byref(owner),ct.byref(error)),0)
            for policy,preparation in ((2,0),(0,2)):
                owner=ct.c_void_p(123);error=error_record()
                self.assertEqual(library.cugeo_raster_rpc_transformer_create(
                    metadata,b"[]",policy,preparation,None,ct.byref(owner),ct.byref(error)),1)
                self.assertFalse(owner.value)

    def test_compound_resources_use_explicit_directory(self):
        selected=os.environ.get("CUGEO_RASTER_RPC_TEST_PROJ_DB")
        if selected is None:self.skipTest("select the provider's existing proj.db for resource-context controls")
        database=Path(selected);self.assertTrue(database.is_file())
        db=Path(self.directory.name)/"database";db.mkdir()
        complete=Path(self.directory.name)/"complete";complete.mkdir()
        for directory in (db,complete):(directory/"proj.db").symlink_to(database)
        (complete/"us_nga_egm96_15.tif").write_bytes(bytes.fromhex(self.data["resources"]["geoid"]))
        case=next(c for c in self.data["cases"] if c["direction"]=="forward" and c["options"].get("terrain_vertical_reference")=="EPSG:4326+5773")
        code="""import json,sys
from cugeo.raster.transform import RPCTransformer
from cugeo.raster.errors import CugeoRasterError
data=json.loads(sys.argv[1])
try:
 with RPCTransformer(data['metadata'],**data['options']) as owner:
  y,x=owner.rowcol(data['x'],data['y'],data['z'],op=lambda v:v)
 print(json.dumps({'x':x.tolist(),'y':y.tolist()}))
except CugeoRasterError as error:print(json.dumps({'code':error.code}))
"""
        contexts=[(None,None,2),(self.directory.name,None,4),(str(db),None,2),(str(complete),None,2),
                  (None,self.directory.name,None),(str(db),self.directory.name,None),
                  (str(complete),str(complete),None),(str(db),str(db),2)]
        for proj_data,directory,expected in contexts:
            with self.subTest(proj_data=proj_data,directory=directory):
                env=dict(os.environ);env.pop("PROJ_DATA",None)
                if proj_data is not None:env["PROJ_DATA"]=proj_data
                options={"RPC_DEM":str(self.vertical_dem),"RPC_DEM_SRS":"EPSG:4326+5773","RPC_HEIGHT":"17","RPC_HEIGHT_SCALE":"1.8"}
                if directory is not None:options["terrain_grid_directory"]=directory
                payload=dict(metadata=self.data["metadata"],options=options,x=case["x"],y=case["y"],z=case["z"])
                result=subprocess.run([sys.executable,"-c",code,json.dumps(payload)],env=env,capture_output=True,text=True,check=True,timeout=30)
                value=json.loads(result.stdout)
                if expected is not None:self.assertEqual(value,{"code":expected})
                else:np.testing.assert_allclose([value["x"],value["y"]],[case["out_x"],case["out_y"]],rtol=0,atol=self.data["tolerance_forward_pixels"])

    def test_pinned_reference_both_directions(self):
        for case in self.data["cases"]:
            with self.subTest(direction=case["direction"], options=case["options"], bounds="metadata" in case):
                options={k:self.paths.get(v,v) for k,v in case["options"].items()}
                with transform.RPCTransformer(case.get("metadata", self.data["metadata"]), **options) as owner:
                    def run():
                        if case["direction"] == "inverse":
                            return owner.xy(case["y"],case["x"],case["z"],offset="ul")
                        b,a = owner.rowcol(case["x"],case["y"],case["z"],op=lambda v:v)
                        return a,b
                    x,y = run() if None not in case["out_x"] else (None,None)
                    if x is not None:
                        tolerance=self.data["tolerance_forward_pixels" if case["direction"] == "forward" else "tolerance_inverse_degrees"]
                        np.testing.assert_allclose(x,case["out_x"],rtol=0,atol=tolerance)
                        np.testing.assert_allclose(y,case["out_y"],rtol=0,atol=tolerance)
                    else:
                        with self.assertRaises(CugeoRasterError) as caught:
                            run()
                        self.assertIsNone(caught.exception.code)
                        self.assertEqual([v["position"] for v in caught.exception.context["failures"]], [i for i,v in enumerate(case["out_x"]) if v is None])

    def test_scattered_dem_batch_does_not_demand_unvisited_codec_blocks(self):
        path=Path(self.directory.name)/"scattered-dem.tif"
        nodes=np.fromfunction(lambda row,column:column+2*row,(16,48)).astype(np.float32)
        with raster.open(path,"w",driver="GTiff",width=48,height=16,count=1,dtype="float32",
                         crs=4326,transform=raster.Affine(1,0,0,0,-1,16),tiled=True,
                         blockxsize=16,blockysize=16,compress="deflate") as writer:
            writer.write(nodes,indexes=1)
        data=bytearray(path.read_bytes())
        self.assertEqual(data[:4],b"II*\x00")
        ifd=struct.unpack_from("<I",data,4)[0]
        tags={}
        for index in range(struct.unpack_from("<H",data,ifd)[0]):
            tag,kind,count,offset=struct.unpack_from("<HHII",data,ifd+2+12*index)
            tags[tag]=(kind,count,offset)
        kind,count,offset=tags[324]
        self.assertEqual(kind,4)
        self.assertGreaterEqual(count,3)
        middle=struct.unpack_from("<I",data,offset+4)[0]
        data[middle]^=255
        path.write_bytes(data)
        metadata=self.identity()
        metadata.long_off=metadata.samp_off=metadata.lat_off=metadata.line_off=8.
        metadata.samp_num_coeff[3]=.25
        xs=np.tile([2.5,42.5],nodes.shape[1]//16)
        ys=np.full_like(xs,8.5)
        heights=nodes[np.floor(16-ys).astype(int),np.floor(xs).astype(int)]
        options=dict(RPC_DEM=str(path),RPC_DEMINTERPOLATION="near")
        rows,columns=transform.rowcol(metadata,xs,ys,op=lambda value:value,**options)
        with self.assertRaises(CugeoRasterError) as failure:
            transform.rowcol(metadata,[18.5],[8.5],op=lambda value:value,**options)
        self.assertEqual(failure.exception.code,4)
        np.testing.assert_allclose(columns,xs+.25*heights+.5,rtol=0,atol=1e-12)
        np.testing.assert_allclose(rows,ys+.5,rtol=0,atol=1e-12)

    def test_module_and_dataset_helpers_against_reference_cases(self):
        path=Path(self.directory.name)/"nonlinear-rpc.tif"
        with raster.open(path,"w",driver="GTiff",width=4,height=3,count=1,dtype="uint8",rpcs=self.data["metadata"]) as writer:
            writer.write(np.zeros((3,4),dtype=np.uint8),indexes=1)
        with raster.open(path) as dataset:
            for case in self.data["cases"]:
                metadata=case.get("metadata",self.data["metadata"])
                options={k:self.paths.get(v,v) for k,v in case["options"].items()}
                for i,(x,y,z,a,b) in enumerate(zip(case["x"],case["y"],case["z"],case["out_x"],case["out_y"])):
                    inverse=case["direction"] == "inverse"
                    calls=[lambda:transform.xy(metadata,y,x,z,offset="ul",**options)] if inverse else [lambda:transform.rowcol(metadata,x,y,z,op=lambda v:v,**options)]
                    if "metadata" not in case:
                        calls.append((lambda:dataset.xy(y,x,z,offset="ul",transform_method=TransformMethod.rpcs,**options)) if inverse else (lambda:dataset.index(x,y,z,transform_method=TransformMethod.rpcs,**options)))
                    for delivery,call in enumerate(calls):
                        with self.subTest(case=case["options"],direction=case["direction"],point=i,delivery=delivery):
                            if a is None:
                                with self.assertRaises(CugeoRasterError) as caught:call()
                                self.assertIsNone(caught.exception.code)
                            elif inverse:
                                np.testing.assert_allclose(call(),(a,b),rtol=0,atol=self.data["tolerance_inverse_degrees"])
                            elif delivery == 0:
                                np.testing.assert_allclose(call(),(b,a),rtol=0,atol=self.data["tolerance_forward_pixels"])
                            else:self.assertEqual(call(),(math.floor(b),math.floor(a)))

    def identity(self):
        values = [0.] * 92
        values[:12] = [-1.,-1.,0.,0.,0.,0.,0.,1.,1.,1.,1.,1.]
        values[14], values[32], values[53], values[72] = 1.,1.,1.,1.
        return RPC._from_native(values)

    def test_public_helpers_rounding_offsets_shapes_and_lifecycle(self):
        value=self.identity()
        with transform.get_transformer(value)() as owner:
            self.assertFalse(owner.closed)
            for offset,(dc,dr) in {"center":(.5,.5),"ul":(0,0),"ur":(1,0),"ll":(0,1),"lr":(1,1)}.items():
                expected=(np.array([2.,3.])+dc-.5,np.array([0.,0.])+dr-.5)
                for observed in (owner.xy(0,[2,3],offset=offset),transform.xy(value,0,[2,3],offset=offset)):
                    np.testing.assert_allclose(observed,expected,rtol=0,atol=1e-10)
            np.testing.assert_allclose(owner.xy(2,3), (3.,2.),rtol=0,atol=1e-10)
            np.testing.assert_allclose(owner.xy(2,3,[0,10]), (3.,2.),rtol=0,atol=1e-10)
            self.assertEqual(owner.rowcol(.5,.5), (np.int64(1),np.int64(1)))
            with self.assertRaises(OverflowError):owner.rowcol(1e20,0)
            row,col=owner.rowcol(np.nextafter(.5,-math.inf),np.nextafter(.5,-math.inf))
            self.assertEqual((row,col),(1,1))
            np.testing.assert_array_equal(owner.rowcol([-.50001,.49999,1.5],0)[1],[-1,0,2])
            seen=[]
            result=owner.rowcol([1.,2.],3.,op=lambda v:seen.append(v) or str(v))
            self.assertEqual(seen,[3.5,3.5,1.5,2.5])
            self.assertEqual(result[0].dtype.kind,"U")
            for result in (owner.xy([],0),owner.rowcol([],0),owner.rowcol([],0,op=lambda v:self.fail("empty callback"))):
                self.assertEqual(result[0].shape,(0,))
            self.assertEqual(owner.xy([],0)[0].dtype,np.dtype("float64"))
            self.assertEqual(owner.rowcol([],0)[0].dtype,np.dtype("int64"))
            self.assertEqual(owner.rowcol([],0,op=lambda v:v)[0].dtype,np.dtype("float64"))
            with self.assertRaises(IndexError): owner.xy(0,0,[])
            for call in (lambda:owner.xy([],[],offset="unknown"),lambda:owner.rowcol([],[],op=3)):
                with self.assertRaises((ValueError,TypeError)):call()
            for bad in ([[1]],complex(1),"1",[math.nan]):
                with self.assertRaises((TypeError,ValueError)):owner.xy(bad,0)
            with self.assertRaises(ValueError):owner.xy([1,2],[1,2,3])
        self.assertTrue(owner.closed)
        owner.close()
        with self.assertRaises(ValueError):owner.xy(0,0)

    def test_antimeridian_extrapolation_and_option_case_order(self):
        value=self.identity();value.long_off=179.
        with transform.RPCTransformer(value) as owner:
            np.testing.assert_allclose(owner.xy(100,2),(181.,100.),rtol=0,atol=1e-9)
            np.testing.assert_allclose(owner.rowcol(-179.,100.,op=lambda v:v),(100.5,2.5),rtol=0,atol=1e-12)
        value=self.identity();value.samp_num_coeff[3]=1.
        with transform.RPCTransformer(value,**{"rpc_height":"9","RPC_HEIGHT":"17"}) as owner:
            np.testing.assert_allclose(owner.rowcol(2.,3.,4.,op=lambda v:v),(3.5,23.5),rtol=0,atol=1e-12)

    def test_dataset_selection_and_output_error_before_callback(self):
        path=Path(self.directory.name)/"rpc.tif"
        with raster.open(path,"w",driver="GTiff",width=4,height=3,count=1,dtype="uint8",rpcs=self.identity()) as writer:
            writer.write(np.zeros((3,4),dtype=np.uint8),indexes=1)
        with raster.open(path) as dataset:
            np.testing.assert_allclose(dataset.xy(2,3,transform_method=TransformMethod.rpcs),(3,2),rtol=0,atol=1e-10)
            self.assertEqual(dataset.index(.5,.5,transform_method=TransformMethod.rpcs),(1,1))
            self.assertEqual(dataset.index(1e20,0,transform_method=TransformMethod.rpcs)[1],10**20)
            self.assertEqual(dataset.index(.5,.5,op=lambda v:v+.7,transform_method=TransformMethod.rpcs),(1,1))
        with transform.RPCTransformer(self.identity(),RPC_PIXEL_ERROR_THRESHOLD=0) as owner:
            with self.assertRaises(CugeoRasterError) as caught:owner.xy(0,0)
            self.assertIsNone(caught.exception.code)
            self.assertEqual(caught.exception.context["failures"][0]["cause"],"nonconvergence")
        value=self.identity();value.samp_den_coeff=[1,-1]+[0]*18
        with transform.RPCTransformer(value) as owner:
            with self.assertRaises(CugeoRasterError) as caught:
                owner.rowcol([0.,1.],0.,op=lambda v:self.fail("callback before batch validation"))
            self.assertIsNone(caught.exception.code)
            self.assertEqual(caught.exception.context["failures"][0]["position"],1)

    def test_option_admission_resources_and_native_mixed_status(self):
        for options in ({"RPC_FOOTPRINT":"POLYGON EMPTY"},{"SOURCE_EXTRA":2}):
            with self.assertRaises(UnsupportedError) as caught:transform.RPCTransformer(self.identity(),**options)
            self.assertEqual(caught.exception.code,2)
        with self.assertRaises(CugeoRasterError) as caught:
            transform.RPCTransformer(self.identity(),RPC_DEM=str(self.dem)+".missing",RPC_DEM_MISSING_VALUE=0)
        self.assertEqual(caught.exception.code,4)
        with transform.RPCTransformer(self.identity(),RPC_DEM=str(self.dem)) as owner:
            x=np.array([9.915,100.]);y=np.array([20.105,100.]);z=np.zeros(2)
            a,b=np.empty(2),np.empty(2);status=np.empty(2,dtype=np.uint8)
            p=lambda v:v.ctypes.data_as(ct.POINTER(ct.c_double))
            error=error_record()
            code=owner._library.cugeo_raster_rpc_transformer_host(owner._handle,0,0,2,p(x),p(y),p(z),p(a),p(b),status.ctypes.data_as(ct.POINTER(ct.c_uint8)),ct.byref(error))
            self.assertEqual(code,0)
            np.testing.assert_array_equal(status,[0,3])
            np.testing.assert_allclose([a[0],b[0]],[10.415,20.605],rtol=0,atol=1e-12)
            self.assertTrue(math.isnan(a[1]) and math.isnan(b[1]))

        with transform.RPCTransformer(self.identity(),RPC_DEM=str(self.dem)) as owner:
            np.testing.assert_allclose(owner.xy(20.09,9.93),(9.93,20.09),rtol=0,atol=1e-10)
            with self.assertRaises(CugeoRasterError) as caught:
                owner.xy(100.,100.)
            self.assertIsNone(caught.exception.code)
            self.assertEqual(caught.exception.context["failures"][0]["cause"],"terrain")
        with transform.RPCTransformer(self.identity(),RPC_DEM=str(self.dem),RPC_DEM_MISSING_VALUE=77) as owner:
            np.testing.assert_allclose(owner.xy(100.,100.),(100.,100.),rtol=0,atol=1e-9)

    def test_planner_keeps_distinct_grid_policy(self):
        value=self.identity()
        value.long_off,value.lat_off=10.,20.
        value.long_scale,value.lat_scale=.1,.2
        value.samp_off,value.line_off=50.,40.
        value.samp_scale,value.line_scale=100.,200.
        with raster.lowlevel.RpcModel.from_geotiff(value) as model:
            result=raster.plan_rpc_grid(model,source_shape=(10,2950),destination_crs=4326,resolution=.01)
            self.assertGreaterEqual(result.shape[1],294)
            with self.assertRaises(ValueError):
                raster.plan_rpc_grid(model,source_shape=(10,3500),destination_crs=4326,resolution=.01)
        value.samp_num_coeff[7]=.05
        value.line_num_coeff[15]=.1
        with raster.lowlevel.RpcModel.from_geotiff(value) as model:
            result=raster.plan_rpc_grid(model,source_shape=(100,100),destination_crs=4326,resolution=.001)
        longitude=lambda pixel: 10.+.1*(2*((pixel-50.5)/100.)/(1.+math.sqrt(1.+.2*((pixel-50.5)/100.))))
        latitude=lambda pixel: 20.+.2*(2/math.sqrt(.3))*math.sinh(math.asinh(1.5*math.sqrt(.3)*((pixel-40.5)/200.))/3)
        west=math.floor(longitude(0)/.001)*.001
        east=math.ceil(longitude(100)/.001)*.001
        south=math.floor(latitude(0)/.001)*.001
        north=math.ceil(latitude(100)/.001)*.001
        np.testing.assert_allclose(result.transform.to_gdal(),[west,.001,0,north,0,-.001],rtol=0,atol=1e-12)
        self.assertEqual(result.shape,(round((north-south)/.001),round((east-west)/.001)))

if __name__ == "__main__": unittest.main()
