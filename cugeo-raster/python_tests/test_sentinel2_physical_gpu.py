# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand CUDA controls with explicit runtime roots and independent TIFFs."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

from python_tests.test_geolocation_gpu import _CudaFixture


@unittest.skipUnless(os.environ.get("CUGEO_RASTER_PHYSICAL_MANIFEST"),
                     "SKIP on-demand physical CUDA needs the matched private B/C manifest")
class PhysicalCudaTests(_CudaFixture, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        path = Path(__file__).resolve().parents[1]/"tools/qualify-sentinel2-physical.py"
        spec = importlib.util.spec_from_file_location("physical_qualifier",path)
        cls.qualifier = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.qualifier)
        cls.manifest = cls.qualifier.resolve_manifest(json.loads(Path(os.environ["CUGEO_RASTER_PHYSICAL_MANIFEST"]).read_text()))
        cls.cases = cls.manifest["cases"]
        assert {case["spacecraft"] for case in cls.cases} >= {"Sentinel-2B", "Sentinel-2C"}

    def test_first_independent_nodes_and_ordinary_warp(self):
        report = self.qualifier.run(self.manifest)
        self.assertGreater(report["nodes"],0)
        self.assertGreater(report["pixels"],0)

    def test_expected_output_controls_reject_wrong_answers(self):
        for negative in ("node","row-order","empty","pixel","validity","line-sign","offset"):
            with self.subTest(negative=negative), self.assertRaises(AssertionError):
                self.qualifier.run(self.manifest,negative)

    def test_mixed_calibration_and_prepared_time_coverage(self):
        from cugeo.raster.extensions.sentinel2 import PhysicalModel
        from cugeo.raster._ffi.errors import CugeoRasterError
        mixed = copy.deepcopy(self.cases[0]["model"])
        different = next(c for c in self.cases if c["spacecraft"] != self.cases[0]["spacecraft"])
        mixed["calibration"] = different["model"]["calibration"]
        with self.assertRaises(CugeoRasterError) as failure:
            PhysicalModel(mixed)
        self.assertEqual(failure.exception.code,4)
        with PhysicalModel(self.cases[0]["model"]) as model:
            with self.assertRaises(CugeoRasterError) as failure:
                model.direct_grid("B02",shape=(2,2),offsets=(0.,1e12),steps=(256.,256.))
            self.assertEqual(failure.exception.code,1)

    def test_default_and_explicit_streams_against_reference(self):
        import numpy as np
        from osgeo import gdal
        from cugeo.raster.extensions.sentinel2 import PhysicalModel
        case = self.cases[0]
        source = gdal.Open(str(self.qualifier.verify(case["reference_grid"])))
        expected = source.ReadAsArray()
        offsets, steps = self.qualifier.registration(case,self.manifest,np)
        for selected in (None,0,1,2,self.cp.cuda.Stream(non_blocking=True)):
            with self.subTest(stream=selected), PhysicalModel(case["model"]) as model:
                with model.direct_grid(case["band"],granule=case["granule"],shape=expected.shape[1:],
                                       offsets=offsets,steps=steps,stream=selected) as grid:
                    grid.wait()
                    fields = grid.arrays()
                    grid.close()
                    model.close()
                    actual = self.cp.stack(fields[:3]).get()
                    status = fields[3].get()
                    self.assertTrue(np.all(status == 0))
                    distance = np.linalg.norm(self.qualifier.ecef(actual,np)-self.qualifier.ecef(expected,np),axis=-1)
                    self.assertTrue(distance.size and np.all(distance <= .001))

    def test_velocity_dependent_refining_against_independent_controls(self):
        controls = self.qualifier.refining_controls(self.manifest)
        self.assertTrue(controls)
        for control in controls:
            facts = json.loads(self.qualifier.verify(control["reference_sensitivity"]).read_text())
            self.assertEqual(facts["synthetic_fixture"],control["synthetic_fixture"])
            if control["synthetic_fixture"]:
                self.assertEqual(facts["constant_refining_xyz_metres"],control["constant_refining_xyz_metres"])
            self.assertTrue(any(facts["velocity_delta_mm_per_second"]))
            self.assertGreater(facts["maximum_ecef_signal_metres"],.002)
            cases = [control[name] for name in ("baseline","velocity")]
            for case in cases:
                self.assertEqual(case["synthetic_fixture"],control["synthetic_fixture"])
                execution = json.loads(self.qualifier.verify(case["reference_execution"]).read_text())
                self.assertEqual(execution["returncode"],0)
                self.assertEqual(execution["synthetic_fixture"],control["synthetic_fixture"])
            manifest = dict(self.manifest,cases=[self.cases[0],*cases])
            self.qualifier.run(manifest)

    def test_shared_model_outputs_survive_completion_and_close(self):
        import numpy as np
        from osgeo import gdal
        from cugeo.raster.extensions.sentinel2 import PhysicalModel
        configuration=next(case["model"] for case in self.cases if case["spacecraft"] == "Sentinel-2C")
        cases=[case for case in self.cases if case["model"] == configuration]
        self.assertTrue(cases)
        self.assertGreater(len({case["band"] for case in cases}),1)
        grids=[]
        expected=[]
        model=PhysicalModel(configuration)
        try:
            for case in cases:
                source=gdal.Open(str(self.qualifier.verify(case["reference_grid"])))
                values=source.ReadAsArray()
                offsets,steps=self.qualifier.registration(case,self.manifest,np)
                grid=model.direct_grid(case["band"],granule=case["granule"],shape=values.shape[1:],offsets=offsets,steps=steps)
                grid.wait()
                grids.append(grid)
                expected.append(values)
            model.close()
            for grid,values in zip(grids,expected):
                arrays=grid.arrays()
                grid.close()
                status=self.cp.asnumpy(arrays[3])
                actual=np.stack([self.cp.asnumpy(a) for a in arrays[:3]])
                valid=np.isfinite(values).all(axis=0) & (values[0] != -32768)
                self.assertTrue(valid.any())
                self.assertTrue(np.array_equal(status==0,valid))
                error=np.linalg.norm(self.qualifier.ecef(actual[:,valid],np)-self.qualifier.ecef(values[:,valid],np),axis=-1)
                self.assertTrue(np.all(error<=.001))
        finally:
            for grid in grids:
                grid.close()
            model.close()

    def test_model_outlives_served_contexts(self):
        script=r'''
import ctypes as ct
import importlib.util
import json
import os
from pathlib import Path
import sys
import numpy as np
from osgeo import gdal
from cugeo.raster.extensions.sentinel2 import _physical
from cugeo.raster._ffi import cuda_driver
from cugeo.raster._ffi.errors import check_result, error_record

spec=importlib.util.spec_from_file_location("physical_context_expected",sys.argv[1])
oracle=importlib.util.module_from_spec(spec)
spec.loader.exec_module(oracle)
manifest=oracle.resolve_manifest(json.loads(Path(os.environ["CUGEO_RASTER_PHYSICAL_MANIFEST"]).read_text()))
case=manifest["cases"][0]
source=gdal.Open(str(oracle.verify(case["reference_grid"])))
expected=source.ReadAsArray()
valid=np.isfinite(expected).all(axis=0) & (expected[0] != -32768)
assert valid.any()
offsets,steps=oracle.registration(case,manifest,np)
bands=("B01","B02","B03","B04","B05","B06","B07","B08","B8A","B09","B10","B11","B12")
model=_physical.PhysicalModel(case["model"])
library=_physical._library()
driver=cuda_driver.driver()
for name,arguments in (
    ("cuInit",[ct.c_uint]),
    ("cuDeviceGet",[ct.POINTER(ct.c_int),ct.c_int]),
    ("cuCtxCreate_v2",[ct.POINTER(ct.c_void_p),ct.c_uint,ct.c_int]),
    ("cuCtxDestroy_v2",[ct.c_void_p]),
    ("cuCtxSetCurrent",[ct.c_void_p]),
    ("cuCtxGetId",[ct.c_void_p,ct.POINTER(ct.c_ulonglong)]),
    ("cuMemcpyDtoH_v2",[ct.c_void_p,ct.c_uint64,ct.c_size_t]),
):
    getattr(driver,name).argtypes=arguments
    getattr(driver,name).restype=ct.c_int
def cuda(code):
    assert code==0,code
def native(code):
    check_result(code,error)
cuda(driver.cuInit(0))
device=ct.c_int()
cuda(driver.cuDeviceGet(ct.byref(device),0))
identities=[]
nodes=0
try:
    for _ in range(2):
        context=ct.c_void_p()
        cuda(driver.cuCtxCreate_v2(ct.byref(context),0,device))
        try:
            identity=ct.c_ulonglong()
            cuda(driver.cuCtxGetId(context,ct.byref(identity)))
            assert identity.value not in identities
            identities.append(identity.value)
            grid=ct.c_void_p()
            error=error_record()
            request=_physical._GridRequest(ct.sizeof(_physical._GridRequest),bands.index(case["band"]),
                case["granule"],expected.shape[2],expected.shape[1],
                (ct.c_double*2)(*offsets),(ct.c_double*2)(*steps))
            native(library.cugeo_raster_sentinel2_physical_grid_prepare_cuda(
                model._require(),ct.byref(request),context.value,0,ct.byref(grid),ct.byref(error)))
            try:
                native(library.cugeo_raster_sentinel2_physical_grid_enqueue_cuda(grid,ct.byref(error)))
                native(library.cugeo_raster_sentinel2_physical_grid_wait(grid,ct.byref(error)))
                fields=_physical._GridFields()
                fields.abi_size=ct.sizeof(fields)
                native(library.cugeo_raster_sentinel2_physical_grid_get_fields(grid,ct.byref(fields),ct.byref(error)))
                assert tuple(fields.shape)==expected.shape[1:]
                actual=np.empty_like(expected,dtype=np.float64)
                status=np.empty(expected.shape[1:],dtype=np.uint8)
                for output,pointer in zip(actual,fields.coordinates):
                    cuda(driver.cuMemcpyDtoH_v2(output.ctypes.data,pointer,output.nbytes))
                cuda(driver.cuMemcpyDtoH_v2(status.ctypes.data,fields.status,status.nbytes))
                assert np.array_equal(status==0,valid)
                distance=np.linalg.norm(oracle.ecef(actual[:,valid],np)-oracle.ecef(expected[:,valid],np),axis=-1)
                assert distance.size and np.all(distance<=.001)
                nodes+=distance.size
            finally:
                native(library.cugeo_raster_sentinel2_physical_grid_close(ct.byref(grid),ct.byref(error)))
                assert not grid
        finally:
            cuda(driver.cuCtxDestroy_v2(context))
    cuda(driver.cuCtxSetCurrent(ct.c_void_p()))
    model.close()
    print(json.dumps(dict(context_lifetime_ids=identities,nodes_compared=nodes,model_closed_after_contexts=True)))
finally:
    model.close()
'''
        result=subprocess.run([sys.executable,"-c",script,str(Path(__file__).resolve().parents[1]/"tools/qualify-sentinel2-physical.py")],
                              capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)
        facts=json.loads(result.stdout)
        self.assertTrue(facts["model_closed_after_contexts"])
        self.assertGreater(facts["nodes_compared"],0)
        self.assertGreater(len(set(facts["context_lifetime_ids"])),1)

    def test_analytic_terrain_degenerate_void_and_restart(self):
        import numpy as np
        code=r'''
#include "cugeo/raster/detail/terrain_ray.cuh"
extern "C" __global__ void controls(double *out,int *status) {
  using namespace cugeo_terrain;
  const int k=threadIdx.x;
  if(k>=4) return;
  const double d=1.e-4;
  double h[6]={NAN,0,0,NAN,0,0}, tree[1]={INFINITY}, meta[64]={};
  Tile t={h,tree,meta,2,3,0,0,0,d,d,0,100};
  V target={1.5*d,.5*d,0}, p=xyz({.25*d,.5*d,100});
  V l=sub(xyz(target),p); l=mul(l,1/norm(l));
  V g;
  status[k]=0;
  if(k==0) {
    for(double &v:h) v=0;
    g=cell(t,{.5*d,.5*d,0},{.01*d,0,0},0,0);
  } else if(k==1) {
    Frame frame={geo(p),target,0,0,0,1,0};
    g=leaf(t,p,l,frame,status+k);
  } else {
    h[0]=h[3]=100;
    meta[0]=2;meta[1]=3;meta[4]=meta[5]=d;meta[6]=0;meta[7]=100;
    p=xyz({target.x,target.y,k==2 ? 10. : -1.});
    l=mul(up(target),-1);
    int id=-1,requests=0,cache[CACHE_SIZE];
    for(int &v:cache) v=-1;
    g=intersection(h,tree,meta,1,p,l,&id,status+k,cache,nullptr,&requests);
  }
  out[3*k]=g.x;out[3*k+1]=g.y;out[3*k+2]=g.z;
}'''
        projection_include=Path(os.environ["CUGEO_PROJ_ROOT"])/"include"
        self.assertTrue((projection_include/"cugeo/proj/experimental/device/route.cuh").is_file())
        kernel=self.cp.RawModule(code=code,backend="nvcc",options=("-std=c++17","-I"+str(Path(__file__).resolve().parents[1]/"include"),"-I"+str(projection_include))).get_function("controls")
        output=self.cp.empty((4,3),dtype=self.cp.float64)
        status=self.cp.zeros(4,dtype=self.cp.int32)
        kernel((1,),(4,),(output,status))
        actual=self.cp.asnumpy(output)
        states=self.cp.asnumpy(status)
        self.assertTrue(np.all(states[:3]==0))
        self.assertNotEqual(states[3],0)
        expected=np.array([[.5e-4,.5e-4,0],[1.5e-4,.5e-4,0],[1.5e-4,.5e-4,0]])
        for values in (actual[:3],expected):
            values[:,:2]=np.rad2deg(values[:,:2])
        self.assertTrue(np.isfinite(actual[:3]).all())
        distance=np.linalg.norm(self.qualifier.ecef(actual[:3].T,np)-self.qualifier.ecef(expected.T,np),axis=-1)
        self.assertTrue(np.all(distance<=.001))
