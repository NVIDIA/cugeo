# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand native physical API controls and fresh-node exports.

The compact default checks one authentic band per supplied case. --all-bands
runs the on-demand full corpus; independent node/pixel checking is a separate
oracle process. Numerical Python implementation imports and kernel JIT fail.
"""
import argparse
import ctypes as C
import gc
import importlib.abc
import json
import os
from pathlib import Path
import sys
import weakref

import cupy as cp
import numpy as np
from cupy_test_cleanup import release_cupy_pools

class NoPhysics(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'erfa' or fullname.startswith(('erfa.', 'physical.earth', 'physical.kinematics', 'physical.linescan', 'physical.terrain', 'physical.sensor', 'physical.metadata', 'physical.calibration', 'physical.labels')):
            raise AssertionError('Python numerical implementation forbidden: '+fullname)

sys.meta_path.insert(0, NoPhysics())
from physical.config import GridSteps, PhysicalConfiguration, PhysicalParameters
from physical.model import PhysicalModel
from physical.product import product_from_paths
from physical.errors import Sen2VMInputError
from physical.bands import band as band_info


def reject(status, action):
    try:
        action()
    except Sen2VMInputError as error:
        assert error.status == status, (error.status, status)
        return
    raise AssertionError('native invalid input accepted')


def forbidden(*args, **kwargs):
    raise AssertionError('Python numerical kernel or CPU-planning CUDA allocation forbidden')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workload', type=Path, required=True)
    p.add_argument('--library', type=Path, required=True)
    p.add_argument('--terrain-library', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--all-bands', action='store_true')
    p.add_argument('--case-count', type=int)
    a = p.parse_args()
    assert os.environ.get('CUGEO_GPU_HELD'), 'GPU admission required'
    assert not a.output.exists()
    a.output.mkdir(parents=True)
    os.environ['CUGEO_PHYSICAL_MODEL_LIBRARY'] = str(a.library.resolve())
    os.environ['CUGEO_PHYSICAL_TERRAIN_LIBRARY'] = str(a.terrain_library.resolve())
    cp.RawKernel = cp.RawModule = forbidden
    cases = json.loads(a.workload.read_text())['cases']
    if a.case_count is not None:
        cases = cases[:a.case_count]
    assert cases
    jobs, controls = [], []
    stream = cp.cuda.Stream(non_blocking=True)
    for case in cases:
        names = list(case['bands']) if a.all_bands else ['B02']
        configuration = PhysicalConfiguration(l1b_product=Path(case['granule']),gipp_folder=Path(case['gipp']),
            dem=Path(case['dem']),geoid=Path(case['geoid']),steps=GridSteps(bands_10m=256.,bands_20m=256.,bands_60m=256.))
        empty = cp.empty
        try:
            cp.empty = forbidden
            model = PhysicalModel.open(configuration, product=product_from_paths(Path(case['granule']),Path(case['datastrip'])),max_samples_per_chunk=65536)
            detector = model.product.granules[0].detector[1:]
            plan = model.plan(PhysicalParameters(bands=tuple(names),detectors=(detector,)))
        finally:
            cp.empty = empty
        controls.append('CPU-only open and plan with CUDA allocation forbidden')
        with stream:
            d = plan._details[(names[0],detector)]
            output = cp.empty((3,*d['shape']),dtype=cp.float64)
            unresolved = cp.empty((),dtype=cp.uint64)
            index = C.c_size_t()
            args = (model._owner,names[0].encode(),detector.encode(),cp.cuda.driver.ctxGetCurrent(),stream.ptr,output.data.ptr)
            reject(1,lambda:model._native.call('compute',*args,output.nbytes-8,unresolved.data.ptr,C.byref(index)))
            reject(1,lambda:model._native.call('compute',*args,output.nbytes,output.data.ptr,C.byref(index)))
            controls.extend(['undersized output rejected','aliased output rejected'])
            host_output=np.empty(output.shape,np.float64)
            host_unresolved=np.empty((),np.uint64)
            host_args=(*args[:-1],host_output.ctypes.data)
            reject(1,lambda:model._native.call('compute',*host_args,output.nbytes,unresolved.data.ptr,C.byref(index)))
            reject(1,lambda:model._native.call('compute',*args,output.nbytes,host_unresolved.ctypes.data,C.byref(index)))
            controls.extend(['host output pointer rejected','host unresolved pointer rejected'])
            retained = []
            for name in names:
                grid = model.compute(name,detector)
                registered = grid.registered_grid(grid.granules[0].granule_id,source_shape=model.product.granules[0].size(band_info(name).resolution))
                retained.append((name,grid,registered))
            ready=C.c_uint32()
            model._native.call('query',model._owner,0,C.byref(ready))
            assert ready.value in (0,1)
            abandoned=model.compute(names[0],detector)
            abandoned_nodes=abandoned.values[0].size
            allocation=weakref.ref(abandoned.values)
            del abandoned
            gc.collect()
            assert allocation() is not None, 'model dropped an in-flight foreign output'
            model.wait()
            gc.collect()
            assert allocation() is None, 'model retained a completed unreferenced output'
            controls.append('foreign output retained until completion and released after wait')
            other=cp.cuda.Stream(non_blocking=True)
            with other:
                reject(1,lambda:model.compute(names[0],detector))
            report=model.report()
            assert report['uncertified_nodes']==0
            assert report['nodes']==sum(grid.values[0].size for _,grid,_ in retained)+abandoned_nodes
            controls.append('rejected stream adds no diagnostic nodes or unresolved count')
            model.close()
            controls.append('close before wait drains work and releases leases')
            for name,grid,registered in retained:
                values=grid.values.get(stream=stream)
                count=int(grid.uncertified_nodes.get(stream=stream))
                assert count==0 and values.dtype==np.float64 and np.isfinite(values).all()
                index=len(jobs)
                directory=a.output/'inputs'/f'job-{index:03}'
                directory.mkdir(parents=True)
                for k,label in enumerate(('longitude','latitude','height')):
                    np.save(directory/(label+'.npy'),values[k],allow_pickle=False)
                destination=case['bands'][name]
                packet=dict(destination=destination,registration_original=[*registered.offset,*registered.step],pixel_center=True,source_sha256=destination['source_sha256'])
                (directory/'packet.json').write_text(json.dumps(packet,indent=2)+'\n')
                jobs.append(dict(index=index,case=case['id'],band=name,directory=str(directory),source=destination['source_image'],packet=packet,nodes=int(values[0].size),all_nodes_fresh=True,uncertified_nodes=count))
                print(case['id'],name,'native fresh nodes',values[0].size,flush=True)
        # A failed native replan must invalidate a successful preceding plan.
        model=PhysicalModel.open(configuration,product=product_from_paths(Path(case['granule']),Path(case['datastrip'])))
        model.plan(PhysicalParameters(bands=(names[0],),detectors=(detector,)))
        reject(1,lambda:model._native.json_call('plan',dict(bands=[],detectors=[detector]),model._owner))
        assert model._native.describe(model._owner)['plans']==[]
        model.close()
        controls.append('failed replan clears previous native plan')
    assert jobs and not any(n.startswith(('physical.earth','physical.kinematics','physical.linescan','physical.terrain','erfa')) for n in sys.modules)
    report=dict(passed=True,execution='native-physical',jobs=jobs,controls=controls,all_nodes_fresh=True,
        physical_nodes=sum(j['nodes'] for j in jobs),python_physics_forbidden=True,jit_forbidden=True,
        runtime_imports=sorted(sys.modules),performance_qualified=False,contention_disclosed=True,
        library=str(a.library),terrain_library=str(a.terrain_library))
    (a.output/'PHYSICAL-RUN.json').write_text(json.dumps(report,indent=2)+'\n')
    print('PASS',len(jobs),'descriptors',report['physical_nodes'],'nodes',len(controls),'API controls',flush=True)


if __name__=='__main__':
    main()
    release_cupy_pools()
