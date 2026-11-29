# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand independent frozen Python physical control generation.

This oracle runner requires an immutable external archive of the control
implementation. The native runtime never imports it. Only small node arrays
are exported; image corpus data is not copied.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--control-root',type=Path,required=True)
    p.add_argument('--workload',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--case-count',type=int)
    p.add_argument('--all-bands',action='store_true')
    a=p.parse_args()
    assert os.environ.get('CUGEO_GPU_HELD') and not a.output.exists()
    root=a.control_root.resolve(strict=True)
    assert root != Path(__file__).resolve().parent and (root/'physical/earth/time.py').is_file()
    sources={str(p.relative_to(root)):sha(p) for p in sorted((root/'physical').rglob('*')) if p.suffix in ('.py','.cu')}
    sys.path.insert(0,str(root))
    import cupy as cp
    import numpy as np
    from physical.config import GridSteps,PhysicalConfiguration,PhysicalParameters
    from physical.model import PhysicalModel
    from physical.product import product_from_paths
    from physical.bands import band as band_info
    assert Path(sys.modules['physical.model'].__file__).resolve().is_relative_to(root)
    cases=json.loads(a.workload.read_text())['cases']
    if a.case_count is not None:cases=cases[:a.case_count]
    assert cases
    a.output.mkdir(parents=True)
    stream=cp.cuda.Stream(non_blocking=True)
    jobs=[]
    for case in cases:
        names=list(case['bands']) if a.all_bands else ['B02']
        product=product_from_paths(Path(case['granule']),Path(case['datastrip']))
        detector=product.granules[0].detector[1:]
        configuration=PhysicalConfiguration(l1b_product=product.root,gipp_folder=Path(case['gipp']),dem=Path(case['dem']),geoid=Path(case['geoid']),steps=GridSteps(bands_10m=256.,bands_20m=256.,bands_60m=256.))
        with stream,PhysicalModel.open(configuration,product=product,max_samples_per_chunk=65536) as model:
            model.plan(PhysicalParameters(bands=tuple(names),detectors=(detector,)))
            for name in names:
                grid=model.compute(name,detector)
                registered=grid.registered_grid(grid.granules[0].granule_id,source_shape=product.granules[0].size(band_info(name).resolution))
                values=grid.values.get(stream=stream)
                assert int(grid.uncertified_nodes.get(stream=stream))==0 and np.isfinite(values).all()
                target=a.output/f'job-{len(jobs):03}.npy'
                np.save(target,values,allow_pickle=False)
                jobs.append(dict(case=case['id'],band=name,path=str(target),sha256=sha(target),nodes=values[0].size,registration=[*registered.offset,*registered.step],shape=values.shape))
                print(case['id'],name,'frozen control nodes',values[0].size,flush=True)
    assert sources=={name:sha(root/name) for name in sources}, 'control source mutated'
    (a.output/'CONTROL.json').write_text(json.dumps(dict(complete=True,all_nodes_fresh=True,jobs=jobs,source_sha256=sources,control_root=str(root),performance_qualified=False),indent=2)+'\n')


if __name__=='__main__':main()
