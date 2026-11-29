# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand warp-only qualification using retained external grids and raw JP2.

No physical-model module is imported. The references manifest identifies the
independently produced lattice and input; destination dimensions stay explicit.
Full exports occur after resident completion.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import cupy as cp
import numpy as np
from cupyx.profiler import time_range
from warp import WarpSession, RegisteredGeolocationGrid, Destination
from warp_artifacts import export_result, save


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--references', type=Path, required=True)
    p.add_argument('--destinations', type=Path, required=True)
    p.add_argument('--library', type=Path, required=True)
    p.add_argument('--inverse-library', type=Path, required=True)
    p.add_argument('--helper-library', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    assert not a.output.exists()
    manifest = json.loads(a.references.read_text())
    workload = json.loads(a.destinations.read_text())
    destinations = {c['id']: c['bands'] for c in workload['cases']}
    assert manifest['ready'] and not manifest['pending_descriptors']
    a.output.mkdir(parents=True)
    stream = cp.cuda.Stream(non_blocking=True)
    jobs, pending, results = [], [], []
    entry = time.monotonic()
    with stream, WarpSession(library=a.library, inverse_library=a.inverse_library,
            helper_library=a.helper_library, stream=stream) as session:
        for case in manifest['cases']:
            for band, ref in case['bands'].items():
                d = destinations[case['id']][band]
                assert ref['ready'] and ref['geometry_qualified'] and sha(ref['grid_npz']) == ref['grid_npz_sha256']
                assert sha(d['source_image']) == d['source_sha256']
                with np.load(ref['grid_npz']) as external:
                    values = external['values']
                    registration = [float(external[k]) for k in ('pixel_offset','line_offset','pixel_step','line_step')]
                    center = bool(external['pixel_center'])
                grid = RegisteredGeolocationGrid(values[0], values[1], tuple(d['source_shape']),
                    tuple(registration[:2]), tuple(registration[2:]), convention='pixel_center' if center else 'pixel_corner', x_nodata=-32768.)
                prepared = session.prepare_grid(grid)
                index = len(jobs)
                packet = dict(destination=d, source_sha256=d['source_sha256'],
                    registration_original=registration,pixel_center=center,output_residency='device')
                jobs.append(dict(index=index,case=case['id'],band=band,source=d['source_image'],
                    packet=packet,external_grid=ref['grid_npz'],external_grid_sha256=ref['grid_npz_sha256']))
                pending.append((prepared,d))
        prepare_seconds = time.monotonic()-entry
        tick = time.monotonic()
        with time_range('independent warp batch to resident'):
            for job, (grid,d) in zip(jobs,pending):
                results.append(session.warp_geolocation(job['source'],grid,
                    destination=Destination(d['width'],d['height'],tuple(d['geotransform']),d['crs']),source_nodata=0.))
        processing_seconds = time.monotonic()-tick
        digests, receipts = [], []
        for job,result in zip(jobs,results):
            digest,receipt = export_result(result,a.output/'epoch-0'/f"job-{job['index']:03}",stream=stream,packet=job['packet'])
            digests.append(digest)
            receipts.append(receipt)
        assert len(jobs) == manifest['total_descriptors'] and not any(n.startswith('physical') for n in sys.modules)
        save(a.output/'WARP-RUN.json',dict(complete=True,jobs=jobs,downstream_digests=digests,
            prepare_seconds=prepare_seconds,processing_seconds=processing_seconds,receipts=receipts,
            runtime_imports=sorted(sys.modules),source_sha256={p.name:sha(p) for p in (Path(__file__),Path(__file__).with_name('warp.py'))}))
        print('complete external-grid warp',len(jobs),'processing_seconds',processing_seconds,flush=True)


if __name__ == '__main__':
    main()
