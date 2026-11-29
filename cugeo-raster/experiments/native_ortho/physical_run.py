# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compute fresh physical lattices, then call the independent local warp API.

Full image exports and reference checks follow the resident completion clock.
Each band/detector is registered independently; no job files drive execution.
"""
import argparse
import concurrent.futures
import threading
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

import cupy as cp
import numpy as np
from cupyx.profiler import time_range
from physical.bands import BAND_NAMES, band as band_info
from physical.config import GridSteps, PhysicalConfiguration, PhysicalParameters
from physical.model import PhysicalModel
from physical.product import product_from_paths
from physical.transfer import recording, to_host
from physical.timing import Timeline
from warp import WarpSession, Destination
from warp_artifacts import save, export_result

def load(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def initialize_stream():
    started = time.monotonic()
    with time_range('CUDA primary context and stream initialization'):
        stream = cp.cuda.Stream(non_blocking=True)
        context = cp.cuda.driver.ctxGetCurrent()
    return stream, dict(seconds=time.monotonic()-started, context=context,
                       device=stream.device_id, thread=threading.get_native_id())


def prepare_case(a, case, timeline):
    with timeline.phase('physical metadata trajectory and lattice setup'):
        names = a.bands or list(case['bands'])
        assert names and len(set(names)) == len(names) and set(names) <= set(case['bands']) and set(names) <= set(BAND_NAMES)
        with time_range('raw product metadata'):
            product = product_from_paths(Path(case['granule']), Path(case['datastrip']))
        config = PhysicalConfiguration(l1b_product=product.root, gipp_folder=Path(case['gipp']),
            dem=Path(case['dem']), geoid=Path(case['geoid']),
            steps=GridSteps(bands_10m=a.step,bands_20m=a.step,bands_60m=a.step))
        setup = time.monotonic()
        model = PhysicalModel.open(config, product=product, max_samples_per_chunk=a.chunk_samples)
        product = model.product
        assert len(product.granules) == 1
        detector = product.granules[0].detector.removeprefix('D')
        model.plan(PhysicalParameters(detectors=(detector,),bands=tuple(names)))
        return names, product, detector, model, time.monotonic()-setup


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workload', type=Path)
    for name in ('granule', 'datastrip', 'gipp', 'dem', 'geoid', 'destinations'):
        p.add_argument('--'+name, type=Path)
    p.add_argument('--bands', nargs='+')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--session-library', type=Path, required=True)
    p.add_argument('--inverse-library', type=Path, default=os.environ.get('CUGEO_FULL_INVERSE_LIBRARY'))
    p.add_argument('--helper-library', type=Path, default=os.environ.get('CUGEO_FULL_CAST_LIBRARY'))
    p.add_argument('--step', type=float, default=256.)
    p.add_argument('--grid-preparation', choices=('device', 'host'), default='device')
    p.add_argument('--chunk-samples', type=int, default=65536)
    p.add_argument('--geometry-only', action='store_true')
    a = p.parse_args()
    os.environ['CUGEO_RASTER_LIBRARY'] = str(a.session_library.resolve())
    held = json.loads(os.environ.get('CUGEO_GPU_HELD', '[]'))
    assert held, 'GPU admission required'
    assert not a.output.exists(), 'use fresh outputs'
    assert all(importlib.util.find_spec(n) is None for n in ('rasterio','osgeo')), 'isolated physical runtime required'
    assert np.isfinite(a.step) and a.step > 0 and a.chunk_samples > 0
    if a.workload:
        assert not any((a.granule,a.datastrip,a.gipp,a.dem,a.geoid,a.destinations))
        cases = load(a.workload)['cases']
    else:
        assert all((a.granule,a.datastrip,a.gipp,a.dem,a.geoid,a.destinations))
        cases = [dict(id=a.granule.name, granule=str(a.granule), datastrip=str(a.datastrip),
            gipp=str(a.gipp), dem=str(a.dem), geoid=str(a.geoid), bands=load(a.destinations))]
    assert cases
    a.output.mkdir(parents=True)
    reads = set()
    def audit(event, args):
        if event != 'open' or not isinstance(args[0], (str, bytes)):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        if isinstance(args[1], str) and any(c in args[1] for c in 'wax+'):
            return
        if path.suffix == '.npz':
            raise RuntimeError('cached geometry refused')
        if path.suffix.lower() in ('.xml','.dbl','.hdr','.tgz','.hgt','.tif','.jp2'):
            reads.add(str(path))
    sys.addaudithook(audit)
    jobs, models, pending, results = [], [], [], []
    timeline = Timeline()
    entry = time.monotonic()
    with timeline.phase('cugeo combined processing to resident; callable split') as combined:
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as initializer:
            future = initializer.submit(initialize_stream)
            first = prepare_case(a, cases[0], timeline)
            stream, initialization = future.result()
        cp.cuda.Device(stream.device_id).use()
        assert cp.cuda.driver.ctxGetCurrent() == initialization['context']
        with stream, WarpSession(library=a.session_library, inverse_library=a.inverse_library,
                helper_library=a.helper_library, stream=stream) as warp:
            for case_index, case in enumerate(cases):
                names, product, detector, model, setup_seconds = first if case_index == 0 else prepare_case(a, case, timeline)
                try:
                    for band in names:
                        tick = time.monotonic()
                        with timeline.phase('physical CUDA terrain intersection'):
                            grid = model.compute(band, detector)
                            stream.synchronize()
                        compute_seconds = time.monotonic()-tick
                        window = grid.granules[0]
                        source_shape = tuple(product.granules[0].size(band_info(band).resolution))
                        destination = case['bands'][band]
                        assert list(source_shape) == destination['source_shape']
                        assert Path(destination['source_image']).resolve() == window.image_path.resolve()
                        digest = sha(window.image_path)
                        assert digest == destination['source_sha256']
                        registered = grid.registered_grid(window.granule_id, source_shape=source_shape)
                        with timeline.phase('registered grid preparation'):
                            prepared = warp.prepare_grid(registered, device=a.grid_preparation == 'device')
                        registration = [*registered.offset, *registered.step]
                        index = len(jobs)
                        directory = a.output/'inputs'/f'job-{index:03}'
                        packet = dict(destination=destination, geometry='fresh local satellite-to-ground model',
                            registration_original=registration, pixel_center=True, grid_shape=list(grid.shape),
                            source_pixels=source_shape[0]*source_shape[1],source_dtype='float32',source_sha256=digest,
                            runtime_pixels='native cuGeo JP2 GPU decode and exact CUDA cast',inverse_route='cuda',
                            output_residency='device',runtime_inverse='native local CUDA experiment',runtime_sampler='native cuGeo CUDA')
                        job = dict(index=index,case=case['id'],band=band,directory=str(directory),source=str(window.image_path),
                            packet=packet,nodes=int(grid.values[0].size),compute_seconds=compute_seconds,
                            grid_preparation=prepared.receipt,all_nodes_fresh=True)
                        jobs.append(job)
                        pending.append((grid, prepared, destination))
                        print(case['id'],band,'fresh nodes',job['nodes'],flush=True)
                    reads.update(str(p.resolve()) for p in model.resource_paths())
                    models.append(dict(case=case['id'],metadata_setup_seconds=setup_seconds,report=model.report()))
                finally:
                    model.close()
            physical_seconds = time.monotonic()-entry
            with timeline.phase('resource and source provenance'):
                source_root=Path(__file__).parent
                source_hashes={str(p.relative_to(source_root)):sha(p) for p in [source_root/name for name in ('physical_run.py','warp.py','warp_driver.rs','warp.h','gpu_driver.rs','inverse.cu','inverse.h','candidate_index.cuh','device_grid.cuh','metadata_driver.rs')]+[*sorted((source_root/'physical').rglob('*.py')),*sorted((source_root/'physical').rglob('*.cu')),*sorted(p for p in (source_root/'physical_native').rglob('*') if p.suffix in ('.rs','.cu','.cpp','.h','.py','.toml','.lock'))]}
                resources=[dict(path=p,sha256=sha(p)) for p in sorted(reads)]
            native_start = time.monotonic()
            if not a.geometry_only:
                for job, (_, prepared, d) in zip(jobs, pending):
                    with timeline.phase('callable native warp'):
                        results.append(warp.warp_geolocation(job['source'], prepared,
                            destination=Destination(d['width'],d['height'],tuple(d['geotransform']),d['crs']),
                            source_nodata=0.,fill=0.))
            stream.synchronize()
            combined_seconds = time.monotonic()-entry
            warp_seconds = time.monotonic()-native_start
            combined.stop()
            with time_range('physical and warp exports; outside processing'):
                for job, (grid, _, _) in zip(jobs, pending):
                    with recording(grid._ledger):
                        values=to_host(grid.values,label='fresh-physical-nodes')
                        unresolved=int(to_host(grid.uncertified_nodes,label='physical-node-status'))
                    assert not unresolved and np.isfinite(values).all()
                    job['uncertified_nodes']=unresolved
                    directory=Path(job['directory'])
                    directory.mkdir(parents=True)
                    for k,name in enumerate(('longitude','latitude','height')):
                        np.save(directory/(name+'.npy'), values[k], allow_pickle=False)
                    job['packet']['geometry_sha256']=hashlib.sha256(values.tobytes()).hexdigest()
                    save(directory/'packet.json',job['packet'])
                digests, native_jobs = [], []
                for job, result in zip(jobs, results):
                    digest, receipt=export_result(result,a.output/'epoch-0'/f"job-{job['index']:03}",stream=stream,packet=job['packet'])
                    digests.append(digest)
                    native_jobs.append(receipt)
            metadata_cpu_stats = dict(implementation='native Rust typed metadata ingestion', python_metadata_roundtrip=False)
            native=dict(complete=True,pid=os.getpid(),context=warp.context,stream=stream.ptr,
                epochs=[dict(jobs=native_jobs,processing_seconds=warp_seconds)],callable=True)
            save(a.output/'session.json',native)
            save(a.output/'SOURCE-IDENTITIES.json',source_hashes)
            save(a.output/'RESOURCE-IDENTITIES.json',resources)
            save(a.output/'jobs.json',dict(ordered=True,jobs=jobs,full_extent=True))
            save(a.output/'PHYSICAL-RUN.json',dict(passed=True,jobs=jobs,models=models,native=native,
                native_physical={name:dict(path=os.environ[name],sha256=sha(os.environ[name])) for name in ('CUGEO_PHYSICAL_MODEL_LIBRARY','CUGEO_PHYSICAL_TERRAIN_LIBRARY')},
                performance_qualified=any(e.get('exclusive') and e.get('quiet') for e in held),
                contention_disclosed=not any(e.get('exclusive') and e.get('quiet') for e in held),
                physical_seconds=physical_seconds,combined_to_resident_seconds=combined_seconds,
                native_launch_to_resident_seconds=warp_seconds,wall_breakdown=timeline.report(combined_seconds),
                initialization=initialization,physical_pid=os.getpid(),raster_pid=os.getpid(),physical_stream=stream.ptr,
                execution='callable',all_nodes_fresh=True,source_sha256=source_hashes,resources=resources,
                metadata_cpu_stats=metadata_cpu_stats,runtime_imports=sorted(sys.modules),
                bridge=dict(downstream_digests=digests),session_library_sha256=sha(a.session_library),
                boundary='Fresh metadata/context/model/registration/decode/projection/inverse/sampling to completed owned resident outputs; all full exports and provenance file writes follow.'))
    print('all jobs complete',len(jobs),'combined_to_resident_seconds',combined_seconds,flush=True)


if __name__ == '__main__':
    main()
