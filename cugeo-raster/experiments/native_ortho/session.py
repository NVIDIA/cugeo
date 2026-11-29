# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run ordered full native bands and warm repetitions in one retained CUDA session.

JSON records the job list; NPY owns numeric metadata and all exported planes.
Environment lists carry the prepared paths to one native invocation. External
GDAL/reference comparisons and TIFF writing follow all native processing.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
from osgeo import gdal
import full


def load(path):
    return json.loads(Path(path).read_text())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--preparation-manifest', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--binary', type=Path, required=True)
    p.add_argument('--case')
    p.add_argument('--bands', nargs='+')
    p.add_argument('--repeat-job', help='Append one selected band as a transition/repetition control')
    p.add_argument('--epochs', type=int, default=1)
    p.add_argument('--warmups', type=int, default=0)
    p.add_argument('--tile-rows', type=int, default=128)
    p.add_argument('--verify-source', action='store_true')
    p.add_argument('--profile', action='store_true')
    p.add_argument('--audit-library', type=Path)
    p.add_argument('--sanitizer', choices=['memcheck', 'initcheck'])
    a = p.parse_args()
    assert a.epochs > 0 and 0 <= a.warmups <= a.epochs and a.tile_rows > 0
    assert not a.output.exists(), 'use a fresh isolated output directory'
    held = json.loads(os.environ.get('CUGEO_GPU_HELD', '[]'))
    assert any(e.get('exclusive') and e.get('quiet') for e in held), 'exclusive quiet admission required'
    assert not (a.profile and a.sanitizer)
    os.environ.update(CUGEO_FULL_INVERSE='cuda', CUGEO_FULL_OUTPUT_RESIDENCY='device', CUGEO_FULL_NATIVE_DECODE='1')
    destinations = load(a.root / 'DESTINATIONS.json')['cases']
    prepared = load(a.preparation_manifest)
    assert prepared['ready'] and prepared['total_descriptors'] == 130
    assert prepared['pending_descriptors'] == [] and prepared['ready_descriptors'] == 130
    assert full.sha(a.root / 'DESTINATIONS.json') == prepared['destinations_sha256']
    cases = {c['id']: Path(c['case']) for c in prepared['cases']}
    qualifications = {c['id']: c['bands'] for c in prepared['cases']}
    if a.case:
        assert a.case in destinations and a.case in cases
    chosen = []
    for case, bundle in destinations.items():
        if a.case and case != a.case:
            continue
        bands = a.bands or list(bundle['bands'])
        assert bands and len(set(bands)) == len(bands) and set(bands) <= set(bundle['bands'])
        chosen.extend((case, band, bundle['bands'][band]) for band in bands)
    assert chosen
    if a.repeat_job:
        repeat = next((v for v in chosen if v[1] == a.repeat_job), None)
        assert repeat is not None
        chosen.append(repeat)
    a.output.mkdir(parents=True)
    jobs = []
    for index, (case, band, destination) in enumerate(chosen):
        directory = a.output / 'inputs' / f'job-{index:03}'
        packet = full.prepare(cases[case], band, destination, directory, verify_source=False)
        qualified = qualifications[case][band]
        assert qualified['ready'] and qualified['geometry_qualified']
        assert packet['geometry_sha256'] == qualified['grid_npz_sha256']
        for engine in ('reference', 'sen2vm'):
            for mode in ('near', 'bilinear'):
                reference = qualified['outputs'][engine][mode]
                assert full.sha(reference['path']) == reference['sha256']
                assert full.sha(cases[case] / engine / f'{band}-{mode}.tif') == reference['sha256']
        sh, sw = destination['source_shape']
        gh, gw = packet['grid_shape']
        dimensions = [sw, sh, gw, gh, destination['width'], destination['height'], a.tile_rows]
        assert all(isinstance(v, int) and 0 < v < 2**53 for v in dimensions)
        meta = [*dimensions,
                *destination['geotransform'], int(destination['crs'].split(':')[1]),
                *packet['registration_original'], int(packet['pixel_center'])]
        assert len(meta) == 19 and all(np.isfinite(meta))
        np.save(directory / 'session-meta.npy', np.array(meta, dtype='<f8'), allow_pickle=False)
        jobs.append({'index': index, 'case': case, 'band': band, 'directory': str(directory),
                     'source': destination['source_image'], 'packet': packet,
                     'reference_identity': qualified['outputs'],
                     'pixels_per_filter': destination['height'] * destination['width']})
    full.save(a.output / 'jobs.json', {'ordered': True, 'jobs': jobs, 'epochs': a.epochs,
                                    'warmups': a.warmups, 'full_extent': True})
    env = os.environ.copy()
    for field in ('directory', 'source'):
        assert all(not any(c in j[field] for c in '\r\n\0') for j in jobs)
    env.update(CUGEO_SESSION_ROOT=str(a.output),
               CUGEO_SESSION_JOBS='\n'.join(j['directory'] for j in jobs),
               CUGEO_SESSION_SOURCES='\n'.join(j['source'] for j in jobs),
               CUGEO_SESSION_EPOCHS=str(a.epochs), CUGEO_SESSION_WARMUPS=str(a.warmups),
               CUGEO_SESSION_VERIFY_SOURCE=str(int(a.verify_source)))
    native = [str(a.binary), 'native_ortho_session', '--ignored', '--nocapture', '--test-threads=1']
    command = native
    if a.profile:
        command = ['nsys', 'profile', '--trace=cuda,nvtx,osrt', '--sample=none', '--cpuctxsw=none',
                   '--osrt-threshold=100000', '--osrt-backtrace-threshold=1000000000', '--wait=all',
                   '--force-overwrite=false', '--output=' + str(a.output / 'persistent'), *native]
    if a.sanitizer:
        sanitizer = os.environ.get('COMPUTE_SANITIZER') or str(Path(os.environ.get('CUDA_HOME', '/usr/local/cuda')) / 'bin/compute-sanitizer')
        command = [sanitizer, '--tool', a.sanitizer,
                   '--error-exitcode', '99', '--log-file', str(a.output / 'sanitizer.log'), *native]
    if a.audit_library:
        assert a.profile, 'SDK interposition belongs only to the separate profiled run'
        env['LD_PRELOAD'] = str(a.audit_library)
        env['CUGEO_SESSION_IO_AUDIT'] = str(a.output / 'sdk-audit.json')
    receipt = {'argv': command, 'native_argv': native, 'binary_sha256': full.sha(a.binary),
               'helpers_sha256': full.sha(env['CUGEO_FULL_CAST_LIBRARY']),
               'inverse_sha256': full.sha(env['CUGEO_FULL_INVERSE_LIBRARY']),
               'environment': {k: v for k, v in env.items() if k.startswith('CUGEO_SESSION')},
               'profiled': a.profile, 'sanitizer': a.sanitizer}
    tick = time.perf_counter()
    with (a.output / 'native.log').open('w') as log:
        with subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT) as process:
            receipt['launcher_pid'] = process.pid
            full.save(a.output / 'command.json', receipt)
            result = process.wait(timeout=1500)
    receipt['invocation_seconds_including_exports'] = time.perf_counter() - tick
    receipt['exit'] = result
    full.save(a.output / 'command.json', receipt)
    assert result == 0, 'native session failed; inspect native.log'
    session = load(a.output / 'session.json')
    assert session['complete'] and len(session['epochs']) == a.epochs
    assert session['released_decoder_states'] == session['leased_after_trim'] == 0
    assert session['context'] and session['stream'] > 2
    reports = []
    for epoch in range(a.epochs):
        raw = load(a.output / f'epoch-{epoch}.json')
        assert raw['complete'] and len(raw['jobs']) == len(jobs) and raw['warmed_decoder_states'] == 1
        for job in jobs:
            out = a.output / f'epoch-{epoch}' / f"job-{job['index']:03}"
            native_run = load(out / 'native-run.json')
            assert native_run['session_pid'] == session['pid'] and native_run['session_context'] == session['context']
            assert native_run['session_stream'] == session['stream'] and native_run['decoder_pool_owner'] == session['decoder_pool_owner']
            assert native_run['decoded_source_bytes'] == job['packet']['source_pixels'] * 2
            assert native_run['pixels'] == job['pixels_per_filter']
            assert len(native_run['inverse_status_counts']) == 7 and sum(native_run['inverse_status_counts']) == job['pixels_per_filter']
            assert all(native_run['inverse_status_counts'][i] == 0 for i in (2, 3, 4, 5, 6))
            shutil.copy2(Path(job['directory']) / 'packet.json', out / 'packet.json')
            full.save(out / 'command.json', receipt)
            tiff_seconds = full.write(out, job['packet']['destination'])
            comparison = full.compare(cases[job['case']], job['band'], out, job['packet']['destination'])
            if a.verify_source:
                decoded = np.load(out / 'source-decoded.npy', mmap_mode='r')
                expected = gdal.Open(job['source']).ReadAsArray().astype(np.float32)
                assert np.array_equal(decoded, expected), 'persistent decoder full source differs from independent GDAL'
            reports.append({'epoch': epoch, 'case': job['case'], 'band': job['band'], 'index': job['index'],
                            'source_verified': a.verify_source, 'tiff_seconds_outside_processing': tiff_seconds,
                            **comparison})
            full.save(a.output / 'validation-progress.json', {'complete': len(reports) == len(jobs) * a.epochs,
                      'passed': all(r['passed'] for r in reports), 'jobs': reports})
            assert comparison['passed']
            print(json.dumps({'epoch': epoch, 'validated_jobs': len(reports), 'of': len(jobs) * a.epochs,
                              'case': job['case'], 'band': job['band'], 'passed': True}), flush=True)
    record = {'complete': True, 'passed': True, 'single_native_process': True, 'profiled': a.profile,
              'sanitizer': a.sanitizer, 'jobs_per_epoch': len(jobs), 'epochs': a.epochs, 'warmups': a.warmups,
              'source_verified': a.verify_source, 'filters': ['nearest', 'bilinear'], 'full_extent': True,
              'full_130_band_matrix': len(jobs) == 130 and a.case is None and not a.bands and not a.repeat_job,
              'timing_eligible': not a.profile and a.sanitizer is None and a.epochs > a.warmups,
              'native': session, 'comparisons': reports, 'invocation': receipt,
              'primary_boundary': 'Warm batch: decode every original full source, exact cast, per-job grid/projection/inverse/nearest/bilinear, final stream completion; all complete outputs resident. Session/context/parser binding/model/plan/workspace setup separate. Full exports/NPY/TIFF/source/reference verification excluded. Native first-entry-to-first-completion also direct.',
              'cache_policy': 'one native process/context/stream and explicit codec pool; compressed snapshots and per-job bindings/plans/cells retained, never decoded outputs reused; full sources decoded each epoch; OS/JIT caches retained; no global cache drop'}
    full.save(a.output / 'SESSION-RUN.json', record)
    print(json.dumps({k: v for k, v in record.items() if k not in ('native', 'comparisons')}), flush=True)


if __name__ == '__main__':
    main()
