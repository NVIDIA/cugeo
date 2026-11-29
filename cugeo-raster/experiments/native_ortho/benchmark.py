# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Local native processing with separate physical-model and validation costs.

Physical geometry is the qualified case's retained reference grid; this harness
does not compute it. cuGeo owns native JPEG2000 decoding, CUDA projection, the explicitly selected
CPU or CUDA inverse, and CUDA sampling. Host intervals and CUDA event intervals
are reported separately. Validation and source-wrapper preparation are untimed.
"""
import argparse
import errno
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import full
from bench_common import BANDS, load, eligible


def receipt_stages(native, inverse):
    if inverse == 'cuda':
        assert native['inverse_route'] == 'cuda-local'
        assert len(native['device_stage_seconds']) == 4
        host_keys = ('raster_prepare_seconds', 'decode_cast_seconds', 'raster_wall_seconds',
                     'host_enqueue_seconds', 'download_check_seconds', 'npy_write_seconds')
        events = dict(zip(('grid_projection', 'inverse_status', 'nearest', 'bilinear'),
                          native['device_stage_seconds']))
    else:
        host_keys = ('raster_prepare_seconds', 'decode_cast_seconds', 'projection_seconds',
                     'cpu_inverse_completion_seconds', 'map_upload_cuda_sample_seconds',
                     'download_check_seconds', 'npy_write_seconds')
        events = {}
    return {'host_seconds': {key: native[key] for key in host_keys},
            'cuda_event_seconds': events}


def link(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source.resolve(), target)
    except OSError as error:
        if error.errno != errno.EXDEV:
            raise
        shutil.copy2(source.resolve(), target)


def prepare_case(qualified, destination, bands):
    assert not destination.exists(), 'use a fresh pipeline output directory'
    destination.mkdir(parents=True)
    facts = load(qualified / 'case.json')
    facts['case'] = str(destination)
    full.save(destination / 'case.json', facts)
    for band in bands:
        name = f'reference/{band}-grid.npz'
        link(qualified / name, destination / name)
    return facts


def measured(a):
    os.environ['CUGEO_FULL_OUTPUT_RESIDENCY'] = 'host'
    case = a.output_dir
    destinations = load(a.root / 'DESTINATIONS.json')['cases'][a.case.name]['bands']
    assert set(destinations) == set(BANDS)
    start = time.perf_counter()
    records = []
    for band in a.bands:
        output = case / 'native' / band
        packet = full.prepare(case, band, destinations[band], output, verify_source=False)
        native_seconds = full.execute(packet, output, a.threads, a.tile_rows, a.binary)
        write_seconds = full.write(output, destinations[band])
        native = load(output / 'native-run.json')
        assert native['complete'] and not native['diagnostics'] and not native['source_verified']
        assert all(sum(c) == native['pixels'] and c[3] == 0 and c[0] > 0 for c in native['counts'])
        record = {'band': band, 'native_process_seconds': native_seconds,
                  'tiff_write_seconds': write_seconds, 'native': native,
                  'raster_timing': receipt_stages(native, a.inverse)}
        records.append(record)
        full.save(case / 'stage-progress.json', {'complete': False, 'bands': records})
        print(json.dumps({'band': band, 'full_pixels': native['pixels'],
                          'native_seconds': native_seconds}), flush=True)
    seconds = time.perf_counter() - start
    full.save(case / 'measured-stages.json', {
        'complete': len(records) == len(a.bands),
        'artifact_wall_seconds_including_validation_exports': seconds,
        'native_process_seconds': sum(r['native_process_seconds'] for r in records),
        'inverse': a.inverse,
        'raster_timing': {
            clock: {key: sum(r['raster_timing'][clock][key] for r in records)
                    for key in records[0]['raster_timing'][clock]}
            for clock in ('host_seconds', 'cuda_event_seconds')},
        'raster_boundaries': 'Host preparation/decode/loop/export intervals retain the '
            'native receipt boundaries and can overlap. CUDA event seconds are separate '
            'device intervals and are never added to host wall seconds. The CUDA host '
            'raster loop includes NPY export; the CPU receipt exposes individual stages.',
        'primary_boundary': 'Native per-band process startup/setup, actual full JP2 decode/cast, '
            'raster stages, output transfers and NPY spooling. Physical geometry is the retained '
            'reference grid; validation TIFF encoding/writing is excluded from the primary value.',
        'bands': records})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--preparation-manifest', type=Path, required=True)
    p.add_argument('--correctness', type=Path, required=True)
    p.add_argument('--case', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--binary', type=Path, required=True)
    p.add_argument('--inverse', choices=['cpu', 'cuda'], default='cuda')
    p.add_argument('--bands', nargs='+', default=list(BANDS))
    p.add_argument('--threads', type=int, default=16)
    p.add_argument('--tile-rows', type=int, default=128)
    p.add_argument('--profile', action='store_true')
    p.add_argument('--child', action='store_true', help=argparse.SUPPRESS)
    a = p.parse_args()
    os.environ['CUGEO_FULL_INVERSE'] = a.inverse
    eligible(a.correctness)
    preparation = load(a.preparation_manifest)
    assert preparation['ready'] and preparation['total_descriptors'] == 130
    assert str(a.case) in {c['case'] for c in preparation['cases']}
    assert os.environ.get('CUGEO_FULL_NATIVE_DECODE') == '1'
    assert os.environ.get('CUGEO_FULL_DIAGNOSTICS') == '0'
    assert a.threads > 0 and a.tile_rows > 0
    assert a.bands and len(a.bands) == len(set(a.bands)) and set(a.bands) <= set(BANDS)
    if a.child:
        measured(a)
        return
    facts = prepare_case(a.case, a.output_dir, a.bands)
    command = [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], '--child']
    if a.profile:
        command = ['nsys', 'profile', '--trace=cuda,nvtx,osrt', '--sample=none',
                   '--cpuctxsw=none', '--osrt-threshold=100000',
                   '--osrt-backtrace-threshold=1000000000', '--wait=all',
                   '--force-overwrite=false', '--output=' + str(a.output_dir / 'full-cugeo'),
                   *command]
    started = time.perf_counter()
    with (a.output_dir / 'pipeline.log').open('w') as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=3600)
    caller_seconds = time.perf_counter() - started
    reports = []
    if result.returncode == 0:
        dest = load(a.root / 'DESTINATIONS.json')['cases'][facts['id']]['bands']
        for band in a.bands:
            reports.append(full.compare(a.case, band, a.output_dir / 'native' / band, dest[band]))
    passed = result.returncode == 0 and len(reports) == len(a.bands) and all(r['passed'] for r in reports)
    stages = load(a.output_dir / 'measured-stages.json') if result.returncode == 0 else None
    outputs = [a.output_dir / 'native' / b / (f + '.tif')
               for b in a.bands for f in ('nearest', 'bilinear')]
    record = {'engine': 'cugeo', 'id': facts['id'], 'full13bands': set(a.bands) == set(BANDS),
              'bands': a.bands, 'inverse': a.inverse,
              'filters': ['nearest', 'bilinear'], 'command': command,
              'exit_code': result.returncode,
              'artifact_caller_seconds_including_validation_exports': caller_seconds,
              'native_process_seconds': stages['native_process_seconds'] if stages else None,
              'profiled': a.profile, 'correctness_passed': passed,
              'timing_eligible': passed and not a.profile, 'stages': stages,
              'binary': str(a.binary), 'binary_sha256': full.sha(a.binary),
              'correctness': str(a.correctness), 'correctness_sha256': full.sha(a.correctness),
              'preparation_manifest': str(a.preparation_manifest),
              'preparation_manifest_sha256': full.sha(a.preparation_manifest),
              'source_wrapper_preparation_excluded': True, 'validation_excluded': True,
              'cache_policy': 'Fresh native process '
                  'per band. OS file cache and existing JIT caches retained; no global drop. '
                  'No persistent prepared-state reuse between pipeline invocations.',
              'writing': 'Untimed validation export: GTiff tiled DEFLATE predictor2 Float32 nodata0 no overviews',
              'outputs': [{'path': str(o), 'sha256': full.sha(o)} for o in outputs if o.exists()],
              'comparisons': reports}
    full.save(a.output_dir / 'benchmark-run.json', record)
    assert passed and len(record['outputs']) == 2 * len(a.bands), 'full pipeline or post-run comparison failed'
    print(json.dumps({k: v for k, v in record.items() if k not in ('comparisons', 'stages', 'outputs')}), flush=True)


if __name__ == '__main__':
    main()
