# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Matched local CPU/CUDA full-band measurements after independent qualification.

Device-resident CUDA timing uses the native internal entry-to-completion clock.
Full exports, NPY/TIFF spooling and validation follow completion and its NVTX
range. The explicit host-output baseline retains its native-process boundary.
Both use native JP2 decoding and the same prepared physical geometry.
"""
import argparse
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import full
from bench_common import load, save

TEN_BANDS = ('B02', 'B03', 'B04', 'B08', 'B05', 'B06', 'B07', 'B8A', 'B11', 'B12')


def prerequisites(a):
    qualification, analytic = load(a.qualification), load(a.analytic)
    assert qualification['passed'] and qualification['complete'] and qualification['full_130_band_matrix']
    assert qualification['requires_cuda_route'] and len(qualification['bands']) == 130
    assert analytic['passed'] and not analytic['failures']
    assert analytic['library_sha256'] == full.sha(os.environ['CUGEO_FULL_INVERSE_LIBRARY'])
    if a.output_residency == 'device':
        binary_hash = full.sha(a.binary)
        helpers_hash = full.sha(os.environ['CUGEO_FULL_CAST_LIBRARY'])
        for band in qualification['bands']:
            assert band['cuda_execution'].get('output_residency') == 'device', 'qualification must exercise retained device outputs'
            assert band['artifacts']['native_binary']['sha256'] == binary_hash
            assert band['artifacts']['helpers_dso']['sha256'] == helpers_hash
    assert os.environ['CUGEO_FULL_NATIVE_DECODE'] == '1'
    held = json.loads(os.environ.get('CUGEO_GPU_HELD', '[]'))
    assert any(e.get('exclusive') and e.get('quiet') for e in held), 'use exclusive quiet admission'
    return qualification, analytic


def measured(a):
    os.environ['CUGEO_FULL_INVERSE'] = a.mode
    os.environ['CUGEO_FULL_OUTPUT_RESIDENCY'] = a.output_residency
    os.environ['CUGEO_FULL_DIAGNOSTICS'] = '0'
    case = next(Path(c['case']) for c in load(a.preparation_manifest)['cases'] if c['id'] == a.case)
    dest = load(a.root / 'DESTINATIONS.json')['cases'][a.case]['bands']
    records = []
    helpers = ctypes.CDLL(os.environ['CUGEO_FULL_CAST_LIBRARY'])
    helpers.cugeo_local_ortho_range_push.argtypes = [ctypes.c_char_p]
    helpers.cugeo_local_ortho_range_push.restype = None
    helpers.cugeo_local_ortho_range_pop.argtypes = []
    helpers.cugeo_local_ortho_range_pop.restype = None
    for band in a.bands:
        output = a.output / a.case / band
        packet = full.prepare(case, band, dest[band], output, verify_source=False)
        helpers.cugeo_local_ortho_range_push((f'{a.mode}/{band}: invocation with deferred export' if a.output_residency == 'device' else f'{a.mode}/{band}: native raster processing; no TIFF').encode())
        try:
            native_seconds = full.execute(packet, output, a.threads, a.tile_rows, a.binary)
        finally:
            helpers.cugeo_local_ortho_range_pop()
        native = load(output / 'native-run.json')
        assert native['complete'] and native['pixels'] == dest[band]['width'] * dest[band]['height']
        if a.output_residency == 'device':
            assert native['output_residency'] == 'device' and not native['source_verified'] and not native['diagnostics']
        processing_seconds = native['processing_seconds'] if a.output_residency == 'device' else native_seconds
        helpers.cugeo_local_ortho_range_push(b'validation TIFF export; outside processing')
        try:
            write_seconds = full.write(output, dest[band])
        finally:
            helpers.cugeo_local_ortho_range_pop()
        records.append({'band': band, 'pixels_per_filter': dest[band]['width'] * dest[band]['height'],
                        'native_processing_seconds': processing_seconds,
                        'native_invocation_seconds_including_exports': native_seconds,
                        'validation_tiff_write_seconds': write_seconds, 'native': native})
        save(a.output / 'measured.json', {'complete': len(records) == len(a.bands), 'mode': a.mode,
             'native_processing_seconds': sum(r['native_processing_seconds'] for r in records), 'bands': records})
        print(json.dumps({'mode': a.mode, 'band': band, 'native_processing_seconds': processing_seconds,
                        'native_invocation_seconds_including_exports': native_seconds,
                          'validation_tiff_write_seconds': write_seconds}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--preparation-manifest', type=Path, required=True)
    p.add_argument('--qualification', type=Path, required=True)
    p.add_argument('--analytic', type=Path, required=True)
    p.add_argument('--case', required=True)
    p.add_argument('--binary', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--mode', choices=['cpu', 'cuda'], required=True)
    p.add_argument('--output-residency', choices=['host', 'device'])
    p.add_argument('--bands', nargs='+', default=list(TEN_BANDS))
    p.add_argument('--threads', type=int, default=16)
    p.add_argument('--tile-rows', type=int, default=128)
    p.add_argument('--profile', action='store_true')
    p.add_argument('--warmup', action='store_true')
    p.add_argument('--child', action='store_true', help=argparse.SUPPRESS)
    a = p.parse_args()
    a.output_residency = a.output_residency or ('device' if a.mode == 'cuda' else 'host')
    assert a.mode == 'cuda' or a.output_residency == 'host'
    prerequisites(a)
    assert a.bands and len(set(a.bands)) == len(a.bands) and set(a.bands) <= set(TEN_BANDS)
    assert a.threads > 0 and a.tile_rows > 0
    if a.child:
        measured(a)
        return
    assert not a.output.exists(), 'use fresh measurement output'
    a.output.mkdir(parents=True)
    command = [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], '--child']
    if a.profile:
        command = ['nsys', 'profile', '--trace=cuda,nvtx,osrt', '--sample=none', '--cpuctxsw=none',
                   '--osrt-threshold=100000', '--osrt-backtrace-threshold=1000000000', '--wait=all',
                   '--force-overwrite=false', '--output=' + str(a.output / ('full-' + a.mode)), *command]
    tick = time.perf_counter()
    with (a.output / 'pipeline.log').open('w') as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=1800)
    caller = time.perf_counter() - tick
    comparisons = []
    if result.returncode == 0:
        case = next(Path(c['case']) for c in load(a.preparation_manifest)['cases'] if c['id'] == a.case)
        destinations = load(a.root / 'DESTINATIONS.json')['cases'][a.case]['bands']
        for band in a.bands:
            comparisons.append(full.compare(case, band, a.output / a.case / band, destinations[band]))
    passed = result.returncode == 0 and len(comparisons) == len(a.bands) and all(c['passed'] for c in comparisons)
    record = {'mode': a.mode, 'case': a.case, 'bands': a.bands, 'filters': ['nearest', 'bilinear'],
              'full_extent': True, 'complete': passed, 'passed': passed, 'profiled': a.profile,
              'warmup': a.warmup, 'timing_eligible': passed and not a.profile and not a.warmup,
              'command': command, 'exit_code': result.returncode,
              'artifact_caller_seconds_including_validation_exports': caller,
              'primary_metric': 'measured.native_processing_seconds',
              'output_residency': a.output_residency,
              'measured': load(a.output / 'measured.json') if result.returncode == 0 else None,
              'binary': str(a.binary), 'binary_sha256': full.sha(a.binary),
              'inverse_library': os.environ['CUGEO_FULL_INVERSE_LIBRARY'],
              'inverse_library_sha256': full.sha(os.environ['CUGEO_FULL_INVERSE_LIBRARY']),
              'helpers_sha256': full.sha(os.environ['CUGEO_FULL_CAST_LIBRARY']),
              'qualification': str(a.qualification), 'qualification_sha256': full.sha(a.qualification),
              'analytic': str(a.analytic), 'analytic_sha256': full.sha(a.analytic),
              'cache_policy': 'Fresh native process/context per full band on both routes; '
                  'OS and existing JIT caches retained after correctness; no global cache drop '
                  'and no persistent process reuse. Warmup and repeat labels are explicit.',
              'boundary': ('Native Rust entry through setup/metadata/parse/decode/projection/inverse/sampling and final stream completion; '
                  'full outputs remain on device. Excludes OS process launch/Rust test dispatch, host exports, NPY/TIFF, '
                  'validation and physical geometry. No subtraction from invocation wall time.' if a.output_residency == 'device' else 'Prepared geometry NPY and original full JP2 through native process '
                  'startup/decode/projection/inverse/sampling and host pixels/status NPY spooling. '
                  'TIFF encoding/writing occurs after primary timing and NVTX processing. Preparation of metadata/NPYs, '
                  'source verification, map diagnostics, physical geometry and post-run '
                  'reference validation excluded. Physical-model cost must be reported separately.'),
              'comparisons': comparisons}
    save(a.output / 'measurement.json', record)
    assert passed, 'measured route or full independent comparison failed'
    print(json.dumps({k: v for k, v in record.items() if k not in ('comparisons', 'measured')}), flush=True)


if __name__ == '__main__':
    main()
