#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Freeze and compare complete raw/sequential/cooperative import phases."""
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[4]
BUILD = REPO / 'build/cugeo-geometry-cuda-metadata-overlap/attempt-1'
BASE = REPO / 'build/cugeo-geometry-cuda-metadata-encoding-evidence/attempt-1'
LOADER = str(REPO / 'build/nvidia-580.173.02/extracted')
CASES = ['original_1m', 'heterogeneous_1m', 'last_mismatch_1m', 'original_1k_prefix']
MODES = ['raw', 'sequential', 'cooperative']


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def env():
    result = os.environ.copy()
    result['LD_LIBRARY_PATH'] = LOADER
    result['PYTHONDONTWRITEBYTECODE'] = '1'
    result.pop('CUDA_MODULE_LOADING', None)
    result.pop('LD_PRELOAD', None)
    return result


def freeze(root):
    root.mkdir(parents=True, exist_ok=False)
    shutil.copytree(Path(__file__).resolve().parent, root / 'source')
    shutil.copytree(BUILD / 'logs', root / 'checks')
    shutil.copytree(BASE / 'fixture', root / 'fixture')
    (root / 'artifacts').mkdir()
    for name in ['overlap_contracts', 'overlap_benchmark']:
        shutil.copy2(BUILD / 'build' / name, root / 'artifacts' / name)
    shutil.copy2(BASE / 'artifacts/libprojection-v2.so', root / 'artifacts/libprojection-v2.so')
    (root / 'reference').mkdir()
    for name in ['encoding.cuh', 'support.cuh']:
        shutil.copy2(BASE / 'source' / name, root / 'reference' / name)
    shutil.copytree(BASE / 'reference/include', root / 'reference/include')
    for name in ['source-v2.tar.gz', 'revision-2.json']:
        shutil.copy2(BASE / 'reference' / name, root / 'reference' / name)
    for label, directory in [('metadata', BASE), ('simd', REPO / 'build/cugeo-geometry-cuda-metadata-simd-evidence/attempt-1')]:
        for name in ['report.json', 'manifest.json']:
            shutil.copy2(directory / name, root / 'reference' / (label + '-' + name))
    shutil.copy2(REPO / 'build/cugeo-geometry-cuda-preparation-assessment/metadata-overlap.json', root / 'reference/overlap-assessment.json')
    (root / 'build').mkdir()
    shutil.copy2(BUILD / 'build/CMakeCache.txt', root / 'build/CMakeCache.txt')
    for target in ['overlap_contracts', 'overlap_benchmark']:
        for name in ['flags.make', 'link.txt', 'build.make']:
            shutil.copy2(BUILD / 'build/CMakeFiles' / (target + '.dir') / name, root / 'build' / (target + '.' + name))
    write(root / 'build/environment.json', {
        'nvcc': subprocess.check_output(['/usr/local/cuda-12.6/bin/nvcc', '--version'], text=True),
        'host_compiler': subprocess.check_output(['c++', '--version'], text=True),
        'CPU': subprocess.check_output(['lscpu'], text=True),
        'nsys': subprocess.check_output(['nsys', '--version'], text=True)})
    assert sha(root / 'fixture/fixture.bin') == 'a1ccd77a0b7c6eb130857bc66412914fdd369c0efd76b8d0e37dd4abe47f07a8'
    assert sha(root / 'artifacts/libprojection-v2.so') == '40a08f691486b9d35dd8a173c4598132beed9e5befc116e835ccd5c183e541d6'
    assert json.loads((root / 'checks/contracts-2.json').read_text())['passed']
    for kind in ['memcheck', 'initcheck', 'racecheck', 'synccheck']:
        text = (root / 'checks' / (kind + '-2.log')).read_text()
        assert ('0 hazards displayed (0 errors, 0 warnings)' if kind == 'racecheck' else 'ERROR SUMMARY: 0 errors') in text
    plan = {'schema': 1, 'frozen_unix': time.time(), 'complete_preparation_qualification': False,
            'processes': 5, 'warm_samples_per_process_case_arm': 30, 'first_after_readiness_samples': 1,
            'cases': CASES, 'arms': MODES, 'slice_bytes': 1 << 20, 'coordinate_chunks': 20,
            'coordinate_bytes': 160000000, 'last_chunk_vertices': 19264, 'stream_policy': 'legacy_default',
            'device_cap': 2 << 30, 'host_payload_cap': 512 << 20, 'retained_physical_bytes': 184 << 20,
            'scratch_physical_bytes': 16 << 20, 'raw_minus_cooperative_required_saving_ms': .8,
            'positive_raw_and_sequential_minus_cooperative_saving_each_process_required': True,
            'no_production_change': True, 'original_fixture_fingerprint': '539735eed1bbdf5acbe4b3171baa4da9de1767f16f5f12d67bd247ce904ccf73',
            'CUDA_MODULE_LOADING': None, 'LD_PRELOAD': None, 'LD_LIBRARY_PATH': LOADER,
            'files': {str(p.relative_to(root)): sha(p) for p in sorted(root.rglob('*')) if p.is_file()}}
    write(root / 'plan.json', plan)
    print('Frozen plan', sha(root / 'plan.json'), flush=True)


def command(root, process, warm=30):
    return [str(root / 'artifacts/overlap_benchmark'), '--library', str(root / 'artifacts/libprojection-v2.so'),
            '--input', str(root / 'fixture/fixture.bin'), '--layout', str(root / 'fixture/fixture.layout'),
            '--process', str(process), '--warm-samples', str(warm)]


def validate(data, process, warm=30):
    assert data['passed'] and data['reference_bag_passed'] and not data['full_preparation_qualification']
    assert data['process'] == process and data['warm_samples_per_arm_case'] == warm
    assert data['device_cap'] == 2 << 30 and data['host_payload_cap'] == 512 << 20
    assert data['host_reserved_payload_bytes'] <= 512 << 20 and data['observed_peak'] <= 2 << 30
    assert data['retained_physical_bytes'] == 184 << 20 and data['scratch_physical_bytes'] == 16 << 20
    assert data['released_physical_bytes'] == 200 << 20 and data['extra_device_allocation_bytes'] == 0
    assert data['stream_policy'] == 'legacy_default' and data['staging_view_bytes'] == 8 << 20
    assert len(data['samples']) == (warm + 1) * 12
    seen = set()
    for s in data['samples']:
        key = s['case'], s['mode'], s['iteration']
        assert key not in seen
        seen.add(key)
        assert s['phase'] == ('warm' if s['iteration'] else 'first_after_readiness')
        n = 1024 if s['case'] == 'original_1k_prefix' else 1000000
        meta = (n + 1) * 24 + n * 3
        encoded = s['mode'] != 'raw' and s['case'] == 'original_1m'
        scanned = s['mode'] != 'raw' and n == 1000000
        cooperative = scanned and s['mode'] == 'cooperative'
        assert s['coordinate_h2d_bytes'] == 160000000 and s['projection_launches'] == 20 and s['last_chunk_vertices'] == 19264
        assert s['key_h2d_bytes'] == n * 9 and s['verified_bytes'] == 80000000 + meta + n * 9
        assert s['metadata_h2d_bytes'] == (0 if encoded else meta)
        assert s['metadata_materialized_bytes'] == (meta if encoded else 0)
        assert s['metadata_scanned_bytes'] == (meta if scanned else 0)
        assert s['encoded_fields'] == (6 if encoded else 0) and s['kernel_argument_bytes'] == (240 if encoded else 0)
        assert s['encoded_value_bytes'] == (51 if encoded else 0) and s['materialization_launches'] == int(encoded)
        assert s['recognition_slices'] == (26 if scanned else 0)
        assert s['cooperative_slices'] == (20 if cooperative else 0)
        assert s['cooperative_scanned_bytes'] == (20 << 20 if cooperative else 0)
        assert s['remaining_scanned_bytes'] == ((meta - (20 << 20 if cooperative else 0)) if scanned else 0)
        assert all(math.isfinite(v) and v >= 0 for k, v in s.items() if k.endswith('_ms'))
    assert seen == {(c, m, i) for c in CASES for m in MODES for i in range(warm + 1)}


def run(root):
    plan = json.loads((root / 'plan.json').read_text())
    for name, digest in plan['files'].items():
        assert sha(root / name) == digest
    output = root / 'measurements'
    output.mkdir()
    query = ['nvidia-smi', '--query-gpu=uuid,name,driver_version,clocks.sm,clocks.mem,temperature.gpu,utilization.gpu,memory.used', '--format=csv,noheader']
    report = {'execution_passed': False, 'complete_preparation_qualification': False, 'plan_sha256': sha(root / 'plan.json'),
              'started_unix': time.time(), 'before': subprocess.check_output(query, env=env(), text=True), 'workers': []}
    records = []
    try:
        for process in range(5):
            args = command(root, process)
            start = time.time()
            result = subprocess.run(args, env=env(), capture_output=True, text=True, timeout=120)
            (output / f'{process}.json').write_text(result.stdout)
            (output / f'{process}.stderr').write_text(result.stderr)
            receipt = {'command': args, 'returncode': result.returncode, 'wall_seconds': time.time() - start}
            report['workers'].append(receipt)
            if result.returncode:
                raise RuntimeError(f'worker {process} failed; output retained')
            data = json.loads(result.stdout)
            validate(data, process)
            receipt['loaded_cuda_libraries'] = {name: sha(name) for name in data['loaded_cuda_libraries']}
            records.append(data)
            print(f'Completed {process + 1}/5 import workers', flush=True)
        report['after'] = subprocess.check_output(query, env=env(), text=True)
        summary = {}
        for case in CASES:
            entry = {}
            for phase in ['first_after_readiness', 'warm']:
                entry[phase] = {}
                for mode in MODES:
                    rows = [s for r in records for s in r['samples'] if (s['case'], s['phase'], s['mode']) == (case, phase, mode)]
                    metrics = {}
                    for field in rows[0]:
                        if field.endswith('_ms'):
                            values = sorted(s[field] for s in rows)
                            metrics[field] = {'median': statistics.median(values), 'p95': values[math.ceil(.95 * len(values)) - 1]}
                    entry[phase][mode] = {'samples': len(rows), 'metrics': metrics}
                for baseline in ['raw', 'sequential']:
                    entry[phase][baseline + '_minus_cooperative_ms'] = entry[phase][baseline]['metrics']['complete_import_ms']['median'] - entry[phase]['cooperative']['metrics']['complete_import_ms']['median']
            for baseline in ['raw', 'sequential']:
                savings = []
                for record in records:
                    groups = [[s['complete_import_ms'] for s in record['samples'] if (s['case'], s['phase'], s['mode']) == (case, 'warm', mode)] for mode in [baseline, 'cooperative']]
                    savings.append(statistics.median(groups[0]) - statistics.median(groups[1]))
                entry[baseline + '_minus_cooperative_per_process_ms'] = savings
            summary[case] = entry
        primary = summary['original_1m']
        report['summary'] = summary
        report['complete_phase_saving_prerequisite_passed'] = primary['warm']['raw_minus_cooperative_ms'] >= .8 and all(x > 0 for x in primary['raw_minus_cooperative_per_process_ms'] + primary['sequential_minus_cooperative_per_process_ms'])
        report['required_saving_ms'] = .8
        report['files_after'] = {name: sha(root / name) for name in plan['files']}
        assert report['files_after'] == plan['files']
        report['execution_passed'] = True
    finally:
        report['finished_unix'] = time.time()
        write(output / 'report.json', report)


if __name__ == '__main__':
    action, directory = sys.argv[1:]
    {'freeze': freeze, 'run': run}[action](Path(directory).resolve())
