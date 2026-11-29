#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Frozen host-only SSE2/AVX2 feasibility, preserving all declared policies."""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[4]
BUILD = REPO / 'build/cugeo-geometry-cuda-metadata-simd/attempt-1'
REFERENCE = REPO / 'build/cugeo-geometry-cuda-metadata-encoding-evidence/attempt-1'
CASES = ['original_1m', 'heterogeneous_1m', 'last_mismatch_1m', 'original_1k_prefix']
POLICIES = ['stream_prefix', 'immediate_repeat']


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as source:
        for chunk in iter(lambda: source.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def freeze(root):
    root.mkdir(parents=True, exist_ok=False)
    shutil.copytree(Path(__file__).resolve().parent, root / 'source')
    shutil.copytree(BUILD / 'logs', root / 'checks')
    shutil.copytree(REFERENCE / 'fixture', root / 'fixture')
    (root / 'artifacts').mkdir()
    shutil.copy2(BUILD / 'build/metadata_simd', root / 'artifacts/metadata_simd')
    (root / 'reference').mkdir()
    for name in ['source/encoding.cuh', 'report.json', 'manifest.json']:
        shutil.copy2(REFERENCE / name, root / 'reference' / Path(name).name)
    (root / 'build').mkdir()
    for name in ['CMakeCache.txt', 'generated_encoding.hpp', 'generated_encoding.receipt.json']:
        shutil.copy2(BUILD / 'build' / name, root / 'build' / name)
    for target in ['metadata_simd', 'recognize_sse2', 'recognize_avx2']:
        for name in ['flags.make', 'build.make']:
            shutil.copy2(BUILD / 'build/CMakeFiles' / (target + '.dir') / name, root / 'build' / (target + '.' + name))
    shutil.copy2(BUILD / 'build/CMakeFiles/metadata_simd.dir/link.txt', root / 'build/link.txt')
    assembly = (root / 'checks/disassembly.txt').read_text()
    variants = {}
    for name in ['recognize_sse2', 'recognize_avx2']:
        match = re.search(r'^([0-9a-f]+) <' + name + r'>:\n(.*?)(?=^[0-9a-f]+ <|\Z)', assembly, re.M | re.S)
        body = match.group(2)
        variants[name] = {'address': match.group(1), 'ymm_references': body.count('%ymm'), 'vpxor_instructions': body.count('vpxor'),
                          'shared_out_of_line_recognize_helper': bool(re.search(r'call.*recognize\(', body))}
        assert not variants[name]['shared_out_of_line_recognize_helper']
    assert variants['recognize_sse2']['ymm_references'] == 0 and variants['recognize_avx2']['ymm_references'] > 0
    dependencies = subprocess.check_output(['ldd', str(root / 'artifacts/metadata_simd')], text=True)
    assert 'libcuda' not in dependencies
    write(root / 'build/environment.json', {'compiler': subprocess.check_output(['c++', '--version'], text=True),
          'cpu': subprocess.check_output(['lscpu'], text=True), 'dependencies': dependencies,
          'cpuinfo': Path('/proc/cpuinfo').read_text().split('\n\n')[0], 'actual_isa': variants})
    assert json.loads((root / 'checks/contracts.json').read_text())['descriptor_comparisons'] == 576
    assert (root / 'checks/unavailable.stderr').read_text().strip() == 'metadata SIMD: AVX2 unavailable: experiment not executed'
    assert sha(root / 'fixture/fixture.bin') == 'a1ccd77a0b7c6eb130857bc66412914fdd369c0efd76b8d0e37dd4abe47f07a8'
    plan = {'schema': 1, 'frozen_unix': time.time(), 'host_only': True, 'CUDA_calls': 0,
            'processes': 5, 'warm_pairs_per_process_case_policy': 30, 'first_after_readiness_pairs': 1,
            'cases': CASES, 'policies': POLICIES, 'host_payload_cap': 512 << 20,
            'primary_case': 'original_1m', 'primary_policy': 'stream_prefix', 'host_recognition_limit_ms': .60,
            'each_process_improvement_required': True, 'eventual_GPU_metadata_saving_requirement_ms': .8,
            'no_production_promotion': True,
            'files': {str(p.relative_to(root)): sha(p) for p in sorted(root.rglob('*')) if p.is_file()}}
    write(root / 'plan.json', plan)
    print('Frozen plan', sha(root / 'plan.json'), flush=True)


def validate(data, process):
    assert data['passed'] and data['AVX2_admitted'] and data['CUDA_calls'] == 0 and data['process'] == process
    assert data['warm_pairs_per_case_policy'] == 30 and data['host_payload_cap'] == 512 << 20
    assert data['host_reserved_payload_bytes'] <= 512 << 20 and len(data['samples']) == 496
    observed, descriptors = set(), {}
    for s in data['samples']:
        key = s['case'], s['policy'], s['iteration'], s['variant']
        assert key not in observed
        observed.add(key)
        assert s['phase'] == ('warm' if s['iteration'] else 'first_after_readiness')
        assert len(s['field_ms']) == len(s['items']) == 6
        assert all(math.isfinite(x) and x >= 0 for x in s['field_ms'])
        assert math.isfinite(s['complete_recognition_ms']) and s['complete_recognition_ms'] >= 0
        assert s['encoded_fields'] == (6 if s['case'] == 'original_1m' else 0)
        assert s['scanned_bytes'] == (0 if s['case'] == 'original_1k_prefix' else 27000024)
        if s['case'] in descriptors:
            assert s['items'] == descriptors[s['case']]
        descriptors[s['case']] = s['items']
    assert observed == {(c, p, i, v) for c in CASES for p in POLICIES for i in range(31) for v in ['sse2', 'avx2']}
    assert len(data['source_fnv64_before_and_after']) == 24


def run(root):
    plan = json.loads((root / 'plan.json').read_text())
    for name, digest in plan['files'].items():
        assert sha(root / name) == digest
    env = os.environ.copy()
    env.pop('CUGEO_GEOMETRY_CUDA_SIMD_FORCE_UNAVAILABLE', None)
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    directory = root / 'measurements'
    directory.mkdir()
    report = {'execution_passed': False, 'host_only': True, 'CUDA_calls': 0,
              'plan_sha256': sha(root / 'plan.json'), 'started_unix': time.time(), 'workers': []}
    records = []
    try:
        for process in range(5):
            command = [str(root / 'artifacts/metadata_simd'), '--input', str(root / 'fixture/fixture.bin'),
                       '--layout', str(root / 'fixture/fixture.layout'), '--process', str(process), '--warm-samples', '30']
            start = time.time()
            result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=90)
            (directory / f'{process}.json').write_text(result.stdout)
            (directory / f'{process}.stderr').write_text(result.stderr)
            report['workers'].append({'command': command, 'returncode': result.returncode, 'wall_seconds': time.time() - start})
            if result.returncode:
                raise RuntimeError(f'worker {process} failed; logs retained')
            data = json.loads(result.stdout)
            validate(data, process)
            if records:
                assert data['source_fnv64_before_and_after'] == records[0]['source_fnv64_before_and_after']
            records.append(data)
            print(f'Completed {process + 1}/5 host-only workers', flush=True)
        summary = {}
        for case in CASES:
            summary[case] = {}
            for policy in POLICIES:
                entry = {}
                for phase in ['first_after_readiness', 'warm']:
                    entry[phase] = {}
                    for variant in ['sse2', 'avx2']:
                        items = [s for r in records for s in r['samples'] if (s['case'], s['policy'], s['phase'], s['variant']) == (case, policy, phase, variant)]
                        times = sorted(s['complete_recognition_ms'] for s in items)
                        entry[phase][variant] = {'samples': len(times), 'median_ms': statistics.median(times), 'p95_ms': times[math.ceil(.95 * len(times)) - 1],
                                               'field_median_ms': [statistics.median(s['field_ms'][i] for s in items) for i in range(6)]}
                    entry[phase]['median_saving_ms'] = entry[phase]['sse2']['median_ms'] - entry[phase]['avx2']['median_ms']
                savings = []
                for r in records:
                    groups = [[s['complete_recognition_ms'] for s in r['samples'] if (s['case'], s['policy'], s['phase'], s['variant']) == (case, policy, 'warm', variant)] for variant in ['sse2', 'avx2']]
                    savings.append(statistics.median(groups[0]) - statistics.median(groups[1]))
                entry['per_process_warm_saving_ms'] = savings
                summary[case][policy] = entry
        report['summary'] = summary
        primary = summary['original_1m']['stream_prefix']
        report['host_feasibility_prerequisite_passed'] = primary['warm']['avx2']['median_ms'] <= .60 and all(x > 0 for x in primary['per_process_warm_saving_ms'])
        report['host_limit_ms'] = .60
        report['eventual_GPU_metadata_saving_requirement_ms'] = .8
        report['files_after'] = {name: sha(root / name) for name in plan['files']}
        assert report['files_after'] == plan['files']
        report['execution_passed'] = True
    finally:
        report['finished_unix'] = time.time()
        write(directory / 'report.json', report)


if __name__ == '__main__':
    action, directory = sys.argv[1:]
    {'freeze': freeze, 'run': run}[action](Path(directory).resolve())
