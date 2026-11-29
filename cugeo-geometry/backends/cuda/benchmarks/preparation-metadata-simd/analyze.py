#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Freeze host SIMD feasibility without promoting its failed prerequisite."""
import hashlib
import json
from pathlib import Path
import shutil
import sys


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def main(root):
    plan = json.loads((root / 'plan.json').read_text())
    result = json.loads((root / 'measurements/report.json').read_text())
    assert result['execution_passed'] and not result['host_feasibility_prerequisite_passed']
    assert result['files_after'] == plan['files']
    for name, digest in plan['files'].items():
        assert sha(root / name) == digest
    records = [json.loads((root / f'measurements/{i}.json').read_text()) for i in range(5)]
    primary = result['summary']['original_1m']['stream_prefix']
    report = {'execution_passed': True, 'host_feasibility_prerequisite_passed': False,
              'subsequent_GPU_experiment': False, 'production_modified': False,
              'decision': 'Stop SIMD route: complete recognition remains above frozen 0.60ms prerequisite.',
              'plan_sha256': sha(root / 'plan.json'), 'measurement_report_sha256': sha(root / 'measurements/report.json'),
              'binary_sha256': sha(root / 'artifacts/metadata_simd'),
              'frozen_algorithm_sha256': sha(root / 'reference/encoding.cuh'),
              'fixture_sha256': sha(root / 'fixture/fixture.bin'),
              'contracts': json.loads((root / 'checks/contracts.json').read_text()),
              'forced_unavailable_guard': {'expected_exit_code': 1, 'message': (root / 'checks/unavailable.stderr').read_text().strip(),
                                           'not_counted_as_accepted_execution': True},
              'actual_ISA': json.loads((root / 'build/environment.json').read_text())['actual_isa'],
              'processes': 5, 'samples': sum(len(r['samples']) for r in records),
              'warm_pairs_per_process_case_policy': 30, 'first_after_readiness_pairs': 1,
              'host_payload_cap': 512 << 20, 'reserved_host_payload_bytes': records[0]['host_reserved_payload_bytes'],
              'CUDA_calls': 0, 'host_limit_ms': .60, 'eventual_GPU_metadata_saving_requirement_ms': .8,
              'primary_SSE2_ms': primary['warm']['sse2']['median_ms'], 'primary_AVX2_ms': primary['warm']['avx2']['median_ms'],
              'primary_saving_ms': primary['warm']['median_saving_ms'], 'summary': result['summary'],
              'limitations': ['Host memcpy prefix and immediate repeat are explicit cache treatments, not guaranteed DRAM/cold-cache placement or CUDA H2D equivalence.',
                             'Both object variants compile the same extracted algorithm; no byte-accumulator or recognition algorithm rewrite is included.',
                             'The AVX2 guard is before dispatch; forced unavailable is a guard proof, not evidence of running on physically unsupported hardware.',
                             'Small gains with wider instructions do not independently prove DRAM bandwidth saturation; no hardware performance counters were collected.',
                             'No GPU metadata or complete preparation gate was rerun, and no production compiler flags changed.',
                             'One initial -Werror misleading-indentation build failure is retained in checks/build-1.log.']}
    write(root / 'report.json', report)
    lines = ['# Host SIMD recognition: failed feasibility prerequisite', '',
             'AVX2 complete recognition is **1.085957 ms**, above the frozen **0.60 ms** prerequisite. '
             'The matching SSE2 value is 1.114500 ms: only 0.028542 ms saved. No further GPU experiment or production change follows.', '',
             '| Case | Policy | SSE2 ms | AVX2 ms | Saving ms |', '|---|---|---:|---:|---:|']
    for case, policies in result['summary'].items():
        for name, data in policies.items():
            warm = data['warm']
            lines.append(f"| {case} | {name} | {warm['sse2']['median_ms']:.6f} | {warm['avx2']['median_ms']:.6f} | {warm['median_saving_ms']:+.6f} |")
    lines += ['', 'All five processes completed the fixed 30 warm pairs plus first-after-readiness pairs for four cases and two cache policies: '
              '2,480 exact descriptor records. The original target improves slightly in every stream-prefix process. '
              'The immediate-repeat AVX2 target is 0.893619 ms, also above the prerequisite. Both treatments are reported separately; neither is called a cold SDK call.', '',
              'The same frozen full-span recognition code was compiled into two objects. The baseline-ISA dispatcher checks AVX2 before dispatch; '
              'disassembly confirms SSE2 without YMM registers and AVX2 with YMM registers, without a shared out-of-line recognition helper. '
              'All 576 unaligned/boundary/affine-wrap/heterogeneous descriptor comparisons and nine exact error comparisons pass. '
              'The forced-unavailable guard rejects explicitly and is not counted as accepted numerical execution.', '',
              'The stream-prefix policy copies the same original 160 MB coordinates into an admitted host buffer before each recognition; '
              'immediate-repeat performs an untimed identical recognition before the measured call. Per-field, prefix, allocation and cleanup costs are retained. '
              'Every process verifies its actual metadata bytes unchanged, and copied source/fixture/binary hashes match before and after measurement. '
              'Host payload stays below 512 MiB. The executable has no CUDA runtime dependency or GPU calls.', '',
              'Wider vectors provide little benefit under the fixed streaming prefix. This does not by itself identify memory bandwidth, cache placement or instruction throughput as the sole bottleneck. '
              'The eventual requirement remains at least 0.8 ms saved in the complete GPU metadata call; that call is not rerun. '
              'The failed original GPU microproof remains unchanged, and the 1M complete-preparation 25% gate remains open.', '']
    (root / 'report.md').write_text('\n'.join(lines))
    (root / 'analysis').mkdir(exist_ok=True)
    shutil.copy2(Path(__file__), root / 'analysis/analyze.py')
    files = {str(p.relative_to(root)): {'sha256': sha(p), 'bytes': p.stat().st_size}
             for p in sorted(root.rglob('*')) if p.is_file() and str(p.relative_to(root)) != 'manifest.json'}
    manifest = {'schema': 1, 'files': files, 'file_count': len(files), 'total_bytes': sum(v['bytes'] for v in files.values())}
    write(root / 'manifest.json', manifest)
    for name, record in files.items():
        assert sha(root / name) == record['sha256'] and (root / name).stat().st_size == record['bytes']
    print('Frozen', len(files), 'files,', manifest['total_bytes'], 'bytes')
    print('report', sha(root / 'report.json'), 'manifest', sha(root / 'manifest.json'))


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
