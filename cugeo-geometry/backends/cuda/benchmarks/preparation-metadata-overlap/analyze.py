#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Archive the completed cooperative-import proof, including its failed gate."""
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import sys


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def timeline(root):
    profile_records = [json.loads(line) for line in (root / 'profile/profile.log').read_text().splitlines()
                       if line.startswith('{"passed":')]
    assert len(profile_records) == 1 and profile_records[0]['passed']
    assert profile_records[0]['warm_samples_per_arm_case'] == 0
    assert len(profile_records[0]['samples']) == 12
    database = sqlite3.connect(f"file:{root / 'profile/overlap.sqlite'}?mode=ro", uri=True)
    database.row_factory = sqlite3.Row
    ranges = database.execute("select start,end,text from NVTX_EVENTS "
                              "where text like '%.%.0' and end is not null order by start").fetchall()
    assert len(ranges) == 12
    result = {}
    for outer in ranges:
        begin, end, name = outer
        case, mode, iteration = name.split('.')
        assert iteration == '0'
        kernels = database.execute(
            'select k.*,s.value name from CUPTI_ACTIVITY_KIND_KERNEL k '
            'join StringIds s on s.id=k.demangledName where start>=? and end<=? order by start',
            (begin, end)).fetchall()
        copies = database.execute('select * from CUPTI_ACTIVITY_KIND_MEMCPY '
                                  'where start>=? and end<=? order by start', (begin, end)).fetchall()
        slices = database.execute("select start,end from NVTX_EVENTS where text='recognition_slice' "
                                  'and start>=? and end<=? order by start', (begin, end)).fetchall()
        h2d = [copy for copy in copies if copy['copyKind'] == 1]
        coordinates = h2d[:20]
        assert [copy['bytes'] for copy in coordinates] == [8 << 20] * 19 + [616448]
        projection = [kernel for kernel in kernels if kernel['name'].startswith('project_xy_bits(')]
        materialize = [kernel for kernel in kernels if kernel['name'].startswith('metadata_encoding::materialize(')]
        encoded = case == 'original_1m' and mode != 'raw'
        expected_h2d = 160036888 if case == 'original_1k_prefix' else (169000000 if encoded else 196000024)
        assert len(projection) == 20 and len(materialize) == int(encoded)
        assert len(kernels) == 20 + int(encoded)
        assert sum(copy['bytes'] for copy in h2d) == expected_h2d
        assert len(copies) == len(h2d)  # Readback is outside this complete-import range.
        assert len(slices) == (26 if mode != 'raw' and case != 'original_1k_prefix' else 0)
        # One stream: these device intervals cannot overlap, so summing their
        # intersections does not double-count recognition time.
        device = sorted(coordinates + projection, key=lambda event: event['start'])
        assert all(left['end'] <= right['start'] for left, right in zip(device, device[1:]))
        span = device[-1]['end'] - device[0]['start']
        dma = sum(copy['end'] - copy['start'] for copy in coordinates)
        projection_time = sum(kernel['end'] - kernel['start'] for kernel in projection)
        overlap = sum(max(0, min(stop, event['end']) - max(start, event['start']))
                      for start, stop in slices for event in device)
        result[name] = {
            'diagnostic_complete_import_ms': (end - begin) / 1e6,
            'actual_kernels': len(kernels), 'actual_projection_kernels': len(projection),
            'actual_materialization_kernels': len(materialize), 'explicit_h2d_bytes': expected_h2d,
            'coordinate_h2d_bytes': sum(copy['bytes'] for copy in coordinates),
            'coordinate_dma_ms': dma / 1e6, 'projection_gpu_ms': projection_time / 1e6,
            'coordinate_device_span_ms': span / 1e6,
            'coordinate_device_gaps_ms': (span - dma - projection_time) / 1e6,
            'recognition_slices': len(slices),
            'recognition_slice_wall_ms': sum(stop - start for start, stop in slices) / 1e6,
            'recognition_overlap_with_coordinate_device_ms': overlap / 1e6,
        }
    sequential = result['original_1m.sequential.0']
    cooperative = result['original_1m.cooperative.0']
    delta = {key: cooperative[key] - sequential[key] for key in (
        'coordinate_device_span_ms', 'coordinate_device_gaps_ms', 'recognition_slice_wall_ms',
        'recognition_overlap_with_coordinate_device_ms')}
    database.close()
    return {'diagnostic_only': True, 'range_checks_passed': True,
            'profile_process': profile_records[0]['process'], 'profile_samples': 12,
            'CUDA_MODULE_LOADING': None, 'LD_PRELOAD': None,
            'ranges': result,
            'target_cooperative_minus_sequential': delta,
            'interpretation': 'Recognition overlaps more device work, but the coordinate sequence develops additional gaps. '
                              'This is not idle-CPU evidence or an additive saving estimate. The five-process normal '
                              'measurements determine the failed prerequisite, even though this instrumented target sample '
                              'happens to favor cooperative over sequential scheduling.',
            'traffic_scope': 'Explicit CUPTI H2D bytes and kernel launches only; no hardware DRAM or PCIe bus counters. '
                             'Encoded calls also pass a 240-byte kernel argument structure (51 logical value bytes).'}


def main(root):
    plan = json.loads((root / 'plan.json').read_text())
    measurements = json.loads((root / 'measurements/report.json').read_text())
    assert measurements['execution_passed']
    assert not measurements['complete_phase_saving_prerequisite_passed']
    assert measurements['files_after'] == plan['files']
    for name, digest in plan['files'].items():
        assert sha(root / name) == digest, name
    records = [json.loads((root / f'measurements/{index}.json').read_text()) for index in range(5)]
    assert sum(len(record['samples']) for record in records) == 1860
    for record in records:
        assert record['released_physical_bytes'] == 200 << 20
        assert record['retained_physical_bytes'] == 184 << 20
        assert record['scratch_physical_bytes'] == 16 << 20
        assert record['extra_device_allocation_bytes'] == 0
        assert record['host_reserved_payload_bytes'] <= 512 << 20
        assert record['observed_peak'] <= 2 << 30
    profile = timeline(root)
    write(root / 'profile/analysis.json', profile)
    target = measurements['summary']['original_1m']
    assert all(value < 0 for value in target['sequential_minus_cooperative_per_process_ms'])
    contracts = json.loads((root / 'checks/contracts-2.json').read_text())
    assert contracts['passed']
    sanitizers = {}
    for tool in ('memcheck', 'initcheck', 'racecheck', 'synccheck'):
        log = (root / f'checks/{tool}-2.log').read_text()
        assert ('ERROR SUMMARY: 0 errors' in log or 'RACECHECK SUMMARY: 0 hazards' in log)
        sanitizers[tool] = {'passed': True, 'log': f'checks/{tool}-2.log',
                            'CUDA_MODULE_LOADING': 'EAGER', 'scope': 'private_import_only'}
    report = {
        'execution_passed': True, 'complete_phase_saving_prerequisite_passed': False,
        'full_preparation_followup': False, 'production_modified': False,
        'decision': 'Stop this overlap route: 0.243136ms saving misses 0.8ms; sequential is faster in every target process.',
        'plan_sha256': sha(root / 'plan.json'),
        'measurement_report_sha256': sha(root / 'measurements/report.json'),
        'profile_analysis_sha256': sha(root / 'profile/analysis.json'),
        'binary_sha256': sha(root / 'artifacts/overlap_benchmark'),
        'fixture_sha256': sha(root / 'fixture/fixture.bin'),
        'reference_projection_library_sha256': sha(root / 'artifacts/libprojection-v2.so'),
        'contracts': contracts, 'sanitizers': sanitizers,
        'processes': 5, 'warm_samples_per_process_case_arm': 30,
        'first_after_readiness_samples_per_process_case_arm': 1, 'total_samples': 1860,
        'required_saving_ms': .8, 'summary': measurements['summary'],
        'coordinate_h2d_bytes': 160000000, 'coordinate_chunks': 20, 'last_chunk_vertices': 19264,
        'retained_physical_bytes': 184 << 20, 'scratch_physical_bytes': 16 << 20,
        'staging_nonowning_view_bytes': 8 << 20, 'extra_device_allocation_bytes': 0,
        'host_reserved_payload_bytes': records[0]['host_reserved_payload_bytes'],
        'stack_state_bytes': 776, 'device_cap': 2 << 30, 'host_payload_cap': 512 << 20,
        'interval_diagnosis': profile['target_cooperative_minus_sequential'],
        'limitations': [
            'Private coordinate/metadata import microcall, not complete preparation or modern SDK device-input preparation.',
            'Common allocation/readiness, readback verification and cleanup are reported separately from the import timer.',
            'All output XY/metadata/key bytes are checked after every measured call; the 1K prefix is a byte-layout control, not an admitted geometry.',
            'Normal timing uses default stream with CUDA_MODULE_LOADING and LD_PRELOAD unset; instrumentation is separate.',
            'Normal and sanitizer proofs concern this copied private importer; no new public numerical qualification is inferred.',
            'Initial build/proof/smoke artifacts remain preliminary before matching per-slice wrappers and default-stream correction.',
            'Previous metadata, AVX2 and preparation failures remain unchanged; no isolated savings are summed.',
        ],
    }
    write(root / 'report.json', report)
    lines = ['# Cooperative metadata recognition: failed saving prerequisite', '',
             'The fixed five-process result saves **0.243136 ms** against raw import, below the unchanged **0.8 ms** prerequisite. '
             'Cooperative scheduling is slower than sequential recognition in all five target processes. No full-preparation follow-up or production change follows.', '',
             '| Case | Raw ms | Sequential ms | Cooperative ms | Raw minus cooperative ms |',
             '|---|---:|---:|---:|---:|']
    for case, data in measurements['summary'].items():
        warm = data['warm']
        values = [warm[mode]['metrics']['complete_import_ms']['median'] for mode in ('raw', 'sequential', 'cooperative')]
        lines.append(f"| {case} | {values[0]:.6f} | {values[1]:.6f} | {values[2]:.6f} | {warm['raw_minus_cooperative_ms']:+.6f} |")
    lines += ['', 'All 1,860 samples completed the predeclared five fresh processes, 30 warm samples and one first-after-readiness sample for every case/arm. '
              'The JSON retains cold and warm outcomes, per-process comparisons, exact output checks, allocation/readiness, verification and cleanup. '
              'Heterogeneous and last-element-mismatch fallbacks regress by about 1.1 ms; the small prefix has no benefit.', '',
              'The Nsight diagnostic finds recognition/device overlap rising from 0.067128 to 0.799471 ms, while coordinate-device gaps rise from '
              '0.198337 to 0.909764 ms. The coordinate sequence expands from 8.541529 to 9.089211 ms. '
              'Its single instrumented first sample happens to favor cooperative scheduling; it does not override the five-process failure. '
              'More overlap did not establish spare CPU capacity or a complete-call gain.', '',
              'Every arm retains the exact 160 MB four-slot coordinate sequence: nineteen 8 MiB copies and a 616,448-byte final copy, '
              'each followed by the unchanged bitwise projection on the legacy default stream. The same 184 MiB retained and 16 MiB scratch '
              'reservations remain live under 2 GiB. Recognition uses 776 stack bytes and adds no allocation, pinning or thread. '
              'Encoded target calls upload 169,000,000 explicit bytes versus 196,000,024 raw bytes, with one additional materialization kernel; '
              'the 240-byte argument structure is recorded separately. These are transfer records, not physical bus/DRAM counters.', '',
              'Final private contracts pass 1,536 descriptor cases, 45 GPU byte/canary cases, 106,570,980 checked bytes, 20 rejections and '
              'nine queued-failure drains. Normal and all four private sanitizer lanes pass with explicit EAGER instrumentation. '
              'The full 1M smoke and each measured sample compare every output XY, metadata and key byte. '
              'Public structural/numerical validation remains unchanged in the frozen preparation reference; this private proof does not expand its qualification.', '',
              'The failed original encoding and AVX2 prerequisites stay independently archived. The 1M complete-preparation 25% gate remains unchanged and open.', '']
    (root / 'report.md').write_text('\n'.join(lines))
    (root / 'analysis').mkdir(exist_ok=True)
    shutil.copy2(Path(__file__), root / 'analysis/analyze.py')
    shutil.copy2(Path(__file__).with_name('remaining-opportunities.md'),
                 root / 'analysis/remaining-opportunities.md')
    # Preserve the actual earlier outcomes used in the closing assessment,
    # rather than relying only on textual recollection of those experiments.
    repository = root.parents[2]
    assessment_sources = {
        'packing-report.json': 'build/cugeo-geometry-cuda-preparation-profile/xy-attempt-2/report.json',
        'packing-import.hpp': 'backends/cuda/benchmarks/preparation-profile/packed_xy_import.hpp',
        'projection-report.json': 'build/cugeo-geometry-cuda-device-projection-evidence/attempt-1/report.json',
        'projection-profile.json': 'build/cugeo-geometry-cuda-device-projection-evidence/attempt-1/profile-1/analysis.json',
        'single-handle-report.json': 'build/cugeo-geometry-cuda-single-handle-evidence/attempt-1/report.json',
        'after-single-handle.json': 'build/cugeo-geometry-cuda-preparation-assessment/after-single-handle.json',
    }
    assessment_dir = root / 'analysis/references'
    assessment_dir.mkdir(exist_ok=True)
    receipt = {}
    for destination, source in assessment_sources.items():
        source_path = repository / source
        shutil.copy2(source_path, assessment_dir / destination)
        receipt[destination] = {'original': source, 'sha256': sha(source_path)}
        assert sha(assessment_dir / destination) == receipt[destination]['sha256']
    write(assessment_dir / 'receipt.json', receipt)
    files = {str(path.relative_to(root)): {'sha256': sha(path), 'bytes': path.stat().st_size}
             for path in sorted(root.rglob('*')) if path.is_file() and path != root / 'manifest.json'}
    manifest = {'schema': 1, 'files': files, 'file_count': len(files),
                'total_bytes': sum(record['bytes'] for record in files.values())}
    write(root / 'manifest.json', manifest)
    for name, record in files.items():
        assert sha(root / name) == record['sha256'] and (root / name).stat().st_size == record['bytes']
    print(json.dumps({'files': len(files), 'bytes': manifest['total_bytes'],
                      'report_sha256': sha(root / 'report.json'), 'manifest_sha256': sha(root / 'manifest.json')}))


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
