# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate actual full-granule Nsight process, kernel, copy and OSRT records."""
import argparse
from pathlib import Path
import sqlite3
import subprocess

from bench_common import load, save


def inspect(database, engine, bands):
    connection = sqlite3.connect('file:' + str(database) + '?mode=ro', uri=True)
    tables = {r[0] for r in connection.execute("select name from sqlite_master where type='table'")}
    assert {'PROCESSES', 'OSRT_API'} <= tables, 'missing target-process/OSRT records'
    processes = connection.execute('select globalPid,pid,name from PROCESSES').fetchall()
    targets, kernels, copies = [], [], []
    if engine == 'sen2vm':
        for gp, pid, name in processes:
            if Path(name).name != 'java':
                continue
            count, threads = connection.execute(
                'select count(*),count(distinct globalTid) from OSRT_API '
                'where (globalTid>>24)=(?>>24)', (gp,)).fetchone()
            if count:
                targets.append({'pid': pid, 'name': name, 'osrt_events': count, 'osrt_threads': threads})
        assert targets and all(t['osrt_threads'] > 0 for t in targets), 'actual Java activity absent'
    else:
        assert {'CUPTI_ACTIVITY_KIND_KERNEL', 'CUPTI_ACTIVITY_KIND_MEMCPY', 'StringIds'} <= tables
        by_pid, memory_by_pid = {}, {}
        for gp, name, count, ns in connection.execute(
                'select k.globalPid,s.value,count(*),sum(k.end-k.start) '
                'from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.demangledName=s.id '
                'group by k.globalPid,s.value'):
            by_pid.setdefault(gp, []).append((name, count, ns))
        for gp, kind, count, size, ns in connection.execute(
                'select globalPid,copyKind,count(*),sum(bytes),sum(end-start) '
                'from CUPTI_ACTIVITY_KIND_MEMCPY group by globalPid,copyKind'):
            memory_by_pid.setdefault(gp, []).append((kind, count, size, ns))
        for gp, pid, name in processes:
            rows = by_pid.get(gp, [])
            if not rows:
                continue
            relevant = (any('CugeoRasterCudaParams' in r[0] for r in rows) if engine == 'cugeo'
                        else 'python' in Path(name).name)
            if not relevant:
                continue
            memory = memory_by_pid.get(gp, [])
            assert memory, 'actual target has no CUDA copies'
            if engine == 'cugeo':
                names = [r[0] for r in rows]
                assert any('grid_coordinates' in n for n in names)
                assert any('transform_contiguous_kernel' in n for n in names)
                assert any('nvjpeg2k::' in n for n in names)
                assert any('u16_to_f32' in n for n in names)
                assert any('inverse_kernel' in n for n in names), 'actual inverse CUDA kernel required'
                assert all(any('CugeoRasterCudaParams' in n and f'(bool){mode}' in n
                               for n in names) for mode in (0, 1)), 'both native samplers required'
            targets.append({'pid': pid, 'name': name, 'kernels': sum(r[1] for r in rows),
                            'copies': sum(r[1] for r in memory), 'copied_bytes': sum(r[2] for r in memory)})
            kernels.extend({'pid': pid, 'name': n, 'count': count, 'gpu_nanoseconds': ns}
                           for n, count, ns in rows)
            copies.extend({'pid': pid, 'kind': kind, 'count': count, 'bytes': size, 'gpu_nanoseconds': ns}
                          for kind, count, size, ns in memory)
        assert len(targets) == (bands if engine == 'cugeo' else 1), 'missing full native band processes'
    return {'passed': True, 'engine': engine, 'bands': bands, 'actual_target_processes': targets,
            'kernel_records': kernels, 'copy_records': copies,
            'cpu_ip_sampling': 'Unavailable under host perf_event_paranoid4; no CPU IP samples claimed. '
                'Actual Java OSRT/thread records are required. Other process names alone do not qualify.',
            'scope': f'Actual full {bands}-band granule; all full outputs independently validated outside profiling.'}


def resident_transfers(connection, record):
    windows = connection.execute(
        "select n.start,n.end,n.globalTid>>24 from NVTX_EVENTS n left join StringIds s on n.textId=s.id "
        "where coalesce(n.text,s.value)='device-resident processing'").fetchall()
    expected = len(record['bands'])
    assert len(windows) == expected and len({p for _, _, p in windows}) == expected
    d2h_kinds = [r[0] for r in connection.execute(
        "select id from ENUM_CUDA_MEMCPY_OPER where name in ('CUDA_MEMCPY_KIND_DTOH','CUDA_MEMCPY_KIND_ATOH','CUDA_MEMCPY_KIND_UVM_DTOH')")]
    assert d2h_kinds
    audited = []
    for start, end, pid in windows:
        assert end is not None and end > start
        copies = connection.execute(
            'select start,end,bytes,copyKind,streamId from CUPTI_ACTIVITY_KIND_MEMCPY where (globalPid>>24)=?', (pid,)).fetchall()
        downloads = [r for r in copies if r[3] in d2h_kinds]
        inside = [r for r in downloads if r[0] < end and r[1] > start]
        assert not inside, f'DtoH overlaps device processing in process {pid}: {inside}'
        assert downloads and all(r[0] >= end for r in downloads), 'missing or premature full export'
        audited.append({'pid': pid, 'processing_start_ns': start, 'processing_end_ns': end,
                        'processing_dtoh_bytes': sum(r[2] for r in inside),
                        'outside_dtoh_bytes': sum(r[2] for r in downloads),
                        'outside_dtoh_copies': len(downloads), 'all_copy_streams': sorted({r[4] for r in copies})})
    expected_bytes = sum(r['native']['resident_result_bytes'] + r['native']['aggregate_d2h_bytes']
                         for r in record['measured']['bands'])
    assert sum(r['outside_dtoh_bytes'] for r in audited) == expected_bytes, 'unexplained or incomplete export traffic'
    return {'passed': True, 'processing_dtoh_bytes': 0, 'expected_full_export_and_aggregate_bytes': expected_bytes,
            'processes': audited, 'boundary': 'All actual CUDA DtoH operations, including decoder/library operations; none filtered out.'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--engine', choices=['cugeo', 'sen2vm'], required=True)
    p.add_argument('--report', type=Path, required=True)
    p.add_argument('--run-record', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    record = load(a.run_record)
    assert record['profiled'] and record['passed'] and record['complete'] and record['full_extent']
    assert record['mode'] == 'cuda' and a.engine == 'cugeo'
    assert record['bands'] and len(record['bands']) == len(set(record['bands']))
    assert len(record['comparisons']) == len(record['bands'])
    assert all(r['passed'] and len(r['records']) == 4 for r in record['comparisons'])
    assert a.report.exists() and a.report.stat().st_size > 0
    database = a.report.with_suffix('.sqlite')
    if not database.exists():
        subprocess.run(['nsys', 'export', '--type=sqlite', '--force-overwrite=false',
                        '--output=' + str(database), str(a.report)], timeout=300, check=True)
    report = inspect(database, a.engine, len(record['bands']))
    connection = sqlite3.connect('file:' + str(database) + '?mode=ro', uri=True)
    labels = {r[0] for r in connection.execute(
        'select coalesce(n.text,s.value) from NVTX_EVENTS n left join StringIds s on n.textId=s.id '
        'where coalesce(n.text,s.value) is not null')}
    required = {'GPU destination projection', 'GPU geolocation inverse and status classification',
                'GPU nearest sampling', 'GPU bilinear sampling'}
    assert required <= labels, 'required actual CUDA stage NVTX labels absent'
    report['nvtx_stages'] = sorted(required)
    if record.get('output_residency') == 'device':
        report['resident_transfers'] = resident_transfers(connection, record)
    report.update(report=str(a.report), sqlite=str(database), bytes=a.report.stat().st_size,
                  run_record=str(a.run_record))
    save(a.output, report)


if __name__ == '__main__':
    main()
