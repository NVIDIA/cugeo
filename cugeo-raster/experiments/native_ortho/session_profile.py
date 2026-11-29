# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Audit the real persistent CUDA PID, epochs, decoder reuse and complete exports."""
import argparse
import json
from pathlib import Path
import sqlite3
import subprocess

import profile_check
import full


def inspect(directory):
    run = json.loads((directory / 'SESSION-RUN.json').read_text())
    assert run['passed'] and run['complete'] and run['profiled'] and run['single_native_process']
    report = directory / 'persistent.nsys-rep'
    database = directory / 'persistent.sqlite'
    if not database.exists():
        subprocess.run(['nsys', 'export', '--type=sqlite', '--force-overwrite=false',
                        '--output=' + str(database), str(report)], check=True, timeout=300)
    native = run['native']
    result = profile_check.inspect(database, 'cugeo', 1)
    assert len(result['actual_target_processes']) == 1
    c = sqlite3.connect('file:' + str(database) + '?mode=ro', uri=True)
    windows = c.execute("select n.start,n.end,n.globalTid>>24 from NVTX_EVENTS n left join StringIds s on n.textId=s.id where coalesce(n.text,s.value)='persistent batch processing' order by n.start").fetchall()
    assert len(windows) == run['epochs'] and len({w[2] for w in windows}) == 1
    pid = windows[0][2]
    copies = c.execute('select start,end,bytes,copyKind from CUPTI_ACTIVITY_KIND_MEMCPY where (globalPid>>24)=?', (pid,)).fetchall()
    kinds = {r[0] for r in c.execute("select id from ENUM_CUDA_MEMCPY_OPER where name in ('CUDA_MEMCPY_KIND_DTOH','CUDA_MEMCPY_KIND_ATOH','CUDA_MEMCPY_KIND_UVM_DTOH')")}
    assert kinds and copies
    downloads = [r for r in copies if r[3] in kinds]
    assert downloads
    for start, end, _ in windows:
        assert end and end > start
        assert not [r for r in downloads if r[0] < end and r[1] > start], 'DtoH overlaps persistent processing'
    assert all(any(end <= r[0] < (windows[i + 1][0] if i + 1 < len(windows) else float('inf'))
                   for i, (_, end, _) in enumerate(windows)) for r in downloads), 'unclassified download outside epoch export'
    expected = sum(j['resident_result_bytes'] + j['aggregate_d2h_bytes'] for e in native['epochs'] for j in e['jobs'])
    assert not run['source_verified'], 'profile transfer budget requires source diagnostic export disabled'
    assert sum(r[2] for r in downloads) == expected, 'missing or hidden full-array/aggregate traffic'
    groups = c.execute('select k.contextId,k.streamId,count(*) from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.demangledName=s.id where (k.globalPid>>24)=? and (s.value like ? or s.value like ?) group by k.contextId,k.streamId', (pid, '%inverse_kernel%', '%CugeoRasterCudaParams%')).fetchall()
    assert len(groups) == 1, 'inverse/samplers must share one context/explicit stream'
    contexts = c.execute('select distinct contextId from CUPTI_ACTIVITY_KIND_KERNEL where (globalPid>>24)=?', (pid,)).fetchall()
    assert len(contexts) == 1, 'all native and codec kernels must share one CUDA context'
    for epoch, (start, end, _) in zip(native['epochs'], windows):
        for pattern, expected_calls in [('inverse_kernel', run['jobs_per_epoch']), ('grid_coordinates', run['jobs_per_epoch']), ('u16_to_f32', run['jobs_per_epoch'])]:
            count = c.execute('select count(*) from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.demangledName=s.id where (k.globalPid>>24)=? and k.start>=? and k.end<=? and s.value like ?', (pid, start, end, '%' + pattern + '%')).fetchone()[0]
            assert count == expected_calls, f'incomplete real {pattern} epoch work'
    sdk = json.loads((directory / 'sdk-audit.json').read_text())
    assert sdk['pid'] == native['pid'], 'SDK evidence must come from the native target'
    assert sdk['handles_created'] == sdk['handles_destroyed'] == sdk['states_created'] == sdk['states_destroyed'] == 1
    assert sdk['identity_mismatches'] == 0 and sdk['decode_image_calls'] == run['epochs'] * run['jobs_per_epoch']
    assert sdk['parser_created'] and sdk['parse_calls']
    result.update(passed=True, scope='One persistent native invocation, all full jobs and epochs independently compared after processing',
                  epochs=run['epochs'], jobs_per_epoch=run['jobs_per_epoch'], processing_dtoh_bytes=0,
                  outside_dtoh_bytes=sum(r[2] for r in downloads), outside_dtoh_copies=len(downloads),
                  single_context_stream_kernel_groups=groups, sdk=sdk, report=str(report), sqlite=str(database))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    full.save(a.output, inspect(a.directory))


if __name__ == '__main__':
    main()
