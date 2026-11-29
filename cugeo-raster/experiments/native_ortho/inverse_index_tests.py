# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand inverse index controls; independent exact models and full traversal.

Run under GPU admission with --library and --output. --baseline-library accepts
the retained pre-index inverse DSO as a distinct numerical control.
"""
import argparse
import ctypes as C
from collections import Counter
from pathlib import Path

import cupy as cp
from cupy_test_cleanup import release_cupy_pools
import numpy as np

import qualify_cuda as q


def affine_cell(i):
    cell = q.Cell()
    for node, point in zip(cell.nodes, ((2*i, 0), (2*i+1, 0), (2*i, 1), (2*i+1, 1))):
        node[:] = point
    cell.parameter_hi[:] = (1, 1)
    cell.world_lo[:] = (2*i, 0)
    cell.world_hi[:] = (2*i+1, 1)
    cell.source_step[:] = (1, 1)
    cell.index[:] = (i, 0)
    cell.source_extent[:] = (128, 2)
    return cell


def equal(left, right):
    xy, status = left
    other, codes = right
    q.require(np.array_equal(status, codes), 'candidate traversal changed classification')
    valid = status == 0
    q.require(np.array_equal(xy[valid].view(np.uint64), other[valid].view(np.uint64)),
              'candidate traversal changed successful coordinate payload')
    q.require(np.isnan(xy[~valid]).all() and np.isnan(other[~valid]).all(),
              'nonunique inverse did not invalidate coordinates')


def original(gpu, function, cells, queries, projection=None):
    with cp.cuda.ExternalStream(gpu.stream.value):
        model = cp.asarray(np.frombuffer(cells, dtype=np.uint8))
        queries = np.asarray(queries, dtype=np.float64).reshape(-1, 2)
        x, y = (cp.asarray(np.ascontiguousarray(queries[:, k])) for k in (0, 1))
        status = cp.zeros(len(queries), cp.uint8) if projection is None else cp.asarray(projection, dtype=cp.uint8)
        gpu.check(function(model.data.ptr, len(cells), x.data.ptr, y.data.ptr,
                           status.data.ptr, len(queries), gpu.stream))
        gpu.check(gpu.cuda.cudaStreamSynchronize(gpu.stream))
        return np.column_stack((cp.asnumpy(x), cp.asnumpy(y))), cp.asnumpy(status)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--baseline-library', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    q.subprocess.run([q.sys.executable, q.os.environ['CUGEO_GPU_RUN'], '--held'], check=True)
    gpu = q.Runtime(args.library, '/usr/local/cuda/lib64/libcudart.so')
    baseline = None
    if args.baseline_library:
        baseline_dso = C.CDLL(str(args.baseline_library))
        baseline = baseline_dso.cugeo_local_ortho_inverse
        baseline.argtypes = [C.c_void_p, C.c_size_t, C.c_void_p, C.c_void_p,
                             C.c_void_p, C.c_size_t, C.c_void_p]
        baseline.restype = C.c_int
    counts = Counter()
    controls = []
    try:
        for record in q.descriptor_records():
            cells = q.cells_for(record)
            queries = [[float(q.corpus.decode(v)) for v in record['input']['target']]]
            indexed = gpu.execute(cells, queries)
            scan = gpu.execute(cells, queries, strategy=1)
            equal(indexed, scan)
            if baseline:
                equal(indexed, original(gpu, baseline, cells, queries))
            counts[q.check_answer(record, indexed[0][0], indexed[1][0])] += 1
            counts['encoded_cases'] += 1
        controls.append('encoded exact roots, sampling boundaries and baseline payload parity')

        cells = (q.Cell * 64)(*[affine_cell(i) for i in range(64)])
        queries = [[2*i+.25, .75] for i in range(64)] + [[1.5, .5], [-1, 0], [200, 0]]
        for chunk in (None, 7):
            answer = gpu.execute(cells, queries, chunk=chunk)
            equal(answer, gpu.execute(cells, queries, strategy=1, chunk=chunk))
            if baseline:
                equal(answer, original(gpu, baseline, cells, queries))
            q.require(np.all(answer[1][:64] == 0) and np.all(answer[1][64:] == 1),
                      'affine inverse lost a candidate or supplied an outside root')
            np.testing.assert_array_equal(answer[0][:64], [[i+.25, .75] for i in range(64)])
            counts['ordered_affine_queries'] += len(queries)
        controls.append('large separated cell set and irregular chunk reuse')

        variants = []
        for lo, hi in ((float('-inf'), float('inf')), (float('nan'), float('nan')),
                       (1., -1.)):
            copy = (q.Cell * len(cells)).from_buffer_copy(cells)
            copy[17].world_lo[0], copy[17].world_hi[0] = lo, hi
            variants.append(('finite cell without usable bounds', copy, queries, None))
        copy = (q.Cell * len(cells)).from_buffer_copy(cells)
        copy[31].kind = 3
        variants.append(('unresolved precedence', copy, [[.25, .75], [199., .5]], [5, 5]))
        copy = (q.Cell * len(copy)).from_buffer_copy(copy)
        copy[63] = affine_cell(0)
        copy[63].index[0] = 63
        variants.append(('remote overlap over unresolved', copy, [[.25, .75]], [4]))
        copy = (q.Cell * len(cells)).from_buffer_copy(cells)
        copy[0].kind, copy[1].kind = 1, 2
        for i in (0, 1):
            for node in copy[i].nodes:
                node[:] = (float('nan'), float('nan'))
        variants.append(('empty and hole cells', copy, [[.25, .75], [2.25, .75]], [1, 1]))
        for name, model, queries, expected in variants:
            answer = gpu.execute(model, queries)
            equal(answer, gpu.execute(model, queries, strategy=1))
            if baseline:
                equal(answer, original(gpu, baseline, model, queries))
            if expected is not None:
                np.testing.assert_array_equal(answer[1], expected)
            counts['fallback_queries'] += len(queries)
            controls.append(name)

        empty = (q.Cell * 0)()
        answer = gpu.execute(empty, [[0, 0]])
        q.require(answer[1][0] == 1, 'empty grid must be outside')
        equal(answer, gpu.execute(empty, [[0, 0]], strategy=1))
        grid = C.c_void_p()
        gpu.check(gpu.prepare(cells, len(cells), 0, gpu.stream, C.byref(grid)))
        try:
            nbytes, indexed = C.c_size_t(), C.c_uint32()
            temporary, synchronizations = C.c_size_t(-1), C.c_size_t()
            gpu.check(gpu.info(grid, C.byref(nbytes), C.byref(indexed),
                               C.byref(temporary), C.byref(synchronizations)))
            q.require(indexed.value != 0, 'candidate index path was not exercised')
            # inverse.h and WARP.md define device payload accounting and host preparation completion.
            q.require(nbytes.value >= C.sizeof(cells), 'retained device storage omits cells')
            q.require(temporary.value == 0, 'host preparation reported temporary device payload')
            q.require(synchronizations.value > 0, 'host preparation completion wait was not reported')
            for cell in cells:
                cell.world_lo[:] = (1000, 1000)
                cell.world_hi[:] = (1001, 1001)
                for node in cell.nodes:
                    node[:] = (1000, 1000)
            with cp.cuda.ExternalStream(gpu.stream.value):
                x, y, status = cp.array([.25]), cp.array([.75]), cp.zeros(1, cp.uint8)
                gpu.check(gpu.call(grid, x.data.ptr, y.data.ptr, status.data.ptr, 1, gpu.stream))
                gpu.check(gpu.cuda.cudaStreamSynchronize(gpu.stream))
                np.testing.assert_array_equal(cp.asnumpy(status), [0])
                np.testing.assert_array_equal(cp.asnumpy(x), [.25])
                np.testing.assert_array_equal(cp.asnumpy(y), [.75])
                different = C.c_void_p()
                gpu.check(gpu.cuda.cudaStreamCreateWithFlags(C.byref(different), 1))
                try:
                    q.require(gpu.call(grid, x.data.ptr, y.data.ptr, status.data.ptr, 1, different) == 400,
                              'prepared inverse accepted a foreign stream')
                finally:
                    gpu.check(gpu.cuda.cudaStreamDestroy(different))
        finally:
            gpu.check(gpu.release(C.byref(grid)))
        q.require(grid.value is None, 'release did not clear the prepared handle')
        gpu.check(gpu.release(C.byref(grid)))
        for strategy, count in ((2, 0), (0, 2**64-1)):
            grid = C.c_void_p(1)
            q.require(gpu.prepare(None, count, strategy, gpu.stream, C.byref(grid)) == 1
                      and grid.value is None, 'invalid preparation did not fail closed')
        controls.append('host preparation accounting, snapshot lifetime, null/invalid extents, release, stream binding')
        q.require(counts['encoded_cases'] != 0, 'no independent encoded cases compared')
        q.save(args.output, {'passed': True, 'tier': 'on demand', 'counts': dict(counts),
                            'controls': controls, 'library_sha256': q.sha(args.library),
                            'baseline_sha256': q.sha(args.baseline_library) if baseline else None,
                            'safe_declines': counts['safe_decline'],
                            'skips': [] if baseline else ['retained pre-index inverse DSO'],
                            **q.identity()})
        print(dict(counts))
    finally:
        gpu.close()


if __name__ == '__main__':
    main()
    release_cupy_pools()
