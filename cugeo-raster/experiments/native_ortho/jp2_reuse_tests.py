# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand JP2 lifetime/oracle and allocation-reuse probe.

Preload jp2_allocation_audit.cpp compiled as a shared library, then libcudart.so.
Its real CUDA
allocation audit guards the requested absence of allocation/free after capacity
is sufficient. Use --baseline to measure both builds in one context and stream.
Timing includes the blocking API call with caller-owned output, excluding pixel
exports; cold/growth calls are reported separately. GDAL-pinned decoded pixels
and the independent interpolation model in warp_tests supply expected results.
"""
import argparse
import ctypes as ct
import gc
import hashlib
import json
from pathlib import Path
import time

import cupy as cp
import numpy as np
from cupy_test_cleanup import release_cupy_pools
from warp import Destination, RegisteredGeolocationGrid, WarpError, WarpPlane, WarpSession
from warp_tests import sample


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--build', type=Path, required=True)
    p.add_argument('--baseline', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--repeats', type=int, default=10)
    p.add_argument('--require-reuse', action='store_true')
    p.add_argument('--mutate-expected', action='store_true')
    a = p.parse_args()
    assert a.repeats > 0
    audit = ct.CDLL(None)
    audit.cugeo_test_allocation_begin.argtypes = []
    audit.cugeo_test_allocation_end.argtypes = [ct.POINTER(ct.c_ulonglong)]
    audit.cugeo_test_allocation_begin.restype = audit.cugeo_test_allocation_end.restype = None

    def measure(action):
        counts = (ct.c_ulonglong * 3)()
        audit.cugeo_test_allocation_begin()
        try:
            tick = time.monotonic()
            value = action()
            seconds = time.monotonic() - tick
        finally:
            audit.cugeo_test_allocation_end(counts)
        return value, dict(seconds=seconds, malloc=counts[0], free=counts[1], bytes=counts[2])

    root = Path(__file__).resolve().parents[2] / 'tests/data/sentinel2_safe'
    manifest = json.loads((root / 'SOURCE_MANIFEST.json').read_text())
    fixtures = []
    for band in ('B01', 'B05', 'B02'):
        f = next(f for f in manifest['fixtures'] if f['artifact']['path'] == 'l1b_' + band + '.jp2')
        assert f['oracle']['producer']['version'].startswith('GDAL 3.8.4')
        path, oracle = root / f['artifact']['path'], root / f['oracle']['pixels']['path']
        assert sha(path) == f['artifact']['sha256']
        assert sha(oracle) == f['oracle']['pixels']['sha256']
        s = f['structure']
        source = np.fromfile(oracle, '<u2').reshape(s['height'], s['width']).astype(np.float32)
        fixtures.append((path, source))
    stream = cp.cuda.Stream(non_blocking=True)
    report = dict(tier='on demand', fixtures=[dict(path=str(path), sha256=sha(path),
        shape=list(source.shape), oracle_sha256=sha(path.with_suffix('.u16'))) for path, source in fixtures],
        pid=__import__('os').getpid(), context=cp.cuda.driver.ctxGetCurrent(), stream=stream.ptr, builds=[])
    with stream:
        for name, build in ([('baseline', a.baseline)] if a.baseline else []) + [('candidate', a.build)]:
            result = dict(name=name, build=str(build), build_sha256=sha(build / 'BUILD.json'), calls=[], checks=[])
            setup = time.monotonic()
            session = WarpSession(library=build / 'libcugeo_raster.so',
                inverse_library=a.build / 'libnative_ortho_inverse.so',
                helper_library=a.build / 'libnative_ortho_helpers.so', stream=stream)
            grids, outputs, destinations = [], [], []
            for path, source in fixtures:
                h, w = source.shape
                x, y = np.meshgrid(np.array([0., float(w)]), np.array([0., float(h)]))
                grids.append(session.prepare_grid(RegisteredGeolocationGrid(x, y, source.shape,
                    (0., 0.), (float(w), float(h)), convention='pixel_corner')))
                destination = Destination(w, h, (0., 1., 0., 0., 0., 1.), 'EPSG:4326')
                destinations.append(destination)
                outputs.append({mode: WarpPlane.empty(destination) for mode in ('nearest', 'bilinear')})
            stream.synchronize()
            result['setup_seconds'] = time.monotonic() - setup

            def call(index, label):
                path, source = fixtures[index]
                value, record = measure(lambda: session.warp_geolocation(path, grids[index],
                    destination=destinations[index], out=outputs[index]))
                record.update(label=label, fixture=index)
                result['calls'].append(record)
                expected = source.copy()
                if a.mutate_expected:
                    expected[0, 0] += 1
                for plane in value.planes.values():
                    np.testing.assert_array_equal(plane.pixels.get(stream=stream), expected)
                    np.testing.assert_array_equal(plane.status.get(stream=stream), np.zeros(source.shape, np.uint8))
                    bits = np.unpackbits(plane.validity.get(stream=stream), bitorder='little')[:source.size]
                    np.testing.assert_array_equal(bits, np.ones(source.size, np.uint8))
                return record

            try:
                call(1, 'cold')
                def invalid_header():
                    try:
                        session.warp_geolocation(fixtures[2][0], grids[0],
                            destination=destinations[0], out=outputs[0])
                    except WarpError as error:
                        assert error.code == 7
                    else:
                        raise AssertionError('mismatched JP2 header accepted')
                _, result['invalid_header_before_growth'] = measure(invalid_header)
                assert result['invalid_header_before_growth']['malloc'] == 0
                result['checks'].append('JP2 header rejected before source capacity growth')
                call(0, 'smaller')
                call(2, 'growth')
                for index in (2, 1, 0, 2):
                    call(index, 'warmup')
                for _ in range(a.repeats):
                    for index in (2, 1, 0):
                        call(index, 'steady')
                result['checks'].append('repeated full decoded pixels/status/validity: same, smaller, larger')
                for index, (path, source) in enumerate(fixtures):
                    destination = Destination(17, 9, (-.75, 1., 0., -.25, 0., 1.), 'EPSG:4326')
                    nodata, fill = float(source[1, 1]), -123.
                    value = session.warp_geolocation(path, grids[index], destination=destination,
                        source_nodata=nodata, fill=fill)
                    for mode, plane in value.planes.items():
                        expected = np.empty((9, 17), np.float32)
                        status = np.empty(expected.shape, np.uint8)
                        for i, j in np.ndindex(expected.shape):
                            expected[i, j], status[i, j] = sample(source, j-.25, i+.25, mode, nodata, fill)
                        np.testing.assert_array_equal(plane.pixels.get(stream=stream), expected)
                        np.testing.assert_array_equal(plane.status.get(stream=stream), status)
                        bits = np.unpackbits(plane.validity.get(stream=stream), bitorder='little')[:expected.size]
                        np.testing.assert_array_equal(bits.reshape(expected.shape), status == 0)
                result['checks'].append('fractional nearest/bilinear, outside, nodata, fill and masks')
                for label, code, action in (
                    ('header shape', 7, lambda: session.warp_geolocation(fixtures[2][0], grids[0], destination=destinations[0], out=outputs[0])),
                    ('missing path', 3, lambda: session.warp_geolocation(root / 'absent.jp2', grids[0], destination=destinations[0], out=outputs[0])),
                    ('invalid fill', 2, lambda: session.warp_geolocation(fixtures[2][0], grids[2], destination=destinations[2], fill=np.inf)),
                ):
                    try:
                        action()
                    except WarpError as error:
                        assert error.code == code, (label, error.code)
                    else:
                        raise AssertionError(label + ' accepted')
                    call(2, 'recovery')
                    result['checks'].append('reuse after ' + label)
            finally:
                _, result['close'] = measure(session.close)
            assert not session.handle.value
            assert result['close']['free'] > 0
            session.close()
            for plane in outputs[2].values():
                np.testing.assert_array_equal(plane.pixels.get(stream=stream), fixtures[2][1])
            result['checks'].append('output readable after close and idempotent close')
            steady = [r for r in result['calls'] if r['label'] == 'steady']
            assert steady
            assert all(r['malloc'] > 0 for r in result['calls'] if r['label'] in ('cold', 'growth'))
            result['steady_median_seconds'] = float(np.median([r['seconds'] for r in steady]))
            result['steady_range_seconds'] = [min(r['seconds'] for r in steady), max(r['seconds'] for r in steady)]
            reused = [r for r in result['calls'] if r['label'] not in ('cold', 'growth')]
            result['reuse'] = all(r['malloc'] == r['free'] == 0 for r in reused)
            report['builds'].append(result)
            del value, plane, outputs
            gc.collect()
            cp.get_default_memory_pool().free_all_blocks()
    stream.synchronize()
    report['passed'] = not a.require_reuse or report['builds'][-1]['reuse']
    a.output.write_text(json.dumps(report, indent=2) + '\n')
    assert report['passed'], 'real CUDA allocation/free after capacity warmup'
    print('PASS JP2 reuse/oracle', sum(len(b['calls']) for b in report['builds']), 'calls')


if __name__ == '__main__':
    main()
    release_cupy_pools()
