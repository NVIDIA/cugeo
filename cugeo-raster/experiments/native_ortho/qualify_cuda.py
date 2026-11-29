# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand independent acceptance of the local CUDA inverse experiment.

All image pixels are compared at native resolution. Exact-model controls use
encoded input nodes and actual projected native queries, never candidate roots
as expectations. Oracle work, copies and files are outside performance runs.
"""
import argparse
from collections import Counter
from copy import deepcopy
import ctypes as C
from fractions import Fraction as F
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import subprocess
import sys

import numpy as np

RASTER = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RASTER))
from scripts import geolocation_exact as exact
from scripts import generate_geolocation_encoded as corpus
from scripts.geolocation_bounds import extrema


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def identity():
    return {'source_head': subprocess.check_output(['git', '-C', str(RASTER), 'rev-parse', 'HEAD'], text=True).strip(),
            'validator': str(Path(__file__).resolve()), 'validator_sha256': sha(__file__),
            'argv': sys.argv,
            'python': sys.executable, 'numpy': np.__version__,
            'exact_model_sha256': sha(RASTER / 'scripts/geolocation_exact.py')}


class Cell(C.Structure):
    _fields_ = [('nodes', (C.c_double * 2) * 4),
                *[(name, C.c_double * 2) for name in
                  ('parameter_lo', 'parameter_hi', 'world_lo', 'world_hi', 'source_offset', 'source_step')],
                *[(name, C.c_uint64 * 2) for name in ('index', 'source_extent')],
                ('center', C.c_uint32), ('kind', C.c_uint32)]


def cells_for(record):
    inp = record['input']
    require(inp['form'] != 'cell', 'descriptor controls require registered grids')
    nx = inp['node_shape'][1]
    planes = [[corpus.decode(v, inp[k]['dtype']) for v in inp[k]['bits']] for k in ('x', 'y')]
    decoded = deepcopy(record)
    decoded['expected']['domains'] = [
        {'index': tuple(d['index']), 'domain': tuple(F(v['fraction']) for v in d['domain'])}
        for d in record['expected']['domains']]
    for field in ('hole_cells', 'unresolved_cells'):
        decoded['expected'][field] = list(map(tuple, record['expected'][field]))
    cells = []
    for (i, j), domain, kind in corpus.native_cells(decoded):
        cell = Cell()
        cell.kind = {'Finite': 0, 'Empty': 1, 'Hole': 2, 'Unresolved(Unresolved::NonFinite)': 3}[kind]
        cell.center = inp['center']
        cell.index[:] = (i, j)
        cell.source_extent[:] = inp['shape']
        cell.source_offset[:] = list(map(corpus.decode, inp['offset']))
        cell.source_step[:] = list(map(corpus.decode, inp['step']))
        if kind == 'Finite':
            nodes = [tuple(planes[k][a if k == 0 else b] if inp['form'] == 'axes'
                           else planes[k][b * nx + a] for k in range(2))
                     for a, b in ((i, j), (i + 1, j), (i, j + 1), (i + 1, j + 1))]
            for dst, p in zip(cell.nodes, nodes):
                dst[:] = p
            outer = [corpus.decode(corpus.bracket(v)[k % 2]) for k, v in enumerate(domain)]
            cell.parameter_lo[:] = outer[::2]
            cell.parameter_hi[:] = outer[1::2]
            bounds = extrema(nodes, outer)
            cell.world_lo[:] = [float(corpus.decode(corpus.bracket(v)[0])) for v in bounds[::2]]
            cell.world_hi[:] = [float(corpus.decode(corpus.bracket(v)[1])) for v in bounds[1::2]]
        cells.append(cell)
    return (Cell * len(cells))(*cells)


def descriptor_records():
    path = RASTER / 'tests/data/geolocation_encoded/cases.json'
    records = json.loads(path.read_text())
    result = [r for r in records if r['scope'] == 'descriptor']
    tiny = F(1, 2**60)
    for name, x, offset, step, shape in (
        ('nearest_just_below_integer', [0, 1], (1, 0), (-1, 1), (2, 2)),
        ('bilinear_just_above_half', [0, 1], (F(1, 2), 0), (1, 1), (2, 2)),
        ('inside_upper_source', [0, 1], (2, 0), (-1, 1), (2, 2)),
        ('inside_lower_source', [0, 1], (0, 0), (1, 1), (2, 2)),
        ('outside_lower_source', [0, 1], (0, 0), (-1, 1), (2, 2)),
        ('distinct_roots_near_shared_edge', [1, 0, 1], (0, 0), (1, 1), (2, 2)),
    ):
        inp = {'form': 'axes', 'node_shape': [2, len(x)], 'shape': list(shape),
               'x': {'dtype': 'f64', 'bits': list(map(corpus.bits, x))},
               'y': {'dtype': 'f64', 'bits': list(map(corpus.bits, (0, 1)))},
               'offset': list(map(corpus.bits, offset)), 'step': list(map(corpus.bits, step)),
               'target': list(map(corpus.bits, (tiny, F(3, 4)))), 'center': False, 'band': True,
               'invalid': [], 'x_nodata': None, 'ignored_y_nodata': None}
        result.append({'id': 'rounded_footprint/' + name, 'input': inp,
                       'expected': exact.encode(corpus.solve(inp)), 'scope': 'descriptor',
                       'populations': ['rounded_footprint'],
                       'source': 'local independent analytic equations'})
    return result


def prepare_packet(output):
    records = descriptor_records()
    counts = Counter(r['expected']['classification'] for r in records)
    require(records and all(counts[c] for c in ('unique', 'absent', 'ambiguous', 'unresolved')),
            'missing analytic classification population')
    for record in records:
        actual = corpus.solve(record['input'])
        require(exact.encode(actual) == record['expected'], record['id'] + ': stale independent corpus')
    report = {'passed': True, 'tier': 'on demand', **identity(), 'cases': len(records),
              'classifications': dict(counts), 'records': records,
              'corpus_sha256': sha(RASTER / 'tests/data/geolocation_encoded/cases.json'),
              'scope': 'complete native descriptor corpus; cell-only mathematical cases excluded',
              'additional_runtime_controls': ['NaN/Inf queries', 'upstream projection failure',
                  'explicit nonblocking stream', 'zero, 1, 17, 257 rows', 'whole vs irregular chunks'],
              'limits': ['Preparing expected answers does not execute or qualify CUDA.']}
    save(output, report)
    return report


class Runtime:
    def __init__(self, library, runtime):
        self.cuda = C.CDLL(str(runtime))
        self.lib = C.CDLL(str(library))
        for name, args in {
            'cudaStreamCreateWithFlags': [C.POINTER(C.c_void_p), C.c_uint],
            'cudaStreamSynchronize': [C.c_void_p], 'cudaStreamDestroy': [C.c_void_p],
            'cudaMalloc': [C.POINTER(C.c_void_p), C.c_size_t], 'cudaFree': [C.c_void_p],
            'cudaMemcpyAsync': [C.c_void_p, C.c_void_p, C.c_size_t, C.c_int, C.c_void_p],
        }.items():
            function = getattr(self.cuda, name)
            function.argtypes = args
            function.restype = C.c_int
        self.call = self.lib.cugeo_local_ortho_inverse
        self.call.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p,
                              C.c_size_t, C.c_void_p]
        self.call.restype = C.c_int
        self.prepare = self.lib.cugeo_local_ortho_inverse_prepare
        self.prepare.argtypes = [C.c_void_p, C.c_size_t, C.c_uint32, C.c_void_p,
                                 C.POINTER(C.c_void_p)]
        self.prepare.restype = C.c_int
        self.release = self.lib.cugeo_local_ortho_inverse_release
        self.release.argtypes = [C.POINTER(C.c_void_p)]
        self.release.restype = C.c_int
        self.info = self.lib.cugeo_local_ortho_inverse_info
        self.info.argtypes = [C.c_void_p, C.POINTER(C.c_size_t), C.POINTER(C.c_uint32),
                              C.POINTER(C.c_size_t), C.POINTER(C.c_size_t)]
        self.info.restype = C.c_int
        self.stream = C.c_void_p()
        self.check(self.cuda.cudaStreamCreateWithFlags(C.byref(self.stream), 1))

    @staticmethod
    def check(code):
        require(code == 0, f'CUDA runtime code {code}')

    def execute(self, cells, queries, projection=None, chunk=None, strategy=0):
        queries = np.asarray(queries, dtype=np.float64).reshape(-1, 2)
        n = len(queries)
        arrays = [np.ascontiguousarray(queries[:, 0]), np.ascontiguousarray(queries[:, 1]),
                  np.zeros(n, np.uint8) if projection is None else np.array(projection, dtype=np.uint8)]
        pointers = []
        grid = C.c_void_p()
        try:
            self.check(self.prepare(cells, len(cells), strategy, self.stream, C.byref(grid)))
            for size in [a.nbytes for a in arrays]:
                p = C.c_void_p()
                self.check(self.cuda.cudaMalloc(C.byref(p), max(1, size)))
                pointers.append(p)
            for p, a in zip(pointers, arrays):
                self.check(self.cuda.cudaMemcpyAsync(p, C.c_void_p(a.ctypes.data), a.nbytes, 1, self.stream))
            if n == 0:
                self.check(self.call(grid, *pointers, 0, self.stream))
            else:
                chunk = chunk or n
                for start in range(0, n, chunk):
                    dst = [C.c_void_p(p.value + start * a.dtype.itemsize)
                           for p, a in zip(pointers, arrays)]
                    self.check(self.call(grid, *dst, min(chunk, n - start), self.stream))
            for p, a in zip(pointers, arrays):
                self.check(self.cuda.cudaMemcpyAsync(C.c_void_p(a.ctypes.data), p, a.nbytes, 2, self.stream))
            self.check(self.cuda.cudaStreamSynchronize(self.stream))
            return np.column_stack(arrays[:2]), arrays[2]
        finally:
            self.check(self.cuda.cudaStreamSynchronize(self.stream))
            self.check(self.release(C.byref(grid)))
            for p in pointers:
                self.check(self.cuda.cudaFree(p))

    def close(self):
        self.check(self.cuda.cudaStreamDestroy(self.stream))


def decode_exact(value):
    return exact.Q(F(value['a']), F(value['b']), F(value['sqrt']))


def exact_floor(value, extent):
    if value >= extent:
        return extent
    lo, hi = 0, extent
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if value < mid:
            hi = mid
        else:
            lo = mid
    return lo


def neighbors(value, extent):
    if value <= F(1, 2):
        return (0, 0)
    if value >= extent - F(1, 2):
        return (extent - 1, extent - 1)
    lo = exact_floor(value - F(1, 2), extent)
    return (lo, lo) if value == lo + F(1, 2) else (lo, lo + 1)


def check_answer(record, coordinates, status):
    expected = record['expected']
    kind = expected['classification']
    status = int(status)
    require(status in (0, 1, 3, 4, 5), 'unknown inverse status')
    if status != 0:
        require(np.isnan(coordinates).all(), 'unsuccessful inverse must write NaNs')
    if status == 5 and kind != 'unresolved':
        return 'safe_decline'
    wanted = {'unique': 0, 'absent': 1, 'ambiguous': 4, 'unresolved': 5}[kind]
    require(status == wanted, f"{record['id']}: status {status}, expected {wanted} ({kind})")
    if wanted == 0:
        roots = expected['exact']['points']
        require(len(roots) == 1 and np.isfinite(coordinates).all(), 'unique source coordinate missing')
        root = list(map(decode_exact, roots[0]))
        extent = record['input']['shape']
        for k in (0, 1):
            value = F(float(coordinates[k]))
            require(0 <= value <= extent[k], 'successful coordinate outside closed geometry domain')
            require(exact_floor(root[k], extent[k]) == math.floor(value),
                    f"{record['id']}: nearest boundary crossed, axis {k}")
            require(neighbors(root[k], extent[k]) == neighbors(value, extent[k]),
                    f"{record['id']}: bilinear nonzero footprint differs, axis {k}")
            require(-F(1, 10**8) <= value - root[k] <= F(1, 10**8),
                    f"{record['id']}: source error exceeds predeclared analytic 1e-8 pixel bound")
    return 'matched'


def analytic(library, runtime, output):
    admission = os.environ['CUGEO_GPU_RUN']
    subprocess.run([sys.executable, admission, '--held'], check=True)
    require(C.sizeof(Cell) == 200, 'unexpected cell ABI layout')
    gpu = Runtime(library, runtime)
    records = descriptor_records()
    failures, declines = [], []
    counts = Counter()
    try:
        for record in records:
            cells = cells_for(record)
            q = [float(corpus.decode(v)) for v in record['input']['target']]
            counts['queries'] += 1
            try:
                result, status = gpu.execute(cells, [q])
                counts['status_' + str(int(status[0]))] += 1
                decision = check_answer(record, result[0], status[0])
                counts[decision] += 1
                if decision == 'safe_decline':
                    declines.append({'id': record['id'], 'expected': record['expected']['classification'],
                                     'populations': record['populations'], 'status': int(status[0])})
            except AssertionError as error:
                failures.append({'id': record['id'], 'error': str(error)})
        base = next(r for r in records if r['id'] == 'search_nonlinear/f64')
        cells = cells_for(base)
        inp = base['input']
        nx = inp['node_shape'][1]
        planes = [[corpus.decode(v, inp[k]['dtype']) for v in inp[k]['bits']] for k in ('x', 'y')]
        nodes = [tuple(plane[b * nx + a] for plane in planes)
                 for a, b in ((0, 0), (1, 0), (0, 1), (1, 1))]
        mixed = []
        for i in range(17):
            target = exact.evaluate(exact.coefficients(nodes), F(i + 1, 32), F(17 - i, 32))
            record = deepcopy(base)
            record['id'] = 'irregular_tail_' + str(i)
            record['input']['target'] = list(map(corpus.bits, target))
            record['expected'] = exact.encode(corpus.solve(record['input']))
            mixed.append(record)
        for n in (0, 1, 17, 257):
            queries = [[float(corpus.decode(v)) for v in mixed[i % len(mixed)]['input']['target']]
                       for i in range(n)]
            whole, ws = gpu.execute(cells, queries)
            tiled, ts = gpu.execute(cells, queries, chunk=7)
            require(np.array_equal(whole, tiled, equal_nan=True) and np.array_equal(ws, ts),
                    f'whole/tiled mismatch at tail size {n}')
            require(np.all(ws == 0), f'nonlinear tail control did not solve at size {n}')
            for i in range(n):
                require(check_answer(mixed[i % len(mixed)], whole[i], ws[i]) == 'matched',
                        'irregular tail did not solve exact control')
            counts['tail_queries'] += n
        for q, projection in [([float('nan'), 0.], 0), ([0., float('inf')], 0), ([0., 0.], 7)]:
            result, statuses = gpu.execute(cells, [q], [projection])
            require(int(statuses[0]) in (3, 5) and np.isnan(result).all(),
                    'nonfinite/upstream-failed query must remain unresolved with NaN map')
            counts['nonfinite_or_upstream_queries'] += 1
    finally:
        gpu.close()
    require(counts['queries'] > 0, 'empty CUDA comparison')
    report = {'passed': not failures, 'all_tested_contract_cases_matched': not failures and not declines,
              'production_exact_certificates_established': False,
              **identity(), 'library': str(library), 'library_sha256': sha(library),
              'cuda_runtime': str(runtime), 'nondefault_nonblocking_stream': True,
              'counts': dict(counts), 'failures': failures, 'safe_declines': declines,
              'numeric_bound': 'predeclared 1e-8 source pixels plus exact nearest/bilinear footprint decisions',
              'limits': ['Safe unresolved declines are reported, not native contract support.',
                         'No universal exact algebraic certificate or cross-architecture guarantee.']}
    save(output, report)
    return report


def gdal_module():
    from osgeo import gdal
    gdal.UseExceptions()
    return gdal


def metadata(ds, destination):
    gdal = gdal_module()
    from osgeo import osr
    require(ds is not None, 'missing raster')
    require(ds.RasterCount == 1 and ds.GetRasterBand(1).DataType == gdal.GDT_Float32,
            'expected single Float32 raw-DN band')
    require([ds.RasterYSize, ds.RasterXSize] == [destination['height'], destination['width']],
            'native destination extent differs')
    require(list(ds.GetGeoTransform()) == destination['geotransform'], 'destination grid differs')
    require(ds.GetRasterBand(1).GetNoDataValue() == 0, 'nodata must be zero')
    crs = osr.SpatialReference(wkt=ds.GetProjection())
    require(int(crs.GetAuthorityCode(None)) == int(destination['crs'].split(':')[1]), 'destination CRS differs')


def compare_band(output, destination, qualified, require_cuda=False):
    gdal = gdal_module()
    packet = json.loads((output / 'packet.json').read_text())
    require({k: v for k, v in packet['destination'].items() if k != 'geometry_grid'}
            == {k: v for k, v in destination.items() if k != 'geometry_grid'},
            'candidate changed destination descriptor')
    require(qualified['ready'] and qualified['geometry_qualified'], 'unqualified reference descriptor')
    require(sha(packet['geometry']) == qualified['grid_npz_sha256'], 'candidate does not use qualified grid')
    require(packet['source_sha256'] == destination['source_sha256'], 'candidate source hash differs')
    inverse = None
    raw = None
    artifacts = {}
    map_audit = Counter()
    if require_cuda:
        command = json.loads((output / 'command.json').read_text())
        binary = command['argv'][0]
        require(sha(binary) == command['binary_sha256'], 'native executable hash changed')
        artifacts['native_binary'] = {'path': binary, 'sha256': command['binary_sha256']}
        for field, key in [('inverse_dso', 'CUGEO_FULL_INVERSE_LIBRARY'),
                           ('helpers_dso', 'CUGEO_FULL_CAST_LIBRARY')]:
            path = command['environment'][key]
            artifacts[field] = {'path': path, 'sha256': sha(path)}
        inverse = json.loads((output / 'native-run.json').read_text())
        require(inverse['complete'] and inverse['inverse_route'] == 'cuda-local',
                'full image acceptance requires the CUDA inverse route')
        require(inverse['pixels'] == destination['height'] * destination['width'], 'incomplete native execution')
        codes = inverse['inverse_status_counts']
        require(len(codes) == 7 and sum(codes) == inverse['pixels'], 'empty/incomplete inverse classification')
        require(codes[2] == codes[6] == 0, 'unknown raw inverse statuses')
        if inverse['diagnostics']:
            raw = np.load(output / 'inverse-status.npy', mmap_mode='r')
            require(raw.shape == (destination['height'], destination['width']) and raw.dtype == np.uint8,
                    'invalid diagnostic inverse status shape/dtype')
            counted = np.bincount(raw.ravel(), minlength=7).tolist()
            require(counted == codes, 'raw inverse statuses differ from recorded populations')
            for mode in ('nearest', 'bilinear'):
                source_map = np.load(output / (mode + '-map.npy'), mmap_mode='r')
                require(source_map.shape == (*raw.shape, 2) and source_map.dtype == np.float64,
                        'invalid diagnostic source map shape/dtype')
                for y in range(0, raw.shape[0], 256):
                    m, r = source_map[y:y + 256], raw[y:y + 256]
                    map_audit['unique_nonfinite_map'] += int(((r == 0) & ~np.isfinite(m).all(axis=2)).sum())
                    map_audit['failed_non_nan_map'] += int(((r != 0) & ~np.isnan(m).all(axis=2)).sum())
                    map_audit['pixels'] += r.size
            require(map_audit['unique_nonfinite_map'] == map_audit['failed_non_nan_map'] == 0,
                    'source map success/NaN fill differs from inverse status')
    report = []
    for mode, filt in (('nearest', 'near'), ('bilinear', 'bilinear')):
        pixels = np.load(output / (mode + '.npy'), mmap_mode='r')
        status = np.load(output / (mode + '-status.npy'), mmap_mode='r')
        require(pixels.dtype == np.dtype('float32') and status.dtype == np.dtype('uint8'), 'output dtype differs')
        require(pixels.shape == status.shape == (destination['height'], destination['width']), 'output shape differs')
        require(pixels.size > 0, 'empty comparison')
        written = gdal.Open(str(output / (mode + '.tif')))
        metadata(written, destination)
        for engine in ('reference', 'sen2vm'):
            reference = qualified['outputs'][engine][filt]
            require(sha(reference['path']) == reference['sha256'], 'reference hash differs')
            ds = gdal.Open(reference['path'])
            metadata(ds, destination)
            counts = Counter()
            codes = Counter()
            maximum = 0.
            examples = []
            tolerance = 0. if mode == 'nearest' else .01
            for y in range(0, pixels.shape[0], 256):
                a = pixels[y:y + 256]
                s = status[y:y + 256]
                b = ds.ReadAsArray(0, y, pixels.shape[1], len(a))
                counts['pixels'] += a.size
                counts['nonfinite'] += int((~np.isfinite(a) | ~np.isfinite(b)).sum())
                counts['unknown_status'] += int((s > 3).sum())
                counts['validity_status_mismatch'] += int(((a != 0) != (s == 0)).sum())
                counts['invalid_fill_mismatch'] += int(((s != 0) & (a != 0)).sum())
                if raw is not None:
                    r = raw[y:y + 256]
                    compatible = (((s == 0) | (s == 2)) & (r == 0))
                    compatible |= (s == 1) & ((r == 0) | (r == 1))
                    compatible |= (s == 3) & ((r == 3) | (r == 4) | (r == 5))
                    counts['inverse_sampler_mismatch'] += int((~compatible).sum())
                counts['mask_mismatch'] += int(((a != 0) != (b != 0)).sum())
                counts['native_valid'] += int((s == 0).sum())
                counts['reference_valid'] += int((b != 0).sum())
                counts['roundtrip_mismatch'] += int((written.ReadAsArray(0, y, a.shape[1], len(a)) != a).sum())
                difference = np.abs(a.astype(np.float64) - b.astype(np.float64))
                bad = difference > tolerance
                counts['over_tolerance'] += int(bad.sum())
                counts['exact'] += int((a == b).sum())
                maximum = max(maximum, float(difference.max(initial=0)))
                codes.update(dict(zip(*[v.tolist() for v in np.unique(s, return_counts=True)])))
                if bad.any() and len(examples) < 8:
                    row, col = np.argwhere(bad)[0]
                    examples.append({'x': int(col), 'y': int(y + row), 'native': float(a[row, col]),
                                     'reference': float(b[row, col]), 'status': int(s[row, col])})
            failures = ('nonfinite', 'unknown_status', 'validity_status_mismatch', 'invalid_fill_mismatch',
                        'inverse_sampler_mismatch', 'mask_mismatch', 'roundtrip_mismatch', 'over_tolerance')
            passed = counts['pixels'] == pixels.size and counts['native_valid'] > 0 and not codes[3]
            passed &= not any(counts[k] for k in failures)
            report.append({'mode': mode, 'engine': engine, 'reference_sha256': reference['sha256'],
                           'counts': dict(counts), 'status_counts': dict(codes), 'tolerance_dn': tolerance,
                           'maximum_difference_dn': maximum, 'passed': bool(passed), 'examples': examples})
    populations_valid = inverse is None or all(inverse['inverse_status_counts'][k] == 0 for k in (3, 4, 5))
    return {'passed': len(report) == 4 and all(r['passed'] for r in report) and populations_valid,
            'geometry_sha256': sha(packet['geometry']), 'records': report,
            'cuda_execution': inverse, 'diagnostic_map_audit': dict(map_audit), 'artifacts': artifacts}


def images(root, outputs, case, bands, report_path, require_cuda=True):
    destinations = json.loads((root / 'DESTINATIONS.json').read_text())
    extended = json.loads((root / 'EXTENDED-READY.json').read_text())
    require(extended['ready'] and extended['pending_descriptors'] == []
            and extended['ready_descriptors'] == extended['total_descriptors'] == 130,
            'reference matrix not ready')
    require(sha(root / 'DESTINATIONS.json') == extended['destinations_sha256'], 'destination manifest changed')
    ready = {r['id']: r['bands'] for r in extended['cases']}
    if case:
        require(case in destinations['cases'], 'unknown requested case')
    results = []
    planned = []
    for identifier, bundle in destinations['cases'].items():
        if case and identifier != case:
            continue
        if bands:
            require(set(bands) <= bundle['bands'].keys(), 'unknown requested band')
        planned.extend((identifier, band, d) for band, d in bundle['bands'].items() if not bands or band in bands)
    require(planned, 'empty requested comparison matrix')
    for identifier, band, d in planned:
        result = compare_band(outputs / identifier / band, d, ready[identifier][band], require_cuda)
        results.append({'case': identifier, 'band': band, **result})
        report = {'passed': len(results) == len(planned) and all(r['passed'] for r in results),
                  'complete': len(results) == len(planned), 'full_130_band_matrix': len(results) == 130,
                  'planned_bands': len(planned), 'compared_bands': len(results),
                  'requires_cuda_route': require_cuda,
                  **identity(), 'destinations_sha256': sha(root / 'DESTINATIONS.json'),
                  'extended_ready_sha256': sha(root / 'EXTENDED-READY.json'), 'bands': results}
        save(report_path, report)
        print(f"{identifier}/{band}: {'PASS' if result['passed'] else 'FAIL'}", flush=True)
    return report


def focused(output, report_path):
    packet = json.loads((output / 'packet.json').read_text())
    with np.load(packet['geometry']) as grid:
        x, y = grid['values'][:2]
        require(np.isfinite(x).all() and np.isfinite(y).all(), 'focused geometry must be finite')
    sh, sw = packet['destination']['source_shape']
    ox, oy, sx, sy = map(F, packet['registration_original'])
    center = packet['pixel_center']
    c = F(1, 2) if center else F(0)
    source = np.load(output / 'source.npy', mmap_mode='r')
    require(source.shape == (sh, sw) and source.dtype == np.float32 and np.isfinite(source).all(),
            'missing finite native source fixture')
    pixels = {mode: np.load(output / (mode + '.npy'), mmap_mode='r').ravel()
              for mode in ('nearest', 'bilinear')}
    statuses = {mode: np.load(output / (mode + '-status.npy'), mmap_mode='r').ravel()
                for mode in pixels}
    maps = {mode: np.load(output / (mode + '-map.npy'), mmap_mode='r').reshape(-1, 2)
            for mode in pixels}
    queries = np.load(output / 'focused-query.npy')
    require(queries.ndim == 2 and queries.shape[1] == 3 and len(queries) > 0,
            'missing actual native projected query population')
    cells = []
    for j in range(x.shape[0] - 1):
        for i in range(x.shape[1] - 1):
            ur = exact.clipped_axis(i, x.shape[1], center, ox, sx, sw, True)
            vr = exact.clipped_axis(j, x.shape[0], center, oy, sy, sh, True)
            domain = (*ur, *vr)
            if ur[0] > ur[1] or vr[0] > vr[1]:
                continue
            nodes = [tuple(F(float(v)) for v in (x[b, a], y[b, a]))
                     for a, b in ((i, j), (i + 1, j), (i, j + 1), (i + 1, j + 1))]
            cells.append((i, j, nodes, domain, extrema(nodes, domain)))
    require(cells, 'empty exact-model geometry population')
    counts = Counter()
    failures = []
    maximum_dn = 0.
    for index_value, qx, qy in queries:
        index = int(index_value)
        try:
            require(index == index_value and 0 <= index < pixels['nearest'].size, 'invalid focused index')
            require(math.isfinite(qx) and math.isfinite(qy), 'nonfinite actual focused query')
            q = (F(float(qx)), F(float(qy)))
            roots, continuum = [], False
            for i, j, nodes, domain, box in cells:
                if any(not box[2 * k] <= q[k] <= box[2 * k + 1] for k in (0, 1)):
                    continue
                solved = exact.solve_cell(nodes, q, domain)
                roots.extend((ox + sx * (i + c + p[0]), oy + sy * (j + c + p[1]))
                             for p in solved['points'])
                continuum |= bool(solved['continua'])
                counts['candidate_cells'] += 1
            roots = exact.unique(roots)
            counts['queries'] += 1
            if continuum or len(roots) > 1:
                require(all(s[index] == 3 for s in statuses.values()), 'ambiguous inverse was sampled or absent')
                counts['ambiguous'] += 1
                continue
            if not roots or not (0 <= roots[0][0] < sw and 0 <= roots[0][1] < sh):
                require(all(s[index] == 1 for s in statuses.values()), 'absent/outside inverse misclassified')
                counts['outside' if roots else 'absent'] += 1
                continue
            root = roots[0]
            nx, ny = [exact_floor(root[k], n) for k, n in enumerate((sw, sh))]
            expected_nearest = source[ny, nx]
            require(statuses['nearest'][index] == (0 if expected_nearest != 0 else 2), 'nearest status differs')
            require(pixels['nearest'][index] == expected_nearest, 'nearest value at SAME native query differs')
            require(tuple(map(math.floor, maps['nearest'][index])) == (nx, ny), 'nearest footprint differs')
            counts['nearest'] += 1
            pairs = [neighbors(root[k], n) for k, n in enumerate((sw, sh))]
            point = [F(float(v)) for v in maps['bilinear'][index]]
            require(tuple(map(math.floor, point)) == (nx, ny), 'bilinear mapped pixel differs')
            require(pairs == [neighbors(point[k], n) for k, n in enumerate((sw, sh))],
                    'exact nonzero bilinear contributor footprint differs')
            z = [int(source[b, a]) for b in pairs[1] for a in pairs[0]]
            if expected_nearest == 0:
                require(statuses['bilinear'][index] == 2 and pixels['bilinear'][index] == 0,
                        'mapped-pixel nodata differs')
                counts['nodata'] += 1
                continue
            require(statuses['bilinear'][index] == 0, 'unique valid bilinear query was not sampled')
            u, v = [F(0) if lo == hi else root[k] - F(1, 2) - lo
                    for k, (lo, hi) in enumerate(pairs)]
            weights = [(1-u)*(1-v), u*(1-v), (1-u)*v, u*v]
            valid = [(value, weight) for value, weight in zip(z, weights) if value != 0]
            denominator = sum(weight for _, weight in valid)
            require(denominator > 0, 'empty exact bilinear contributor weight')
            ideal = sum(value * weight for value, weight in valid) / denominator
            error = exact.Q(F(float(pixels['bilinear'][index]))) - ideal
            require(-F(1, 100) <= error <= F(1, 100), 'bilinear SAME native query error exceeds 0.01 DN')
            # Decimal conversion is diagnostic; acceptance above stays exact.
            from decimal import Decimal, localcontext
            with localcontext() as context:
                context.prec = 50
                dec = lambda f: Decimal(f.numerator) / Decimal(f.denominator)
                value = dec(error.a) + dec(error.b) * dec(error.d).sqrt()
                maximum_dn = max(maximum_dn, float(abs(value)))
            counts['bilinear'] += 1
        except (AssertionError, ValueError, OverflowError) as error:
            failures.append({'index': index, 'query': [float(qx), float(qy)], 'error': str(error)})
    require(counts['queries'] > 0 and counts['nearest'] > 0 and counts['bilinear'] > 0,
            'empty focused valid-pixel comparison')
    report = {'passed': not failures, **identity(), 'counts': dict(counts), 'failures': failures,
              'queries': str(output / 'focused-query.npy'), 'queries_sha256': sha(output / 'focused-query.npy'),
              'geometry_sha256': sha(packet['geometry']), 'maximum_bilinear_error_dn': maximum_dn,
              'nearest': 'exact source value and footprint at the SAME actual projected native query',
              'bilinear': 'exact nonzero contributor set; exact rational/quadratic DN error <= 0.01',
              'limits': ['Focused queries do not establish universal numerical completion.',
                         'This check does not establish production CPU enclosure certificates.']}
    save(report_path, report)
    return report


def cuda_queries(output, library, runtime, report_path):
    packet = json.loads((output / 'packet.json').read_text())
    queries = np.load(output / 'focused-query.npy')
    require(queries.ndim == 2 and queries.shape[1] == 3 and len(queries) > 0,
            'missing actual native projected queries')
    with np.load(packet['geometry']) as grid:
        values = grid['values'][:2]
        require(np.isfinite(values).all(), 'actual-query controls require finite grid')
        planes = [{'dtype': 'f64', 'bits': [corpus.bits(float(v)) for v in plane.ravel()]}
                  for plane in values]
    ox, oy, sx, sy = packet['registration_original']
    inp = {'form': 'dense', 'node_shape': list(values.shape[1:]),
           'shape': list(reversed(packet['destination']['source_shape'])),
           'x': planes[0], 'y': planes[1], 'center': packet['pixel_center'], 'band': True,
           'offset': list(map(corpus.bits, (ox, oy))), 'step': list(map(corpus.bits, (sx, sy))),
           'invalid': [], 'x_nodata': None, 'ignored_y_nodata': None}
    records = []
    for index, qx, qy in queries:
        require(math.isfinite(qx) and math.isfinite(qy), 'nonfinite native focused query')
        control = deepcopy(inp)
        control['target'] = list(map(corpus.bits, (qx, qy)))
        records.append({'id': 'actual_query_' + str(int(index)), 'input': control,
                        'expected': exact.encode(corpus.solve(control))})
    cells = cells_for(records[0])
    subprocess.run([sys.executable, os.environ['CUGEO_GPU_RUN'], '--held'], check=True)
    gpu = Runtime(library, runtime)
    try:
        coordinates, statuses = gpu.execute(cells, queries[:, 1:])
    finally:
        gpu.close()
    failures, declines = [], []
    counts = Counter()
    for record, point, status in zip(records, coordinates, statuses):
        counts['queries'] += 1
        counts['status_' + str(int(status))] += 1
        try:
            decision = check_answer(record, point, status)
            counts[decision] += 1
            if decision == 'safe_decline':
                declines.append(record['id'])
        except AssertionError as error:
            failures.append({'id': record['id'], 'error': str(error)})
    report = {'passed': not failures and not declines, **identity(), 'counts': dict(counts),
              'failures': failures, 'safe_declines': declines, 'band_output': str(output),
              'queries_sha256': sha(output / 'focused-query.npy'), 'geometry_sha256': sha(packet['geometry']),
              'library': str(library), 'library_sha256': sha(library),
              'scope': 'CUDA inverse at saved actual native GPU queries; full model from original input nodes',
              'limits': ['No new destination projection or full-image sampling is executed by this control.']}
    save(report_path, report)
    return report


def profile(database, labels, report_path):
    require(database.is_file() and database.stat().st_size > 0 and labels,
            'missing profile database or empty requested band scope')
    require(len(labels) == len(set(labels)), 'duplicate requested profile labels')
    connection = sqlite3.connect('file:' + str(database.resolve()) + '?mode=ro', uri=True)
    try:
        tables = {r[0] for r in connection.execute("select name from sqlite_master where type='table'")}
        require({'NVTX_EVENTS', 'StringIds', 'CUPTI_ACTIVITY_KIND_KERNEL',
                 'CUPTI_ACTIVITY_KIND_MEMCPY', 'OSRT_API', 'PROCESSES'} <= tables,
                'profile lacks actual CUDA/NVTX/copy/OSRT/process evidence')
        strings = dict(connection.execute('select id,value from StringIds'))
        columns = [c[1] for c in connection.execute('pragma table_info(NVTX_EVENTS)')]
        nvtx = [dict(zip(columns, row)) for row in connection.execute('select * from NVTX_EVENTS')]
        for event in nvtx:
            event['label'] = event.get('text') or strings.get(event.get('textId'), '')
        records = []
        for label in labels:
            ranges = [e for e in nvtx if e['label'] == label and e.get('end') is not None
                      and e['end'] > e['start']]
            require(len(ranges) == 1, f'{label}: missing or ambiguous actual NVTX band range')
            event = ranges[0]
            pid = event['globalTid'] >> 24
            rows = connection.execute(
                'select s.value,count(*),sum(k.end-k.start) from CUPTI_ACTIVITY_KIND_KERNEL k '
                'join StringIds s on s.id=k.demangledName '
                'where (k.globalPid>>24)=? and k.start>=? and k.end<=? group by s.value',
                (pid, event['start'], event['end'])).fetchall()
            names = [r[0] for r in rows]
            required = ('grid_coordinates', 'transform_contiguous_kernel', 'inverse_kernel',
                        'nvjpeg2k::', 'u16_to_f32')
            for name in required:
                require(any(name in n for n in names), f'{label}: no actual {name} GPU activity')
            for mode in (0, 1):
                require(any('CugeoRasterCudaParams' in n and f'(bool){mode}' in n for n in names),
                        f'{label}: native sampler {mode} absent')
            copies = connection.execute(
                'select copyKind,count(*),sum(bytes) from CUPTI_ACTIVITY_KIND_MEMCPY '
                'where (globalPid>>24)=? and start>=? and end<=? group by copyKind',
                (pid, event['start'], event['end'])).fetchall()
            require(copies, f'{label}: actual copy activity absent')
            inside = [e['label'] for e in nvtx if e.get('globalTid') is not None and (e['globalTid'] >> 24) == pid
                      and e['start'] >= event['start'] and e['start'] < event['end']]
            require(not any('cpu' in n.lower() and 'inverse' in n.lower() for n in inside),
                    f'{label}: CPU inverse range present')
            osrt = connection.execute('select count(*) from OSRT_API where (globalTid>>24)=? '
                                      'and start>=? and end<=?',
                                      (pid, event['start'], event['end'])).fetchone()[0]
            require(osrt > 0, f'{label}: target OSRT evidence absent')
            records.append({'label': label, 'encoded_pid': pid, 'osrt_events': osrt,
                            'kernels': [{'name': n, 'count': count, 'gpu_nanoseconds': ns} for n, count, ns in rows],
                            'copies': [{'kind': kind, 'count': count, 'bytes': size} for kind, count, size in copies]})
    finally:
        connection.close()
    report = {'passed': len(records) == len(labels), **identity(), 'database': str(database),
              'database_sha256': sha(database), 'bands': records,
              'limits': ['Activity and named ranges do not establish absent CPU instruction execution.',
                         'No CPU IP sampling, throughput claim or diagnostic-off boundary is inferred.']}
    save(report_path, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='mode', required=True)
    packet = commands.add_parser('packet')
    packet.add_argument('--output', type=Path, required=True)
    controls = commands.add_parser('analytic')
    controls.add_argument('--library', type=Path, required=True)
    controls.add_argument('--cuda-runtime', type=Path, default=Path('/usr/local/cuda/lib64/libcudart.so'))
    controls.add_argument('--output', type=Path, required=True)
    comparison = commands.add_parser('images')
    comparison.add_argument('--root', type=Path, required=True)
    comparison.add_argument('--outputs', type=Path, required=True)
    comparison.add_argument('--case')
    comparison.add_argument('--bands', nargs='+')
    comparison.add_argument('--output', type=Path, required=True)
    comparison.add_argument('--baseline-control', action='store_true',
                            help='Validate retained CPU artifacts as comparator controls only.')
    focus = commands.add_parser('focused')
    focus.add_argument('--band-output', type=Path, required=True)
    focus.add_argument('--output', type=Path, required=True)
    actual = commands.add_parser('cuda-queries')
    actual.add_argument('--band-output', type=Path, required=True)
    actual.add_argument('--library', type=Path, required=True)
    actual.add_argument('--cuda-runtime', type=Path, default=Path('/usr/local/cuda/lib64/libcudart.so'))
    actual.add_argument('--output', type=Path, required=True)
    trace = commands.add_parser('profile')
    trace.add_argument('--sqlite', type=Path, required=True)
    trace.add_argument('--labels', nargs='+', required=True)
    trace.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.mode == 'packet':
            result = prepare_packet(args.output)
        elif args.mode == 'analytic':
            result = analytic(args.library, args.cuda_runtime, args.output)
        elif args.mode == 'focused':
            result = focused(args.band_output, args.output)
        elif args.mode == 'cuda-queries':
            result = cuda_queries(args.band_output, args.library, args.cuda_runtime, args.output)
        elif args.mode == 'profile':
            result = profile(args.sqlite, args.labels, args.output)
        else:
            result = images(args.root, args.outputs, args.case, args.bands, args.output, not args.baseline_control)
        print(json.dumps({k: v for k, v in result.items() if k not in ('records', 'bands', 'safe_declines')}, indent=2))
        return 0 if result['passed'] else 1
    except Exception as error:
        previous = json.loads(args.output.read_text()) if args.output.exists() else {}
        save(args.output, {**previous, 'passed': False, 'complete': False, **identity(),
                           'error': f'{type(error).__name__}: {error}'})
        raise


if __name__ == '__main__':
    sys.exit(main())
