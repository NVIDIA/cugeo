# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Measure file -> native GPU columns/geometry -> SQL against GDAL -> upload -> the same SQL.

Standalone evidence runner; writes test-owned KML under build/kml-benchmark and
prints JSON measurements. Run each route in a fresh process under gpu_run
--exclusive --quiet, with CUGEO_GEOMETRY_CUDF_LIBRARY set. First/warm reads use fresh
sessions; filesystem caches are not evicted. Full rows and consumer results
are checked outside timing. Device memory is the peak live requested bytes
through the public session allocator, excluding stock-libcudf temporaries,
CUDA modules, process caches and host memory. No GDS claim is made: the runner
forces KvikIO POSIX compatibility mode before opening any source. Timing ends
after device synchronization; correctness copyback and formatting are excluded.
For explanatory Nsight traces, --profile brackets each timed read/consumer
with cudaProfilerStart/Stop; use --capture-range=cudaProfilerApi.
"""
from __future__ import annotations

import argparse
from collections import Counter
import ctypes
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'python'))
sys.path.insert(0, str(ROOT / 'backends/cudf/tests'))
FIELDS = ['id', 'Name', 'description', 'value']
PROJECTED_FIELDS = ['Name', 'value']
CONSUMER = 'SELECT value, "Name", ST_NPoints(geometry) AS vertices FROM features WHERE "Name" IS NOT NULL'


class RequestedMemory:
    def __init__(self):
        self.library = ctypes.CDLL(os.environ['CUGEO_GEOMETRY_CUDF_LIBRARY'])
        self.library.cudaMallocAsync.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_void_p]
        self.library.cudaMallocAsync.restype = ctypes.c_int
        self.library.cudaFreeAsync.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self.library.cudaFreeAsync.restype = ctypes.c_int
        self.library.cudaDeviceSynchronize.argtypes = []
        self.library.cudaDeviceSynchronize.restype = ctypes.c_int
        self.live = self.peak = 0

    def allocate(self, nbytes, stream):
        pointer = ctypes.c_void_p()
        status = self.library.cudaMallocAsync(ctypes.byref(pointer), nbytes, stream.__cuda_stream__()[1])
        if status == 2: raise MemoryError('device allocation exhausted')
        if status: raise RuntimeError(f'cudaMallocAsync status {status}')
        self.live += nbytes
        self.peak = max(self.peak, self.live)
        return pointer.value

    def deallocate(self, pointer, nbytes, stream):
        status = self.library.cudaFreeAsync(pointer, stream.__cuda_stream__()[1])
        if status: raise RuntimeError(f'cudaFreeAsync status {status}')
        self.live -= nbytes

    def synchronize(self):
        status = self.library.cudaDeviceSynchronize()
        if status: raise RuntimeError(f'cudaDeviceSynchronize status {status}')


def dataset(rows, shape):
    parts = ['<kml xmlns="http://www.opengis.net/kml/2.2"><Document><name>Features</name>'
             '<Schema id="s"><SimpleField name="value" type="int"/></Schema>']
    expected = []
    for i in range(rows):
        x, y = i % 100, (i // 100) % 80
        family = i % 3 if shape == 'mixed' else 2 if shape == 'polygons' else 0
        if family == 0:
            geometry = f'<Point><coordinates>{x}.125,{y}.25</coordinates></Point>'
            points = 1
        elif family == 1:
            geometry = f'<LineString><coordinates>{x},{y} {x + 1},{y + 1} {x + 2},{y}</coordinates></LineString>'
            points = 3
        else:
            geometry = (f'<Polygon><outerBoundaryIs><LinearRing><coordinates>{x},{y} {x + 2},{y} '
                        f'{x + 2},{y + 2} {x},{y + 2} {x},{y}</coordinates></LinearRing></outerBoundaryIs>'
                        f'<innerBoundaryIs><LinearRing><coordinates>{x + .5},{y + .5} {x + .5},{y + 1} '
                        f'{x + 1},{y + 1} {x + 1},{y + .5} {x + .5},{y + .5}</coordinates></LinearRing></innerBoundaryIs></Polygon>')
            points = 10
        label = 'é 水 ' + str(i)
        parts.append(f'<Placemark id="p{i}"><name>{label}</name><description><![CDATA[<b>& text</b>]]></description>'
                     f'<ExtendedData><SchemaData schemaUrl="#s"><SimpleData name="value">{i}</SimpleData>'
                     f'</SchemaData></ExtendedData>{geometry}</Placemark>')
        expected.append((i, label, points))
    parts.append('</Document></kml>')
    return ''.join(parts).encode(), Counter(expected)


def gdal_table(path, columns=FIELDS):
    import pyarrow as pa
    import pyogrio

    metadata, table = pyogrio.read_arrow(path, layer='Features', columns=columns)
    if metadata['crs'] != 'EPSG:4326': raise ValueError('GDAL source CRS differs')
    geometry = metadata['geometry_name'] or 'wkb_geometry'
    ordinal = table.schema.get_field_index(geometry)
    field = pa.field('geometry', table.schema[ordinal].type, metadata={
        b'ARROW:extension:name': b'geoarrow.wkb',
        b'ARROW:extension:metadata': b'{"crs":"4326","crs_type":"srid"}'})
    return table.set_column(ordinal, field, table.column(ordinal))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--route', choices=['native', 'gdal'], required=True)
    parser.add_argument('--shape', choices=['points', 'polygons', 'mixed'], default='mixed')
    parser.add_argument('--rows', type=int, nargs='+', default=[128, 8192])
    parser.add_argument('--repeat', type=int, default=4)
    parser.add_argument('--profile', action='store_true')
    args = parser.parse_args()
    if args.repeat < 2 or not args.rows or min(args.rows) < 1: parser.error('positive rows and at least two reads are required')
    subprocess.run([str(ROOT / 'tools/gpu_run'), '--held', '--exclusive', '--quiet'], check=True)
    os.environ['KVIKIO_COMPAT_MODE'] = 'ON'
    import cugeo.geometry as geo
    import filegdb_file_fixture as producer
    from kml_source_oracle import geometry_matches

    producer._check_reference(producer._identity(), live=True)
    hardware = subprocess.run(['nvidia-smi', '--query-gpu=name,compute_cap,driver_version', '--format=csv,noheader'],
                              capture_output=True, text=True, check=True).stdout.strip()
    report = {'route': args.route, 'hardware': hardware, 'shape': args.shape,
              'backend': geo.build_identity().to_dict(), 'transport': 'POSIX staging; KVIKIO_COMPAT_MODE=ON; no GDS',
              'library_sha256': hashlib.sha256(Path(os.environ['CUGEO_GEOMETRY_CUDF_LIBRARY']).read_bytes()).hexdigest(),
              'consumer': CONSUMER, 'filesystem': 'generated local files; page cache not evicted',
              'timer': 'file read through completed GPU consumer; cudaDeviceSynchronize before stop; validation copyback excluded',
              'profiled': args.profile,
              'cpu_load': list(os.getloadavg()), 'cpu_affinity': len(os.sched_getaffinity(0)),
              'memory_scope': 'peak live requested bytes through session allocator; stock-libcudf temporaries/process caches excluded',
              'runs': []}
    directory = ROOT / 'build/kml-benchmark'; directory.mkdir(parents=True, exist_ok=True)
    for count in args.rows:
        data, expected = dataset(count, args.shape)
        path = directory / f'{args.shape}-{count}.kml'; path.write_bytes(data)
        for iteration in range(args.repeat):
            memory = RequestedMemory()
            session = geo.Session(memory_resource=memory)
            source = arrow = None
            if args.profile and memory.library.cudaProfilerStart(): raise RuntimeError('cudaProfilerStart failed')
            started = time.perf_counter()
            if args.route == 'native':
                source = geo.table_from_file(path, options={'layer': 'Features'})
                read_done = upload_done = started
            else:
                arrow = gdal_table(path, PROJECTED_FIELDS)
                read_done = time.perf_counter()
                source = session.table_from_arrow(arrow)
                upload_done = time.perf_counter()
            result = session.sql(CONSUMER, tables={'features': source})
            memory.synchronize()
            finished = time.perf_counter()
            if args.profile and memory.library.cudaProfilerStop(): raise RuntimeError('cudaProfilerStop failed')
            run = {'rows': count, 'read': 'first_for_input' if iteration == 0 else 'warm', 'iteration': iteration,
                   'process_first_query': not report['runs'],
                   'file_bytes': len(data), 'file_sha256': hashlib.sha256(data).hexdigest(),
                   'end_to_end_seconds': finished - started, 'allocator_peak_live_bytes': memory.peak,
                   'host_arrow_bytes': arrow.nbytes if arrow is not None else None,
                   'gdal_read_seconds': read_done - started if arrow is not None else None,
                   'upload_decode_seconds': upload_done - read_done if arrow is not None else None,
                   'sql_seconds': finished - upload_done}
            if Counter(result.rows) != expected: raise AssertionError('consumer differs from the independent input coordinate model')
            reference = gdal_table(path)
            run['expanded_arrow_bytes'] = reference.select([*PROJECTED_FIELDS, 'geometry']).nbytes
            run['complete_row_arrow_bytes'] = reference.nbytes
            complete_source = session.table_from_arrow(reference) if args.route == 'gdal' else source
            complete = session.sql('SELECT id, "Name", description, value, geometry FROM features',
                                   tables={'features': complete_source}, geometry_encoding='wkb')
            native_rows = complete.rows
            expected_rows = reference.to_pylist()
            if len(native_rows) != len(expected_rows): raise AssertionError('full-row count differs')
            for actual, wanted in zip(native_rows, expected_rows, strict=True):
                if actual[:4] != tuple(wanted[key] for key in FIELDS): raise AssertionError('full attributes differ from GDAL')
                if not geometry_matches(actual[4].hex(), wanted['geometry'].hex(), 1e-12): raise AssertionError('full ordered geometry differs from GDAL')
            report['runs'].append(run)
            del result, complete, native_rows, reference, expected_rows
            if args.route == 'gdal': source.release(); complete_source.release()
            del complete_source
            session.close(); del source, session, arrow; gc.collect()
            if memory.live != 0: raise AssertionError(f'allocator did not return to baseline: {memory.live}')
    print(json.dumps(report, sort_keys=True))


if __name__ == '__main__': main()
