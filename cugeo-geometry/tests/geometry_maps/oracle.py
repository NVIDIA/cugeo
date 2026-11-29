# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Input-derived occurrence models over unchanged, hash-checked SQL captures."""

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / 'crates/execution/tests/fixtures'
sys.path.insert(0, str(ROOT / 'tools'))


def checked(directory, name, manifest):
    data = (directory / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != manifest['sha256'][name]:
        raise ValueError(f'oracle hash mismatch: {directory / name}')
    return data


def guard_answers():
    sdk = ROOT / 'backends/cuda'
    pins = json.loads((sdk / 'tests/classification/frozen-captures.json').read_text())
    pin = next(p for p in pins['captures'] if p['fixture'] == 'tests/classification/postgis-pairs.bin')
    receipt = (sdk / pin['receipt']).read_bytes()
    if hashlib.sha256(receipt).hexdigest() != pin['metadata_sha256']:
        raise ValueError('classification receipt hash mismatch')
    from oracle_manifest import check_identity

    check_identity(json.loads(receipt)['reference'])
    data = (sdk / pin['fixture']).read_bytes()
    if hashlib.sha256(data).hexdigest() != pin['fixture_sha256']:
        raise ValueError('classification oracle hash mismatch')
    if data[:8].hex() != pin['historical_magic_hex']:
        raise ValueError('classification oracle header mismatch')
    offset = 8

    def read(fmt):
        nonlocal offset
        values = struct.unpack_from(fmt, data, offset)
        offset += struct.calcsize(fmt)
        return values

    answers = {}
    for _ in range(read('<Q')[0]):
        length = read('<I')[0]
        name = data[offset:offset + length].decode()
        offset += length
        fields = read('<iiBBBBB10bQQQ4d')
        parts, rings, vertices = fields[17:20]
        offset += 8 * (parts + rings + 2) + 32 * vertices
        for _ in range(10):
            offset += 4 + struct.unpack_from('<I', data, offset)[0]
        if name.startswith('guard-'):
            value = fields[7]
            answers[name] = None if value == -1 else bool(value) if value in (0, 1) else 'crs'
    if offset != len(data) or not answers:
        raise ValueError('incomplete classification oracle')
    return answers


def corpus():
    import pyarrow.parquet as pq
    from oracle_manifest import check_identity

    directory = FIXTURES / 'region-pair-families'
    manifest = json.loads((directory / 'manifest.json').read_text())
    check_identity(manifest['reference'])
    checked(directory, 'point-polygon.parquet', manifest)
    records = pq.read_table(directory / 'point-polygon.parquet').to_pylist()
    geometries = {r['b_buildingkey']: r['b_boundary'] for r in records if r['b_buildingkey'] is not None}
    intersects = {tuple(map(int, line.split('\t')[:2])) for line in
                  checked(directory, 'point-polygon-neq.tsv', manifest).decode().splitlines()}
    areas = {}
    for line in checked(directory, 'point-polygon-q9.tsv', manifest).decode().splitlines():
        a, b, aa, ab, *_ = line.split('\t')
        areas[int(a)], areas[int(b)] = float(aa), float(ab)
    if not intersects or not areas:
        raise ValueError('empty geometry oracle')

    export = FIXTURES / 'device-export'
    em = json.loads((export / 'manifest.json').read_text())
    check_identity(em['reference'])
    empty_polygon = bytes.fromhex(json.loads(checked(export, 'geometry-postgis.json', em))['planar']['iso_wkb'][5])
    if empty_polygon != bytes.fromhex('010300000000000000'):
        raise ValueError('expected XY POLYGON EMPTY evidence')
    measures = FIXTURES / 'geometry-functions'
    mm = json.loads((measures / 'manifest.json').read_text())
    measure_rows = {int(row[0]): row for line in checked(measures, 'measures.tsv', mm).decode().splitlines()
                    if (row := line.split('\t'))}
    check_identity(mm['reference'])
    for key, points, family in ((1, '1', 'ST_Point'), (4, '0', 'ST_Point'), (13, '0', 'ST_Polygon')):
        if measure_rows[key][1:3] != [points, family]:
            raise ValueError(f'measure evidence row {key} has a different family or emptiness')
        if points == '0' and measure_rows[key][3:7] != ['\\N'] * 4:
            raise ValueError(f'measure evidence row {key} has nonempty bounds')
    if measure_rows[15][1:] != ['\\N'] * 7:
        raise ValueError('expected NULL measure evidence')
    point_area = float(measure_rows[1][-1])
    empty_point_area = float(measure_rows[4][-1])
    empty_area = float(measure_rows[13][-1])
    null_area = None if measure_rows[15][-1] == '\\N' else float(measure_rows[15][-1])
    guards = guard_answers()

    # Keys identify input records, independently of every device occurrence map.
    pairs = [(1, 2), (3, 2), (9, 8), (10, 8), (11, 8), (13, 2), (14, 2), (1, 13), (1, 'empty'), (1, 8)]
    labels = [8, 8, 3, 9, 3, 8, 2, 2, 9, 8]
    rows = []
    for i, (p, r) in enumerate(pairs):
        point = geometries[p]
        region = empty_polygon if r == 'empty' else geometries[r]
        if point is None:
            predicate = guards['guard-p0-r2-crs0']
        elif region is None:
            predicate = guards['guard-p3-r0-crs0']
        elif p == 14:
            predicate = guards['guard-p1-r2-crs0']
        elif r == 'empty':
            predicate = guards['guard-p3-r1-crs0']
        else:
            predicate = (p, r) in intersects
        rows.append({'label': labels[i], 'payload': 1000 + 17 * i, 'name': f'parcel-{i}',
                     'sample': point, 'footprint': region,
                     'sample_area': null_area if point is None else empty_point_area if p == 14 else point_area,
                     'area': null_area if region is None else empty_area if r == 'empty' else areas[r],
                     'intersects': predicate})
    return rows


def polygonal_corpus():
    """Authored XY polygonal inputs with distinct families and EMPTY members."""
    def polygon(rings):
        return struct.pack('<BII', 1, 3, len(rings)) + b''.join(
            struct.pack('<I', len(ring)) + b''.join(struct.pack('<dd', *p) for p in ring)
            for ring in rings)

    def multi(parts):
        return struct.pack('<BII', 1, 6, len(parts)) + b''.join(parts)

    shell = [(0, 0), (4, 0), (4, 4), (0, 4), (0, 0)]
    hole = [(1, 1), (1, 2), (2, 2), (2, 1), (1, 1)]
    other = [(6, 0), (7, 0), (7, 1), (6, 1), (6, 0)]
    empty, area = polygon([]), polygon([shell, hole])
    multipart = multi([empty, area, polygon([other])])
    values = [area, multi([area]), multipart, empty, multi([]), None, area, multipart, multi([empty, empty])]
    parts = [multi([area]), multipart, multi([empty]), multi([]), None, multipart,
             multi([area]), multipart, multi([empty])]
    return [dict(label=[8, 8, 3, 9, 3, 8, 2, 2, 3][i], payload=2000 + i,
                 name=f'boundary-{i}', sample=g, footprint=parts[i])
            for i, g in enumerate(values)]


def boundary_corpus():
    """Authored Point shell/hole boundary, hole-interior, NULL and EMPTY witnesses."""
    polygon = polygonal_corpus()[0]["sample"]
    coordinates = [(0., 0.), (0., 2.), (0.5, 0.5), (1., 1.5), (1.5, 1.5), (5., 5.)]
    points = [struct.pack("<BIdd", 1, 1, x, y) for x, y in coordinates]
    points += [struct.pack("<BIdd", 1, 1, float("nan"), float("nan")), None]
    return [dict(label=[8, 8, 3, 9, 3, 8, 2, 2][i], payload=4000 + i,
                 name=f"witness-{i}", sample=value, footprint=polygon)
            for i, value in enumerate(points)]


def measure_corpus(*, polygonal=False):
    """Authored measure inputs, including shell bounds of an exterior hole."""
    import wkb_emptiness_file_fixture as wkb

    rows = polygonal_corpus() if polygonal else corpus()
    if polygonal:
        shell = wkb.square(0, 0, 4, 4)
        hole = wkb.square(10, 10, 11, 11)
        long_ring = ([(i / 8, 0.) for i in range(16)] + [(2., i / 8) for i in range(16)]
                     + [(2. - i / 8, 2.) for i in range(16)]
                     + [(0., 2. - i / 8) for i in range(16)] + [(0., 0.)])
        extra = [wkb.polygon([shell, hole]),
                 wkb.polygon([[(-2.5, -1.25), (0.75, -1.25), (-1., 2.125), (-2.5, -1.25)]]),
                 wkb.polygon([[(0., 0.), (1., 0.), (2., 0.), (0., 0.)]]),
                 wkb.polygon([[(1., 1.)] * 4]), wkb.polygon([long_ring])]
    else:
        extra = [wkb.point(p) for p in ((-2.5, 3.125), (0.25, -7.75), (-0., 1.), (1., -0.))]
    return rows + [dict(label=8 if i % 2 == 0 else 3, payload=3000 + i, name=f"measure-{i}",
                        sample=value, footprint=None) for i, value in enumerate(extra)]


def envelope_inputs():
    """Authored finite boxes and separate reference-valid nonfinite capability holds."""
    import wkb_emptiness_file_fixture as wkb

    rings = [[(2., 0.), (2., 4.), (2., 2.), (2., 0.)],
             [(1., 1.)] * 4,
             [(0., 3.), (4., 3.), (2., 3.), (0., 3.)],
             [(0., 0.), (2., 2.), (4., 4.), (0., 0.)],
             [(-0., 0.), (math.nextafter(1., 2.), 0.), (1., 2.), (-0., 0.)]]
    degenerate = [wkb.polygon([ring]) for ring in rings]
    def rows(values):
        return [dict(label=[8, 8, 3][i % 3], payload=5000 + i, name=f'box-{i}',
                     sample=value, footprint=values[-i - 1]) for i, value in enumerate(values)]
    return {'points': measure_corpus(), 'polygonal': measure_corpus(polygonal=True),
            'degenerate': rows(degenerate),
            'nonfinite': rows([wkb.point(p) for p in ((math.nan, 1.), (math.inf, 1.), (1., -math.inf))])}


def eager_envelopes():
    """Required stored geometry and pinned container answers, checked without a reference service."""
    from geometry_functions_file_fixture import eager_envelope_fixture

    return eager_envelope_fixture()


def compare_envelopes(actual, expected, srid):
    """Exact copied coordinates, NULLs, axes, labels and ordered EMPTY members; polygon ring rotation/winding free."""
    from geometry_makevalid_oracle import decode

    def shape(tree):
        if tree is None:
            return None
        family, axes, label, value = tree
        if axes != 0 or label != srid:
            raise AssertionError('Envelope axes or stored SRID differ')
        def point(bits):
            return tuple('nan' if math.isnan(v := struct.unpack('>d', bytes.fromhex(b))[0]) else v for b in bits)
        if family == 1:
            value = point(value)
        elif family == 2:
            value = [point(p) for p in value]
        elif family == 3:
            rings = []
            for ring in value:
                points = [point(p) for p in ring]
                if points and points[0] != points[-1]:
                    raise AssertionError('unclosed Envelope ring')
                body = points[:-1]
                rings.append(min(run[i:] + run[:i] for run in (body, body[::-1])
                                 for i in range(len(body))) if body else [])
            value = rings
        else:
            value = [shape(child) for child in value]
        return family, value
    if len(actual) != len(expected):
        raise AssertionError('Envelope occurrence count differs')
    for i, (value, wanted) in enumerate(zip(actual, expected)):
        if shape(decode(value)) != shape(decode(wanted)):
            raise AssertionError(f'Envelope geometry differs at occurrence {i}')


def expected(rows, positions):
    missing = {key: None for key in rows[0]}
    selected = [dict(missing if p is None else rows[p]) for p in positions]
    if None in positions:
        for row in selected:
            for key in ('label', 'payload'):
                if row[key] is not None:
                    row[key] = float(row[key])
    return selected


def exact_area(geometry):
    """A shapely geometry's exact area as a Fraction (per part the shell's
    |area| minus each hole's) and the tolerance B of
    contracts/geometry-functions.md AREA: the sum over rings of
    gamma(n + 4) W L + n eta, plus (R + 1) u times the rings' summed exact
    |area|, plus eta (n a ring's points with closure, W its box's larger
    side, L its edges' summed |dx| + |dy|, R the rings); (0, eta) for
    anything not polygonal."""
    from fractions import Fraction

    eta, u = Fraction(2) ** -1074, Fraction(2) ** -53
    polygons = (list(geometry.geoms) if geometry.geom_type == "MultiPolygon"
                else [geometry] if geometry.geom_type == "Polygon" else [])
    area, terms, magnitudes, rings = Fraction(0), Fraction(0), Fraction(0), 0
    for polygon in polygons:
        if polygon.is_empty:
            continue
        for index, ring in enumerate([polygon.exterior, *polygon.interiors]):
            points = [(Fraction(x), Fraction(y)) for x, y, *_ in ring.coords]
            if len(points) < 3:
                continue
            rings += 1
            twice = abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(points, points[1:])))
            area += twice / 2 if index == 0 else -twice / 2
            magnitudes += twice / 2
            side = max(max(p[0] for p in points) - min(p[0] for p in points),
                       max(p[1] for p in points) - min(p[1] for p in points))
            length = sum(abs(b[0] - a[0]) + abs(b[1] - a[1]) for a, b in zip(points, points[1:]))
            n = len(points)
            terms += (n + 4) * u / (1 - (n + 4) * u) * side * length + n * eta
    return area, terms + (rings + 1) * u * magnitudes + eta


def area_within(actual, reference, wkb):
    """Whether the engine's finite or infinite ``actual`` area answers the
    reference's float ``reference`` area of the geometry ``wkb`` (WKB bytes or
    hex): equal when either is not finite, else within 2B of it
    (contracts/geometry-functions.md Area)."""
    import math
    from fractions import Fraction
    import shapely

    if not (math.isfinite(actual) and math.isfinite(reference)):
        return actual == reference or (math.isnan(actual) and math.isnan(reference))
    _, bound = exact_area(shapely.from_wkb(wkb))
    return abs(Fraction(actual) - Fraction(reference)) <= 2 * bound


def compare(actual, wanted, *, ordered=True):
    def row_key(row):
        return tuple(sorted((key, struct.pack('>d', value) if isinstance(value, float) else value)
                            for key, value in row.items()))

    if not actual and wanted:
        raise AssertionError('no rows compared')
    measures = (('sample_area', 'sample'), ('area', 'footprint'))
    answers = {(key, row[geometry]): row[key] for row in wanted for key, geometry in measures}

    def answered(row):
        row = dict(row)
        for key, geometry in measures:
            answer = answers.get((key, row[geometry]))
            if (isinstance(row[key], float) and isinstance(answer, float)
                    and area_within(row[key], answer, row[geometry])):
                row[key] = answer
        return row

    actual = [answered(row) for row in actual]
    left, right = [row_key(row) for row in actual], [row_key(row) for row in wanted]
    equal = left == right if ordered else Counter(left) == Counter(right)
    if not equal:
        raise AssertionError('occurrence rows differ')


def eager_scalars(rows):
    """Standard input WKB for Point, Polygon and EMPTY of each family."""
    def rectangle(low, high, top=None):
        top = high if top is None else top
        coordinates = [(low, low), (high, low), (high, top), (low, top), (low, low)]
        return struct.pack("<BIII", 1, 3, 1, len(coordinates)) + b"".join(
            struct.pack("<dd", x, y) for x, y in coordinates)

    return [rows[0]["sample"], rows[0]["footprint"], rows[6]["sample"], rows[8]["footprint"],
            rows[2]["footprint"], rectangle(1, 3), rectangle(2, 6), rectangle(-1, 5)] + [
                struct.pack("<BIdd", 1, 1, x, y) for x, y in ((3., 3.), (1.5, 1.5), (0., 2.))] + [polygonal_corpus()[0]["sample"], rectangle(-1, 8, 5)]


def eager(*, polygonal=False, boundary=False):
    """Required stored full occurrence rows, one case per independently authored eager scalar."""
    import manifest_cases
    import oracle_manifest
    from geometry_functions_file_fixture import eager_capture_sql

    path = ROOT / "tests/fixtures/eager-query.json"
    result = json.loads(path.read_bytes())
    oracle_manifest.check(path.parent, result, names=(), unrecorded=None, capture=eager_capture_sql)
    cases = result["boundary_cases" if boundary else "polygonal_cases" if polygonal else "cases"]
    problems = manifest_cases.problems(
        {"cases": [case["scalar"] for case in cases]},
        {"cases": [scalar.hex() for scalar in eager_scalars(corpus())]})
    if problems:
        raise ValueError("; ".join(problems))
    if not cases or any(not case["rows"] for case in cases):
        raise ValueError("eager reference compared no rows")
    return cases


def eager_measures(*, polygonal=False):
    """Required independent full rows and measures for the authored geometry profiles."""
    eager()
    result = json.loads((ROOT / "tests/fixtures/eager-query.json").read_bytes())
    record = result["measures"]["polygonal" if polygonal else "points"]
    if not record["rows"] or len(record["rows"]) != len(measure_corpus(polygonal=polygonal)):
        raise ValueError("incomplete eager measure rows")
    return record


def buffer_native():
    from geometry_functions_file_fixture import eager_buffer_native

    return eager_buffer_native()


def buffer_presentation():
    from geometry_functions_file_fixture import eager_buffer_fixture

    return eager_buffer_fixture()



def buffer_distance_indexes():
    """Authored receiver/host-label pairs; pinned pandas defines occurrence equality."""
    import numpy as np
    import pandas as pd
    from datetime import date
    from decimal import Decimal
    from fractions import Fraction

    if pd.__version__ != buffer_presentation()["reference"]["pandas"]:
        raise ValueError("index equality controls require the captured pandas version")
    integers = pd.Index([8, 8, 3], dtype="int64", name="resident")
    binary = pd.Index([1, 0, 1], dtype="int64")
    strings = pd.Index(["a", "a", ""], dtype=object)
    large = pd.Index([2**53 + 1, 0], dtype="int64")
    cases = [
        ("range", pd.RangeIndex(3), pd.RangeIndex(3, name="host")),
        ("range_float", pd.RangeIndex(3), pd.Index([0., 1., 2.])),
        ("range_descending", pd.RangeIndex(7, 1, -2), pd.Index([7., 5., 3.])),
        ("range_reordered", pd.RangeIndex(3), pd.Index([1, 0, 2])),
        ("range_single", pd.RangeIndex(1, 2, 10), pd.RangeIndex(1, 2)),
        ("range_empty", pd.RangeIndex(10, 10, 3), pd.Index([], dtype=object)),
        ("integer", integers, pd.Index([8, 8, 3], name="other")),
        ("integer_float", integers, pd.Index([8., 8., 3.])),
        ("integer_float32", integers, pd.Index(np.array([8, 8, 3], dtype="float32"))),
        ("unsigned_resident", pd.Index([0, 2**63+1], dtype="uint64"), pd.Index([0, 2**63+1], dtype="uint64")),
        ("unsigned_signed_mismatch", pd.Index([2**64-1], dtype="uint64"), pd.Index([-1], dtype="int64")),
        ("unsigned_float", pd.Index([2**53+1], dtype="uint64"), pd.Index([float(2**53)])),
        ("narrow_integer", pd.Index([8, 8, 3], dtype="int8"), pd.Index([8., 8., 3.])),
        ("integer_unsigned", integers, pd.Index([8, 8, 3], dtype="uint64")),
        ("integer_object", integers, pd.Index([8, 8., 3], dtype=object)),
        ("integer_nonintegral", integers, pd.Index([8., 8., 3.5])),
        ("integer_object_fraction", integers, pd.Index([8, 8, 3.5], dtype=object)),
        ("integer_object_infinity", binary, pd.Index([1, 0, float("inf")], dtype=object)),
        ("integer_object_overflow", binary, pd.Index([1, 0, 2**64], dtype=object)),
        ("integer_object_imaginary", binary, pd.Index([1, 0, 1+1j], dtype=object)),
        ("integer_reordered", integers, pd.Index([8, 3, 8])),
        ("integer_short", integers, pd.Index([8, 8])),
        ("integer_long_numpy", integers, pd.Index([8, 8, 3, np.float32(0)], dtype=object)),
        ("integer_mixed", integers, pd.Index([8, "x", 3], dtype=object)),
        ("integer_date", integers, pd.Index([date(2020, 1, 1), 8, 3], dtype=object)),
        ("integer_missing", integers, pd.Index([8., float("nan"), 3.])),
        ("integer_nullable", integers, pd.Index([8, 8, 3], dtype="Int64")),
        ("integer_arrow", integers, pd.Index([8, 8, 3], dtype="int64[pyarrow]")),
        ("integer_category", integers, pd.CategoricalIndex([8, 8, 3])),
        ("integer_multi", integers, pd.MultiIndex.from_tuples([(8,), (8,), (3,)])),
        ("integer_bool", binary, pd.Index([True, False, True])),
        ("integer_bool_mismatch", integers, pd.Index([True, True, True])),
        ("integer_complex", binary, pd.Index([1+0j, 0j, 1+0j])),
        ("integer_complex_imaginary", binary, pd.Index([1+0j, 0j, 1+1j])),
        ("integer_object_numbers", binary, pd.Index([Decimal(1), Fraction(0), True], dtype=object)),
        ("large_float", large, pd.Index([float(2**53), 0.])),
        ("large_object_float", large, pd.Index([float(2**53), 0.], dtype=object)),
        ("large_object_integer", large, pd.Index([2**53+1, 0.], dtype=object)),
        ("category_float32_precision", pd.Index([2**24+1]), pd.CategoricalIndex(np.array([2**24], dtype="float32"))),
        ("object_numpy_float32", pd.Index([2**24+1]), pd.Index([np.float32(2**24)], dtype=object)),
        ("object_numpy_float32_mismatch", pd.Index([2**24+2]), pd.Index([np.float32(2**24)], dtype=object)),
        ("object_numpy_float64", large, pd.Index([np.float64(2**53), 0], dtype=object)),
        ("object_numpy_complex64", pd.Index([2**24+1]), pd.Index([np.complex64(2**24)], dtype=object)),
        ("object_mixed_precision", pd.Index([2**24+1, 2**53+1]),
         pd.Index([np.float32(2**24), np.float64(2**53)], dtype=object)),
        ("object_mixed_python_float", pd.Index([2**24+1, 2**24+1]),
         pd.Index([np.float32(2**24), float(2**24)], dtype=object)),
        ("float32_precision", pd.Index([2**24+1], dtype="int64"), pd.Index([2**24], dtype="float32")),
        ("unsigned_boundary", pd.Index([-1], dtype="int64"), pd.Index([2**64-1], dtype="uint64")),
        ("strings", strings, pd.Index(["a", "a", ""], name="host")),
        ("strings_bytes", strings, pd.Index([b"a", b"a", b""], dtype=object)),
        ("strings_mixed", strings, pd.Index(["a", 1, ""], dtype=object)),
        ("strings_reordered", strings, pd.Index(["a", "", "a"])),
        ("strings_category", strings, pd.CategoricalIndex(["a", "a", ""])),
        ("empty_integer_string", pd.Index([], dtype="int64"), pd.Index([], dtype=object)),
        ("empty_string_integer", pd.Index([], dtype=object), pd.Index([], dtype="int64")),
        ("empty_integer_nullable", pd.Index([], dtype="int64"), pd.Index([], dtype="Int64")),
        ("empty_integer_datetime", pd.Index([], dtype="int64"), pd.DatetimeIndex([])),
        ("empty_string_multi", pd.Index([], dtype=object), pd.MultiIndex.from_arrays([[], []])),
    ]

    for name, label in (("numpy_datetime", np.datetime64(1, "D")),
                        ("numpy_timedelta", np.timedelta64(1, "D")),
                        ("timestamp", pd.Timestamp("2026-01-01")),
                        ("timedelta", pd.Timedelta(1, "D")),
                        ("numpy_half", np.float16(1))):
        cases.append((name, pd.Index([1, 2]), pd.Index([label, 2], dtype=object)))
    for integer, half in ((2049, 2048), (2050, 2048), (4098, 4096), (4099, 4096),
                          (65519, 65504), (-65519, -65504), (65520, 65504), (-65520, -65504),
                          (65520, np.inf), (-65520, -np.inf), (2**63-1, np.inf), (-(2**63), -np.inf),
                          (65504, 65504), (-65504, -65504), (0, 0), (1, 1)):
        cases.append((f"half_{integer}_{half}", pd.Index([integer]),
                      pd.Index([np.float16(half)], dtype=object)))
    cases += [("half_warning_repeated", pd.Index([65520, 65520]), pd.Index([np.float16(np.inf)]*2, dtype=object)),
              ("half_after_mismatch", pd.Index([0, 65520]), pd.Index([np.float16(1), np.float16(np.inf)], dtype=object)),
              ("half_after_integer_mismatch", pd.Index([0, 65520]), pd.Index([1, np.float16(np.inf)], dtype=object)),
              ("half_before_integer_mismatch", pd.Index([65520, 0]), pd.Index([np.float16(np.inf), 1], dtype=object))]
    return cases


def buffer_cells(table):
    """Standard WKB cells from an explicit Arrow export, without a geometry engine."""
    field = table.schema.field(0)
    encoding = field.metadata[b"ARROW:extension:name"]
    def polygon(rings):
        return struct.pack("<BII", 1, 3, len(rings)) + b"".join(
            struct.pack("<I", len(ring)) + b"".join(struct.pack("<dd", p["x"], p["y"]) for p in ring)
            for ring in rings)
    values = []
    for value in table.column(0).to_pylist():
        if value is None:
            values.append(None)
        elif encoding == b"geoarrow.wkb":
            values.append(value.hex())
        elif encoding == b"geoarrow.polygon":
            values.append(polygon(value).hex())
        elif encoding == b"geoarrow.multipolygon":
            values.append((struct.pack("<BII", 1, 6, len(value)) + b"".join(map(polygon, value))).hex())
        else:
            raise AssertionError(f"expected polygonal Buffer result, got {encoding}")
    return values


def compare_buffers(actual, expected, sources, distance, index, expected_index, *, retained_ewkb_srid=None):
    """Full SRID-zero reference shapes at native BUFFER tolerance; retained EWKB keeps the declared label.

    Standard WKB/native GeoArrow requires zero labels. A retained EWKB export checks every root/member
    label against retained_ewkb_srid, including zero, before labelling the independent comparison copy.
    This is cugeo_geometry_cudf_table_export_geometry_arrow presentation; the reference shape remains unchanged.
    """
    sys.path.insert(0, str(ROOT / "crates/execution/tests/support"))
    from buffer_geometry_comparison import buffer_within, geometry

    if not expected or not sources or len(actual) != len(expected) or len(sources) != len(expected):
        raise AssertionError("incomplete Buffer comparison")
    if index != expected_index:
        raise AssertionError("Buffer occurrence index differs")
    label = 0 if retained_ewkb_srid is None else retained_ewkb_srid
    for ordinal, (value, wanted, source) in enumerate(zip(actual, expected, sources)):
        trees = [geometry(r"\N" if cell is None else cell) for cell in (value, wanted, source)]

        def labelled(tree, stored, target, side, member=()):
            if tree is None:
                return None
            if tree[2] != stored:
                raise AssertionError(f"Buffer {side} SRID differs at row {ordinal}, index={index[ordinal]!r}, "
                                     f"member={member}: got {tree[2]}, expected {stored}")
            payload = [labelled(child, stored, target, side, (*member, i)) for i, child in enumerate(tree[3])] \
                if tree[0] >= 4 else tree[3]
            return [*tree[:2], target, payload]

        trees[0] = labelled(trees[0], label, label, "actual")
        trees[1] = labelled(trees[1], 0, label, "reference")
        if not buffer_within(*trees, distance):
            def headers(tree):
                if tree is None:
                    return None
                return (tree[:3], [headers(child) for child in tree[3]] if tree[0] >= 4 else [])

            raise AssertionError(f"Buffer geometry differs at row {ordinal}, index={index[ordinal]!r}: "
                                 f"actual headers={headers(trees[0])}, expected headers={headers(trees[1])}; "
                                 f"actual_wkb={value}")


def compare_arrow(actual, expected):
    """Exact logical Arrow rows, validity and metadata, including floating payload bits."""
    if not actual.schema.equals(expected.schema, check_metadata=True):
        raise AssertionError("Arrow snapshot schema differs")

    def value(item):
        if isinstance(item, float):
            return struct.pack(">d", item)
        if isinstance(item, dict):
            return {key: value(child) for key, child in item.items()}
        if isinstance(item, list):
            return [value(child) for child in item]
        return item

    if value(actual.to_pylist()) != value(expected.to_pylist()):
        raise AssertionError("Arrow snapshot rows differ")
