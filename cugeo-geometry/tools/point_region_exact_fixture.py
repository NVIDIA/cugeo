#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Render/check the exact Point/Region answers of contracts/point-region-semantics.md.

`generate` writes, under backends/cuda/tests/preparation/fixtures/point-region-exact/:

- `near-boundary.tsv`: generated Point/Polygon pairs whose separately rounded binary64
  orientation determinant has another sign than the exact one: Points strictly inside or
  outside a ring whose rounded determinant is 0, and Points on an edge whose rounded
  determinant is not. One line per pair: name, Point WKB hex, region WKB hex, and the
  twelve topology answers (Intersects, Contains, Within, Covers, CoveredBy, Touches, each
  Point-first then region-first) as `0`/`1`.
- `divergences.tsv`: every stored pinned-PostGIS topology answer of the frozen
  classification corpora (backends/cuda/tests/classification/postgis-*.bin), the
  frozen row-ID corpus (backends/cuda/tests/fragments/postgis-rows.bin) and the
  nonfinite Point corpus (backends/cuda/tests/preparation/fixtures/nonfinite-points)
  that differs from the exact answer. One line per answer: corpus file, case
  (classification id, `dataset:query`, or `point,region` rows), answer (corpus.cpp's or
  nonfinite_points.cpp's column, or the row-ID pair `left,right`), PostGIS answer, exact
  answer, exact location.
- `manifest.json`: this generator, the sha256 of both files and, as `derived_from`, of
  the stored corpora they read; no reference ran.

`check` renders both files again and compares them and the manifest. Neither runs a
reference. The answers come from an independent model in exact rational arithmetic
(fractions.Fraction over the binary64 inputs): each ring's location by the closed-segment
boundary test and the nonzero winding number, the part/ring walk and first terminal result
of the contract's shared classifier, the operation guards (outward binary32 envelopes) and
its truth table.
"""

import argparse
from fractions import Fraction
import json
import math
from pathlib import Path
import random
import struct

import oracle_manifest as oracle

ROOT = Path(__file__).resolve().parents[1]
SDK = ROOT / 'backends/cuda'
DIRECTORY = SDK / 'tests/preparation/fixtures/point-region-exact'
GENERATOR = 'tools/point_region_exact_fixture.py'
CLASSIFICATION = [f'tests/classification/postgis-{name}.bin'
                  for name in ('adversarial', 'bounds', 'multipart', 'pairs')]
NONFINITE = 'tests/preparation/fixtures/nonfinite-points/nonfinite_points_postgis.tsv'
ROWS = 'tests/fragments/postgis-rows.bin'
INPUTS = sorted(f'backends/cuda/{name}' for name in (*CLASSIFICATION, NONFINITE, ROWS))

INTERSECTS, CONTAINS, WITHIN, COVERS, COVERED_BY, TOUCHES = 1, 2, 3, 4, 5, 7
OUTSIDE, BOUNDARY, INTERIOR = 'outside', 'boundary', 'interior'
FLT_MAX = struct.unpack('<f', struct.pack('<I', 0x7f7fffff))[0]


def f32_bits(value):
    return struct.unpack('<I', struct.pack('<f', value))[0]


def f32(bits):
    return struct.unpack('<f', struct.pack('<I', bits))[0]


def f32_step(value, up):
    """The binary32 neighbor of binary32 `value` toward +inf (`up`) or -inf."""
    if value == 0:
        return f32(0x00000001) if up else -f32(0x00000001)
    bits = f32_bits(value)
    return f32(bits + 1 if (value > 0) == up else bits - 1)


def profile(value, up):
    """profile_bounds.cuh: `value` clamped to +-FLT_MAX, rounded outward to binary32."""
    clamped = min(max(value, -FLT_MAX), FLT_MAX)
    rounded = struct.unpack('<f', struct.pack('<f', clamped))[0]
    if (rounded < clamped) if up else (rounded > clamped):
        rounded = f32_step(rounded, up)
    return rounded


def box(points):
    xs, ys = [x for x, _ in points], [y for _, y in points]
    return (profile(min(xs), False), profile(min(ys), False),
            profile(max(xs), True), profile(max(ys), True))


def overlaps(a, b):
    return a[0] <= b[2] and a[2] >= b[0] and a[1] <= b[3] and a[3] >= b[1]


def contains(a, b):
    return a[0] <= b[0] and a[2] >= b[2] and a[1] <= b[1] and a[3] >= b[3]


def ring_location(point, ring):
    """The closed ring's location of `point` in exact arithmetic: Boundary on a closed edge,
    else Interior where the nonzero winding number is not 0."""
    px, py = map(Fraction, point)
    winding = 0
    for (ax, ay), (bx, by) in zip(ring, ring[1:]):
        ax, ay, bx, by = map(Fraction, (ax, ay, bx, by))
        if ax == bx and ay == by:
            continue
        side = (bx - ax) * (py - ay) - (by - ay) * (px - ax)
        if side == 0 and min(ax, bx) <= px <= max(ax, bx) and min(ay, by) <= py <= max(ay, by):
            return BOUNDARY
        winding += int(ay <= py < by and side > 0)
        winding -= int(by <= py < ay and side < 0)
    return INTERIOR if winding else OUTSIDE


def location(point, parts):
    """The shared classifier's walk: parts in order, the first ring of a part its shell; a
    Boundary ring ends the walk, a shell Outside or a hole Interior leaves its part, and a
    part whose rings all pass is Interior."""
    for rings in parts:
        for index, ring in enumerate(rings):
            found = ring_location(point, ring)
            if found == BOUNDARY:
                return BOUNDARY
            if (found == INTERIOR) != (index == 0):
                break
        else:
            if rings:
                return INTERIOR
    return OUTSIDE


def answer(operation, region_first, where):
    if operation == TOUCHES:
        return where == BOUNDARY
    if operation == INTERSECTS:
        return where != OUTSIDE
    if operation == CONTAINS:
        return region_first and where == INTERIOR
    if operation == WITHIN:
        return not region_first and where == INTERIOR
    if operation == COVERS:
        return region_first and where != OUTSIDE
    return not region_first and where != OUTSIDE


def admitted(operation, point, parts):
    """Coarse admission of a finite Point (predicate.cuh coarse_admits)."""
    region = box([vertex for rings in parts for ring in rings for vertex in ring])
    own = box([point])
    return overlaps(own, region) if operation in (INTERSECTS, TOUCHES) else contains(region, own)


def exact(operation, region_first, point, parts):
    if not all(map(math.isfinite, point)) or not admitted(operation, point, parts):
        return False, OUTSIDE
    where = location(point, parts)
    return answer(operation, region_first, where), where


class Reader:
    def __init__(self, data, offset=0):
        self.data, self.offset = data, offset

    def take(self, layout):
        values = struct.unpack_from('<' + layout, self.data, self.offset)
        self.offset += struct.calcsize('<' + layout)
        return values

    def text(self):
        (size,) = self.take('I')
        value = self.data[self.offset:self.offset + size].decode()
        self.offset += size
        return value


def classification_cases(path):
    """The rows of a frozen classification corpus as corpus.cpp reads them: a historical
    fixture's payload starts after its 8-byte magic."""
    data = (SDK / path).read_bytes()
    assert data[:8] == b'SCUDAPR2', f'{path}: not a historical classification fixture'
    reader = Reader(data, 8)
    (count,) = reader.take('Q')
    for _ in range(count):
        name = reader.text()
        point_srid, region_srid, point_state, _, region_state, _, family = reader.take('iiBBBBB')
        expected = reader.take('10b')
        parts, rings, vertices = reader.take('QQQ')
        point = reader.take('4d')[:2]
        part_rings = reader.take(f'{parts + 1}Q')
        ring_coordinates = reader.take(f'{rings + 1}Q')
        coordinates = reader.take(f'{4 * vertices}d')
        for _ in range(10):
            reader.text()
        ring_list = [[(coordinates[4 * v], coordinates[4 * v + 1])
                      for v in range(ring_coordinates[r], ring_coordinates[r + 1])]
                     for r in range(rings)]
        yield {'id': name, 'srids': (point_srid, region_srid), 'states': (point_state, region_state),
               'family': family, 'expected': expected, 'point': point,
               'parts': [ring_list[part_rings[p]:part_rings[p + 1]] for p in range(parts)]}
    assert reader.offset == len(data), f'{path}: trailing bytes'


def classification_divergences(path):
    """corpus.cpp's columns: (operation - 1) * 2 + order for Intersects..CoveredBy."""
    rows, names = [], set()
    for case in classification_cases(path):
        assert case['id'] not in names, f'{path}: duplicate case {case["id"]}'
        names.add(case['id'])
        if (any(value < 0 for value in case['expected']) or case['states'] != (2, 2)
                or case['srids'][0] != case['srids'][1]):
            continue
        assert case['family'] in (3, 6), f'{path} {case["id"]}: family {case["family"]}'
        for column, stored in enumerate(case['expected']):
            value, where = exact(column // 2 + 1, column % 2 == 1, case['point'], case['parts'])
            if value != bool(stored):
                rows.append((path, case['id'], column, stored, int(value), where))
    assert names, f'{path}: no cases'
    return rows


def nonfinite_divergences():
    """nonfinite_points.cpp's columns: kTopology[k / 2] (Intersects, Contains, Within, Covers,
    CoveredBy, Touches), Point-first for even k."""
    points, families, parts, pairs = {}, {}, {}, {}
    for line in (SDK / NONFINITE).read_text().splitlines():
        fields = line.split()
        if not fields or fields[0].startswith('#'):
            continue
        if fields[0] == 'point' and fields[2] == 'NONEMPTY':
            points[int(fields[1])] = tuple(struct.unpack('>d', bytes.fromhex(v))[0] for v in fields[3:5])
        elif fields[0] == 'region' and fields[2] == 'NONEMPTY':
            families[int(fields[1])] = int(fields[3])
        elif fields[0] == 'vertex':
            j, part, ring = map(int, fields[1:4])
            rings = parts.setdefault(j, [])
            rings.extend([] for _ in range(part + 1 - len(rings)))
            rings[part].extend([] for _ in range(ring + 1 - len(rings[part])))
            rings[part][ring].append(tuple(struct.unpack('>d', bytes.fromhex(v))[0] for v in fields[4:6]))
        elif fields[0] == 'pair':
            pairs[tuple(map(int, fields[1:3]))] = fields[3:]
    operations = (INTERSECTS, CONTAINS, WITHIN, COVERS, COVERED_BY, TOUCHES)
    rows = []
    for (i, j), stored in sorted(pairs.items()):
        if i not in points or families.get(j) not in (3, 6) or 'NULL' in stored:
            continue
        for column, text in enumerate(stored):
            value, where = exact(operations[column // 2], column % 2 == 1, points[i], parts[j])
            if value != (text == 't'):
                rows.append((NONFINITE, f'{i},{j}', column, int(text == 't'), int(value), where))
    return rows


def rows_queries():
    """The datasets of the frozen row-ID corpus as row_corpus.cpp reads them: Points, regions,
    and per query the operation, order, SQL-left domain and stored (left, right) pair bag."""
    data = (SDK / ROWS).read_bytes()
    assert data[:8] == b'SCUDARW1', f'{ROWS}: not a historical row fixture'
    reader = Reader(data, 8)

    def geometry(point):
        rows, parts, rings, vertices = reader.take('QQQQ')
        states = reader.take(f'{rows}B')
        reader.take(f'{rows}B')
        if not point:
            families = reader.take(f'{rows}B')
            row_parts, part_rings = reader.take(f'{rows + 1}Q'), reader.take(f'{parts + 1}Q')
            ring_coordinates = reader.take(f'{rings + 1}Q')
        xy = reader.take(f'{4 * vertices}d')
        if point:
            return [(states[i], (xy[4 * i], xy[4 * i + 1])) for i in range(rows)]
        ring_list = [[(xy[4 * v], xy[4 * v + 1]) for v in range(ring_coordinates[k], ring_coordinates[k + 1])]
                     for k in range(rings)]
        return [(states[i], families[i], [ring_list[part_rings[q]:part_rings[q + 1]]
                                          for q in range(row_parts[i], row_parts[i + 1])])
                for i in range(rows)]

    (datasets,) = reader.take('Q')
    for _ in range(datasets):
        name = reader.text()
        srids = reader.take('ii')
        points, regions = geometry(True), geometry(False)
        reader.take('Bq' * len(regions))
        (count,) = reader.take('Q')
        for query in range(count):
            operation, order, offset, size, exists, absent, pairs = reader.take('IIQQQQQ')
            reader.take(f'{exists + absent}Q')
            stored = set(zip(*[iter(reader.take(f'{2 * pairs}Q'))] * 2))
            assert len(stored) == pairs, f'{ROWS} {name}: repeated pair'
            yield f'{name}:{query}', srids, points, regions, operation, order, range(offset, offset + size), stored
    assert reader.offset == len(data), f'{ROWS}: trailing bytes'


def rows_divergences():
    """Each (left, right) pair of a row-ID corpus query whose stored membership differs from
    the exact answer; the left row is the Point first and the region second."""
    rows = []
    for key, srids, points, regions, operation, order, domain, stored in rows_queries():
        for left in domain:
            for right in range(len(points) if order else len(regions)):
                point, region = (points[right], regions[left]) if order else (points[left], regions[right])
                if point[0] != 2 or region[0] != 2 or srids[0] != srids[1]:
                    continue
                assert region[1] in (3, 6), f'{ROWS} {key}: family {region[1]}'
                value, where = exact(operation, order == 1, point[1], region[2])
                if value != ((left, right) in stored):
                    rows.append((ROWS, key, f'{left},{right}', int(not value), int(value), where))
    return rows


def wkb_point(x, y):
    return struct.pack('<BIdd', 1, 1, x, y).hex()


def wkb_polygon(rings):
    data = struct.pack('<BII', 1, 3, len(rings))
    for ring in rings:
        data += struct.pack('<I', len(ring)) + b''.join(struct.pack('<dd', *v) for v in ring)
    return data.hex()


def rounded_side(a, b, p):
    """point_region.cuh's former binary64 determinant: five separately rounded operations."""
    return (b[0] - a[0]) * (p[1] - a[1]) - (p[0] - a[0]) * (b[1] - a[1])


def exact_side(a, b, p):
    a, b, p = [tuple(map(Fraction, v)) for v in (a, b, p)]
    return (b[0] - a[0]) * (p[1] - a[1]) - (p[0] - a[0]) * (b[1] - a[1])


def half_disk(a, b, edges=200):
    """The ring a -> b, then `edges` - 1 arc edges back to a on the left of a -> b."""
    ux, uy = (b[0] - a[0]) / 2, (b[1] - a[1]) / 2
    cx, cy = a[0] + ux, a[1] + uy
    arc = [(cx + ux * math.cos(t) - uy * math.sin(t), cy + uy * math.cos(t) + ux * math.sin(t))
           for t in (math.pi * k / edges for k in range(1, edges))]
    return [a, b, *arc, a]


def near_boundary():
    """Rings with one edge a -> b, in a quadrilateral or triangle and in a 200-edge half disk
    (whose candidates also take the cooperative and prepared group paths), at several
    scales; then, beside a -> b:

    - Points strictly inside or outside whose rounded determinant is 0: a random Point of the
      edge's line rounded to binary64, and its neighbors one ulp up and down in Y;
    - Points exactly on the edge whose rounded determinant is not 0: on lines y = m x
      through the origin, with endpoints and Points whose m x is exact, so that the
      coordinate differences round.

    Seeded, so the output is fixed."""
    generator = random.Random(3767)
    cases = []

    def take(name, kind, point, ring, found):
        if found.get(kind, 0) < 2:
            found[kind] = found.get(kind, 0) + 1
            cases.append((f'{name}-{kind}-{found[kind]}', point, ring))

    for scale, (ox, oy) in ((1.0, (0.0, 0.0)), (1e-9, (1e-7, -3e-7))):
        a, b = (ox, oy), (ox + 3 * scale, oy + scale)
        quad = [a, b, (ox + 3 * scale, oy + 2 * scale), (ox, oy + 2 * scale), a]
        for name, ring in ((f'quad{scale:g}', quad), (f'disk{scale:g}', half_disk(a, b))):
            found = {}
            for _ in range(100000):
                if found.get(INTERIOR, 0) >= 2 and found.get(OUTSIDE, 0) >= 2:
                    break
                t = generator.random()
                x, y = a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])
                for p in ((x, y), (x, math.nextafter(y, math.inf)), (x, math.nextafter(y, -math.inf)),
                          (math.nextafter(x, math.inf), y), (math.nextafter(x, -math.inf), y)):
                    if (min(a[0], b[0]) < p[0] < max(a[0], b[0]) and rounded_side(a, b, p) == 0
                            and exact_side(a, b, p) != 0):
                        take(name, location(p, [[ring]]), p, ring, found)
            assert found.get(INTERIOR) == 2 and found.get(OUTSIDE) == 2, f'{name}: {found}'
    for slope, exponent in ((3.0, 0), (-0.625, -20), (3.0, 30), (-0.625, -60)):
        k = 2.0 ** exponent
        u = k * (1 + generator.getrandbits(40) * 2.0 ** -40)
        v = k * (1 + generator.getrandbits(40) * 2.0 ** -40)
        a, b = (-u, -slope * u), (v, slope * v)
        lift = (0.0, 2 * abs(slope) * k + k)
        triangle = [a, b, (v, slope * v + lift[1]), a] if slope > 0 else [a, b, (-u, -slope * u + lift[1]), a]
        for name, ring in ((f'line{slope:g}e{exponent}', triangle),
                           (f'linedisk{slope:g}e{exponent}', half_disk(a, b))):
            found = {}
            for _ in range(100000):
                if found.get(BOUNDARY, 0) >= 2:
                    break
                w = generator.choice((k * 2.0 ** -generator.randrange(20, 80),
                                      (generator.random() * (u + v) - u)))
                w = math.ldexp(round(math.ldexp(w, 48 - math.frexp(w)[1])), math.frexp(w)[1] - 48) if w else w
                p = (w, slope * w)
                if (-u < w < v and exact_side(a, b, p) == 0 and rounded_side(a, b, p) != 0
                        and location(p, [[ring]]) == BOUNDARY):
                    take(name, BOUNDARY, p, ring, found)
            assert found.get(BOUNDARY) == 2, f'{name}: {found}'
    rows = []
    operations = (INTERSECTS, CONTAINS, WITHIN, COVERS, COVERED_BY, TOUCHES)
    for name, point, ring in cases:
        answers = ''.join(str(int(exact(operation, order == 1, point, [[ring]])[0]))
                          for operation in operations for order in (0, 1))
        rows.append('\t'.join((name, wkb_point(*point), wkb_polygon([ring]), answers)))
    return '\n'.join(rows) + '\n'


def render():
    divergences = []
    for path in CLASSIFICATION:
        divergences += classification_divergences(path)
    divergences += nonfinite_divergences()
    divergences += rows_divergences()
    lines = ['\t'.join(map(str, row)) for row in divergences]
    return {'divergences.tsv': ('\n'.join(lines) + '\n').encode(),
            'near-boundary.tsv': near_boundary().encode()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('generate', 'check'))
    args = parser.parse_args()
    rendered = render()
    path = DIRECTORY / 'manifest.json'
    if args.command == 'generate':
        DIRECTORY.mkdir(parents=True, exist_ok=True)
        for name, data in rendered.items():
            (DIRECTORY / name).write_bytes(data)
        manifest = {'generator': GENERATOR, 'derived_from': oracle.input_digests(INPUTS),
                    'sha256': oracle.digests(rendered)}
        path.write_bytes(oracle.encode(manifest))
    try:
        manifest = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        raise oracle.StoredOracleError(f'exact Point/Region manifest is unreadable: {error}') from error
    derived_from = oracle.input_digests(INPUTS)
    if manifest.get('derived_from') != derived_from:
        raise oracle.StoredOracleError('derived_from: the stored corpora differ from the manifest')
    if extra := oracle.stored(DIRECTORY) - set(rendered):
        raise oracle.StoredOracleError(f'stored files: {sorted(extra)} are under the fixture directory but not recorded')
    for name, data in rendered.items():
        if not (DIRECTORY / name).is_file() or (DIRECTORY / name).read_bytes() != data:
            raise oracle.StoredOracleError(f'rendered files: {name} differs from the generator')
    if path.read_bytes() != oracle.seal(DIRECTORY, {'generator': GENERATOR, 'derived_from': derived_from},
                                        sorted(rendered)):
        raise oracle.StoredOracleError(f'stored files: {oracle.MANIFEST} differs from the derived fixture seal')
    divergences = len(rendered['divergences.tsv'].splitlines())
    cases = len(rendered['near-boundary.tsv'].splitlines())
    print(f'exact Point/Region fixture: {divergences} reference divergences; {cases} near-boundary cases')


if __name__ == '__main__':
    main()
