# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent finite XY set model for the aggregate reference corpus.

Inputs are numeric geometry descriptors, not reference answers or decoded product
state. Integer cell boundaries, segment sets and Point sets corroborate captured
union geometry, including component/ring ownership. This bounded test model sets
no public numerical, ordering, family or execution contract.
"""
from __future__ import annotations

import itertools
import math
import struct

import wkb_emptiness_file_fixture as wkb
from geometry_makevalid_oracle import decode

NAMES = ('Point', 'LineString', 'Polygon', 'MultiPoint', 'MultiLineString',
         'MultiPolygon', 'GeometryCollection')


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def box(x, y, width=2, height=2):
    return (3, [wkb.square(x, y, x + width, y + height)])


def empty(family):
    return (family, None if family == 1 else [])


def present():
    return [(1, (0, 0)), (2, [(10, 0), (12, 0)]), box(20, 0),
            (4, [(1, (30, 0)), (1, (32, 0))]),
            (5, [(2, [(40, 0), (42, 0)]), (2, [(40, 2), (42, 2)])]),
            (6, [box(50, 0), box(55, 0)]),
            (7, [(1, (60, 0)), (2, [(62, 0), (64, 0)]), box(66, 0)])]


def move(geometry, offset):
    if geometry is None:
        return None
    family, value = geometry
    if family == 1:
        value = None if value is None else (value[0] + offset, value[1])
    elif family == 2:
        value = [(x + offset, y) for x, y in value]
    elif family == 3:
        value = [[(x + offset, y) for x, y in ring] for ring in value]
    else:
        value = [move(child, offset) for child in value]
    return (family, value)


def encoded(geometry):
    if geometry is None:
        return None
    family, value = geometry
    if family == 1:
        return wkb.point(wkb.EMPTY_POINT if value is None else value)
    if family == 2:
        return wkb.line(value)
    if family == 3:
        return wkb.polygon(value)
    return wkb.multi(family, [encoded(child) for child in value])


def cases():
    shapes = present()
    bags = [('zero', []), ('null', [None, None])]
    for family, shape in enumerate(shapes, 1):
        e = empty(family)
        for name, bag in [('empty', [e]), ('empty_repeat', [e, e]),
                          ('empty_null', [e, None]), ('singleton', [shape]),
                          ('repeat', [shape, shape]), ('present_null', [shape, None]),
                          ('empty_present_null', [e, shape, None])]:
            bags.append((f'{family}_{name}', bag))
        for other, second in enumerate(shapes, 1):
            bags.append((f'empty_pair_{family}_{other}', [e, empty(other)]))
            bags.append((f'present_pair_{family}_{other}', [shape, move(second, 100)]))
    for family in (4, 5, 6):
        children = shapes[family - 1][1]
        e = empty(family - 3)
        for name, values in [('first', [e, *children]), ('middle', [children[0], e, *children[1:]]),
                             ('last', [*children, e]), ('every', [e, e]), ('none', [])]:
            bags.append((f'members_{family}_{name}', [(family, values)]))
    nested = (7, [(7, [(1, (1, 2)), empty(2)]), empty(3)])
    mixed = (7, [(7, shapes[:3]), empty(4), (7, shapes[3:])])
    bags.extend([('nested', [nested]), ('nested_mixed', [mixed]),
                 ('nested_repeat_null', [mixed, mixed, None]), ('all_families', shapes),
                 ('overlap', [box(0, 0), box(1, 1)]),
                 ('edge', [box(0, 0), box(2, 0)]), ('corner', [box(0, 0), box(2, 2)]),
                 ('hole', [box(0, 0, 4, 1), box(0, 3, 4, 1), box(0, 1, 1, 2), box(3, 1, 1, 2)]),
                 ('fill', [box(0, 0, 4, 4), box(1, 1)]),
                 ('cross_lines', [(2, [(0, 1), (2, 1)]), (2, [(1, 0), (1, 2)])])])
    result = []
    for name, bag in bags:
        for keyed in (False, True):
            rows = []
            for key, shift in ([(None, 0), (7, 1000), (11, 2000)] if keyed else [(None, 0)]):
                for geometry in bag:
                    rows.append(dict(id=len(rows), key=key, geometry=move(geometry, shift)))
            result.append(dict(name=f'{name}_{"keyed" if keyed else "global"}',
                               keyed=keyed, srid=4326, inputs=rows, invalid=None))
    result.append(dict(name='invalid_line', keyed=False, srid=4326, inputs=[],
                       invalid="ST_GeomFromText('LINESTRING(0 0)',4326)"))
    for name, groups in [
            ('heterogeneous_validity_keyed', [(None, [None, None]), (0, [empty(3)]),
                                              (7, [shapes[0], shapes[0], None])]),
            ('heterogeneous_families_keyed', [(None, [shapes[0]]), (7, [shapes[1], None]),
                                              (11, [shapes[2], empty(3)])])]:
        members = [(key, geometry) for key, bag in groups for geometry in bag]
        rows = [dict(id=i, key=key, geometry=geometry) for i, (key, geometry) in enumerate(members)]
        result.append(dict(name=name, keyed=True, srid=4326, inputs=rows, invalid=None))
    squares = overlapping_squares(800)
    for count in (400, 800):
        rows = [dict(id=i, key=None, geometry=g) for i, g in enumerate(squares[:count])]
        result.append(dict(name=f'overlapping_squares_{count}_global', keyed=False, srid=4326,
                           inputs=rows, invalid=None))
    # Two fragments of one parcel whose boundaries interleave within 3.5e-14: off the model's
    # integer grid, so the pinned reference alone holds the answer (modelled=False).
    shared = [(709.0, 402.62622897855084), (709.0, 403.0), (709.1466039969388, 403.0)]
    fragments = [
        [(709.2132294144121, 402.96233558724913), (709.350569182055, 402.8493140095203),
         (709.4894299602688, 402.70007702918315)],
        [(709.2811136046588, 402.9239595701423), (709.3901352261677, 402.8067914410656),
         (709.367943955262, 402.6817465112804)]]
    rows = [dict(id=i, key=None, geometry=(3, [chain + shared + chain[:1]]))
            for i, chain in enumerate(fragments)]
    result.append(dict(name='near_collinear_fragments_global', keyed=False, srid=0, inputs=rows,
                       invalid=None, modelled=False))
    return result


def overlapping_squares(count):
    """Square buffers of points (ST_Buffer(point, 20, 'endcap=square')) at pseudo-random integer
    offsets within [0, 30): every pair overlaps, so one group's members cross each other about
    count squared times."""
    state, squares = 1, []
    for _ in range(count):
        state = (state * 1103515245 + 12345) % 2 ** 31
        squares.append(box((state >> 8) % 30, (state >> 20) % 30, 40, 40))
    return squares


def leaves(geometry):
    family, value = geometry
    if family < 4:
        return [geometry]
    return [leaf for child in value for leaf in leaves(child)]


def inside(point, rings):
    x, y = point
    def ring_contains(ring):
        hits = 0
        for (ax, ay), (bx, by) in zip(ring, ring[1:]):
            if (ay > y) != (by > y) and x < ax + (y - ay) * (bx - ax) / (by - ay):
                hits += 1
        return hits % 2 == 1
    return bool(rings) and ring_contains(rings[0]) and not any(map(ring_contains, rings[1:]))


def cells(polygons):
    out = set()
    for rings in polygons:
        if not rings:
            continue
        points = [p for ring in rings for p in ring]
        xs, ys = range(min(p[0] for p in points), max(p[0] for p in points)), \
            range(min(p[1] for p in points), max(p[1] for p in points))
        turns = [(a[0] == b[0]) - (a[1] == b[1]) for a, b in zip(rings[0], rings[0][1:])]
        if len(rings) == 1 and len(turns) == 4 and turns in ([1, -1, 1, -1], [-1, 1, -1, 1]):
            # A shell of four edges alternately vertical and horizontal is its box.
            out.update(itertools.product(xs, ys))
            continue
        for x in xs:
            for y in ys:
                if inside((x + 0.5, y + 0.5), rings):
                    out.add((x, y))
    return out


def edge(a, b):
    return tuple(sorted((tuple(a), tuple(b))))


def ring_edges(ring):
    require(len(ring) >= 4 and ring[0] == ring[-1], 'model ring closure')
    edges = []
    for a, b in zip(ring, ring[1:]):
        dx, dy = b[0] - a[0], b[1] - a[1]
        require((dx == 0) != (dy == 0), 'model boundary direction')
        size = abs(dx) + abs(dy)
        require(size == int(size), 'model boundary coordinate')
        for i in range(int(size)):
            p = (a[0] + i * dx / size, a[1] + i * dy / size)
            q = (p[0] + dx / size, p[1] + dy / size)
            edges.append(edge(p, q))
    return tuple(sorted(edges))


def polygon_components(region):
    remaining, polygons = set(region), []
    while remaining:
        component, stack = set(), [min(remaining)]
        while stack:
            p = stack.pop()
            if p not in remaining:
                continue
            remaining.remove(p)
            component.add(p)
            x, y = p
            stack.extend([(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)])
        boundary = set()
        for x, y in component:
            ring = wkb.square(x, y, x + 1, y + 1)
            for a, b in zip(ring, ring[1:]):
                directed = (tuple(a), tuple(b))
                opposite = directed[::-1]
                if opposite in boundary:
                    boundary.remove(opposite)
                else:
                    boundary.add(directed)
        loops = []
        while boundary:
            a, b = min(boundary)
            ring = [a, b]
            boundary.remove((a, b))
            while ring[-1] != ring[0]:
                options = [pair for pair in boundary if pair[0] == ring[-1]]
                require(len(options) == 1, 'model ambiguous boundary')
                a, b = options[0]
                boundary.remove((a, b))
                ring.append(b)
            area = sum(a[0] * b[1] - a[1] * b[0] for a, b in zip(ring, ring[1:]))
            loops.append((area > 0, ring_edges(ring)))
        outer = [r for shell, r in loops if shell]
        require(len(outer) == 1, 'model exterior component')
        polygons.append((outer[0], tuple(sorted(r for shell, r in loops if not shell))))
    return sorted(polygons)


def noded(lines):
    segments = {edge(a, b) for line in lines for a, b in zip(line, line[1:])}
    points = {p for segment in segments for p in segment}
    for a, b in segments:
        for c, d in segments:
            if a[1] == b[1] and c[0] == d[0] and a[0] <= c[0] <= b[0] and c[1] <= a[1] <= d[1]:
                points.add((c[0], a[1]))
    result = set()
    for a, b in segments:
        split = sorted(p for p in points if a[0] <= p[0] <= b[0] and a[1] <= p[1] <= b[1]
                       and (b[0] - a[0]) * (p[1] - a[1]) == (b[1] - a[1]) * (p[0] - a[0]))
        result.update(edge(p, q) for p, q in zip(split, split[1:]))
    return sorted(result)


def expected(geometries):
    present_rows = [g for g in geometries if g is not None]
    if not present_rows:
        return None
    atoms = [leaf for g in present_rows for leaf in leaves(g)]
    points = sorted({tuple(v) for f, v in atoms if f == 1 and v is not None})
    lines = noded([v for f, v in atoms if f == 2 and v])
    polygons = polygon_components(cells([v for f, v in atoms if f == 3]))
    if not points and not lines and not polygons:
        return (max(g[0] for g in present_rows), [])
    parts = []
    for family, members in ((1, points), (2, lines), (3, polygons)):
        if members:
            parts.append((family if len(members) == 1 else family + 3, members))
        elif family == 2 and any(f == 2 for f, _ in atoms) and points:
            parts.append((2, []))
    if len(parts) == 1:
        return parts[0]
    members = []
    for family, values in parts:
        base = family if family < 4 else family - 3
        members.extend([(base, [value]) for value in values] if values else [(base, [])])
    return (7, members)


def signature(tree, srid):
    family, axes, actual_srid, value = tree
    require(axes == 0 and actual_srid == srid, 'model axes/SRID')
    def point(bits):
        p = tuple(struct.unpack('>d', bytes.fromhex(v))[0] for v in bits)
        if all(math.isnan(v) for v in p):
            return None
        require(all(math.isfinite(v) and v == int(v) and
                    struct.pack('>d', float(int(v))).hex() == raw for v, raw in zip(p, bits)),
                'model coordinate bits')
        return p
    if family == 1:
        p = point(value)
        return (1, [] if p is None else [p])
    if family == 2:
        points = [point(p) for p in value]
        require(not points or len(points) == 2, 'model line member boundary')
        return (2, [] if not points else [edge(*points)])
    if family == 3:
        rings = [[point(p) for p in ring] for ring in value]
        return (3, [] if not rings else [(ring_edges(rings[0]),
                                        tuple(sorted(ring_edges(r) for r in rings[1:])))])
    children = [signature(child, srid) for child in value]
    if family != 7:
        require(all(f == family - 3 and len(v) == 1 for f, v in children), 'model Multi member boundary')
        return (family, sorted(v[0] for _, v in children))
    require(all(f != 7 for f, _ in children), 'model collection member boundary')
    return (7, sorted(children))


def check_geometry(geometries, tree, srid):
    wanted = expected(geometries)
    if wanted is None:
        require(tree is None, 'model NULL domain')
        return
    require(tree is not None, 'model NULL domain')
    got = signature(tree, srid)
    if wanted[0] == 7:
        wanted = (7, sorted(wanted[1]))
    require(got[0] == wanted[0], 'model output type')
    require(got == wanted, 'model geometry members/coordinates')
