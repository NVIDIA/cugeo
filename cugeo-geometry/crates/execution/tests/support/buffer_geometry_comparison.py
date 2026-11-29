# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Full-row Buffer and centroid comparison by the BUFFER and CENTROID tolerances.

Reads JSON `{"root": DIR, "batches": [...]}` on stdin; each batch holds `actual`
and `expected` rows (lists of TSV cells), and the input rows the first cell of a row
names by id: `table` and `column` (the Parquet input under DIR and its WKB geometry
column) or `sources` (id to WKB hex, null for a NULL geometry),
`distances` (per column: null, or the distance of the Buffer whose EWKB hex the
cell holds), `areas` (per column: null, or the distance of the Buffer whose area
the cell holds), optionally `centroids` (the indexes of columns that hold a centroid
or its ordinate) and `centroid_sources` (per centroid column index as text:
`envelope`, the centroid of the row's box, or the EWKB hex of the one geometry
every row's centroid is of), optionally `relative` (per column: null, or the
relative tolerance of a cell that holds a finite number), and `ordered`; any other
cell compares as exact text.
Writes one JSON bool per batch: whether the rows match in order, or as bags when
not `ordered`.

A Buffer cell matches when its text is equal, or by the BUFFER tolerance of
`backends/cuda/contracts/geometry-functions.md`: tau = 2^-46 max(S, |d|),
S the largest finite ordinate magnitude of the input row; the same family and
SRID, polygons matched order-free with their holes, rings with the same vertex
counts and directions that follow each other: every vertex of either, in ring
order from any start, lies within tau of the other's closed boundary at a
position that goes once around it, stepping back at most 2 tau. The actual
rings are simple, do not cross one another and touch without disconnecting a
polygon's interior (tangled), and each hole lies inside its shell and outside
its polygon's other holes (misplaced), decided exactly. A resolution-limited
row (1e-4 |d| < 2^-40 S, d nonzero) may differ in vertex counts and also needs
its area within tau times the expected perimeter plus the shoelace sums'
rounding.

An area cell matches when its text is equal, or both are finite and differ by
at most tau times 2 L + 2 pi |d| N, L the length of the input row's segments and
N the number of its points (a bound on the Buffer's perimeter: its boundary lies
on the bands along the segments and the circles around the points), plus
2^-40 of the larger area, the contract's rounding level, for the two area sums.

Centroid cells are float8 ordinates or Point EWKB. Coordinates are graded
under the same contract's CENTROID agreement tolerance.
"""

import itertools
import json
import math
import struct
import sys
from fractions import Fraction
from pathlib import Path

LIBRARY = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(LIBRARY / "tools"))
from geometry_makevalid_oracle import canonical, decode


def geometry(cell):
    if not isinstance(cell, str):
        raise ValueError("expected an EWKB hex cell or TSV NULL")
    return canonical(decode(None if cell == r"\N" else cell))


def point(bits):
    return tuple(struct.unpack(">d", bytes.fromhex(value))[0] for value in bits)


def coordinates(tree):
    if tree is None:
        return []
    family, _, _, value = tree
    if family == 1:
        return [point(value)]
    if family == 2:
        return list(map(point, value))
    if family == 3:
        return [point(p) for ring in value for p in ring]
    return [p for child in value for p in coordinates(child)]


def scale(tree):
    return max((abs(v) for p in coordinates(tree) for v in p if math.isfinite(v)), default=0.0)


def length(tree):
    """The length of a tree's segments, its rings closed."""
    if tree is None or tree[0] == 1:
        return 0.0
    family, _, _, value = tree
    if family == 2:
        runs = [list(map(point, value))]
    elif family == 3:
        runs = [[point(p) for p in ring + ring[:1]] for ring in value]
    else:
        return sum(length(child) for child in value)
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for run in runs for a, b in zip(run, run[1:]))


def edges(ring):
    """The segments of an open ring (no repeated first vertex), the closing one last."""
    return list(zip(ring, ring[1:] + ring[:1]))


def project(p, a, b):
    """(distance from p to segment ab, fraction along ab of the nearest point)."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    length2 = dx * dx + dy * dy
    t = 0.0 if length2 == 0 else min(1.0, max(0.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / length2))
    return math.hypot(p[0] - (a[0] + t * dx), p[1] - (a[1] + t * dy)), t


def follows(u, v, tau):
    """Whether open ring u follows open ring v: each vertex of u, in order, lies within tau of v's closed boundary,
    at a position (arc length along v; of the points within tau, the one that steps least from the previous vertex's)
    that goes once around v, stepping back at most 2 tau. A ring of v no longer than 4 tau has no order to follow."""
    segments = edges(v)
    lengths = [math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in segments]
    starts = [sum(lengths[:k]) for k in range(len(lengths))]
    around = sum(lengths)
    positions = []
    for p in u:
        near = [(d, starts[k] + t * lengths[k])
                for k, (a, b) in enumerate(segments) for d, t in [project(p, a, b)] if d <= tau]
        if not near:
            return False
        positions.append(near)
    if around <= 4 * tau:
        return True

    def step(a, b):
        s = (b - a) % around
        return s - around if s > around - 2 * tau else s

    first = here = min(positions[0])[1]
    walked = 0.0
    for near in positions[1:]:
        _, there = min((step(here, s), s) for _, s in near)
        walked, here = walked + step(here, there), there
    return round((walked + step(here, first)) / around) == 1


def orientation(o, a, b):
    """The exact sign of the cross product (a - o) x (b - o): from binary64 when it clears that evaluation's error
    bound (with room for underflow), else in integers over the common power-of-two denominator."""
    left, right = (a[0] - o[0]) * (b[1] - o[1]), (a[1] - o[1]) * (b[0] - o[0])
    cross, bound = left - right, 4 * sys.float_info.epsilon * (abs(left) + abs(right)) + math.ldexp(1, -1060)
    if math.isfinite(cross) and math.isfinite(bound) and abs(cross) > bound:
        return 1 if cross > 0 else -1
    ratios = [v.as_integer_ratio() for p in (o, a, b) for v in p]
    common = max(d for _, d in ratios)
    ox, oy, ax, ay, bx, by = [n * (common // d) for n, d in ratios]
    cross = (ax - ox) * (by - oy) - (ay - oy) * (bx - ox)
    return (cross > 0) - (cross < 0)


def in_box(a, b, p):
    return min(a[0], b[0]) <= p[0] <= max(a[0], b[0]) and min(a[1], b[1]) <= p[1] <= max(a[1], b[1])


def meet(a, b, c, d):
    """How closed segments ab and cd meet, exactly: (whether they cross at a point inside both, the endpoints of either
    that lie on the other)."""
    o1, o2, o3, o4 = orientation(a, b, c), orientation(a, b, d), orientation(c, d, a), orientation(c, d, b)
    ends = [q for q, o, e, f in ((c, o1, a, b), (d, o2, a, b), (a, o3, c, d), (b, o4, c, d))
            if o == 0 and in_box(e, f, q)]
    return o1 * o2 < 0 and o3 * o4 < 0, ends


def along(o, p, q):
    """Whether the rays from o through p and through q point the same way, exactly."""
    return orientation(o, p, q) == 0 and all(
        (p[i] > o[i]) == (q[i] > o[i]) and (p[i] < o[i]) == (q[i] < o[i]) for i in (0, 1))


def within(o, u, v, w):
    """Whether the ray from o through w lies strictly inside the angle of at most half a turn between the rays through
    u and v (counterclockwise from u when they are opposite); w is on neither, and u and v do not point the same way."""
    if orientation(o, u, v) < 0:
        u, v = v, u
    return orientation(o, u, w) > 0 and orientation(o, w, v) > 0


def rays(ring, k, p):
    """The far ends of the two rays an open ring has at p, a point of its edge k: its neighbors where p is a vertex,
    else the edge's ends."""
    m = len(ring)
    if p == ring[k]:
        return ring[k - 1], ring[(k + 1) % m]
    if p == ring[(k + 1) % m]:
        return ring[k], ring[(k + 2) % m]
    return ring[k], ring[(k + 1) % m]


def crossing(o, u, v, w, x):
    """Whether two rings, one with rays from o through u and v and the other through w and x, share a segment or cross
    at o: two of the rays point the same way, or w and x lie on different sides of the first ring's rays."""
    if along(o, u, v) or along(o, w, x) or any(along(o, p, q) for p in (u, v) for q in (w, x)):
        return True
    return within(o, u, v, w) != within(o, u, v, x)


def tangled(polygons):
    """Whether the open rings of polygons (lists of rings) meet where a valid polygonal result's cannot, decided
    exactly: a ring has fewer than three distinct vertices, two consecutive edges of it fold back over each other, or
    two other edges of it share a point; two rings share a segment or cross, at a point inside an edge of each or at a
    vertex, where the rays of one lie on both sides of the other's; or the touch points of one polygon's rings join
    them in a cycle (two rings touching twice, or a chain of touches back to its first ring), which disconnects its
    interior. Other touches pass. Repeated consecutive vertices are skipped."""
    rings = [[p for k, p in enumerate(ring) if p != ring[k - 1]] or ring[:1]
             for polygon in polygons for ring in polygon]
    owner = [n for n, polygon in enumerate(polygons) for _ in polygon]
    if any(len(ring) < 3 for ring in rings):
        return True
    contacts = set()
    found = sorted(((min(a[0], b[0]), r, k, a, b)
                    for r, ring in enumerate(rings) for k, (a, b) in enumerate(edges(ring))), key=lambda e: e[0])
    for i, (_, r, k, a, b) in enumerate(found):
        right, low, high = max(a[0], b[0]), min(a[1], b[1]), max(a[1], b[1])
        for x0, s, j, c, d in itertools.islice(found, i + 1, None):
            if x0 > right:
                break
            if max(c[1], d[1]) < low or min(c[1], d[1]) > high:
                continue
            m = len(rings[r])
            if r == s and (j - k) % m in (1, m - 1):
                if along(*((b, a, d) if (j - k) % m == 1 else (a, b, c))):
                    return True
            else:
                proper, ends = meet(a, b, c, d)
                if proper or (ends and (r == s or any(
                        crossing(q, *rays(rings[r], k, q), *rays(rings[s], j, q)) for q in ends))):
                    return True
                if owner[r] == owner[s]:
                    contacts.update((n, (owner[r], q)) for q in ends for n in (r, s))
    parent = {}
    def root(node):
        while parent.setdefault(node, node) != node:
            node = parent[node]
        return node
    for ring, q in contacts:
        top, other = root(ring), root(q)
        if top == other:
            return True
        parent[top] = other
    return False


def inside(p, ring):
    """Whether p, on no edge of the open ring, lies inside it, exactly: the parity of the ring's crossings of the ray
    from p toward +x."""
    return sum((a[1] > p[1]) != (b[1] > p[1]) and (orientation(a, b, p) > 0) == (b[1] > a[1])
               for a, b in edges(ring)) % 2 == 1


def off(ring, other):
    """A vertex of ring on no edge of other, or None."""
    return next((p for p in ring if not any(orientation(a, b, p) == 0 and in_box(a, b, p) for a, b in edges(other))),
                None)


def misplaced(polygons):
    """Whether a hole of polygons (lists of open rings, shell first) that are not tangled lies outside its shell or
    inside another hole of its polygon, decided exactly. Two rings of such a polygon share at most one point and do
    not cross, so one has a vertex off the other and lies on that vertex's side of it."""
    for shell, *holes in filter(None, polygons):
        for hole in holes:
            p = off(hole, shell)
            if p is None or not inside(p, shell):
                return True
            for other in holes:
                if other is not hole and ((q := off(hole, other)) is None or inside(q, other)):
                    return True
    return False


def shoelace(ring):
    """(signed area, perimeter, rounding bound) of an open ring."""
    if not ring:
        return 0.0, 0.0, 0.0
    o = ring[0]
    area = perimeter = magnitude = 0.0
    for a, b in edges(ring):
        first, second = (a[0] - o[0]) * (b[1] - o[1]), (b[0] - o[0]) * (a[1] - o[1])
        area += first - second
        magnitude += abs(first) + abs(second)
        perimeter += math.hypot(b[0] - a[0], b[1] - a[1])
    return area / 2, perimeter, 8 * len(ring) * sys.float_info.epsilon * magnitude


def ring_within(actual, expected, tau, counts_free):
    a, e = list(map(point, actual)), list(map(point, expected))
    if not a or not e or not all(math.isfinite(v) for p in a + e for v in p):
        return False
    if not counts_free and len(a) != len(e):
        return False
    if (shoelace(a)[0] > 0) != (shoelace(e)[0] > 0):
        return False
    return follows(a, e, tau) and follows(e, a, tau)


def matching(actual, expected, equal, ordered=False):
    if len(actual) != len(expected):
        return False
    if ordered:
        return all(equal(a, e, i) for i, (a, e) in enumerate(zip(actual, expected)))
    edges = [[j for j, e in enumerate(expected) if equal(a, e, j)] for a in actual]
    owners = {}
    def assign(i, visited):
        for j in edges[i]:
            if j not in visited:
                visited.add(j)
                if j not in owners or assign(owners[j], visited):
                    owners[j] = i
                    return True
        return False
    return all(assign(i, set()) for i in range(len(actual)))


def polygons(tree):
    return [tree] if tree[0] == 3 else tree[3]


def polygon_within(actual, expected, tau, counts_free):
    if actual[:3] != expected[:3] or len(actual[3]) != len(expected[3]):
        return False
    if not expected[3]:
        return True
    return ring_within(actual[3][0], expected[3][0], tau, counts_free) and matching(
        actual[3][1:], expected[3][1:], lambda a, e, _: ring_within(a, e, tau, counts_free))


def area(tree):
    """(area, perimeter, rounding) of a polygonal tree."""
    total = perimeter = rounding = 0.0
    for polygon in polygons(tree):
        for k, ring in enumerate(polygon[3]):
            a, p, r = shoelace(list(map(point, ring)))
            total += abs(a) if k == 0 else -abs(a)
            perimeter, rounding = perimeter + p, rounding + r
    return total, perimeter, rounding


def buffer_within(actual, expected, source, distance):
    if actual == expected:
        return True
    if actual is None or expected is None or actual[:3] != expected[:3] or actual[0] not in (3, 6):
        return False
    s = scale(source)
    tau = math.ldexp(max(s, abs(distance)), -46)
    counts_free = distance != 0 and 1e-4 * abs(distance) < math.ldexp(s, -40)
    if not matching(polygons(actual), polygons(expected),
                    lambda a, e, _: polygon_within(a, e, tau, counts_free)):
        return False
    rings = [[list(map(point, ring)) for ring in polygon[3]] for polygon in polygons(actual)]
    if tangled(rings) or misplaced(rings):
        return False
    if not counts_free:
        return True
    (got, _, got_rounding), (want, perimeter, want_rounding) = area(actual), area(expected)
    return abs(got - want) <= tau * perimeter + got_rounding + want_rounding


def area_within(actual, expected, source, distance):
    if actual == expected:
        return True
    try:
        a, e = float(actual), float(expected)
    except ValueError:
        return False
    if source is None or not math.isfinite(a) or not math.isfinite(e):
        return False
    tau = math.ldexp(max(scale(source), abs(distance)), -46)
    perimeter = 2 * length(source) + 2 * math.pi * abs(distance) * len(coordinates(source))
    return abs(a - e) <= tau * perimeter + math.ldexp(max(abs(a), abs(e)), -40)


def relative_within(actual, expected, tolerance):
    if actual == expected:
        return True
    try:
        a, e = float(actual), float(expected)
    except ValueError:
        return False
    return math.isfinite(a) and math.isfinite(e) and abs(a - e) <= tolerance * max(abs(a), abs(e))


CENTROID_RELATIVE = 1e-13
CENTROID_REFERENCE_CAP = 5e-11


def centroid_tolerance(source, envelope=False):
    """Return the absolute centroid tolerance including the SQL rounding bound.

    Count closing vertices and omit EMPTY members. For `envelope`, count
    the box's 1, 2 or 5 vertices. Return None if the finite vertex set is
    empty, the rounding cap is exceeded or the tolerance is nonfinite.
    """
    points = [p for p in coordinates(source) if all(math.isfinite(v) for v in p)]
    if not points:
        return None
    floor = max(1.0, scale(source))
    k = 1.0
    if envelope:
        wide, tall = len({x for x, _ in points}) > 1, len({y for _, y in points}) > 1
        n = 5 if wide and tall else 2 if wide or tall else 1
    else:
        rings = [ring for polygon in polygons(source) for ring in polygon[3]] if source[0] in (3, 6) else []
        n = len(points) + len(rings)
        total = absolute = 0.0
        for polygon in polygons(source) if rings else []:
            for index, ring in enumerate(polygon[3]):
                a = abs(shoelace([(x / floor, y / floor) for x, y in map(point, ring)])[0])
                total += a if index == 0 else -a
                absolute += a
        if total != 0.0:
            k = absolute / abs(total)
    rounding = (n - 1) * 2.0 ** -53
    if rounding > CENTROID_REFERENCE_CAP:
        return None
    tolerance = (CENTROID_RELATIVE + rounding) * floor * k
    return tolerance if math.isfinite(tolerance) else None


def self_crossing(source):
    """Whether a ring of nonzero area of the polygonal input row `source` is not simple, decided exactly: CENTROID's
    divergence, a centroid computed but not held to the tolerance."""
    if source is None or source[0] not in (3, 6):
        return False
    rings = [list(map(point, ring)) for polygon in polygons(source) for ring in polygon[3]]
    return any(sum(Fraction(a[0]) * Fraction(b[1]) - Fraction(b[0]) * Fraction(a[1]) for a, b in edges(ring))
               and tangled([[ring]]) for ring in rings)


def centroid_cell(cell):
    """(header, ordinates) of a centroid cell: a Point's EWKB hex, or a float8 ordinate's text; None otherwise. The hex
    is tried first: an all-digit hex string is also a decimal float's text."""
    try:
        tree = geometry(cell)
    except (ValueError, struct.error):
        tree = None
    if tree is not None and tree[0] == 1:
        return tuple(tree[:3]), point(tree[3])
    try:
        return (), (float(cell),)
    except ValueError:  # fail-open-ok: centroid_within reads None as a mismatch
        return None


def centroid_within(actual, expected, source, envelope=False):
    """Compare captured centroid cells, with Point headers exact.

    Matching NaNs compare equal. With envelope=False, a non-simple ring of
    nonzero area permits any pair of finite ordinates.
    """
    if actual == expected:
        return True
    a, e = centroid_cell(actual), centroid_cell(expected)
    if a is None or e is None or a[0] != e[0] or len(a[1]) != len(e[1]):
        return False
    if all(math.isnan(x) and math.isnan(y) for x, y in zip(a[1], e[1])):
        return True
    if not envelope and self_crossing(source):
        return all(math.isfinite(x) and math.isfinite(y) for x, y in zip(a[1], e[1]))
    tolerance = centroid_tolerance(source, envelope)
    return tolerance is not None and all(
        (math.isnan(x) and math.isnan(y)) or (math.isfinite(x) and math.isfinite(y) and abs(x - y) <= tolerance)
        for x, y in zip(a[1], e[1]))


def compare_batches(batches, inputs):
    """`inputs(table, column)`: the table's {id text: input geometry tree}."""
    if not isinstance(batches, list) or not batches:
        raise ValueError("expected nonempty row batches")
    result = []
    for batch in batches:
        distances, areas, ordered = batch["distances"], batch["areas"], batch["ordered"]
        facts = list(zip(distances, areas)) if isinstance(distances, list) and isinstance(areas, list) \
            and len(distances) == len(areas) else []
        centroids = batch.get("centroids", [])
        if not isinstance(centroids, list) or not all(
                type(c) is int and 0 <= c < len(facts) and facts[c] == (None, None) for c in centroids):
            raise ValueError("invalid centroid columns")
        if not facts or type(ordered) is not bool \
                or not (centroids or any(d is not None or r is not None for d, r in facts)) \
                or not all((d is None or r is None) and all(
                    v is None or (isinstance(v, (int, float)) and math.isfinite(v)) for v in (d, r))
                    for d, r in facts):
            raise ValueError("invalid Buffer column facts")
        overrides = batch.get("centroid_sources", {})
        if not isinstance(overrides, dict) or not all(
                key.isdigit() and int(key) in centroids and isinstance(value, str) for key, value in overrides.items()):
            raise ValueError("invalid centroid sources")
        relative = batch.get("relative", [None] * len(facts))
        if not isinstance(relative, list) or len(relative) != len(facts) or not all(
                t is None or (type(t) is float and math.isfinite(t) and t > 0 and facts[c] == (None, None)
                              and c not in centroids)
                for c, t in enumerate(relative)):
            raise ValueError("invalid relative tolerances")
        literals = {int(key): geometry(value) for key, value in overrides.items() if value != "envelope"}
        boxes = {int(key) for key, value in overrides.items() if value == "envelope"}
        sources = {str(i): geometry(r"\N" if hex_ is None else hex_) for i, hex_ in batch["sources"].items()} \
            if "sources" in batch else inputs(batch["table"], batch["column"])
        sides = []
        for rows in (batch["actual"], batch["expected"]):
            side = []
            for row in rows:
                if len(row) != len(facts) or not all(isinstance(c, str) for c in row) \
                        or row[0] not in sources:
                    raise ValueError("invalid row or absent input provenance")
                side.append([c if d is None else geometry(c) for c, d in zip(row, distances)])
            sides.append(side)
        def equal(a, e, _):
            return a[0] == e[0] and all(
                buffer_within(x, y, sources[a[0]], d) if d is not None
                else area_within(x, y, sources[a[0]], r) if r is not None
                else centroid_within(x, y, literals.get(c, sources[a[0]]), c in boxes) if c in centroids
                else relative_within(x, y, relative[c]) if relative[c] is not None
                else x == y
                for c, (x, y, (d, r)) in enumerate(zip(a, e, facts)))
        result.append(matching(sides[0], sides[1], equal, ordered))
    return result


if __name__ == "__main__":
    import pyarrow.parquet as pq
    request = json.load(sys.stdin)
    root = Path(request["root"])
    tables = {}
    def inputs(table, column):
        if (table, column) not in tables:
            rows = pq.read_table(root / f"{table}.parquet", columns=["id", column]).to_pylist()
            tables[table, column] = {str(row["id"]): geometry(r"\N" if row[column] is None else row[column].hex())
                                     for row in rows}
        return tables[table, column]
    json.dump(compare_batches(request["batches"], inputs), sys.stdout)
