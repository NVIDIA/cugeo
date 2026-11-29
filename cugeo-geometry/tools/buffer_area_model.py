#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent model of the area of a LineString's round buffer.

`line_buffer(points, distance, quad_segs)` returns `(area, boundary)` for the round buffer
(round joins and caps) of the line through `points` (at least two distinct points, finite,
distance > 0), as GEOS's offset curve builder defines that region: the union of each
segment's strip of half-width `distance`, a fillet wedge at every outside turn and
reversal, and a half-disc cap at each end. A fillet runs clockwise from the left offset
of one segment to that of the next, with points every `total / n` of its angle, where n
is its angle over the quantum pi / (2 quad_segs), rounded half up, and none when n < 1;
a turn whose offsets lie within distance / 1000 of each other is a triangle. GEOS
simplifies the input line first (removing collinear and shallow concave vertices within
distance / 100); the model does not.

The pieces' vertices are binary64 values computed from the input as given (move a line
far from the origin back to it first: the region is the same, moved). `area` is the
exact area (a Fraction) of the union of those convex pieces: vertical slabs between every
vertex abscissa and every abscissa where two pieces' edges cross, each slab's union
length taken at its middle, where it is linear. `boundary` is the sum of the pieces'
perimeters, which bounds the length of the union's boundary.
"""

from __future__ import annotations

import math
from fractions import Fraction

# An outside turn whose two offsets lie closer than this times the distance joins them by
# a chord, as the reference does, not by a fillet.
SEPARATION = 1.0e-3


def _distinct(points):
    out = []
    for p in points:
        if not out or p != out[-1]:
            out.append(p)
    return out


def _left(a, b, d):
    """The left offset of segment a -> b at distance d: its two points."""
    length = math.hypot(b[0] - a[0], b[1] - a[1])
    ux, uy = (b[0] - a[0]) / length, (b[1] - a[1]) / length
    return (a[0] - uy * d, a[1] + ux * d), (b[0] - uy * d, b[1] + ux * d)


def _cross(a, b, c):
    """The exact sign of (b - a) x (c - a)."""
    ax, ay, bx, by, cx, cy = map(Fraction, (*a, *b, *c))
    value = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
    return (value > 0) - (value < 0)


def _fillet(center, p0, p1, d, quantum):
    """The clockwise fillet's points from p0 to p1 around `center`, both ends included."""
    start = math.atan2(p0[1] - center[1], p0[0] - center[0])
    end = math.atan2(p1[1] - center[1], p1[0] - center[0])
    if start <= end:
        start += 2.0 * math.pi
    total = abs(start - end)
    count = int(total / quantum + 0.5)
    points = [p0]
    if count >= 1:
        step = total / count
        points += [(center[0] + d * math.cos(start - i * step), center[1] + d * math.sin(start - i * step))
                   for i in range(1, count)]
    return points + [p1]


def _side(points, d, quantum):
    """The wedges on the left of `points`: at clockwise turns and at reversals, and the end cap."""
    wedges = []
    for a, b, c in zip(points, points[1:], points[2:]):
        o0, o1 = _left(a, b, d)[1], _left(b, c, d)[0]
        turn = _cross(a, b, c)
        reversal = turn == 0 and (b[0] - a[0]) * (c[0] - b[0]) + (b[1] - a[1]) * (c[1] - b[1]) < 0
        if turn < 0 and math.hypot(o1[0] - o0[0], o1[1] - o0[1]) < d * SEPARATION:
            wedges.append([b, o0, o1])
        elif turn < 0 or reversal:
            wedges.append([b] + _fillet(b, o0, o1, d, quantum))
    a, b = points[-2], points[-1]
    o_left = _left(a, b, d)[1]
    o_right = _left(b, a, d)[0]
    wedges.append([b] + _fillet(b, o_left, o_right, d, quantum))
    return wedges


def pieces(points, d, quad_segs):
    """The convex pieces whose union is the buffer."""
    points = _distinct([(float(x), float(y)) for x, y in points])
    if len(points) < 2 or not d > 0:
        raise ValueError("the model takes a line of two distinct points and a positive distance")
    quantum = math.pi / 2.0 / quad_segs
    strips = []
    for a, b in zip(points, points[1:]):
        (l0, l1), (r1, r0) = _left(a, b, d), _left(b, a, d)
        strips.append([l0, l1, r1, r0])
    return strips + _side(points, d, quantum) + _side(points[::-1], d, quantum)


def _y_at(edge, x):
    (x0, y0), (x1, y1) = edge
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


def _crossing_x(e, f):
    """The abscissa where segments e and f cross properly, or None."""
    (a, b), (c, d) = e, f
    def orient(p, q, r):
        value = (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
        return (value > 0) - (value < 0)
    if orient(a, b, c) * orient(a, b, d) >= 0 or orient(c, d, a) * orient(c, d, b) >= 0:
        return None
    t = ((c[0] - a[0]) * (d[1] - c[1]) - (c[1] - a[1]) * (d[0] - c[0])) / \
        ((b[0] - a[0]) * (d[1] - c[1]) - (b[1] - a[1]) * (d[0] - c[0]))
    return a[0] + t * (b[0] - a[0])


def union_area(polygons) -> Fraction:
    """The exact area of the union of convex polygons (vertex lists, any orientation)."""
    shapes = []
    for polygon in polygons:
        vertices = [(Fraction(x), Fraction(y)) for x, y in polygon]
        edges = [(p, q) for p, q in zip(vertices, vertices[1:] + vertices[:1]) if p[0] != q[0]]
        if edges:
            shapes.append((min(v[0] for v in vertices), max(v[0] for v in vertices), edges))
    events = {v[0] for _, _, edges in shapes for edge in edges for v in edge}
    boxed = sorted(((min(e[0][0], e[1][0]), max(e[0][0], e[1][0]), min(e[0][1], e[1][1]),
                     max(e[0][1], e[1][1]), k, e)
                    for k, (_, _, edges) in enumerate(shapes) for e in edges), key=lambda t: t[0])
    for i, (x0, x1, y0, y1, k, e) in enumerate(boxed):
        for u0, u1, v0, v1, m, f in boxed[i + 1:]:
            if u0 > x1:
                break
            if m == k or v0 > y1 or v1 < y0:
                continue
            x = _crossing_x(e, f)
            if x is not None:
                events.add(x)
    xs = sorted(events)
    shapes.sort(key=lambda s: s[0])
    area = Fraction(0)
    for left, right in zip(xs, xs[1:]):
        middle = (left + right) / 2
        spans = []
        for lo, hi, edges in shapes:
            if lo >= right:
                break
            if hi <= left:
                continue
            ys = [_y_at(edge, middle) for edge in edges
                  if min(edge[0][0], edge[1][0]) < middle < max(edge[0][0], edge[1][0])]
            if ys:
                spans.append((min(ys), max(ys)))
        spans.sort()
        length, top = Fraction(0), None
        for lo, hi in spans:
            if top is None or lo > top:
                length += hi - lo
                top = hi
            elif hi > top:
                length += hi - top
                top = hi
        area += (right - left) * length
    return area


def line_buffer(points, distance: float, quad_segs: int = 8) -> tuple[Fraction, float]:
    """The buffer's exact area over the model's pieces, and the pieces' total perimeter."""
    shapes = pieces(points, distance, quad_segs)
    boundary = sum(math.hypot(q[0] - p[0], q[1] - p[1])
                   for shape in shapes for p, q in zip(shape, shape[1:] + shape[:1]))
    return union_area(shapes), boundary
