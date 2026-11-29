# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-only exact real roots of two bilinear polynomials on a rational rectangle.

Fraction arithmetic and quadratic fields are oracle infrastructure, never a
production implementation or a host fallback. No expected root enters search.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from math import isqrt

def rat(x):
    if isinstance(x, F):
        return x
    if isinstance(x, (int, str)):
        return F(x)
    return F(float(x))

def sign(x):
    return (x > 0) - (x < 0)

@dataclass(frozen=True, eq=False)
class Q:
    """Real a + b*sqrt(d); arithmetic requires a common quadratic field.

    Equality also accepts equivalent representations in different fields.
    Ordering is used only within one field or against rational bounds.
    """
    a: F = F(0)
    b: F = F(0)
    d: F = F(0)

    def __post_init__(self):
        a, b, d = map(rat, (self.a, self.b, self.d))
        if d < 0:
            raise ValueError('negative radicand')
        if b and d:
            n, z = (isqrt(d.numerator), isqrt(d.denominator))
            if n * n == d.numerator and z * z == d.denominator:
                a, b, d = (a + b * F(n, z), F(0), F(0))
        else:
            b, d = (F(0), F(0))
        object.__setattr__(self, 'a', a)
        object.__setattr__(self, 'b', b)
        object.__setattr__(self, 'd', d)

    def _pair(self, other):
        other = other if isinstance(other, Q) else Q(rat(other))
        if self.b and other.b and self.d != other.d:
            raise ValueError('different quadratic fields in arithmetic')
        return (other, self.d if self.b else other.d)

    def __add__(self, other):
        o, d = self._pair(other)
        return Q(self.a + o.a, self.b + o.b, d)
    __radd__ = __add__

    def __neg__(self):
        return Q(-self.a, -self.b, self.d)

    def __sub__(self, other):
        return self + -as_q(other)

    def __rsub__(self, other):
        return as_q(other) + -self

    def __mul__(self, other):
        o, d = self._pair(other)
        return Q(self.a * o.a + self.b * o.b * d, self.a * o.b + self.b * o.a, d)
    __rmul__ = __mul__

    def __truediv__(self, other):
        o, d = self._pair(other)
        n = o.a * o.a - o.b * o.b * d
        if n == 0:
            raise ValueError('zero exact denominator')
        return Q((self.a * o.a - self.b * o.b * d) / n, (self.b * o.a - self.a * o.b) / n, d)

    def __rtruediv__(self, other):
        return as_q(other) / self

    def sgn(self):
        if not self.b:
            return sign(self.a)
        if not self.a:
            return sign(self.b)
        if sign(self.a) == sign(self.b):
            return sign(self.a)
        return sign(self.a) * sign(self.a * self.a - self.b * self.b * self.d)

    def __eq__(self, other):
        o = as_q(other)
        if not self.b or not o.b or self.d == o.d:
            return (self - o).sgn() == 0
        x = self.a - o.a
        if x == 0:
            return sign(self.b) == sign(o.b) and self.b * self.b * self.d == o.b * o.b * o.d
        left = Q(x, self.b, self.d)
        # Squaring across fields requires retaining the unsquared sign.
        square_difference = Q(x * x + self.b * self.b * self.d - o.b * o.b * o.d, 2 * x * self.b, self.d)
        return square_difference.sgn() == 0 and left.sgn() == sign(o.b)

    def __lt__(self, other):
        return (self - as_q(other)).sgn() < 0

    def __le__(self, other):
        return (self - as_q(other)).sgn() <= 0

    def __gt__(self, other):
        return (self - as_q(other)).sgn() > 0

    def __ge__(self, other):
        return (self - as_q(other)).sgn() >= 0

    def json(self):
        return {'a': str(self.a), 'b': str(self.b), 'sqrt': str(self.d)}

def as_q(x):
    return x if isinstance(x, Q) else Q(rat(x))

def cross(a, b):
    return a[0] * b[1] - a[1] * b[0]

def sub(a, b):
    return tuple((x - y for x, y in zip(a, b)))

def coefficients(nodes):
    a, b, c, d = [tuple(map(rat, p)) for p in nodes]
    return (a, sub(b, a), sub(c, a), sub(sub(d, b), sub(c, a)))

def evaluate(co, u, v):
    a, b, c, d = co
    return tuple((a[k] + b[k] * u + c[k] * v + d[k] * u * v for k in range(2)))

def polys(co, target):
    a, b, c, d = co
    t = sub(target, a)
    return ((-cross(b, d), cross(t, d) - cross(b, c), cross(t, c)), (-cross(c, d), cross(t, d) - cross(c, b), cross(t, b)))

def quadratic(poly):
    a, b, c = poly
    if a == 0:
        return [] if b == 0 else [Q(-c / b)]
    disc = b * b - 4 * a * c
    if disc < 0:
        return []
    roots = [Q(-b / (2 * a), F(s, 1) / (2 * a), disc) for s in [-1, 1]]
    return roots[:1] if roots[0] == roots[1] else roots

def point_equal(p, q):
    return len(p) == len(q) == 2 and all(x == y for x, y in zip(p, q))

def point_in(p, rect):
    l, h, b, t = rect
    return l <= p[0] <= h and b <= p[1] <= t

def unique(points):
    out = []
    for p in points:
        if not any((point_equal(p, q) for q in out)):
            out.append(p)
    return out

def same_points(a, b):
    return (len(a) == len(b) == len(unique(a)) == len(unique(b))
            and all(any(point_equal(p, q) for q in b) for p in a))

def result(points=(), continua=(), audit=None):
    curves = list(continua)

    def covered(p, c):
        if not point_in(p, c['domain']):
            return False
        if any((point_equal(p, q) for q in c.get('excluded_points', []))):
            return False
        if c['type'] == 'rectangle':
            return True
        a, b, e, d = c['coefficients']
        return a + b * p[0] + e * p[1] + d * p[0] * p[1] == 0
    finite = [p for p in unique(points) if not any((covered(p, c) for c in curves))]
    return {'kind': 'continuum' if curves else 'finite' if finite else 'absent', 'points': finite, 'continua': curves, 'audit': audit or {}}

def line_system(base, direction, low, high, fixed, axis):
    hit = next((k for k in range(2) if direction[k] != 0), None)
    if hit is None:
        if any(base):
            return result()
        if low == high:
            p = (fixed, as_q(low)) if axis == 0 else (as_q(low), fixed)
            return result([p])
        rect = (fixed, fixed, as_q(low), as_q(high)) if axis == 0 else (as_q(low), as_q(high), fixed, fixed)
        return result(continua=[{'type': 'rectangle', 'domain': rect}])
    z = -base[hit] / direction[hit]
    if not low <= z <= high or any((base[k] + direction[k] * z != 0 for k in range(2))):
        return result()
    return result([(fixed, z) if axis == 0 else (z, fixed)])

def scalar_zero(g, rect):
    """Classify a scalar bilinear zero set by its corner signs and zero edges."""
    l, h, b, t = rect
    a, x, y, z = g
    if not y and (not z):
        if not x:
            return result(continua=[{'type': 'rectangle', 'domain': rect}]) if a == 0 else result()
        u = -a / x
        return result(continua=[{'type': 'rectangle', 'domain': (u, u, b, t)}]) if l <= u <= h else result()
    if not x and (not z):
        v = -a / y
        return result(continua=[{'type': 'rectangle', 'domain': (l, h, v, v)}]) if b <= v <= t else result()
    corners = [(l, b), (h, b), (l, t), (h, t)]
    values = [a + x * u + y * v + z * u * v for u, v in corners]
    mn, mx = (min(values), max(values))
    if mn > 0 or mx < 0:
        return result()
    zero = [i for i, v in enumerate(values) if v == 0]
    edge_zero = any((i in zero and j in zero for i, j in [(0, 1), (0, 2), (1, 3), (2, 3)]))
    if mn < 0 < mx or edge_zero:
        if mn == mx == 0:
            return result(continua=[{'type': 'rectangle', 'domain': rect}])
        pivot = next((c for c in g if c))
        neighbors = {0: (1, 2), 1: (0, 3), 2: (0, 3), 3: (1, 2)}
        isolated = [tuple(map(as_q, corners[i])) for i in zero if values[neighbors[i][0]] * values[neighbors[i][1]] > 0]
        curve = {'type': 'scalar_curve', 'coefficients': tuple((c / pivot for c in g)), 'domain': rect}
        if isolated:
            curve['excluded_points'] = isolated
        return result(isolated, [curve])
    return result([tuple(map(as_q, corners[i])) for i in zero])

def solve_cell(nodes, target, rectangle=(F(0), F(1), F(0), F(1))):
    """Discover the complete closed-domain inverse set from four finite nodes.

    Node order is 00, 10, 01, 11. Rational coefficients produce rational or
    real quadratic isolated points. Continua retain restricted implicit curves
    or rectangles, with isolated corner exclusions. Empty rectangles are absent.
    """
    rect = tuple(map(rat, rectangle))
    l, h, b, t = rect
    if l > h or b > t:
        return result(audit={'empty_rectangle': True})
    co = coefficients(nodes)
    a, B, C, D = co
    target = tuple(map(rat, target))
    base = sub(a, target)
    if l == h:
        out = line_system(tuple((base[k] + B[k] * l for k in range(2))), tuple((C[k] + D[k] * l for k in range(2))), b, t, Q(l), 0)
        out['audit']['restricted_axis'] = 'u'
        return out
    if b == t:
        out = line_system(tuple((base[k] + C[k] * b for k in range(2))), tuple((B[k] + D[k] * b for k in range(2))), l, h, Q(b), 1)
        out['audit']['restricted_axis'] = 'v'
        return out
    pu, pv = polys(co, target)
    paths = []
    points = []
    curves = []
    for axis, poly in enumerate([pu, pv]):
        roots = quadratic(poly) if any(poly) else []
        local = []
        segments = []
        for z in roots:
            low, high = (l, h) if axis == 0 else (b, t)
            if not low <= z <= high:
                continue
            v1, v2 = (B, C) if axis == 0 else (C, B)
            numerator = tuple((target[k] - a[k] - v1[k] * z for k in range(2)))
            denominator = tuple((v2[k] + D[k] * z for k in range(2)))
            pivot = next((k for k in range(2) if denominator[k] != 0), None)
            if pivot is None:
                if all((n == 0 for n in numerator)):
                    rr = (z, z, Q(b), Q(t)) if axis == 0 else (Q(l), Q(h), z, z)
                    segments.append({'type': 'rectangle', 'domain': rr})
                continue
            recovered = numerator[pivot] / denominator[pivot]
            p = (z, recovered) if axis == 0 else (recovered, z)
            if point_in(p, rect) and all((x == y for x, y in zip(evaluate(co, *p), target))):
                local.append(p)
        points += local
        curves += segments
        paths.append({'polynomial': poly, 'algebraic_roots': roots, 'points': local, 'continua': segments})
    if not any(pu) and (not any(pv)):
        # Both zero eliminants force all coefficient vectors to be collinear.
        vectors = [base, B, C, D]
        if not all((cross(x, y) == 0 for x in vectors for y in vectors)):
            raise ValueError('both-zero resultant rank proof')
        rows = [tuple((v[k] for v in vectors)) for k in range(2)]
        g = next((r for r in rows if any(r)), (F(0),) * 4)
        out = scalar_zero(g, rect)
    else:
        if any(pu) and any(pv) and (not curves):
            if not same_points(paths[0]['points'], paths[1]['points']):
                raise ValueError('elimination paths disagree')
        out = result(points, curves)
    for p in out['points']:
        if not (point_in(p, rect) and all((x == y for x, y in zip(evaluate(co, *p), target)))):
            raise ValueError('enumerated point invalid')
    out['audit'] = {'paths': paths, 'both_zero': not any(pu) and (not any(pv))}
    return out

def clipped_axis(i, n, center, offset, step, extent, band):
    if step == 0:
        raise ValueError('zero source step')
    l = F(-1, 2) if band and center and (i == 0) else F(0)
    h = (F(3, 2) if center else F(2)) if band and i == n - 2 else F(1)
    endpoints = [(edge - offset) / step - i - (F(1, 2) if center else 0) for edge in [F(0), F(extent)]]
    return (max(l, min(endpoints)), min(h, max(endpoints)))

def solve_grid(x, y, target, shape, offset=(0, 0), step=(1, 1), center=False, invalid=(), band=True):
    """Union complete-cell inverses in physical source pixel-corner units.

    Invalid node indexes remove incident cells. Extend only boundary cells,
    then clip to closed [0,W] x [0,H]; signed nonzero steps are supported.
    Exact equality deduplicates shared edges. Imagery sampling is separate.
    """
    ny, nx = (len(x), len(x[0]))
    points = []
    curves = []
    cells = []
    if not (ny >= 2 and nx >= 2 and (len(y) == ny) and all((len(r) == nx for r in x + y))):
        raise ValueError('invalid exact oracle input')
    invalid = set(map(tuple, invalid))
    for j in range(ny - 1):
        for i in range(nx - 1):
            if any((p in invalid for p in [(i, j), (i + 1, j), (i, j + 1), (i + 1, j + 1)])):
                continue
            ur = clipped_axis(i, nx, center, rat(offset[0]), rat(step[0]), shape[0], band)
            vr = clipped_axis(j, ny, center, rat(offset[1]), rat(step[1]), shape[1], band)
            if ur[0] > ur[1] or vr[0] > vr[1]:
                continue
            nodes = [(x[jj][ii], y[jj][ii]) for ii, jj in [(i, j), (i + 1, j), (i, j + 1), (i + 1, j + 1)]]
            sol = solve_cell(nodes, target, (*ur, *vr))
            c = F(1, 2) if center else F(0)

            def source(p):
                return tuple((rat(offset[k]) + rat(step[k]) * (ij + c + p[k]) for k, ij in enumerate([i, j])))
            points.extend((source(p) for p in sol['points']))
            for curve in sol['continua']:
                l, h, b, t = curve['domain']
                p0, p1 = (source((l, b)), source((h, t)))
                transformed = {'type': curve['type'], 'domain': (min(p0[0], p1[0]), max(p0[0], p1[0]), min(p0[1], p1[1]), max(p0[1], p1[1]))}
                if curve['type'] == 'scalar_curve':
                    a0, a1, a2, a3 = curve['coefficients']
                    alpha, gamma = (1 / rat(step[0]), 1 / rat(step[1]))
                    beta = -rat(offset[0]) / rat(step[0]) - i - c
                    delta = -rat(offset[1]) / rat(step[1]) - j - c
                    transformed['coefficients'] = (a0 + a1 * beta + a2 * delta + a3 * beta * delta, a1 * alpha + a3 * alpha * delta, a2 * gamma + a3 * beta * gamma, a3 * alpha * gamma)
                if curve.get('excluded_points'):
                    transformed['excluded_points'] = [source(p) for p in curve['excluded_points']]
                curves.append(transformed)
            cells.append({'index': (i, j), 'domain': (*ur, *vr), 'solution': sol})
    out = result(points, curves)
    out['audit'] = {'cells': cells}
    return out

def separable(xaxis, yaxis, target, shape, offset=(0, 0), step=(1, 1), center=False, invalid=(), band=True):
    hits = []
    for k, axis in enumerate([xaxis, yaxis]):
        rr = []
        for i, (a, b) in enumerate(zip(axis, axis[1:])):
            l, h = clipped_axis(i, len(axis), center, rat(offset[k]), rat(step[k]), shape[k], band)
            if l > h:
                continue
            a, b, q = (rat(a), rat(b), rat(target[k]))
            if a == b:
                if a == q:
                    rr.append((i, l, h))
            else:
                z = (q - a) / (b - a)
                if l <= z <= h:
                    rr.append((i, z, z))
        hits.append(rr)
    points = []
    curves = []
    invalid = set(map(tuple, invalid))
    c = F(1, 2) if center else 0
    for i, l, h in hits[0]:
        for j, b, t in hits[1]:
            if any((p in invalid for p in [(i, j), (i + 1, j), (i, j + 1), (i + 1, j + 1)])):
                continue
            ss = sorted((rat(offset[0]) + rat(step[0]) * (i + c + u) for u in [l, h]))
            tt = sorted((rat(offset[1]) + rat(step[1]) * (j + c + v) for v in [b, t]))
            if l == h and b == t:
                points.append(tuple(map(as_q, [ss[0], tt[0]])))
            else:
                curves.append({'type': 'rectangle', 'domain': (*ss, *tt)})
    return result(points, curves, audit={'axis_hits': hits})

def encode(x):
    if isinstance(x, Q):
        return x.json()
    if isinstance(x, F):
        return {'fraction': str(x)}
    if isinstance(x, dict):
        return {k: encode(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [encode(v) for v in x]
    return x
