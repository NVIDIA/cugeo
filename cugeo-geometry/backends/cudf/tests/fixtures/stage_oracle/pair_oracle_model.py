# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent of cuGeo: the pinned reference defines float8 errors, NULLIF,
ordering and Point metrics. Binary64 sqrt(dx*dx+dy*dy) underflows at 1e-200;
ST_Distance is NULL for EMPTY or distances not below FLT_MAX.
documented_point_distance separately models scaled underflow. Stored captures
validate both models."""
from __future__ import annotations

import math
from decimal import Decimal

FLT_MAX = 3.4028234663852886e38
DBL_MIN = 2.0 ** -1022
EMPTY = 'EMPTY'

class PgError(Exception):
    def __init__(self, sqlstate: str, message: str):
        super().__init__(f'{sqlstate}: {message}')
        self.sqlstate = sqlstate
        self.message = message

def overflow():
    return PgError('22003', 'value out of range: overflow')

def underflow():
    return PgError('22003', 'value out of range: underflow')

def f8(value):
    """numeric/int -> float8 (correctly rounded, as PostgreSQL's numeric_float8)."""
    return None if value is None else float(value)

def add(a, b):
    if a is None or b is None:
        return None
    r = a + b
    if math.isinf(r) and not math.isinf(a) and not math.isinf(b):
        raise overflow()
    return r

def sub(a, b):
    if a is None or b is None:
        return None
    r = a - b
    if math.isinf(r) and not math.isinf(a) and not math.isinf(b):
        raise overflow()
    return r

def div(a, b):
    if a is None or b is None:
        return None
    if b == 0.0:
        if math.isnan(a):
            return math.nan
        raise PgError('22012', 'division by zero')
    r = a / b
    if math.isinf(r) and not math.isinf(a):
        raise overflow()
    if r == 0.0 and a != 0.0 and not math.isinf(b):
        raise underflow()
    return r

def eq(a, b):
    """float8 `=`: NULL if either is NULL; NaN equals NaN; -0 equals 0."""
    if a is None or b is None:
        return None
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return a == b

def gt(a, b):
    """float8 `>` (NaN is greater than every other value)."""
    if a is None or b is None:
        return None
    if math.isnan(a):
        return not math.isnan(b)
    if math.isnan(b):
        return False
    return a > b

def nullif(a, b):
    return None if eq(a, b) is True else a


# Absolute uncertainties of the fixed pair-metric expressions used by the oracles.
# Budgets depend only on independent reference values and exact scalar operands.
def metric_error(reference):
    return 0.0 if reference is None or not math.isfinite(reference) or reference == 0 else \
        1e-14 * max(1.0, abs(reference))


def scaled_metric_error(reference, divisor):
    error = metric_error(reference)
    if not error:
        return 0.0
    error /= abs(divisor)
    return math.nextafter(error + 2 * math.ulp(abs(reference / divisor) + error), math.inf)


def ratio_error(numerator, denominator, error):
    if numerator is None or denominator is None or not error or not math.isfinite(numerator) or \
            not math.isfinite(denominator) or numerator == 0:
        return 0.0
    if abs(denominator) <= error:
        return math.inf
    reference = numerator / denominator
    propagated = abs(reference) * (error / (abs(denominator) - error))
    return math.nextafter(propagated + 2 * math.ulp(abs(reference) + propagated), math.inf)


def ratio_minimum_magnitude(numerator, denominator, error):
    """Outward magnitude floor for a fixed-numerator quotient with no upper bound."""
    if numerator is None or denominator is None or numerator == 0 or denominator == 0 or \
            not math.isfinite(numerator) or not math.isfinite(denominator) or error < abs(denominator):
        return 0.0
    upper = math.nextafter(abs(denominator) + error, math.inf)
    return math.nextafter(abs(numerator) / upper, 0.0)


def slack_error(reference, reported):
    error = metric_error(reference)
    if not error or reported is None:
        return 0.0
    error += 2 * math.ulp(abs(reference + 1.5) + error)
    return math.nextafter(error + 2 * math.ulp(abs((reference + 1.5) - reported) + error), math.inf)


def _is_point(p):
    return p is not None and p != EMPTY

def makeline_length(a, b):
    if a is None or b is None:
        return None
    if a == EMPTY or b == EMPTY:
        return 0.0
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    return math.sqrt(dx * dx + dy * dy)

def point_distance(a, b):
    if not (_is_point(a) and _is_point(b)):
        return None
    d = makeline_length(a, b)
    return d if d < FLT_MAX else None  # NaN is NULL too

def documented_point_distance(a, b):
    """cuGeo's ST_Distance of two Points: point_distance, with a sum of squares
    below DBL_MIN taken again on the differences scaled by 2**600."""
    d = point_distance(a, b)
    if d is None:
        return None
    dx, dy = b[0] - a[0], b[1] - a[1]
    if dx * dx + dy * dy >= DBL_MIN:
        return d
    dx, dy = dx * 2.0 ** 600, dy * 2.0 ** 600
    return math.sqrt(dx * dx + dy * dy) * 2.0 ** -600

def _segment_distance(p, a, b):
    ax, ay = a
    bx, by = b
    px, py = p
    if (ax, ay) == (bx, by):
        return math.sqrt((px - ax) ** 2 + (py - ay) ** 2)
    r = ((px - ax) * (bx - ax) + (py - ay) * (by - ay)) / ((bx - ax) ** 2 + (by - ay) ** 2)
    if r <= 0:
        return math.sqrt((px - ax) ** 2 + (py - ay) ** 2)
    if r >= 1:
        return math.sqrt((px - bx) ** 2 + (py - by) ** 2)
    s = ((ay - py) * (bx - ax) - (ax - px) * (by - ay)) / ((bx - ax) ** 2 + (by - ay) ** 2)
    return abs(s) * math.sqrt((bx - ax) ** 2 + (by - ay) ** 2)

def _inside_ring(p, ring):
    x, y = p
    inside = False
    for (x0, y0), (x1, y1) in zip(ring, ring[1:]):
        if (y0 > y) != (y1 > y) and x < x0 + (y - y0) * (x1 - x0) / (y1 - y0):
            inside = not inside
    return inside

def point_polygons_distance(p, polygons):
    """Planar distance from a Point to a (Multi)Polygon given as [[ring, ...], ...].

    None for a NULL or EMPTY operand (ST_DWithin is then FALSE or NULL).
    """
    if not _is_point(p) or polygons is None or not polygons:
        return None
    best = math.inf
    for rings in polygons:
        if _inside_ring(p, rings[0]) and not any(_inside_ring(p, h) for h in rings[1:]):
            return 0.0
        for ring in rings:
            for a, b in zip(ring, ring[1:]):
                best = min(best, _segment_distance(p, a, b))
    return best

def shoelace(ring):
    area = 0.0
    for (x0, y0), (x1, y1) in zip(ring, ring[1:]):
        area += x0 * y1 - x1 * y0
    return abs(area) / 2.0

def clip_convex(subject, clipper):
    """Sutherland-Hodgman: subject ∩ clipper, both convex closed CCW or CW rings."""
    def side(p, a, b):
        return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
    orientation = 1.0 if sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1)
                             in zip(clipper, clipper[1:])) > 0 else -1.0
    output = subject[:-1]
    for a, b in zip(clipper, clipper[1:]):
        if not output:
            break
        points, output = output, []
        for i, cur in enumerate(points):
            prev = points[i - 1]
            cur_in = orientation * side(cur, a, b) >= 0
            prev_in = orientation * side(prev, a, b) >= 0
            if cur_in != prev_in:
                dxp, dyp = cur[0] - prev[0], cur[1] - prev[1]
                dxc, dyc = b[0] - a[0], b[1] - a[1]
                t = (dxc * (prev[1] - a[1]) - dyc * (prev[0] - a[0])) / (dyc * dxp - dxc * dyp)
                output.append((prev[0] + t * dxp, prev[1] + t * dyp))
            if cur_in:
                output.append(cur)
    return output + output[:1] if output else []

def _value_key(value):
    if isinstance(value, float):
        if math.isnan(value):
            return (1, 0.0)
        return (0, value + 0.0)  # -0 ties +0
    return (0, value)

def sort_key(value, desc=False, nulls_first=None):
    """One PostgreSQL ORDER BY item as a Python sort key."""
    if nulls_first is None:
        nulls_first = desc
    if value is None:
        return (0 if nulls_first else 2, (0, 0))
    rank, v = _value_key(value)
    if desc:
        rank, v = -rank, -v
    return (1, (rank, v))

def order_by(rows, *keys, limit=None):
    """rows: list of tuples; keys: (column index, desc, nulls_first or None)."""
    out = sorted(rows, key=lambda r: tuple(sort_key(r[c], d, n) for c, d, n in keys))
    return out if limit is None else out[:limit]

def decimal_text(value: Decimal | None):
    return None if value is None else str(value)
