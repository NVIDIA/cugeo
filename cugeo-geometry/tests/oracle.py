# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent exact arithmetic on the supplied binary64 values; no geometry engine calls."""
from fractions import Fraction as F


def orient(a, b, p):
    ax, ay, bx, by, px, py = map(F, (*a, *b, *p))
    determinant = (bx-ax)*(py-ay) - (by-ay)*(px-ax)
    return (determinant > 0) - (determinant < 0)


def on_segment(p, a, b):
    """Whether `p` lies on the closed segment `a`-`b`."""
    return (orient(a, b, p) == 0 and min(a[0], b[0]) <= p[0] <= max(a[0], b[0])
            and min(a[1], b[1]) <= p[1] <= max(a[1], b[1]))


def segments_intersect(a, b, c, d):
    """Whether the closed segments `a`-`b` and `c`-`d` share a point."""
    return ((orient(a, b, c) * orient(a, b, d) < 0 and orient(c, d, a) * orient(c, d, b) < 0)
            or on_segment(c, a, b) or on_segment(d, a, b) or on_segment(a, c, d) or on_segment(b, c, d))


def intersects_ring(point, ring):
    winding = 0
    px, py = point
    for a, b in zip(ring, ring[1:]):
        ax, ay = a
        bx, by = b
        if a == b:
            continue
        side = orient(a,b,point)
        if on_segment(point, a, b):
            return True
        if ay <= py < by and side > 0:
            winding += 1
        elif by <= py < ay and side < 0:
            winding -= 1
    return winding != 0
