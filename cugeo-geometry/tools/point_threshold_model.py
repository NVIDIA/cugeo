# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent mpmath Gaussian-longitude and elliptic-distance WGS84 model.

Consumes binary64 degree points. Returns meter enclosures from analytic arcs,
chord/parallel bounds, or an auxiliary-sphere inverse at the caller's precision.
No native reference or device implementation is imported.
"""
from functools import lru_cache

import mpmath as mp


@lru_cache(maxsize=None)
def quadrature(digits):
    return mp.gauss_quadrature(max(24, digits // 4), "legendre")


def ellipsoid(a, b):
    x, y, u, v = map(mp.mpf, (*a, *b))
    major = mp.mpf(6378137)
    f = 1 / mp.mpf("298.257223563")
    e2 = f * (2 - f)
    radians = mp.pi / 180
    lon = abs(u - x)
    if lon > 180:
        lon = 360 - lon
    if y == v and (lon == 0 or abs(y) == 90):
        return mp.mpf(0), mp.mpf(0)

    def meridian(start, end):
        start, width = min(start, end) * radians, abs(end - start) * radians
        return major * (1 - e2) * width * mp.quad(
            lambda t: (1 - e2 * mp.sin(start + width * t) ** 2) ** mp.mpf("-1.5"), [0, 1])

    if lon == 0 or abs(y) == 90 or abs(v) == 90:
        value = meridian(y, v)
        return value, value
    if lon == 180:
        cap = mp.mpf(90 if y + v >= 0 else -90)
        value = meridian(y, cap) + meridian(v, cap)
        return value, value
    if y == v == 0 and lon < 180 * (1 - f):
        value = major * lon * radians
        return value, value
    if y == v and lon < mp.mpf("1e-12"):
        parallel = major * mp.cos(y * radians) / mp.sqrt(1 - e2 * mp.sin(y * radians) ** 2)
        return 2 * parallel * mp.sin(lon * radians / 2), parallel * lon * radians
    if abs(v) > abs(y):
        y, v = v, y
    if y > 0:
        y, v = -y, -v

    def beta(phi):
        z = (1 - f) * mp.sin(phi * radians)
        c = mp.cos(phi * radians)
        h = mp.sqrt(z * z + c * c)
        return z / h, c / h

    s1, c1 = beta(y)
    s2, c2 = beta(v)
    shifts, weights = quadrature(mp.mp.dps)
    equator = y == v == 0

    def angles(alpha):
        k = mp.sin(alpha) * c1
        if equator:
            return k, -mp.pi, mp.mpf(0)
        t = mp.sqrt(max(0, (s1 - s2) * (s1 + s2) + (mp.cos(alpha) * c1) ** 2))
        return k, mp.atan2(s1, mp.cos(alpha) * c1), mp.atan2(s2, t)

    def longitude(alpha):
        k, start, end = angles(alpha)
        if equator or (v == -y and alpha >= mp.pi / 2):
            omega = mp.pi
        else:
            omega = mp.atan2(k * mp.sin(end - start),
                             mp.cos(start) * mp.cos(end) + k * k * mp.sin(start) * mp.sin(end))
        midpoint, half = (start + end) / 2, (end - start) / 2
        correction = half * mp.fsum(
            weights[i] / (1 + mp.sqrt(1 - e2 * (1 - (1 - k * k) *
                mp.sin(midpoint + half * shifts[i]) ** 2))) for i in range(len(shifts)))
        return omega - e2 * k * correction

    low = mp.pi / 2 if equator else mp.mpf(0)
    high = mp.pi
    target = lon * radians
    for _ in range(48):
        mid = (low + high) / 2
        if longitude(mid) < target:
            low = mid
        else:
            high = mid
    alpha = mp.findroot(lambda t: (longitude(t) - target) / target, (low, high),
                        tol=mp.power(10, -mp.mp.dps * mp.mpf(".7")), maxsteps=64)
    if not low <= alpha <= high:
        raise ValueError("independent inverse root escaped its canonical bracket")
    k, start, end = angles(alpha)
    parameter = -(1 - k * k) * e2 / (1 - e2)
    value = major * (1 - f) * (mp.ellipe(end, parameter) - mp.ellipe(start, parameter))
    return value, value
