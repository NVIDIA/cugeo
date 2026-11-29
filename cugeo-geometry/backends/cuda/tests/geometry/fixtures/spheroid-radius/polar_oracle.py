# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Enclose the ellipsoid minimum from a Point to a pole-crossing meridian."""
from math import factorial, inf, nextafter
from pathlib import Path
import json
import runpy

import mpmath as mp

POINT = (-179, 84)
LINE = ((0, 80), (180, 80))
MAJOR = 6_378_137
QUADRATURE = runpy.run_path(str(Path(__file__).with_name('oblique_oracle.py')))
ORDER, power, product = (QUADRATURE[name] for name in ('ORDER', 'power', 'product'))
iv = mp.iv
MINOR = MAJOR * (1 - 1 / iv.mpf('298.257223563'))
DISK = iv.mpf('0.02')


def cosine_squared_series():
    # cos(z)^2 = (1 + cos(2z))/2 and |sin(z)| < .021 on |z|=.02.
    assert (iv.exp(DISK) - iv.exp(-DISK)) / 2 < iv.mpf('.021')
    series = [iv.mpf(0)] * (ORDER + 1)
    series[0] = iv.mpf(1)
    for n in range(2, ORDER + 1, 2):
        series[n] = iv.mpf((-1)**(n//2) * 2**(n-1)) / factorial(n)
    return series


def reduced_sine(latitude):
    sine = MINOR / MAJOR * iv.sin(latitude)
    return sine / iv.sqrt(sine*sine + iv.cos(latitude)**2)


def quadrature(t, target_sine, longitude):
    # sin(beta)=sin(beta_vertex)*cos(u) removes the Clairaut turning singularity.
    vertex_sine_squared = (target_sine / iv.cos(t))**2
    assert 0 < vertex_sine_squared < iv.mpf('.996')
    cosine_squared = cosine_squared_series()
    cos_reduced = [-vertex_sine_squared*c for c in cosine_squared]
    cos_reduced[0] += 1
    variance = (MAJOR*MAJOR - MINOR*MINOR)*vertex_sine_squared
    metric_squared = [variance*c for c in cosine_squared]
    metric_squared[0] += MINOR*MINOR
    change = iv.mpf('.021')**2
    assert cos_reduced[0] - change > iv.mpf('.0035')
    assert metric_squared[0] - variance*change > 0
    assert metric_squared[0] + variance*change < 7_000_000**2
    series = power(metric_squared, iv.mpf('.5'))
    limit = 7_000_000
    if longitude:
        series = [x*iv.sqrt(cos_reduced[0])/MAJOR for x in product(series, power(cos_reduced, -1))]
        limit = 400
        assert 7_000_000/(MAJOR*iv.mpf('.0035')) < limit
    ratio = t/DISK
    assert 0 < ratio < 1
    tail = limit*t*ratio**(ORDER+1)/(1-ratio)
    integral = sum(c*t**(n+1)/(n+1) for n,c in enumerate(series))
    return integral + iv.mpf([-tail.b, tail.b])


def certify():
    assert LINE[0][1] == LINE[1][1] and LINE[1][0] - LINE[0][0] == 180
    degree = iv.pi / 180
    latitude = POINT[1]*degree
    gap = abs((POINT[0] - LINE[1][0] + 180) % 360 - 180)*degree
    target_sine = reduced_sine(latitude)
    center = iv.mpf('0.001830411245924925015411798806350005615136476924836427')
    spread = iv.mpf('1e-28')
    lower, upper = center-spread, center+spread
    assert quadrature(lower, target_sine, True) < gap < quadrature(upper, target_sine, True)
    fraction = iv.mpf([lower.a, upper.b])
    distance = quadrature(fraction, target_sine, False)
    assert distance < 17_000

    # An ECEF coordinate along the meridian plane separates the other half.
    assert MAJOR*iv.sqrt(1-target_sine**2)*iv.cos(gap) > 17_000
    band = degree/5
    assert LINE[1][1]*degree < latitude-band < latitude+band < 90*degree
    vertex_sine = target_sine/iv.cos(fraction)
    assert reduced_sine(latitude-band) < vertex_sine < reduced_sine(latitude+band)
    curvature_radius = MINOR*MINOR/MAJOR
    assert curvature_radius*band > 17_000
    # Fenchel and Klingenberg bound injectivity below by pi times the minimum
    # curvature radius. Rauch comparison gives strict squared-distance
    # convexity along this geodesic meridian band inside half that radius.
    assert 17_000 + 2*band*MAJOR*MAJOR/MINOR < iv.pi*curvature_radius/2

    low, high = (mp.mpf(value) for value in distance._mpi_)
    below = float(low)
    if mp.mpf(below) >= low:
        below = nextafter(below, -inf)
    above = nextafter(below, inf)
    scale = 10**24
    minimum = [int(mp.floor(low*scale))-1, int(mp.ceil(high*scale))+1]
    assert mp.mpf(below)*scale < minimum[0] <= minimum[1] < mp.mpf(above)*scale
    return {'point': POINT, 'line': LINE, 'minimum_scale': scale,
            'minimum': minimum, 'radii_m': [below, above], 'truth': [False, True]}


if __name__ == '__main__':
    print(json.dumps(certify(), indent=2, sort_keys=True))
