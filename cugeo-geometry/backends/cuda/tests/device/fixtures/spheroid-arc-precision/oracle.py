# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate/check rows.tsv from independent 800-digit weighted SLERP.

Inputs are exact binary64 degrees and angular fractions. Expected coordinates
use global Cartesian endpoints and sine weights, without a tangent frame.
The final field requires a coordinate (1), permits uncertainty (0), or requires
unavailable precision (-1). No product code or reference engine is imported. Run through geometry's uv project.
"""
import argparse
import math
from pathlib import Path

import mpmath as mp


def render():
    mp.mp.dps = 800
    rad = mp.pi / 180

    def vector(p):
        lon, lat = (mp.mpf(x) * rad for x in p)
        return mp.matrix([mp.cos(lat) * mp.cos(lon), mp.cos(lat) * mp.sin(lon), mp.sin(lat)])

    def cross(a, b):
        return mp.matrix([a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]])

    def parts(x):
        hi = float(x)
        lo = float(x - mp.mpf(hi))
        error = math.nextafter(float(abs(x - mp.mpf(hi) - mp.mpf(lo)) + mp.mpf('1e-400')), math.inf)
        return hi, lo, error

    arcs = [
        ('oblique', (10., 0.), (20., 10.)),
        ('dateline', (170., 13.), (-168., 28.)),
        ('north', (-73., 86.), (121., 87.)),
        ('south', (21., -89.9), (-141., -89.8)),
        ('short', (10., 20.), (math.nextafter(10., math.inf), math.nextafter(20., math.inf))),
        ('subnormal', (0., 0.), (math.ulp(0.), 1.)),
        ('subnormal-straddle', (math.ulp(0.), 20.), (-math.ulp(0.), 30.)),
        ('subnormal-wide', (1e-320, -20.), (-1e-320, 40.)),
        ('past-pole', (0., 90.), (180., 10.)),
        ('through-pole', (0., 80.), (180., 80.)),
        ('antipodal-equator', (0., 0.), (180., 0.)),
        ('antipodal-oblique', (21., 37.), (-159., -37.)),
        ('antipodal-poles', (0., 90.), (3., -90.)),
        ('tiny', (0., 0.), (1e-300, 2e-300)),
        ('near-antipodal', (21., 37.), (-158.999999, -37.000001)),
        ('adjacent-antipodal', (21., 37.), (math.nextafter(-159., math.inf), -37.)),
        ('equator', (-43., 0.), (119., 0.)),
        ('meridian', (13., -75.), (13., 82.)),
        ('pole-endpoint', (73., 90.), (-36., 12.)),
        ('point', (-0., 27.), (-0., 27.)),
        ('dateline-point', (180., 12.), (-180., 12.)),
        ('pole-point', (73., 90.), (-36., 90.)),
    ]
    fractions = [0., math.ulp(0.), 2.**-52, .125, .38170564824708177, .5, .875,
                 math.nextafter(1., 0.), 1.]
    rows = []
    for name, a, b in arcs:
        for reverse in (False, True):
            left, right = (b, a) if reverse else (a, b)
            u, v = vector(left), vector(right)
            theta = mp.atan2(mp.norm(cross(u, v)), mp.fdot(u, v))
            antipodal = name.startswith('antipodal-')
            for fraction in ([0., .5, 1.] if antipodal else fractions):
                undefined = antipodal or (name == 'through-pole' and fraction == .5)
                if undefined:
                    lon, lat = mp.mpf(0), mp.mpf(0)
                elif fraction == 0:
                    lon, lat = map(mp.mpf, left)
                elif fraction == 1:
                    lon, lat = map(mp.mpf, right)
                elif name in ('point', 'dateline-point', 'pole-point'):
                    lon, lat = map(mp.mpf, left)
                else:
                    t = mp.mpf(fraction)
                    p = u * mp.sin((1-t)*theta) + v * mp.sin(t*theta)
                    lon = mp.atan2(p[1], p[0]) / rad
                    lat = mp.atan2(p[2], mp.sqrt(p[0]**2+p[1]**2)) / rad
                # Width in meters, using the WGS84 global metric upper bound.
                limit = math.ulp(3459443.1674976387528626463) if name == 'oblique' else 1e-6
                values = (*left, *right, fraction, *parts(lon), *parts(lat), limit)
                required = -1 if undefined else int(not (
                    abs(left[1]) == 90 and left[1] != right[1] and fraction == math.ulp(0.)))
                rows.append(f'{name}-{int(reverse)} ' + ' '.join(x.hex() for x in values) + f' {required}')
    return '\n'.join(rows) + '\n'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    path = Path(__file__).with_name('rows.tsv')
    output = render()
    if args.check:
        if path.read_text() != output:
            raise SystemExit('stale SLERP fixture')
        print('SLERP fixture: checked')
    else:
        path.write_text(output)
