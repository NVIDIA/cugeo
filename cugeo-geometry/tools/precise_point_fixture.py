# /// script
# requires-python = ">=3.12"
# dependencies = ["mpmath==1.4.1"]
# ///
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate/check double-double Point inverse cases with independent WGS84 models.

Writes backends/cuda/tests/sdk/precise_point_cases.hpp.

Clairaut quadrature in geodetic latitude qualifies an oblique interior sample
and radius signs. The independent elliptic-integral model supplies other points
and enclosure corners. Recompute at 80 and 120 digits; no reference process.
"""
import argparse
import itertools
import math
from pathlib import Path

import mpmath as mp
import point_threshold_model

OUTPUT = Path(__file__).resolve().parents[1] / 'backends/cuda/tests/sdk/precise_point_cases.hpp'


def split(value):
    high = float(value)
    low = float(mp.mpf(value) - mp.mpf(high))
    return high, low


def render(digits):
    mp.mp.dps = digits
    rad = mp.pi / 180
    major = mp.mpf(6378137)
    f = 1 / mp.mpf('298.257223563')
    e2 = f * (2 - f)
    t = mp.mpf('0.38170564824708177319699128580743291')

    def vector(lon, lat):
        return mp.matrix([mp.cos(lat*rad)*mp.cos(lon*rad), mp.cos(lat*rad)*mp.sin(lon*rad), mp.sin(lat*rad)])

    u, v = vector(10, 0), vector(20, 10)
    theta = mp.acos(mp.fdot(u, v))
    p = u * mp.sin((1-t)*theta)/mp.sin(theta) + v * mp.sin(t*theta)/mp.sin(theta)
    lon = mp.atan2(p[1], p[0])/rad
    lat = mp.atan2(p[2], mp.sqrt(p[0]**2+p[1]**2))/rad

    def metric(phi):
        q = 1 - e2*mp.sin(phi)**2
        return major*(1-e2)/q**mp.mpf('1.5'), major*mp.cos(phi)/mp.sqrt(q)

    def longitude(h):
        return mp.quad(lambda phi: h*metric(phi)[0]/(metric(phi)[1]*mp.sqrt(metric(phi)[1]**2-h*h)), [lat*rad, 25*rad])

    def distance(h):
        return mp.quad(lambda phi: metric(phi)[0]/mp.sqrt(1-(h/metric(phi)[1])**2), [lat*rad, 25*rad])

    h = mp.findroot(lambda z: longitude(z) - (lon+10)*rad, (mp.mpf('4.4e6'), mp.mpf('4.6e6')))
    radius = float(distance(h))
    cases, references = [], []

    def normalize(x):
        return (x+180) % 360 - 180

    def add(name, coords, errors=None, expected=None, radius=-1., unnormalized=False):
        limbs = [split(x) for x in coords]
        if unnormalized:
            limbs = [(lo, hi) for hi, lo in limbs]
        centers = [mp.mpf(hi) + mp.mpf(lo) for hi, lo in limbs]
        if expected is None:
            expected = point_threshold_model.ellipsoid(centers[:2], centers[2:])[1]
        references.append(expected)
        coordinate_errors = [abs(mp.mpf(x)-y) for x, y in zip(coords, centers)]
        eh, el = split(expected)
        error = abs(expected-mp.mpf(eh)-mp.mpf(el)) + mp.mpf('1e-30')
        error = float(mp.power(2, mp.ceil(mp.log(error, 2))))
        def outward(value):
            rounded = float(value)
            return math.nextafter(rounded, math.inf) if rounded < value else rounded

        errors = [outward(mp.mpf(e)+delta) if e or delta else e
                  for e, delta in zip(errors or [0.]*4, coordinate_errors)]
        # Endpoint motion bounds the position Balls and any discarded low limbs.
        # 1e-15 m is the focused inverse target; 1e-30 m is the model
        # tolerance, above the 80/120-digit quadrature and root discrepancy.
        motion = 6400000 * rad * mp.fsum(mp.mpf(e)+abs(mp.mpf(lo))
                                       for (_, lo), e in zip([split(x) for x in centers], errors))
        max_error = math.nextafter(float(motion + mp.mpf('1e-15') + mp.mpf('1e-30')), math.inf)
        fields = [f'{{{{{hi.hex()}, {lo.hex()}}}, {err.hex()}}}' for (hi, lo), err in zip(limbs, errors)]
        sign = -1 if radius < 0 else int(mp.mpf(radius) >= expected)
        rounded = [mp.mpf(hi) for hi, lo in limbs]
        rounded_distance = point_threshold_model.ellipsoid(rounded[:2], rounded[2:])[1] if radius >= 0 else 0
        rounded_sign = -1 if radius < 0 else int(mp.mpf(radius) >= rounded_distance)
        cases.append(f'  {{"{name}", {{{fields[0]}, {fields[1]}}}, {{{fields[2]}, {fields[3]}}}, '
                     f'{{{eh.hex()}, {el.hex()}}}, {error.hex()}, {max_error.hex()}, {radius.hex()}, {sign}, {rounded_sign}}},')

    for shift in (0, 175, -175):
        for reflection in (1, -1):
            coords = [normalize(mp.mpf(-10)+shift), reflection*mp.mpf(25), normalize(lon+shift), reflection*lat]
            for r in (radius, math.nextafter(radius, math.inf)):
                add(f'oblique-{shift}-{reflection}-{r.hex()}', coords, expected=distance(h), radius=r)

    for side in (-1, 1):
        target = mp.mpf(radius) + side*mp.mpf('1e-12')
        root = mp.findroot(lambda z: distance(z)-target, (h-1, h+1))
        x = longitude(root)/rad-10
        add(f'radius-low-limb-{side}', [-10, 25, x, lat], expected=target, radius=radius)

    for signs in itertools.product((-1, 1), repeat=4):
        coords = [mp.mpf(-10), mp.mpf(25), lon, lat]
        errors = [2.**-30]*4
        corner = [x+s*mp.mpf(e) for x, s, e in zip(coords, signs, errors)]
        expected = point_threshold_model.ellipsoid(corner[:2], corner[2:])[1]
        add('oblique-product-'+''.join('p' if s > 0 else 'm' for s in signs), coords,
            errors=errors, expected=expected)

    for name, coords, errors in (
        ('latitude-order', [2, 25, 22, 25], [0., 2.**-28, 0., 2.**-28]),
        ('latitude-fold', [2, -25, 22, 25], [0., 2.**-28, 0., 2.**-28]),
        ('dateline', [180, 20, -180, 25], [2.**-28, 0., 2.**-28, 0.]),
        ('hemisphere-fold', [0, 0, 22, 25], [0., 2.**-28, 0., 0.]),
        ('longitude-fold', [0, 20, 180, -20], [0., 0., 2.**-28, 0.]),
    ):
        for signs in itertools.product((-1, 1), repeat=sum(e > 0 for e in errors)):
            active = iter(signs)
            corner = [mp.mpf(x)+(next(active)*mp.mpf(e) if e else 0) for x, e in zip(coords, errors)]
            corner[0], corner[2] = normalize(corner[0]), normalize(corner[2])
            expected = point_threshold_model.ellipsoid(corner[:2], corner[2:])[1]
            add(name+str(signs), coords, errors, expected)

    for name, coords in (
        ('latitude-low-limb-order', [0, mp.mpf(25)+mp.mpf(2)**-55, 20, mp.mpf(25)-mp.mpf(2)**-55]),
        ('latitude-low-limb-fold', [0, -mp.mpf(25)-mp.mpf(2)**-55, 20, mp.mpf(25)-mp.mpf(2)**-55]),
        ('latitude-low-limb-close', [0, mp.mpf(25)-mp.mpf(2)**-55,
                                     mp.mpf(2)**-55, mp.mpf(25)+mp.mpf(2)**-55]),
        ('meridian-low-limb', [13, mp.mpf(20)+mp.mpf(2)**-55, 13, 25]),
        ('antipodal', [0, 20, 180, -20]),
        ('pole', [90, 90, 12, 25]),
        ('equator', [0, 0, 20, 0]),
        ('tiny', [0, 0, mp.mpf(2)**-1070, 0]),
        ('near-antipodal', [0, 20, mp.mpf(180)-mp.mpf(2)**-50, -20]),
        ('near-pole', [0, mp.mpf(90)-mp.mpf(2)**-45, 23, mp.mpf(90)-mp.mpf(2)**-44]),
    ):
        add(name, coords)

    for name, coords in (
        ('coincident', [13, 25, 13, 25]),
        ('opposite-poles', [180, -90, -180, 90]),
        ('inside-pole-low-limb', [0, mp.mpf(90)-mp.mpf(2)**-60, 23, 25]),
        ('inside-longitude-low-limb', [mp.mpf(180)-mp.mpf(2)**-60, 20, 23, 25]),
        ('longitude-low-limb-zero', [13, 20, mp.mpf(13)+mp.mpf(2)**-55, 25]),
        ('longitude-low-limb-fold', [0, 20, mp.mpf(180)-mp.mpf(2)**-55, -20]),
    ):
        add(name, coords)
    add('negative-zero', [-0., -0., 23, 25], errors=[-0.]*4)

    # The exact geodetic-latitude integral supplies both ends of a pole-touching Ball.
    delta = mp.mpf(2)**-40
    for latitude in (mp.mpf(90)-2*delta, mp.mpf(90)):
        expected = point_threshold_model.ellipsoid([0, latitude], [0, 25])[1]
        add('latitude-interval-boundary-'+str(latitude), [0, mp.mpf(90)-delta, 0, 25],
            errors=[0., float(delta), 0., 0.], expected=expected)

    delta = mp.mpf(2)**-60
    for latitude in (mp.mpf(90)-2*delta, mp.mpf(90)):
        expected = point_threshold_model.ellipsoid([0, latitude], [0, 25])[1]
        add('latitude-low-limb-interval-'+str(latitude), [0, mp.mpf(90)-delta, 0, 25],
            errors=[0., float(delta), 0., 0.], expected=expected)

    # Exact sum is preserved even when the components arrive in the opposite order.
    add('unnormalized', [-10, 25, lon, lat], expected=distance(h), unnormalized=True)

    return ('// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.\n'
            '// SPDX-License-Identifier: Apache-2.0\n\n'
            '// Generated by tools/precise_point_fixture.py.\n'
            'constexpr PreciseCase precise_cases[] = {\n'+'\n'.join(cases)+'\n};\n', references)


def check(path, expected):
    if path.read_text() != expected:
        raise ValueError('stale precise Point fixture')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('generate', 'check'))
    args = parser.parse_args()
    first, low = render(80)
    second, high = render(120)
    discrepancy = max(abs(a-b) for a, b in zip(low, high, strict=True))
    if first != second or discrepancy > mp.mpf('1e-30'):
        raise SystemExit('precision disagreement')
    if args.command == 'generate':
        OUTPUT.write_text(second)
    else:
        try:
            check(OUTPUT, second)
        except ValueError as error:
            parser.exit(1, f'{error}\n')
    print(f'precise Point fixture: {len(high)} rows, 80/120 digits agree; '
          f'max model discrepancy {float(discrepancy):.6g} m')


if __name__ == '__main__':
    main()
