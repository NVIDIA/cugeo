# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Enclose an oblique line minimum and its adjacent radii without a reference engine.

Clairaut's integral gives distance and longitude for the minimizing geodesic.
Interval Taylor quadrature and a complex-domain remainder certify those
integrals. First variation, curvature comparison and injectivity prove
which endpoint and interior stationary point give the global minimum.
"""
from functools import lru_cache
from math import factorial, nextafter, inf
import json
import mpmath as mp

mp.mp.dps = 90
iv = mp.iv
iv.dps = 86

# For a complex latitude within 0.1 rad of a real center in [0,0.45],
# |sin| < .552, Re(cos) > .799 and |Im(cos)| < .101. With h/a < .71,
# Re(W) > .997 and Re(Q) > .12, so both integrands are analytic there.
# Their moduli are below 4 rad/rad and 25e6 m/rad, respectively.
ORDER = 40
PANELS = 12
RADIUS = iv.mpf('0.1')
MAJOR = 6378137
WEST = ((-30, 20), (-10, 25))
EAST = ((10, 0), (20, 10))


def eccentricity_squared(lib):
    f = lib.mpf(10**9) / 298257223563
    return f * (2 - f)


def cross(a, b):
    return tuple(a[j] * b[k] - a[k] * b[j] for j, k in ((1, 2), (2, 0), (0, 1)))


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def frame(lib):
    def vector(lon, lat):
        phi, lam = lat * lib.pi / 180, lon * lib.pi / 180
        return lib.cos(phi) * lib.cos(lam), lib.cos(phi) * lib.sin(lam), lib.sin(phi)

    u, v = (vector(*position) for position in EAST)
    n = cross(u, v)
    length = lib.sqrt(dot(n, n))
    return u, tuple(x / length for x in cross(n, u)), lib.atan2(length, dot(u, v))


def location(lib, t):
    u, w, theta = frame(lib)
    s, c = lib.sin(theta * t), lib.cos(theta * t)
    x, y, z = tuple(a * c + b * s for a, b in zip(u, w))
    dx, dy, dz = tuple(theta * (b * c - a * s) for a, b in zip(u, w))
    horizontal = lib.sqrt(x*x + y*y)
    return (lib.atan2(y, x), lib.atan2(z, horizontal),
            (x*dy - y*dx) / horizontal**2, dz / horizontal)


def product(f, g):
    return [sum(f[i] * g[n-i] for i in range(n+1)) for n in range(ORDER+1)]


def power(f, exponent):
    out = [f[0] ** exponent]
    for n in range(1, ORDER+1):
        out.append(sum(((exponent+1)*k-n)*f[k]*out[n-k] for k in range(1, n+1)) / (n*f[0]))
    return out


@lru_cache(maxsize=16)
def trig_series(t):
    _, lo, _, _ = location(iv, iv.mpf(t))
    hi = 25*iv.pi/180
    step = (hi-lo)/PANELS
    half = step/2
    assert half > 0 and half < RADIUS
    out = []
    e2 = eccentricity_squared(iv)
    for panel in range(PANELS):
        c = lo + (panel+iv.mpf('0.5'))*step
        assert c > 0 and c < iv.mpf('0.45')
        s, co = iv.sin(c), iv.cos(c)
        deriv = (s, co, -s, -co)
        cosine = [deriv[(i+1)%4]/factorial(i) for i in range(ORDER+1)]
        twice = (iv.cos(2*c), -iv.sin(2*c), -iv.cos(2*c), iv.sin(2*c))
        cos_sq = [twice[i%4]*(2**i)/factorial(i)/2 for i in range(ORDER+1)]
        cos_sq[0] += iv.mpf('0.5')
        w = [e2*v for v in cos_sq]
        w[0] += 1-e2
        longitude = product(power(cosine, -1), power(w, iv.mpf('-0.5')))
        distance = product(cosine, power(w, iv.mpf('-1.5')))
        out.append((cos_sq, w, longitude, distance))
    return step, half, out


def integral(t, h, longitude):
    e2 = eccentricity_squared(iv)
    q = h / MAJOR
    assert q > 0 and q < iv.mpf('0.71')
    step, half, panels = trig_series(t)
    weights = [half**i/(i+1) for i in range(0, ORDER+1, 2)]
    result = iv.mpf(0)
    for cosine, w, angle_series, distance_series in panels:
        denominator = power([c-q*q*f for c,f in zip(cosine,w)], iv.mpf('-0.5'))
        series = product(angle_series if longitude else distance_series, denominator)
        result += sum(series[2*i]*weight for i,weight in enumerate(weights))
    factor = (1-e2)*(q if longitude else MAJOR)
    ratio = half / RADIUS
    tail = PANELS*step*(4 if longitude else 25*10**6)*ratio**(ORDER+1)/(1-ratio)
    return step*factor*result + iv.mpf([-tail.b, tail.b])


def meridian(lib, phi):
    w = 1 - eccentricity_squared(lib)*lib.sin(phi)**2
    return MAJOR*(1-eccentricity_squared(lib))/(w*lib.sqrt(w)), MAJOR*lib.cos(phi)/lib.sqrt(w)


def h_bracket(t):
    lam, phi, *_ = location(mp, mp.mpf(t))
    top = 25*mp.pi/180
    target = lam+10*mp.pi/180
    def residual(h):
        return mp.quad(lambda v: h*meridian(mp,v)[0]/(meridian(mp,v)[1]*
                      mp.sqrt(meridian(mp,v)[1]**2-h*h)), [phi,top])-target
    root = mp.findroot(residual, mp.mpf('4509439.4'))
    delta = mp.mpf('1e-20')
    a,b = (iv.mpf(mp.nstr(x, 78)) for x in (root-delta,root+delta))
    wanted = location(iv,iv.mpf(t))[0]+10*iv.pi/180
    assert integral(t,a,True) < wanted < integral(t,b,True)
    return iv.mpf([a.a,b.b])


def derivative(t):
    h = h_bracket(t)
    _, phi, dl, dp = location(iv, iv.mpf(t))
    m, parallel = meridian(iv, phi)
    return h*dl - m*iv.sqrt(1-(h/parallel)**2)*dp


def tangent_global_proof():
    # Spherical arc latitude satisfies tan(phi) = c*cos(s) + d*sin(s)
    # at longitude offset s. Differentiate to bound both inclinations.
    rad = iv.pi / 180
    tan = lambda x: iv.sin(x) / iv.cos(x)
    c = tan(20*rad)
    d = (tan(25*rad) - c*iv.cos(20*rad)) / iv.sin(20*rad)
    assert d*iv.cos(20*rad)-c*iv.sin(20*rad) > 0
    left_slope = d/(1+c*c)
    assert left_slope < iv.mpf('0.322')
    major, speed, curvature_radius = MAJOR, 6400000, 6335000
    f = iv.mpf(10**9)/298257223563
    minor = major*(1-f)
    assert minor*minor/major > curvature_radius and major*major/minor < speed
    for first,last in ((20,30),(30,40),(40,50)):
        path = speed*rad*iv.sqrt(last**2+25**2)
        latitude = (35*rad+path/curvature_radius)/2
        parallel = major*iv.cos(latitude)
        assert path/parallel < iv.pi
        # Clairaut h = net-longitude / integral(ds / H(phi)^2).
        assert parallel**2/(speed*iv.sqrt(1+iv.mpf(25)**2/first**2)) > speed*left_slope

    # The metric inclination of the eastern tangent is between .95 and 1.05.
    # The distance gradient at its southern endpoint points east and south.
    # A geodesic toward the north could turn first to the south only by reaching
    # latitude <= -25; that route would exceed the feasible path-length bound.
    path = speed*rad*iv.sqrt(30**2+25**2)
    assert path < curvature_radius*75*rad
    slope_lower = curvature_radius/speed*iv.cos(10*rad)**2
    slope_upper = speed/(major*iv.cos(10*rad)**2)
    assert iv.mpf('0.95') < slope_lower < slope_upper < iv.mpf('1.05')
    assert iv.mpf('0.95')**2/(1+iv.mpf('1.05')**2) > iv.mpf('0.4')

    # Klingenberg and total curvature give injectivity >= pi*m. Hessian
    # comparison then bounds the distance Hessian in perpendicular directions
    # below the cut locus. The Gauss-map tangent acceleration is < 70000.
    delta = major**2-minor**2
    acceleration = (delta/(2*minor) + major**2*delta/minor**3 +
                    delta**2/(2*minor**3) + 3*delta**3/(8*minor**5))
    angular = path/curvature_radius
    assert angular < iv.pi/2
    assert iv.mpf('0.4')*curvature_radius*iv.cos(angular)/iv.sin(angular) > acceleration


def certify():
    if WEST != ((-30, 20), (-10, 25)) or EAST != ((10, 0), (20, 10)):
        raise ValueError("fixed oblique proof requires its authored coordinates")
    tangent_global_proof()
    # The western arc is minimized at its eastern endpoint. Along the eastern
    # arc the distance to that endpoint is strictly convex; certify the sign
    # on both sides of the one interior stationary point.
    center=mp.mpf('0.38170564824708177319699128580743291')
    delta=mp.mpf('1e-23')
    left, t, right=(mp.nstr(x,78) for x in (center-delta,center,center+delta))
    assert derivative(left) < 0 < derivative(right)
    distance = integral(t, h_bracket(t), False)
    angular = frame(iv)[2]
    offset = abs(iv.mpf(t)-iv.mpf([left,right])).b
    displacement = 6400000*angular*offset
    minimum = iv.mpf([(distance-displacement).a,distance.b])
    lo,hi = (mp.mpf(x) for x in (minimum.a._mpi_[0],minimum.b._mpi_[1]))
    below=float(lo)
    if mp.mpf(below)>=lo:
        below=nextafter(below,-inf)
    above=nextafter(below,inf)
    assert mp.mpf(below)<lo<=hi<mp.mpf(above)
    scale = 10**24
    lower = int(mp.floor(lo*scale))-1
    upper = int(mp.ceil(hi*scale))+1
    assert mp.mpf(below)*scale < lower <= upper < mp.mpf(above)*scale
    return {'arcs': [WEST,EAST], 'minimum_scale': scale, 'minimum': [lower,upper],
            'radii_m': [below,above], 'truth': [False,True], 'stationary_fraction': [left,right]}



if __name__=='__main__':
    print(json.dumps(certify(), indent=2, sort_keys=True))
