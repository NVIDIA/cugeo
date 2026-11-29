# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent rational enclosures for merge-tier UTM primitive controls.

Atan uses direct alternating series or Machin pi/4 reduction, never the
implementation's trig-table reduction. Strict rounding cells decide values;
norm cells are decided by exact squares. Host libm only seeds the norm search.
The binary64 emulation of the node evaluation only checks its error bound; no
expected value comes from it.
"""
from fractions import Fraction as F
from functools import cache
import json
import math

from ..paths import ROOT, SPDX_LINE_COMMENT
from . import utm_coefficients


def cell(x):
    before, after = math.nextafter(x, -math.inf), math.nextafter(x, math.inf)
    left = F(before) if math.isfinite(before) else -F(2**1024)
    right = F(after) if math.isfinite(after) else F(2**1024)
    return (left + F(x))/2, (F(x) + right)/2


def rounded(lo, hi):
    x = float((lo + hi)/2)
    left, right = cell(x)
    if not left < lo <= hi < right:
        raise ValueError("undecided rational rounding cell")
    return x


@cache
def arctan(z, bits=240):
    if not z:
        return F(0), F(0)
    if z < 0:
        lo, hi = arctan(-z, bits)
        return -hi, -lo
    if z > F(1, 2):
        raise ValueError("atan series outside decreasing enclosure domain")
    term, total = z, F(0)
    for k in range(4*bits):
        total += term
        following = -term*z*z*F(2*k + 1, 2*k + 3)
        if abs(following) < z/F(2**bits):
            return tuple(sorted((total, total + following)))
        term = following
    raise ValueError("atan enclosure did not converge")


@cache
def pi_bounds(bits=240):
    a, b = arctan(F(1, 5), bits), arctan(F(1, 239), bits)
    return 4*(4*a[0] - b[1]), 4*(4*a[1] - b[0])


def angle(y, x):
    if math.isnan(x) or math.isnan(y):
        return math.nan, (F(0), F(0))
    pi = pi_bounds()
    if not math.isfinite(x) or not math.isfinite(y) or x == 0 or y == 0:
        if math.isinf(x) and math.isinf(y):
            multiple = F(3 if x < 0 else 1, 4)
        elif math.isinf(y) or (x == 0 and y != 0):
            multiple = F(1, 2)
        elif math.isinf(x):
            multiple = F(1 if x < 0 else 0)
        else:
            multiple = F(1 if math.copysign(1., x) < 0 else 0)
        lo, hi = (p*multiple for p in pi)
    else:
        xx, yy = F(abs(x)), F(abs(y))
        ratio = min(xx, yy)/max(xx, yy)
        if ratio <= F(1, 2):
            lo, hi = arctan(ratio)
        else:
            lower, upper = arctan((ratio - 1)/(ratio + 1))
            lo, hi = pi[0]/4 + lower, pi[1]/4 + upper
        if yy > xx:
            lo, hi = pi[0]/2 - hi, pi[1]/2 - lo
        if x < 0:
            lo, hi = pi[0] - hi, pi[1] - lo
    if math.copysign(1., y) < 0:
        lo, hi = -hi, -lo
    return (rounded(lo, hi) if lo or hi else math.copysign(0., y)), (lo, hi)


def series_bounds(z, cosine):
    """Enclosure of sin(z) or cos(z) for an exact rational |z| <= 8."""
    if not z:
        return (F(1), F(1)) if cosine else (F(0), F(0))
    term, total = (F(1) if cosine else z), F(0)
    target = F(1, 2**260) if cosine else abs(z)/F(2**240)
    for k in range(160):
        total += term
        den = (2*k + 1)*(2*k + 2) if cosine else (2*k + 2)*(2*k + 3)
        following = -term*z*z/den
        if abs(following) < target:
            return tuple(sorted((total, total + following)))
        term = following
    raise ValueError("trig enclosure did not converge")


@cache
def trig_bounds(x, cosine):
    if not math.isfinite(x):
        raise ValueError("nonfinite trig enclosure input")
    if abs(x) <= 8:
        return series_bounds(F(x), cosine)
    # x = k*pi/2 + r, |r| <= pi/4 + 2^-200, with pi enclosed past x's exponent.
    pilo, pihi = pi_bounds(math.frexp(x)[1] + 300)
    k = round(F(x)/(pilo/2))
    lo, hi = sorted((F(x) - k*pihi/2, F(x) - k*pilo/2))
    if hi - lo > F(1, 2**250) or max(abs(lo), abs(hi)) > F(4, 5):
        raise ValueError("trig reduction enclosure too wide")
    quadrant = k % 4
    use_cosine = cosine != (quadrant % 2 == 1)
    ends = series_bounds(lo, use_cosine) + series_bounds(hi, use_cosine)
    bounds = [min(ends), max(ends)]
    if use_cosine and lo <= 0 <= hi:
        bounds[1] = F(1)
    negate = (quadrant in (1, 2)) if cosine else (quadrant >= 2)
    return (-bounds[1], -bounds[0]) if negate else tuple(bounds)


def trig(x, cosine):
    if not math.isfinite(x):
        return math.nan
    if x == 0:
        return 1. if cosine else x
    return rounded(*trig_bounds(x, cosine))


def reduced(x):
    """Enclosure of r = x - k pi/2 for the kernel's k, the integer nearest
    x RN(2/pi), ties to even."""
    pilo, pihi = pi_bounds()
    k = round(F(x)*F(2/math.pi))
    return sorted((F(x) - k*pihi/2, F(x) - k*pilo/2))


def reduced_trig(x, cosine):
    """Enclosure of sin r or cos r."""
    lo, hi = reduced(x)
    ends = series_bounds(lo, cosine) + series_bounds(hi, cosine)
    return min(ends), max(ends)


def series_tolerance(x):
    """Relative distance from a rounding boundary within which series_sincos,
    documented within 2^-59 at |r| = pi/4 and falling with r^4, may misround."""
    reach = max(abs(r) for r in reduced(x))
    return F(1, 2**59)*(reach/F(785, 1000))**4 + F(1, 2**100)


def boundary_distance(lo, hi):
    """Rounded value of an enclosure and its distance from the nearest rounding boundary."""
    y = rounded(lo, hi)
    left, right = cell(y)
    return y, min(lo - left, right - hi)


def node_decision(x):
    """RN(sin|r|), RN(cos r) and whether node_sincos must decide them.

    Its two-word results lie within NODE_ERROR/2 of the exact values and its
    interval half-width is at least NODE_ERROR times the head plus 2^-1060, so
    a boundary within NODE_ERROR/4 relative plus 2^-1061 is always inside the
    interval and one beyond three half-widths never is.
    """
    error, floor = F(utm_coefficients.NODE_ERROR), F(1, 2**1060)
    values, decided = [], True
    for cosine in (False, True):
        lo, hi = reduced_trig(x, cosine)
        lo, hi = sorted((abs(lo), abs(hi)))
        y, distance = boundary_distance(lo, hi)
        if distance <= error*lo/4 + floor/2:
            decided = False
        elif distance <= 3*(error*hi + floor):
            raise ValueError("node control between its decision bands")
        values.append(y)
    return values[0], values[1], decided


def series_values(x):
    """RN(sin r), RN(cos r): series_sincos's results beyond series_tolerance."""
    values = []
    for cosine in (False, True):
        lo, hi = reduced_trig(x, cosine)
        y, distance = boundary_distance(lo, hi)
        if distance <= series_tolerance(x)*max(abs(lo), abs(hi)):
            raise ValueError("series control within its rounding tolerance")
        values.append(y)
    return values


def node_emulation(r_hi, r_lo, nodes):
    """node_sincos's two-word sin|r| and cos r, operation for operation in binary64."""
    lane = float.fromhex('0x1.8p52')

    def fma(a, b, c):
        return float(F(a)*F(b) + F(c))

    sine, cosine = utm_coefficients.NODE_SINE, utm_coefficients.NODE_COSINE
    m, dl = abs(r_hi), -r_lo if r_hi < 0 else r_lo
    shifted = fma(m, 128., lane)
    sh, sl, ch, cl = nodes[int(shifted - lane)]
    d = m - (shifted - lane)*2**-7
    z = d*d
    s3 = (d*z)*fma(fma(z, sine[2], sine[1]), z, sine[0])
    c2 = z*fma(fma(z, cosine[2], cosine[1]), z, cosine[0])
    u, v = fma(dl, c2, dl + s3), fma(-dl, d, c2)
    ph, qh = ch*d, sh*d
    pl, ql = fma(ch, d, -ph), fma(sh, d, -qh)
    s, c = sh + ph, ch - qh
    s_lo = ((sh - s) + ph) + (pl + fma(ch, u, fma(sh, v, fma(cl, d, sl))))
    c_lo = ((ch - c) - qh) + (fma(ch, v, fma(-sh, u, fma(-sl, d, cl))) - ql)
    return (s, s_lo), (c, c_lo)


def validate_node_error():
    """Check node_sincos's two-word results within NODE_ERROR/4 at each node's
    ends, centre and quarter points, for both signs of a half-ulp low word."""
    error, nodes = F(utm_coefficients.NODE_ERROR)/4, utm_coefficients.angle_nodes()
    for j in range(utm_coefficients.NODE_COUNT):
        for t in (-1, -F(1, 2), 0, F(1, 2), 1):
            m = float(F(j, 128) + t/256)
            if not 0 < m <= math.pi/4:
                continue
            for low in (-math.ulp(m)/2, math.ulp(m)/2):
                for cosine, (head, tail) in zip((False, True), node_emulation(m, low, nodes)):
                    lo, hi = series_bounds(F(m) + F(low), cosine)
                    if max(abs(F(head) + F(tail) - lo), abs(F(head) + F(tail) - hi)) > error*F(head):
                        raise ValueError("node evaluation exceeds its error bound")


def validate_constants():
    """Certify the coefficient, table and split-pi assumptions independently."""
    u, eta, radius = F(1, 2**53), F(1, 2**1074), F(1, 64)
    for j, coefficient in enumerate(utm_coefficients.ATAN_RESIDUAL, 1):
        exact = F((-1)**j, 2*j + 1)
        if coefficient != rounded(exact, exact):
            raise ValueError("atan coefficient outside exact rational cell")
    rows = utm_coefficients.angle_nodes()
    if len(rows) <= 100 or len(utm_coefficients.ATAN_RESIDUAL) != 6:
        raise ValueError("incomplete numerical constants")
    if any(left[0] >= right[0] or left[2] <= right[2] for left, right in zip(rows, rows[1:])):
        raise ValueError("nonmonotone selector table")
    for k, row in enumerate(rows):
        for cosine, offset in ((False, 0), (True, 2)):
            lo, hi = trig_bounds(k/128, cosine)
            h, l = row[offset:offset + 2]
            if h != rounded(lo, hi) or l != rounded(lo - F(h), hi - F(h)):
                raise ValueError("trig table outside rational rounding cells")
            if max(abs(lo - F(h) - F(l)), abs(hi - F(h) - F(l))) > F(1, 2**106):
                raise ValueError("trig table pair error exceeds envelope")
    pilo, pihi = pi_bounds()
    high, tail, middle, low = utm_coefficients.half_pi_split()
    if high != float.fromhex('0x1.921fb54442d18p+0') or tail != rounded(pilo/2 - F(high), pihi/2 - F(high)):
        raise ValueError("split pi outside rational cell")
    if (F(middle)*F(2)**(50 - math.frexp(middle)[1])).denominator != 1:
        raise ValueError("pi/2 middle word exceeds 50 significant bits")
    if max(abs(pilo/2 - F(high) - F(middle) - F(low)), abs(pihi/2 - F(high) - F(middle) - F(low))) > F(1, 2**150):
        raise ValueError("three-word pi/2 error exceeds envelope")
    # The first omitted Taylor term on |r| <= 0.786 > pi/4, relative to the
    # least |sin r| and cos r there.
    reach = F(786, 1000)
    for cosine, first, floor in ((False, 3, 1 - reach**2/6), (True, 4, 1 - reach**2/2)):
        values = utm_coefficients.taylor_coefficients(cosine)
        for n, value in zip(range(first, 2*len(values) + first, 2), values):
            if value != F((-1)**(n//2), math.factorial(n)):
                raise ValueError("Taylor coefficient is not (-1)^(n/2)/n!")
        omitted = 2*len(values) + first
        if reach**(omitted - (0 if cosine else 1))/math.factorial(omitted)/floor >= F(1, 2**67):
            raise ValueError("Taylor truncation exceeds envelope")
    for coefficients, first in ((utm_coefficients.NODE_SINE, 3), (utm_coefficients.NODE_COSINE, 2)):
        for n, value in zip(range(first, 2*len(coefficients) + first, 2), coefficients):
            exact = F((-1)**(n//2), math.factorial(n))
            if value != rounded(exact, exact):
                raise ValueError("node coefficient outside exact rational cell")
    # Omitted terms on |d| <= 2^-8, relative: in sin|r| at j >= 1, where
    # S <= 2 sin|r| and sin|r| >= sin 2^-8; at j = 0, against sin d; in cos r >= 7/10.
    reach = F(1, 256)
    least = reach*(1 - reach**2/6)
    sine_omitted, cosine_omitted = reach**9/math.factorial(9), reach**8/math.factorial(8)
    if max(2*cosine_omitted + sine_omitted/least, (cosine_omitted + sine_omitted)*F(10, 7)) > F(1, 2**78):
        raise ValueError("node Taylor truncation exceeds envelope")
    validate_node_error()
    q, z = 8*u*radius, 2*radius**2
    hrel = F(5, 6)*u/(1-z) + u*radius**2
    hfloor = F(1, 2)/(1-z) + F(1, 2)
    prel, pfloor = (2*u + u*u)*radius**3, F(1, 2) + (1+u)*radius/2
    wrel = u*(radius**3 + prel)/2 + prel/2 + radius**3*hrel
    wfloor = u*pfloor/2 + pfloor/2 + radius**3*hfloor + F(1, 2)
    crel, cfloor = u*q*(2 + z + radius**2), q + F(1, 2)
    # RN(v) has absolute error <=u|v|+eta/2, including subnormal results.
    conditions = [
        (1+u)*radius**2 + eta/2 < z,
        (1+u)*(z/2 + (1+u)/3) + eta/2 < F(1, 2),
        F(1, 5)/(1-z)**2 < 1,
        wrel <= 16*u*radius**3, wfloor < 4,
        (1+u)*(1+z) + eta/2 < 2,
        crel < u*u, cfloor < 2, q*q/2 < u*u,
        wfloor + cfloor < 16,
        16*u*radius**3 + radius**15/15 + 8192*u*u + 8208*eta < F(1, 2**66),
    ]
    if not all(conditions):
        raise ValueError("conditional gradual-underflow budget exceeded")


def norm(x, y):
    if math.isinf(x) or math.isinf(y):
        return math.inf
    if math.isnan(x) or math.isnan(y):
        return math.nan
    square = F(x)**2 + F(y)**2
    maximum = float.fromhex('0x1.fffffffffffffp1023')
    if square >= ((F(maximum) + F(2**1024))/2)**2:
        return math.inf
    if not square:
        return 0.
    seed = math.hypot(x, y)
    for _ in range(8):
        left, right = cell(seed)
        if left >= 0 and square < left*left:
            seed = math.nextafter(seed, 0.)
        elif square > right*right:
            seed = math.nextafter(seed, math.inf)
        elif (left < 0 or left*left < square) and square < right*right:
            return seed
        else:
            raise ValueError("undecided squared norm cell")
    raise ValueError("norm cell search did not converge")


def outputs():
    validate_constants()
    controls = json.loads((ROOT/'tests/fixtures/utm_primitives.json').read_text())
    if not controls:
        raise ValueError("empty UTM primitive controls")
    def literal(value):
        return {"nan": "NAN", "inf": "INFINITY", "-inf": "-INFINITY"}.get(value.hex(), value.hex())
    rows, dots = [], []
    def pair(lo, hi):
        high = float((lo + hi)/2)
        low = float((lo + hi)/2 - F(high))
        if max(abs(lo - F(high) - F(low)), abs(hi - F(high) - F(low))) >= F(1, 2**104):
            raise ValueError("two-word certificate exceeds its radius")
        return high, low
    for c in controls:
        kind, x, y = c['kind'], float.fromhex(c['a']), float.fromhex(c['b'])
        tail, second_tail, diagnostic = 0., 0., False
        if kind == 0:
            expected, second = trig(x, False), trig(x, True)
            if abs(x) <= utm_coefficients.SINCOS_LIMIT:
                series_values(x)
        elif kind == 7:
            expected, second, decided = node_decision(x)
            tail = float(decided)
        elif kind == 8:
            expected, second = series_values(x)
        elif kind == 9:
            (expected, tail), (second, second_tail) = (pair(*trig_bounds(x, cosine)) for cosine in (False, True))
            y = float(round(F(x)*F(2/math.pi)) % 2)
        elif kind == 1:
            expected, second = norm(x, y), 0.
            diagnostic = min(abs(x), abs(y)) == 2**-1074 and max(abs(x), abs(y)) == float.fromhex('0x1.fffffffffffffp1023')
        elif kind == 2:
            expected, bounds = angle(x, y)
            lo, hi = sorted((abs(bounds[0]), abs(bounds[1])))
            second = rounded(lo, hi)
            # A two-word reference needs an absolute enclosure, not a strict
            # rounding decision when the tail lies on a binary64 midpoint.
            tail = float((lo + hi)/2 - F(second))
            if max(abs(lo - F(second) - F(tail)), abs(hi - F(second) - F(tail))) >= F(1, 2**104):
                raise ValueError("two-word angle certificate exceeds its radius")
            if math.isfinite(x) and math.isfinite(y) and x and y:
                major, minor = max(abs(x), abs(y)), min(abs(x), abs(y))
                a, exponent = math.frexp(major)
                b = F(minor) / F(2)**exponent
                if F(2)**-1022 <= b and F(float(b)) == b:
                    _, beta = angle(float(b), a)
                    k = int(beta[0]*128)
                    if int(beta[1]*128) != k:
                        raise ValueError("independent node enclosure straddles an integer")
                    sinlo, sinhi = trig_bounds(k/128, False)
                    coslo, coshi = trig_bounds(k/128, True)
                    nh, nl = pair(b*coslo - F(a)*sinhi, b*coshi - F(a)*sinlo)
                    dh, dl = pair(F(a)*coslo + b*sinlo, F(a)*coshi + b*sinhi)
                    fields = ', '.join(literal(v) for v in (a, float(b), nh, nl, dh, dl))
                    dots.append(f'  {{{k}, {fields}}},\n')
        else:
            expected = float({3: lambda: math.isfinite(x) and .25 <= x <= 2.,
                              4: lambda: math.isfinite(x) and abs(x) <= 2**-6 - 2**-55,
                              5: lambda: math.isfinite(x) and abs(x) <= 2**-56,
                              6: lambda: math.isfinite(x) and 0 < x <= math.pi}[kind]())
            second = 0.
        values = ', '.join(literal(v) for v in (x, y, expected, second, tail, second_tail))
        rows.append(f'  {{{json.dumps(c["name"])}, {kind}, {str(diagnostic).lower()}, {values}}},\n')
    header = (SPDX_LINE_COMMENT + '// Generated by tools/generate.py; do not edit.\n'
              'static const PrimitiveControl primitive_controls[] = {\n' + ''.join(rows) + '};\n'
              'static const DotControl dot_controls[] = {\n' + ''.join(dots) + '};\n')
    return {ROOT/'tests/fixtures/utm_primitives.cuh': header}
