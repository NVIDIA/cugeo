# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent exact-rational and Decimal oracles for proof arithmetic."""

from decimal import Decimal, localcontext
from fractions import Fraction as F
import json
import math

from ..paths import ROOT


def enclosure(lo, hi):
    try:
        low, high = float(lo), float(hi)
    except OverflowError:
        return None
    if not math.isfinite(low) or not math.isfinite(high):
        return None
    if F(low) > lo:
        low = math.nextafter(low, -math.inf)
    if F(high) < hi:
        high = math.nextafter(high, math.inf)
    return [low, high] if math.isfinite(low) and math.isfinite(high) else None


def atan(x):
    term = x
    total = F(0)
    for n in range(96):
        total += term / (2*n+1)
        term *= -x*x
    adjacent = total + term / 193
    return min(total, adjacent), max(total, adjacent)


def outputs():
    cases = []
    largest = float.fromhex('0x1.fffffffffffffp+1023')
    tiny = math.ulp(0.0)
    pairs = [
        ([0.0, 0.0], [-1.0, 1.0]),
        ([-3.0, 7.0], [-5.0, 11.0]),
        ([0.1, 0.3], [0.2, 0.7]),
        ([float(2**53), float(2**53+2)], [1.0, 1.0]),
        ([tiny, 2*tiny], [0.5, 0.5]),
        ([float.fromhex('0x1p-1022')]*2, [0.5, 0.5]),
        ([largest, largest], [2.0, 2.0]),
    ]
    for left, right in pairs:
        a, b = [list(map(F, values)) for values in [left, right]]
        for op in ['add', 'subtract', 'multiply', 'divide']:
            exact = []
            if op == 'divide' and b[0] <= 0 <= b[1]:
                expected = None
            else:
                for x in a:
                    for y in b:
                        exact.append({'add': lambda: x+y, 'subtract': lambda: x-y,
                                      'multiply': lambda: x*y, 'divide': lambda: x/y}[op]())
                expected = enclosure(min(exact), max(exact))
            cases.append({'operation': op, 'left': left, 'right': right, 'expected': expected})
    exponential = []
    with localcontext() as context:
        context.prec = 110
        for x in [0.0, 0.25, 1.0, 4.0, 12.0, 25.0]:
            value = Decimal.from_float(x).exp()
            expected = [1.0, 1.0] if x == 0 else enclosure(F(value.next_minus()), F(value.next_plus()))
            exponential.append({'input': x, 'expected': expected})
    a, b = atan(F(1, 5)), atan(F(1, 239))
    pi = (16*a[0]-4*b[1], 16*a[1]-4*b[0])
    trigonometric = []
    for x in [0.0, 0.5, 1.0, 1.5, math.nextafter(math.pi/2, 0.0)]:
        t, term, total = F(x), F(1), F(1)
        for n in range(1, 65):
            term *= -t*t / ((2*n-1)*(2*n))
            total += term
        adjacent = total + term * -t*t / (129*130)
        trigonometric.append({'input': x, 'expected': enclosure(min(total, adjacent), max(total, adjacent))})
    arctangent = []
    for x in [0.0, 0.25, 0.5, 1.0, 2.0, 12.0]:
        if x == 1:
            result = (pi[0]/4, pi[1]/4)
        elif x > 1:
            lower, upper = atan(1/F(x))
            result = (pi[0]/2-upper, pi[1]/2-lower)
        else:
            result = atan(F(x))
        arctangent.append({'input': x, 'expected': enclosure(*result)})
    fixture = {'arithmetic': cases, 'exp': exponential, 'cos': trigonometric,
               'atan': arctangent, 'pi': enclosure(*pi)}
    return {ROOT/'tests/fixtures/rectangle_intervals.json': json.dumps(fixture, indent=2, allow_nan=False)+'\n'}
