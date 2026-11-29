# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent power-basis/Bernstein oracle for mathematical UTM coefficients.

Each row starts at n**(row_index+1). Bernstein convex hulls enclose the
whole admitted third-flattening interval, not just parameter samples.
"""

from fractions import Fraction as F
import json
from math import comb

from ..paths import ROOT
from .rectangle_intervals import enclosure


SERIES = {
    'gaussian_to_geodetic': [
        '2 -2/3 -2 116/45 26/45 -2854/675',
        '7/3 -8/5 -227/45 2704/315 2323/945',
        '56/15 -136/35 -1262/105 73814/2835',
        '4279/630 -332/35 -399572/14175',
        '4174/315 -144838/6237', '601676/22275',
    ],
    'geodetic_to_gaussian': [
        '-2 2/3 4/3 -82/45 32/45 4642/4725',
        '5/3 -16/15 -13/9 904/315 -1522/945',
        '-26/15 34/21 8/5 -12686/2835',
        '1237/630 -12/5 -24832/14175',
        '-734/315 109598/31185', '444337/155925',
    ],
    'ellipsoidal_to_spherical': [
        '-1/2 2/3 -37/96 1/360 81/512 -96199/604800',
        '-1/48 -1/15 437/1440 -46/105 1118711/3870720',
        '-17/480 37/840 209/4480 -5569/90720',
        '-4397/161280 11/504 830251/7257600',
        '-4583/161280 108847/3991680', '-20648693/638668800',
    ],
    'spherical_to_ellipsoidal': [
        '1/2 -2/3 5/16 41/180 -127/288 7891/37800',
        '13/48 -3/5 557/1440 281/630 -1983433/1935360',
        '61/240 -103/140 15061/26880 167603/181440',
        '49561/161280 -179/168 6601661/7257600',
        '34729/80640 -3418889/1995840', '212378941/319334400',
    ],
}


def bernstein_range(coefficients, left, right):
    degree = len(coefficients)-1
    powers = [(right-left)**k * sum(coefficients[j]*comb(j, k)*left**(j-k)
                                  for j in range(k, degree+1))
              for k in range(degree+1)]
    bernstein = [sum(powers[k]*F(comb(i, k), comb(degree, k)) for k in range(i+1))
                 for i in range(degree+1)]
    return min(bernstein), max(bernstein)


def outputs():
    inverse_flattening = F(298257223563, 10**9)
    flattenings = [1/inverse_flattening, 1/F(float(inverse_flattening)),
                   F(1/float(inverse_flattening))]
    left, right = (f/(2-f) for f in (min(flattenings), max(flattenings)))
    scales = [F(9996, 10000), F(float('0.9996'))]
    numerator = [F(1), F(0), F(1, 4), F(0), F(1, 64), F(0), F(1, 256)]
    lo, hi = bernstein_range(numerator, left, right)
    result = {'qn': enclosure(min(scales)*lo/(1+right), max(scales)*hi/(1+left))}
    for field, rows in SERIES.items():
        result[field] = [enclosure(*bernstein_range([F(0)]*(index+1) + list(map(F, row.split())), left, right))
                         for index, row in enumerate(rows)]
    if result['qn'] is None or any(pair is None for field in SERIES for pair in result[field]):
        raise ValueError('missing coefficient oracle enclosure')
    return {ROOT/'tests/fixtures/utm_coefficient_bounds.json': json.dumps(result, indent=2, allow_nan=False)+'\n'}
