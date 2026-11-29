# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent inverse-UTM normalization threshold samples and comparison rules."""
from __future__ import annotations

import numpy as np


def longitude_representations_agree(actual, expected):
    """Allow equivalent wraps only within four degree ULPs of PROJ's discontinuity."""
    actual, expected = np.asarray(actual), np.asarray(expected)
    limit = (np.pi + 1e-12) * (180.0 / np.pi)
    def near(value):
        return np.minimum(np.abs(np.abs(value) - limit),
                          np.abs(np.abs(value) - (360.0 - limit))) <= 4 * np.spacing(180.0)
    return (np.abs(actual - expected) <= 180.0) | (near(actual) & near(expected))


def normalization_neighborhoods(forward, inverse):
    """Bisect runtime PROJ's wrap discontinuity, then sample projected ULP neighbors.

    Callbacks return two ordinates, with nonfinite forward results for rejected
    seeds. Every inverse sample must succeed. Each CRS must supply a threshold.
    """
    rows = []
    for latitude in (-85., -80., -60., -30., -1., 0., 1., 30., 60., 80., 85.):
        for longitude in (-180., 180.):
            x, y = forward(longitude, latitude)
            if not np.isfinite([x, y]).all():
                continue
            def longitude_at(easting):
                result = inverse(easting, y)
                if not np.isfinite(result).all():
                    raise AssertionError("required inverse normalization oracle failed")
                return result[0]
            for step in (-1e-4, 1e-4):
                a, b = x, x + step
                side = np.signbit(longitude_at(a))
                if side == np.signbit(longitude_at(b)):
                    continue
                for _ in range(128):
                    middle = .5 * (a + b)
                    if middle == a or middle == b:
                        break
                    if np.signbit(longitude_at(middle)) == side:
                        a = middle
                    else:
                        b = middle
                else:
                    raise AssertionError("normalization threshold bisection did not converge")
                lower = a
                for _ in range(256):
                    lower = np.nextafter(lower, -np.inf)
                for _ in range(513):
                    rows.append((lower, y))
                    lower = np.nextafter(lower, np.inf)
    if not rows:
        raise AssertionError("no required normalization threshold samples")
    return np.array(rows, dtype=np.float64).T
