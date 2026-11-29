# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent IODD raw-row interpolation model for on-demand qualification.

Reads original big-endian columns directly, without constructing the native
normalized lattice. Coordinates are [VIS km, sun deg, height km, view deg,
relative azimuth deg]. Returns six SI fields and six NaNs outside the domain.
"""

from itertools import product

import numpy as np


def sample_raw(raw, *, band, resolution, coordinates):
    names = [
        "B01",
        "B02",
        "B03",
        "B04",
        "B05",
        "B06",
        "B07",
        "B08",
        "B8A",
        "B09",
        "B10",
        "B11",
        "B12",
    ]
    selected = [1, 2, 3, 7] if resolution == 10 else [*range(7), *range(8, 13)]
    slot = selected.index(names.index(band))
    rows = np.frombuffer(raw, dtype=">f4").reshape(len(selected), 8, 8, 104)
    axes = (
        [5, 7, 10, 15, 23, 40, 80, 120],
        np.arange(0, 71, 10),
        np.arange(0, 3.51, 0.5),
        [0, 10],
        np.arange(0, 181, 30),
    )
    result = []
    for coordinate in coordinates:
        vis, sun, height, view, azimuth = coordinate
        if not (
            np.isfinite(coordinate).all()
            and 5 <= vis <= 120
            and 0 <= sun <= 70
            and height >= 0
            and 0 <= view <= 10
            and 0 <= azimuth <= 180
        ):
            result.append(np.full(6, np.nan))
            continue
        brackets = []
        for axis, value in zip(axes, (vis, sun, min(height, 3.5), view, azimuth)):
            lo = min(
                max(np.searchsorted(axis, value, side="right") - 1, 0), len(axis) - 2
            )
            weight = (value - axis[lo]) / (axis[lo + 1] - axis[lo])
            brackets.append(((lo, 1 - weight), (lo + 1, weight)))
        total = np.zeros(6)
        for corner in product(*brackets):
            (v, z, h, angle, a) = (item[0] for item in corner)
            weight = np.prod([item[1] for item in corner])
            if weight == 0:
                continue
            row = rows[slot, v, z]
            columns = np.array([0, 1, 2, 3, 4, 5])
            if angle:
                columns[:5] = [10 + a, 6, 7, 8, 9]

            def at(level, row=row, columns=columns):
                return row[2 + level * 17 + columns].astype(np.float64)

            values = at(h) if h < 6 else at(5) + (h - 5) * (at(5) - at(4))
            total += weight * values * [10, 10, 10, 1, 1, 1]
        result.append(total)
    return np.asarray(result)
