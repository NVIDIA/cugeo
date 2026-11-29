# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math

import numpy as np


IDENTITY = (0.0, 1.0, 0.0, 0.0, 0.0, 1.0)


def cases():
    yield (
        "integer_nearest",
        np.array(
            [
                [[0, 10, 20], [10, 0, 20], [10, 20, 0]],
                [[0, 0, 0], [11, 12, 13], [14, 15, 16]],
            ],
            dtype=np.uint16,
        ),
        np.array([[True, True, True], [True, True, False]]),
        0,
        "nearest",
        IDENTITY,
        (2, 3),
    )
    yield (
        "float_nan_nearest",
        np.array(
            [
                [[np.nan, 10, 20], [10, np.nan, 20], [10, 20, np.nan]],
                [[np.nan, np.nan, np.nan], [11, 12, 13], [14, 15, 16]],
            ],
            dtype=np.float32,
        ),
        np.array([[True, True, True], [True, True, False]]),
        math.nan,
        "nearest",
        IDENTITY,
        (2, 3),
    )
    bilinear = np.array(
        [[[11, 12, 13], [0, 10, 20]], [[14, 15, 16], [17, 18, 19]]],
        dtype=np.uint16,
    )
    yield (
        "bilinear_zero_weight",
        bilinear,
        np.array([[True, False], [True, True]]),
        0,
        "bilinear",
        IDENTITY,
        (2, 2),
    )
    yield (
        "bilinear_contributing_nodata",
        bilinear,
        np.ones((2, 2), dtype=bool),
        0,
        "bilinear",
        (0.5, 1.0, 0.0, 0.0, 0.0, 1.0),
        (1, 1),
    )
    yield (
        "bilinear_contributing_mask",
        bilinear,
        np.array([[True, False], [True, True]]),
        None,
        "bilinear",
        (0.5, 1.0, 0.0, 0.0, 0.0, 1.0),
        (1, 1),
    )

    for validity, nodata, label in (
        (np.ones((2, 2), dtype=bool), 0, "nodata"),
        (np.array([[True, False], [True, True]]), None, "mask"),
    ):
        yield (f"bilinear_edges_{label}", bilinear, validity, nodata,
               "bilinear", (0, 0.5, 0, 0, 0, 0.5), (4, 4))
    for height, width, shape in ((1, 3, (4, 6)), (3, 1, (6, 4))):
        source = np.array([[11, 12, 13], [14, 0, 16], [17, 18, 19]],
                          dtype=np.uint16).reshape(height, width, 3)
        validity = np.array([True, True, False]).reshape(height, width)
        yield (f"bilinear_degenerate_{height}x{width}_nodata_mask", source,
               validity, 0, "bilinear", (0, width / shape[1], 0,
                                        0, 0, height / shape[0]), shape)


def expected(source, source_validity, nodata, interpolation, transform, shape,
             output_fill=999, nodata_policy="any_band", coordinates=None):
    height, width, bands = source.shape
    if height == 1 or width == 1:
        interpolation = "nearest"
    output = np.full((*shape, bands), output_fill, dtype=source.dtype)
    validity = np.zeros(shape, dtype=bool)
    status = np.empty(shape, dtype=np.uint8)
    for row in range(shape[0]):
        for column in range(shape[1]):
            x = (
                transform[0]
                + transform[1] * (column + 0.5)
                + transform[2] * (row + 0.5)
            )
            y = (
                transform[3]
                + transform[4] * (column + 0.5)
                + transform[5] * (row + 0.5)
            )
            if coordinates is not None:
                x, y = coordinates[row, column]
            covered = 0 <= x < width and 0 <= y < height
            if interpolation == "nearest":
                neighbors = [(math.floor(y), math.floor(x), 1.0)]
            else:
                x -= 0.5
                y -= 0.5
                x0, y0 = math.floor(x), math.floor(y)
                dx, dy = x - x0, y - y0
                neighbors = [
                    (y0 + j, x0 + i, wx * wy)
                    for j, wy in ((0, 1.0 - dy), (1, dy))
                    for i, wx in ((0, 1.0 - dx), (1, dx))
                    if wx * wy != 0.0
                ]
            neighbors = [(r, c, weight) for r, c, weight in neighbors
                         if 0 <= r < height and 0 <= c < width]
            def valid(r, c):
                return source_validity[r, c] and not (
                    nodata is not None and (all if nodata_policy == "all_bands" else any)(
                        math.isnan(value) if math.isnan(nodata) else value == nodata
                        for value in source[r, c]))

            mapped = (math.floor(y + (0.5 if interpolation == "bilinear" else 0)),
                      math.floor(x + (0.5 if interpolation == "bilinear" else 0)))
            neighbors = [(r, c, weight) for r, c, weight in neighbors if valid(r, c)]
            if not covered:
                status[row, column] = 1
            elif not valid(*mapped) or not neighbors:
                status[row, column] = 2
            else:
                values = sum(
                    source[r, c].astype(np.float64) * weight
                    for r, c, weight in neighbors
                )
                values /= sum(weight for _, _, weight in neighbors)
                if interpolation == "nearest":
                    output[row, column] = source[neighbors[0][0], neighbors[0][1]]
                elif np.issubdtype(source.dtype, np.integer):
                    output[row, column] = np.rint(values).astype(source.dtype)
                else:
                    output[row, column] = values.astype(source.dtype)
                validity[row, column] = True
                status[row, column] = 0
    return output, validity, status
