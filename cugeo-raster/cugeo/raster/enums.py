# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public raster enumerations."""

import enum

__all__ = ["Resampling", "TransformMethod"]


class Resampling(enum.IntEnum):
    """Rasterio 1.4.4 method IDs; recognition does not imply execution support."""

    nearest = 0
    bilinear = 1
    cubic = 2
    cubic_spline = 3
    lanczos = 4
    average = 5
    mode = 6
    gauss = 7
    max = 8
    min = 9
    med = 10
    q1 = 11
    q3 = 12
    sum = 13
    rms = 14


class TransformMethod(enum.Enum):
    """Dataset coordinate metadata selection."""

    affine = "transform"
    rpcs = "rpcs"
