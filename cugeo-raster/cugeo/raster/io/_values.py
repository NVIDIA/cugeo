# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Owned ordinary metadata values; enum representation grants no codec capability."""

from collections import UserDict
from enum import IntEnum
from typing import NamedTuple


class Profile(UserDict):
    """Shallow mutable metadata copy; item assignment rejects the obsolete affine key."""

    defaults = {}

    def __init__(self, data=(), **kwds):
        super().__init__()
        values = self.defaults.copy()
        values.update(data)
        values.update(kwds)
        self.data.update(values)

    def __setitem__(self, key, value):
        if key == "affine":
            raise TypeError("affine key is prohibited")
        self.data[key] = value


class BoundingBox(NamedTuple):
    """Immutable (left, bottom, right, top) coordinates in the source CRS and units."""

    left: float
    bottom: float
    right: float
    top: float


class ColorInterp(IntEnum):
    """Rasterio color names and integer values, independent of native admission."""

    undefined = 0
    gray = 1
    grey = 1
    palette = 2
    red = 3
    green = 4
    blue = 5
    alpha = 6
    hue = 7
    saturation = 8
    lightness = 9
    cyan = 10
    magenta = 11
    yellow = 12
    black = 13
    Y = 14
    Cb = 15
    Cr = 16
    pan = 17
    coastal = 18
    rededge = 19
    nir = 20
    swir = 21
    mwir = 22
    lwir = 23
    tir = 24
    other_ir = 25
    sar_ka = 30
    sar_k = 31
    sar_ku = 32
    sar_x = 33
    sar_c = 34
    sar_s = 35
    sar_l = 36
    sar_p = 37
