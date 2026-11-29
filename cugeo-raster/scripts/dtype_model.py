# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent rational/IEEE storage model for read-conversion oracles."""

import math
import struct
from fractions import Fraction
import numpy as np

def integer_result(value, dtype):
    limits = np.iinfo(dtype)
    if math.isnan(value):
        return 0
    if value <= limits.min:
        return int(limits.min)
    if value >= limits.max:
        return int(limits.max)
    magnitude = abs(Fraction(float(value)))
    rounded = (2 * magnitude.numerator + magnitude.denominator) // (
        2 * magnitude.denominator
    )
    return int(math.copysign(rounded, value))


def converted(value, dtype):
    if np.dtype(dtype).kind in "iu":
        return integer_result(value, dtype)
    if dtype == "float64":
        return float(value)
    if abs(value) > float.fromhex("0x1.fffffep+127"):
        return math.copysign(math.inf, value)
    return struct.unpack("f", struct.pack("f", value))[0]


def classify_integer(value, observed, source, destination):
    expected = integer_result(value, destination)
    if observed == expected:
        return None
    if source == "float32" and destination == "int32" and math.isnan(value):
        assert observed == np.iinfo("int32").min and expected == 0
        return "missing_nan_guard"
    if source == "float32" and destination == "int16" and math.isnan(value):
        assert observed == -32768 and expected == 0
        return "vectorized_nan_clamp"
    assert np.dtype(source).kind == "f" and math.isfinite(value), (source, destination, value, observed, expected)
    shifted = np.array(value, dtype=source) + np.array(math.copysign(0.5, value), dtype=source)
    exact_shift = Fraction(float(value)) + Fraction(1 if value >= 0 else -1, 2)
    assert Fraction(float(shifted)) != exact_shift
    assert observed == integer_result(math.trunc(float(shifted)), destination)
    return "inexact_half_addition"
