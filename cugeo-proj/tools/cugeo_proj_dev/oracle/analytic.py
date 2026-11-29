# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pure binary64 reference helpers for analytic hard cases."""

from __future__ import annotations

import math
import sys
from decimal import Decimal, localcontext


def reference_fma(first: float, second: float, addend: float) -> float:
    """Return a correctly rounded binary64 fused multiply-add reference."""
    with localcontext() as context:
        context.prec = 80
        return float(
            Decimal.from_float(first) * Decimal.from_float(second)
            + Decimal.from_float(addend)
        )


def compensated_hypot(first: float, second: float) -> float:
    """Mirror the canonical compensated binary64 CUDA radial sequence."""
    major = max(abs(first), abs(second))
    minor = min(abs(first), abs(second))
    if major == 0.0:
        return 0.0
    minor_squared = minor * minor
    total = reference_fma(major, major, minor_squared)
    root = math.sqrt(total)
    root_squared = root * root
    major_squared = major * major
    partial = reference_fma(-minor, minor, root_squared - major_squared)
    partial_sum = partial + reference_fma(root, root, -root_squared)
    correction = partial_sum - reference_fma(major, major, -major_squared)
    return root - correction / (2.0 * root)


def physical_radial_domain(dx: float, dy: float, limit: float) -> bool:
    """Apply the canonical public-metre radial boundary predicate."""
    major = max(abs(dx), abs(dy))
    minor = min(abs(dx), abs(dy))
    if not major <= limit:
        return False
    if major == 0.0:
        return True
    total = major * major + minor * minor
    limit_squared = limit * limit
    ambiguity = 32.0 * sys.float_info.epsilon * limit_squared
    if total < limit_squared - ambiguity:
        return True
    if total > limit_squared + ambiguity:
        return False
    return compensated_hypot(major, minor) <= limit


def unfused_multiply_add(first: float, second: float, addend: float) -> float:
    return first * second + addend


_DECIMAL_PI = Decimal(
    "3.141592653589793238462643383279502884197169399375105820974944592307816406286208998628034825342117068"
)


def _decimal_sin_small(value: Decimal) -> Decimal:
    term = value
    result = value
    index = 1
    while True:
        term *= -(value * value) / Decimal((2 * index) * (2 * index + 1))
        updated = result + term
        if updated == result:
            return result
        result = updated
        index += 1


def _decimal_atanh_small(value: Decimal) -> Decimal:
    square = value * value
    term = value
    result = value
    index = 1
    while True:
        term *= square
        updated = result + term / Decimal(2 * index + 1)
        if updated == result:
            return result
        result = updated
        index += 1


def _decimal_asin_small(value: Decimal) -> Decimal:
    """Return asin(value) without leaving the high-precision polar oracle."""
    result = value
    one = Decimal(1)
    for _ in range(20):
        sine = _decimal_sin_small(result)
        correction = (sine - value) / (one - sine * sine).sqrt()
        updated = result - correction
        if updated == result:
            return result
        result = updated
    return result
