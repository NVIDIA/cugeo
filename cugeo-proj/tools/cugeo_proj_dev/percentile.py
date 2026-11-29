# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Linearly interpolated percentiles of measured samples."""

from __future__ import annotations

from typing import Sequence


def percentile(values: Sequence[float], fraction: float) -> float | None:
    """Return the *fraction* quantile of *values*, or ``None`` for no values.

    *fraction* lies in [0, 1]. The quantile interpolates linearly between the
    sorted values at position ``fraction * (len(values) - 1)``.
    """
    if not values:
        return None
    ordered = sorted(values)
    position = fraction * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight
