# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validation and float64 widening of coordinate and validity arrays."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

_NAMES = ("x", "y", "z")


def _check_coordinates(values: Sequence[Any], is_complex: Any) -> None:
    for name, value in zip(_NAMES, values):
        if is_complex(value):
            raise TypeError(f"{name} must contain real numeric values")
        if value.ndim != 1 or (value.size and value.strides[0] <= 0):
            raise ValueError(
                f"{name} must be a one-dimensional array with positive stride"
            )
    if any(value.size != values[0].size for value in values):
        raise ValueError("coordinate lengths differ")


def _check_widened(values: Sequence[Any]) -> None:
    for name, value in zip(_NAMES, values):
        if value.size and value.strides[0] < 8:
            raise ValueError(
                f"{name} must be a one-dimensional array with positive stride"
            )


def is_device_array(value: Any) -> bool:
    return hasattr(value, "__cuda_array_interface__")


def host_coordinates(values: Sequence[Any]) -> tuple[Any, ...]:
    """Return one-dimensional float64 NumPy views or copies of ``values``."""

    import numpy as np

    arrays = tuple(np.asarray(value) for value in values)
    _check_coordinates(arrays, np.iscomplexobj)
    widened = tuple(np.asarray(value, dtype=np.float64) for value in arrays)
    _check_widened(widened)
    return widened


def host_validity(
    validity: Any | None, count: int, coordinates: Sequence[Any]
) -> Any | None:
    """Intersect explicit validity with every coordinate's NumPy mask.

    Return ``None`` when neither validity nor masks are supplied.
    """

    import numpy as np

    valid = None if validity is None else np.asarray(validity, dtype=np.bool_)
    if valid is not None and (valid.ndim != 1 or valid.size != count):
        raise ValueError(
            "validity must be one-dimensional and match the coordinate count"
        )
    for value in coordinates:
        mask = np.ma.getmask(value)
        if mask is not np.ma.nomask:
            unmasked = np.logical_not(mask)
            valid = unmasked if valid is None else valid & unmasked
    return valid


def device_coordinates(values: Sequence[Any], stream: Any) -> tuple[Any, ...]:
    """Return float64 CuPy arrays for matching NumPy or CuPy ``values``.

    Conversion and copies run on ``stream``.
    """

    import cupy as cp
    import numpy as np

    if not (
        all(isinstance(value, np.ndarray) for value in values)
        or all(isinstance(value, cp.ndarray) for value in values)
    ):
        raise TypeError(
            "coordinates must all be NumPy arrays or all be CuPy arrays"
        )
    _check_coordinates(values, lambda value: value.dtype.kind == "c")
    with stream:
        widened = tuple(cp.asarray(value, dtype=cp.float64) for value in values)
    _check_widened(widened)
    return widened


def device_validity(validity: Any | None, count: int, stream: Any) -> Any | None:
    if validity is None:
        return None
    import cupy as cp

    with stream:
        valid = cp.asarray(validity, dtype=cp.bool_)
    if valid.ndim != 1 or valid.size != count:
        raise ValueError(
            "validity must be one-dimensional and match the coordinate count"
        )
    return valid
