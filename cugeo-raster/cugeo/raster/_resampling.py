# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Python imagery method normalization and native ID translation."""

from __future__ import annotations

import operator
from collections.abc import Collection
from inspect import getattr_static
from typing import Any

import numpy as np

from ._ffi.errors import UnsupportedError
from .enums import Resampling


_IMAGERY = {Resampling.nearest: 1, Resampling.bilinear: 2}
_OVERVIEW = {Resampling.nearest: 1}


def normalize(value: Any) -> Resampling:
    """Return a canonical integer-scalar method; reject booleans and arrays.

    Noninteger inputs raise TypeError; unknown IDs raise ValueError.
    """
    message = (
        "resampling must be a Resampling member or an integer scalar; "
        "booleans and arrays are not accepted"
    )
    absent = object()
    protocols = (
        "__array__", "__array_interface__", "__array_struct__",
        "__cuda_array_interface__", "__dlpack__",
    )
    if isinstance(value, (bool, np.bool_, np.ndarray)) or (
        not isinstance(value, (int, np.integer))
        and any(getattr_static(value, protocol, absent) is not absent for protocol in protocols)
    ):
        raise TypeError(message)
    try:
        number = operator.index(value)
    except TypeError as error:
        raise TypeError(message) from error
    return Resampling(number)


def admit(
    value: Any,
    operation: str,
    methods: Collection[Resampling] = (Resampling.nearest, Resampling.bilinear),
) -> Resampling:
    """Normalize and refuse unavailable methods with missing-capability code 2."""
    method = normalize(value)
    if method not in methods:
        failure = UnsupportedError(
            f"{operation}: resampling {method.name} is unavailable (missing capability)",
            context={"origin": "binding"},
        )
        failure.code = 2
        raise failure
    return method


def imagery_id(method: Resampling) -> int:
    return _IMAGERY[method]


def imagery_method(native_id: int) -> Resampling:
    for method, value in _IMAGERY.items():
        if value == native_id:
            return method
    raise ValueError(f"unknown native imagery method: {native_id}")


def overview_id(method: Resampling) -> int:
    return _OVERVIEW[method]
