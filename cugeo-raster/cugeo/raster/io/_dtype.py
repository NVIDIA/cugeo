# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ordinary read dtype spelling and effective-destination admission."""


def normalize(value):
    import numpy as np

    if value is None:
        return None
    try:
        return np.dtype(value)
    except (TypeError, ValueError) as error:
        raise TypeError("out_dtype must be a recognized NumPy dtype") from error


def check_plan_conflict(requests, dtype):
    """Reject normalized execution dtypes that conflict with a frozen plan."""
    from .._core import ReadBatchPlan

    if isinstance(requests, ReadBatchPlan) and dtype is not None and any(
            schema.dtype != dtype.name or not dtype.isnative for schema in requests._schemas):
        raise ValueError("out_dtype conflicts with the immutable read plan")


def admit(dtype):
    from .._ffi.errors import ErrorCode, UnsupportedError
    from .._ffi.structures import _NATIVE_SAMPLE_TYPES

    if dtype.kind not in "iufc" or dtype.subdtype is not None:
        raise TypeError("pixel destination must be a scalar numeric dtype")
    if not dtype.isnative or dtype.name not in _NATIVE_SAMPLE_TYPES:
        raise UnsupportedError("read destination dtype is outside the native six-type domain",
                               code=ErrorCode.UNSUPPORTED, context={"origin": "binding"})
    return dtype
