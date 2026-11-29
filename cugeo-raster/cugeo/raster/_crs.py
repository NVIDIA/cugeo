# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Complete CRS transport and horizontal-only operation admission."""

import ctypes as ct
import sys

from cugeo.proj import CRS
from cugeo.proj.errors import ResourceLimitError as CoordinateResourceLimitError
from cugeo.proj._ffi import structures as _coordinate_types

from ._ffi.errors import UnsupportedError, ResourceLimitError


_NORMALIZATION_CONTROLS = sys.getsizeof((None, None))+3*sys.getsizeof({0: None})


def normalize(value, *, memory_budget_bytes=None, retained_input_bytes=0):
    """Delegate complete normalization and its scalar admission to cugeo-proj.

    Only a value created here contributes preparation facts. Existing canonical
    metadata and its historical preparation remain caller storage.
    """
    existing = isinstance(value, CRS)
    try:
        crs = CRS.from_user_input(value, memory_budget_bytes=memory_budget_bytes,
            retained_input_bytes=retained_input_bytes+_NORMALIZATION_CONTROLS
                if memory_budget_bytes is not None else 0)
    except CoordinateResourceLimitError as cause:
        failure = ResourceLimitError('CRS preparation exceeds remaining capacity', code=8)
        facts = getattr(cause, 'memory_info', None)
        failure.receipt = dict(complete=False, crs_preparation=None if facts is None else dict(facts))
        raise failure from cause
    return crs, None if existing or memory_budget_bytes is None else crs.memory_info


def preparation_bytes(facts):
    return 0 if facts is None else facts['retained_bytes']


class _Transport(ct.c_char_p):
    __slots__ = ('_buffer',)

    def __new__(cls, buffer):
        return super().__new__(cls)

    def __init__(self, buffer):
        self._buffer = buffer
        super().__init__(ct.addressof(ct.c_char.from_buffer(buffer)))

    def __len__(self):
        return len(self._buffer)


_TRANSPORT_CONTROLS = (ct.sizeof(_coordinate_types._Error)+sys.getsizeof(_coordinate_types._Error())
    +sys.getsizeof(ct.c_size_t())+sys.getsizeof(ct.c_char())+sys.getsizeof(_Transport(bytearray(1)))
    +2*sys.getsizeof(memoryview(b""))+sys.getsizeof({0: None})+sys.getsizeof(bytearray())+1)


def transport_bytes(buffer):
    return len(buffer)+_TRANSPORT_CONTROLS


def _transport_failure(capacity, required):
    failure = ResourceLimitError("CRS transport exceeds remaining capacity", code=8)
    failure.receipt = dict(complete=False, crs_transport=dict(
        capacity_bytes=capacity, required_bytes=required,
        control_bytes=_TRANSPORT_CONTROLS, materialized_bytes=0,
        opaque_resources_bytes=None))
    return failure


def encode(crs, *, capacity_bytes=None):
    """Borrow complete UTF-8 transport with NUL and admitted query/view controls.

    Size queries precede payload growth. No Unicode or bytes copy is created.
    Opaque PROJ storage is unknown. Axes, units and components are kept.
    """
    if capacity_bytes is not None and _TRANSPORT_CONTROLS > capacity_bytes:
        raise _transport_failure(capacity_bytes, None)
    required = crs.to_wkt_into(version="WKT2_2019")
    if capacity_bytes is not None and required+_TRANSPORT_CONTROLS > capacity_bytes:
        raise _transport_failure(capacity_bytes, required+_TRANSPORT_CONTROLS)
    buffer = bytearray(required)
    crs.to_wkt_into(buffer, version="WKT2_2019")
    return _Transport(buffer)


def horizontal(value):
    """Normalize through the shared authority and admit a complete 2D CRS."""
    crs, _ = normalize(value)
    if crs.type_name not in ("Geographic 2D CRS", "Projected CRS") or len(crs.axis_info) != 2:
        error = UnsupportedError("operation requires a complete two-dimensional horizontal CRS")
        error.code = 2
        raise error
    return crs
