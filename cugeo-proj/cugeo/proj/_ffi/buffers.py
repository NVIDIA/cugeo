# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ctypes as ct
from typing import Any

from .structures import _Bitmap, _Buffer, _Status

def _host_buffer(array: Any) -> _Buffer:
    stride = array.strides[0] if array.size else 8
    return _Buffer(
        ct.sizeof(_Buffer),
        0,
        int(array.ctypes.data),
        0 if array.size == 0 else (array.size - 1) * stride + 8,
        0,
        stride,
        array.size,
    )

def _unused_buffer() -> _Buffer:
    return _Buffer(ct.sizeof(_Buffer), 0, None, 0, 0, 0, 0)


def _optional_status(status: _Status | None) -> Any:
    """A pointer to ``status``, or a null pointer when it is ``None``."""

    return ct.POINTER(_Status)() if status is None else ct.pointer(status)


def _status(array: Any) -> _Status:
    stride = array.strides[0] if array.size else 1
    return _Status(
        ct.sizeof(_Status),
        0,
        ct.cast(int(array.ctypes.data), ct.POINTER(ct.c_uint8)),
        array.nbytes,
        0,
        stride,
        array.size,
    )


def _bitmap(array: Any, count: int, bit_offset: int = 0) -> _Bitmap:
    return _Bitmap(
        ct.sizeof(_Bitmap),
        0,
        ct.cast(int(array.ctypes.data), ct.POINTER(ct.c_uint8)),
        array.nbytes,
        bit_offset,
        count,
    )

def _device_buffer(array: Any) -> _Buffer:
    base = int(array.data.mem.ptr)
    offset = int(array.data.ptr) - base
    stride = int(array.strides[0]) if array.size else int(array.dtype.itemsize)
    return _Buffer(
        ct.sizeof(_Buffer),
        0,
        base,
        int(array.data.mem.size),
        offset,
        stride,
        int(array.size),
    )


def _device_status(array: Any) -> _Status:
    base = int(array.data.mem.ptr)
    offset = int(array.data.ptr) - base
    stride = int(array.strides[0]) if array.size else 1
    return _Status(
        ct.sizeof(_Status),
        0,
        ct.cast(base, ct.POINTER(ct.c_uint8)),
        int(array.data.mem.size),
        offset,
        stride,
        int(array.size),
    )


def _device_output_bitmap(input_bitmap: Any) -> Any:
    """Allocate a zeroed output bitmap that spans whole 4-byte words."""

    import cupy as cp

    return cp.zeros(-(-int(input_bitmap.size) // 4) * 4, dtype=cp.uint8)


def _device_bitmap(array: Any, count: int) -> _Bitmap:
    base = int(array.data.mem.ptr)
    offset = int(array.data.ptr) - base
    if offset:
        raise ValueError(
            "sliced device bitmap adapters must supply bit_offset explicitly"
        )
    if array.ndim != 1 or (array.size and int(array.strides[0]) != 1):
        raise ValueError("packed device validity must be contiguous")
    return _Bitmap(
        ct.sizeof(_Bitmap),
        0,
        ct.cast(base, ct.POINTER(ct.c_uint8)),
        int(array.data.mem.size),
        0,
        count,
    )
