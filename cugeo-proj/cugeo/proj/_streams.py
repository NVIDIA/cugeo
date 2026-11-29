# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CUDA stream admission and ownership for the allocating Python adapters."""

from __future__ import annotations

import ctypes as ct
import operator
from functools import wraps
from traceback import walk_tb
from typing import Any

_ABANDONED_STAGING: list[Any] = []


def _stream_handle(stream: Any) -> int:
    import numpy as np

    try:
        protocol = stream.__cuda_stream__
    except AttributeError:
        raw = getattr(stream, "ptr", stream)
        if isinstance(raw, ct.c_void_p):
            raw = 0 if raw.value is None else raw.value
    else:
        result = protocol()
        if not isinstance(result, tuple) or len(result) != 2:
            raise TypeError("__cuda_stream__ must return (version, integer handle)")
        version, raw = result
        if isinstance(version, (bool, np.bool_)):
            raise ValueError("__cuda_stream__ version must be 0")
        if operator.index(version) != 0:
            raise ValueError("__cuda_stream__ version must be 0")
    if isinstance(raw, (bool, np.bool_)):
        raise TypeError("CUDA stream handle must be an integer, excluding bool")
    value = operator.index(raw)
    if value < 0 or value > ct.c_size_t(-1).value:
        raise ValueError("CUDA stream handle must fit uintptr_t")
    return value


class _SelectedStream:
    """Retain the supplied owner while scoping CuPy work on its CUDA stream."""

    def __init__(self, stream: Any) -> None:
        if stream is not None:
            handle = _stream_handle(stream)
        import cupy as cp

        if stream is None:
            stream = cp.cuda.get_current_stream()
            handle = _stream_handle(stream)
        self.owner = stream
        self.ptr = handle
        self._staging_started = False
        self._scope = (
            cp.cuda.Stream.null if handle in (0, 1)
            else cp.cuda.Stream.ptds if handle == 2
            else cp.cuda.ExternalStream(handle)
        )

    def __enter__(self) -> Any:
        entered = self._scope.__enter__()
        self._staging_started = True
        return entered

    def __exit__(self, *args: Any) -> Any:
        return self._scope.__exit__(*args)


def _device_stream(method: Any) -> Any:
    @wraps(method)
    def enqueue(*args: Any, stream: Any = None, **kwargs: Any) -> Any:
        selected = _SelectedStream(stream)
        try:
            return method(*args, stream=selected, **kwargs)
        except BaseException as error:
            if not selected._staging_started:
                raise
            drained = False
            try:
                import cupy as cp

                if not cp.cuda.runtime.streamIsCapturing(selected.ptr):
                    selected._scope.synchronize()
                    drained = True
            except BaseException:
                pass
            if not drained:
                # Copy owner references before callers can clear the source frames.
                owners = tuple(
                    tuple(frame.f_locals.values())
                    for frame, _ in walk_tb(error.__traceback__)
                )
                _ABANDONED_STAGING.append((selected, owners))
            raise

    return enqueue
