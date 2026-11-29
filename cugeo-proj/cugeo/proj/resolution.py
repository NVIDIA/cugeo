# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolution of CRS pairs to one PROJ operation."""

from __future__ import annotations

import ctypes as ct
import json
import os
from typing import Any

from ._ffi.library import _check, _error, _integer_text, _lib, _string_call
from ._ffi.structures import RowFailure
from .crs import CRS
from .execution import _refuse_copy


def _epoch(epoch: float | None, reference_epoch: bool) -> dict[str, str] | None:
    if reference_epoch:
        if epoch is not None:
            raise ValueError("supply either epoch or reference_epoch, not both")
        return {"choice": "reference_epoch"}
    if epoch is None:
        return None
    return {"choice": "supplied", "decimal_year": repr(float(epoch))}


def _pin(operation: str | dict[str, Any] | None) -> dict[str, Any] | None:
    if operation is None or isinstance(operation, dict):
        return operation
    return {"pin": "authority", "code": operation}


def _crs(value: str | int | CRS) -> str:
    if isinstance(value, CRS):
        return value.to_wkt("WKT2_2019")
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise TypeError("CRS must be an EPSG integer or CRS string")
    return "EPSG:" + _integer_text(value) if isinstance(value, int) else value


class Resolution:
    """One PROJ operation selected for a CRS pair.

    ``Transformer.from_crs`` resolves its CRS pair internally. Use this class
    to inspect the selection or to save it as a record before execution.
    """

    __reduce_ex__ = _refuse_copy

    def __init__(self, handle: ct.c_void_p):
        self._handle = handle

    @classmethod
    def resolve(
        cls,
        source: str | int | CRS,
        target: str | int | CRS,
        *,
        area_of_interest: tuple[float, float, float, float] | None = None,
        resource_directory: str | os.PathLike[str] | None = None,
        operation: str | dict[str, Any] | None = None,
        epoch: float | None = None,
        reference_epoch: bool = False,
    ) -> "Resolution":
        """Resolve a CRS pair. ``operation`` pins an operation authority code
        or a candidate; ``epoch`` is a batch decimal year."""

        request: dict[str, Any] = {"source": _crs(source), "target": _crs(target)}
        if area_of_interest is not None:
            request["area_of_interest"] = [float(value) for value in area_of_interest]
        if resource_directory is not None:
            request["resource_directory"] = os.fspath(resource_directory)
        if (value := _pin(operation)) is not None:
            request["pin"] = value
        if (value := _epoch(epoch, reference_epoch)) is not None:
            request["epoch"] = value
        handle = ct.c_void_p()
        error = _error()
        _check(
            _lib().cugeo_proj_resolution_create(
                json.dumps(request).encode(), 0, 0, None,  ct.byref(handle), ct.byref(error)
            ),
            error,
        )
        return cls(handle)

    @classmethod
    def from_record(
        cls,
        record: str | dict[str, Any],
        *,
        resource_directory: str | os.PathLike[str] | None = None,
    ) -> "Resolution":
        """Load and verify a resolved-operation record."""

        text = record if isinstance(record, str) else json.dumps(record)
        directory = (
            None if resource_directory is None else os.fspath(resource_directory).encode()
        )
        handle = ct.c_void_p()
        error = _error()
        _check(
            _lib().cugeo_proj_resolution_load_record(
                text.encode(), directory, ct.byref(handle), ct.byref(error)
            ),
            error,
        )
        return cls(handle)

    def explain(self) -> dict[str, Any]:
        return _string_call(_lib().cugeo_proj_resolution_explain, self._live())

    def record(self) -> dict[str, Any]:
        return _string_call(_lib().cugeo_proj_resolution_record, self._live())

    def _dimensions(self) -> int:
        dimensions = ct.c_uint32()
        error = _error()
        _check(
            _lib().cugeo_proj_resolution_dimensions(
                self._live(), ct.byref(dimensions), ct.byref(error)
            ),
            error,
        )
        return int(dimensions.value)

    def _executor(self, axis_order: int) -> int:
        executor = ct.c_uint32()
        error = _error()
        _check(
            _lib().cugeo_proj_resolution_executor(
                self._live(), axis_order, 0, 0, None,  ct.byref(executor), ct.byref(error)
            ),
            error,
        )
        return int(executor.value)

    def _live(self) -> ct.c_void_p:
        if not self._handle:
            raise ValueError("the resolution is closed")
        return self._handle

    def close(self) -> None:
        if self._handle:
            _lib().cugeo_proj_resolution_release(self._handle)
            self._handle = ct.c_void_p()

    def __enter__(self) -> "Resolution":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
