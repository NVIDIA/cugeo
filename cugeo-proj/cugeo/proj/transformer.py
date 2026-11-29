# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import os
from typing import Any

from ._arrays import (
    device_coordinates,
    device_validity,
    host_coordinates,
    host_validity,
    is_device_array,
)
from ._projection import _ProjectionBackend
from ._route import _RouteBackend
from .device_resource import DeviceResource
from .crs import CRS
from ._streams import _device_stream
from .execution import CudaExecution, _refuse_copy
from .errors import InvalidArgumentError
from .resolution import Resolution

# cugeo_proj_axis_order and cugeo_proj_executor in include/cugeo/proj/resolution.h.
_ALWAYS_XY = 0
_NATIVE = 1
_ROUTE = 2


def _record_axis(record: str) -> bool:
    """Read top-level axis metadata from a native-verified JSON C string."""

    text = record.split("\0", 1)[0].lstrip()
    if not text.startswith("{"):
        return True
    index, depth = 0, 0
    key_expected, seen, axis = True, False, True
    while index < len(text):
        char = text[index]
        if char == '"':
            if depth == 1 and key_expected:
                key, index = json.decoder.scanstring(text, index + 1)
                key_expected = False
                if key == "always_xy":
                    if seen:
                        raise InvalidArgumentError("duplicate recorded always_xy")
                    seen = True
                    start = text.index(":", index) + 1
                    while text[start] in " \t\r\n":
                        start += 1
                    if text.startswith("true", start):
                        axis = True
                    elif text.startswith("false", start):
                        axis = False
                    else:
                        raise InvalidArgumentError("recorded always_xy must be a Boolean")
                continue
            index += 1
            while text[index] != '"':
                index += 2 if text[index] == "\\" else 1
        elif char in "[{":
            depth += 1
        elif char in "]}":
            depth -= 1
        elif char == "," and depth == 1:
            key_expected = True
        index += 1
    return axis


class Transformer:
    """Transform coordinates between two CRSs with the operation PROJ selects.

    Execution requires equal source and target ordinate counts, two or three.
    An admitted pair takes ``x`` and ``y``, plus ``z`` for three dimensions.
    A two-dimensional pair executes as
    a registered projection plan when one executes the selected operation in
    ``always_xy`` order and PROJ applies that operation to every row, and
    otherwise as a typed route of datum, unit and projection steps. When PROJ
    chooses an operation for each point and chooses one over the rows, rows
    outside that region fail with ``OUT_OF_DOMAIN``; ``explain()`` states the
    region as ``pick_region``. When it chooses several, each row runs PROJ's
    choice for it; ``explain()`` states them as ``row_choice``.
    """

    __reduce_ex__ = _refuse_copy

    def __init__(
        self,
        source: str | int | CRS,
        target: str | int | CRS,
        *,
        always_xy: bool = True,
        area_of_interest: tuple[float, float, float, float] | None = None,
        resource_directory: str | os.PathLike[str] | None = None,
        operation: str | dict[str, Any] | None = None,
        epoch: float | None = None,
        reference_epoch: bool = False,
        device_resource: DeviceResource | None = None,
    ):
        self._backend: Any = None
        self._resolution: Resolution | None = None
        resolution = Resolution.resolve(
            source,
            target,
            area_of_interest=area_of_interest,
            resource_directory=resource_directory,
            operation=operation,
            epoch=epoch,
            reference_epoch=reference_epoch,
        )
        self._adopt(
            resolution,
            always_xy=always_xy,
            owned=True,
            device_resource=device_resource,
        )

    @classmethod
    def from_crs(
        cls,
        source: str | int | CRS,
        target: str | int | CRS,
        *,
        always_xy: bool = True,
        area_of_interest: tuple[float, float, float, float] | None = None,
        resource_directory: str | os.PathLike[str] | None = None,
        operation: str | dict[str, Any] | None = None,
        epoch: float | None = None,
        reference_epoch: bool = False,
        device_resource: DeviceResource | None = None,
    ) -> "Transformer":
        """Resolve ``source`` to ``target`` and prepare execution.

        ``area_of_interest`` is ``(west, south, east, north)`` in degrees.
        ``resource_directory`` is the only directory searched for grids.
        ``operation`` pins an operation authority code such as ``"EPSG:1173"``.
        ``epoch`` is the decimal year of every row in a time-dependent
        operation, and ``reference_epoch`` selects the frame's reference epoch.
        Each CRS definition is read as PROJ's ``proj_create_crs_to_crs`` reads
        it. A definition with a coordinate epoch, such as
        ``"EPSG:9989@2020.0"``, supplies the epoch; a different ``epoch`` or
        ``reference_epoch`` raises ``InvalidArgumentError``.

        ``device_resource`` makes CUDA preparation and workspaces allocate
        from it; the transformer then prepares at construction, in the
        resource's context, which must be current. Without it, preparation
        uses ``cudaMalloc`` when the first device call needs it.
        """

        return cls(
            source,
            target,
            always_xy=always_xy,
            area_of_interest=area_of_interest,
            resource_directory=resource_directory,
            operation=operation,
            epoch=epoch,
            reference_epoch=reference_epoch,
            device_resource=device_resource,
        )

    @classmethod
    def from_resolution(
        cls,
        resolution: Resolution,
        *,
        always_xy: bool = True,
        device_resource: DeviceResource | None = None,
    ) -> "Transformer":
        """Execute an existing resolution. The caller keeps ownership of
        ``resolution`` and must not close it while this transformer is open."""

        transformer = cls.__new__(cls)
        transformer._backend = None
        transformer._resolution = None
        transformer._adopt(
            resolution,
            always_xy=always_xy,
            owned=False,
            device_resource=device_resource,
        )
        return transformer

    @classmethod
    def from_record(
        cls,
        record: str | dict[str, Any],
        *,
        resource_directory: str | os.PathLike[str] | None = None,
        always_xy: bool | None = None,
        device_resource: DeviceResource | None = None,
    ) -> "Transformer":
        """Load and verify a record, preserving its execution axis order.

        ``always_xy`` overrides the recorded convention. A bare resolution
        record without a convention defaults to XY order. A duplicate or
        non-Boolean recorded convention raises ``InvalidArgumentError``.
        """

        resolution = Resolution.from_record(
            record, resource_directory=resource_directory
        )
        try:
            recorded_axis = (
                _record_axis(record) if isinstance(record, str)
                else record.get("always_xy", True)
            )
            if not isinstance(recorded_axis, bool):
                raise InvalidArgumentError("recorded always_xy must be a Boolean")
            if always_xy is None:
                always_xy = recorded_axis
        except BaseException:
            resolution.close()
            raise
        transformer = cls.__new__(cls)
        transformer._backend = None
        transformer._resolution = None
        transformer._adopt(
            resolution,
            always_xy=always_xy,
            owned=True,
            device_resource=device_resource,
        )
        return transformer

    def _adopt(
        self,
        resolution: Resolution,
        *,
        always_xy: bool,
        owned: bool,
        device_resource: DeviceResource | None,
    ) -> None:
        try:
            self._dimensions = resolution._dimensions()
            axis_order = _ALWAYS_XY if always_xy else _NATIVE
            if resolution._executor(axis_order) == _ROUTE:
                self._backend = _RouteBackend(resolution, axis_order, device_resource)
            else:
                self._backend = _ProjectionBackend(resolution, device_resource)
        except BaseException:
            if owned:
                resolution.close()
            raise
        self._resolution = resolution
        self._owns_resolution = owned
        self._always_xy = bool(always_xy)

    @property
    def dimensions(self) -> int:
        """3 for a pair of three-dimensional CRSs, otherwise 2."""

        return self._dimensions

    def explain(self) -> dict[str, Any]:
        return self._live().explain()

    def prepared_explain(self) -> dict[str, Any]:
        return self._live().prepared_explain()

    def to_record(self) -> dict[str, Any]:
        """Return a record that ``from_record`` verifies and executes."""

        if self._resolution is None:
            raise ValueError("the transformer is closed")
        return {**self._resolution.record(), "always_xy": self._always_xy}

    def _coordinates(self, x: Any, y: Any, z: Any | None) -> tuple[Any, ...]:
        if self._dimensions == 3:
            if z is None:
                raise ValueError("this CRS pair is three-dimensional; supply z")
            return (x, y, z)
        if z is not None:
            raise ValueError("this CRS pair is two-dimensional; z is not accepted")
        return (x, y)

    @staticmethod
    def _select(
        result: tuple[Any, ...],
        failures: Any,
        return_status: bool,
        return_failures: bool,
    ) -> tuple[Any, ...]:
        selected = result[:-1]
        if return_status:
            selected += (result[-1],)
        if return_failures:
            selected += (failures(),)
        return selected

    def transform(
        self,
        x: Any,
        y: Any,
        z: Any | None = None,
        *,
        validity: Any | None = None,
        return_status: bool = False,
        return_failures: bool = False,
        stream: Any | None = None,
    ) -> tuple[Any, ...]:
        """Transform host or CuPy arrays.

        Returns the output coordinates, then the row statuses when
        ``return_status`` is set, then one ``RowFailure`` per row when
        ``return_failures`` is set. NumPy input runs through PROJ on the host.
        A host row is null if any ordinate is masked or ``validity`` excludes
        it. CuPy input runs on CUDA.
        """

        values = self._coordinates(x, y, z)
        device = [is_device_array(value) for value in values]
        if any(device) and not all(device):
            raise TypeError(
                "coordinates must all be host arrays or all be CuPy arrays"
            )
        if all(device):
            return self.transform_device(
                *values[:2],
                values[2] if len(values) == 3 else None,
                validity=validity,
                return_status=return_status,
                return_failures=return_failures,
                stream=stream,
            )
        source_values = values
        values = host_coordinates(source_values)
        valid = host_validity(validity, values[0].size, source_values)
        result = self._live().transform_host(values, valid, return_failures)
        return self._select(
            result[:-1], lambda: result[-1], return_status, return_failures
        )

    def transform_device(
        self,
        x: Any,
        y: Any,
        z: Any | None = None,
        *,
        validity: Any | None = None,
        return_status: bool = False,
        return_failures: bool = False,
        stream: Any | None = None,
    ) -> tuple[Any, ...]:
        """Run on CUDA, wait, and return CuPy arrays in the order that
        ``transform`` uses."""

        execution = self.enqueue_device(
            x,
            y,
            z,
            validity=validity,
            stream=stream,
            return_failures=return_failures,
        )
        try:
            result = execution.wait()
            return self._select(
                result, lambda: execution.failures(), return_status, return_failures
            )
        finally:
            execution.close()

    @_device_stream
    def enqueue_device(
        self,
        x: Any,
        y: Any,
        z: Any | None = None,
        *,
        validity: Any | None = None,
        stream: Any | None = None,
        return_failures: bool = False,
    ) -> CudaExecution:
        """Allocate adapter storage, enqueue on CUDA, and return an execution.

        This convenience adapter may convert or copy inputs, allocate outputs,
        pack validity, and grow the workspace before it calls the allocation-free
        native enqueue function. With ``return_failures`` the execution also
        collects one ``RowFailure`` per row for ``failures()``; without it no
        cause is computed.
        """

        source_values = self._coordinates(x, y, z)
        values = device_coordinates(source_values, stream)
        valid = device_validity(validity, int(values[0].size), stream)
        owners = [*source_values, *values, validity, valid, stream]
        return self._live().enqueue(values, valid, stream, owners, return_failures)

    def _live(self) -> Any:
        if self._backend is None:
            raise ValueError("the transformer is closed")
        return self._backend

    def __enter__(self) -> "Transformer":
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()

    def close(self) -> None:
        if self._backend is not None:
            self._backend.close()
            self._backend = None
        if self._resolution is not None:
            if self._owns_resolution:
                self._resolution.close()
            self._resolution = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
