# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ctypes as ct
import json
import pathlib
from decimal import Decimal
from typing import Any, NoReturn

from .._native import load_native_library
from ..errors import (
    BufferError,
    CaptureError,
    CudaError,
    CudaUnavailableError,
    InternalError,
    InvalidArgumentError,
    InvalidCrsError,
    MissingResourceError,
    OutOfMemoryError,
    ProjError,
    ProjVersionRequiredError,
    ResourceLimitError,
    UnsupportedError,
    WorkspaceBusyError,
)
from .signatures import configure_signatures
from .structures import _Error


_ERROR_TYPES = {
    1: InvalidArgumentError,
    2: UnsupportedError,
    3: ProjError,
    4: BufferError,
    5: WorkspaceBusyError,
    6: CudaUnavailableError,
    7: CudaError,
    8: CaptureError,
    9: InvalidCrsError,
    10: MissingResourceError,
    11: ProjVersionRequiredError,
    12: OutOfMemoryError,
    13: ResourceLimitError,
    255: InternalError,
}


def _library_path() -> pathlib.Path:
    return native_library_path()


_loaded: ct.CDLL | None = None


def native_library_path() -> pathlib.Path:
    """Selected native payload for consumers sharing cugeo-proj's authority.

    Selects an explicit override, then the configured Geometry image's provider,
    then installed or checkout payloads. An unavailable automatic CUDA runtime
    can select the intact installed host payload; explicit overrides and image
    providers never fall back. Retains that choice for every consumer.
    """
    return pathlib.Path(_lib()._name)


def _lib() -> ct.CDLL:
    global _loaded
    if _loaded is None:
        try:
            package = pathlib.Path(__file__).parent.parent
            lib = load_native_library(package, package.parents[1])
            lib.cugeo_proj_abi_version.argtypes = []
            lib.cugeo_proj_abi_version.restype = ct.c_uint32
            observed = lib.cugeo_proj_abi_version()
            if observed != 12:
                raise ImportError(f"cugeo-proj ABI {observed} is incompatible with ABI 12")
            configure_signatures(lib)
        except (OSError, AttributeError) as error:
            raise ImportError(f"cannot load selected cugeo-proj native payload: {error}") from error
        _loaded = lib
    return _loaded


def _error() -> _Error:
    value = _Error()
    value.abi_size = ct.sizeof(_Error)
    return value


def _check(result: int, error: _Error) -> None:
    if result == 0:
        return
    message = bytes(error.message).split(b"\0", 1)[0].decode("utf-8", "replace")
    exception_type = _ERROR_TYPES.get(result, InternalError)
    raise exception_type(message)


def _integer_text(value: int) -> str:
    # Decimal's exact integer conversion does not use Python's configurable
    # integer-string digit limit or change that process-wide setting.
    return str(Decimal(value))


def _epsg(value: str | int) -> int | None:
    """Return the EPSG code of ``value``, an integer or ``'EPSG:<digits>'``,
    and ``None`` for any other string.

    Raises ``UnsupportedError`` for a value that is neither an integer nor a
    string.
    """

    if isinstance(value, int):
        return value
    if isinstance(value, str):
        authority, _, code = value.partition(":")
        if authority.upper() == "EPSG" and code.isascii() and code.isdigit():
            return int(Decimal(code))
        return None
    raise UnsupportedError("CRS must be an EPSG integer or a CRS definition string")


def _refuse_unregistered(definitions: tuple[str | int, ...], message: str) -> NoReturn:
    """Refuse a CRS pair that no registered operation serves.

    Raises ``InvalidCrsError`` when the runtime PROJ refuses one of
    ``definitions``, ``ProjError`` when PROJ cannot judge one, and
    ``UnsupportedError`` with ``message`` otherwise. Each integer is read as an
    EPSG code.
    """

    for definition in definitions:
        _raise_unless_proj_creates(
            "EPSG:" + _integer_text(definition) if isinstance(definition, int) else definition
        )
    raise UnsupportedError(message)


def _raise_unless_proj_creates(definition: str) -> None:
    """Raise when operation resolution, which asks PROJ, rejects the definition
    as an invalid CRS or a PROJ fault."""

    request = json.dumps({"source": definition, "target": definition}).encode()
    resolution = ct.c_void_p()
    error = _error()
    result = _lib().cugeo_proj_resolution_create(
        request, 0, 0, None,  ct.byref(resolution), ct.byref(error)
    )
    if resolution:
        _lib().cugeo_proj_resolution_release(resolution)
    if _ERROR_TYPES.get(result) in (InvalidCrsError, ProjError):
        _check(result, error)


def _string_call(function: Any, *prefix: Any) -> dict[str, Any]:
    required = ct.c_size_t()
    error = _error()
    _check(function(*prefix, None, 0, ct.byref(required), ct.byref(error)), error)
    output = ct.create_string_buffer(required.value)
    _check(
        function(*prefix, output, len(output), ct.byref(required), ct.byref(error)),
        error,
    )
    return json.loads(output.value)


def _current_cuda_context() -> int:
    driver = ct.CDLL("libcuda.so.1")
    context = ct.c_void_p()
    if driver.cuCtxGetCurrent(ct.byref(context)) != 0 or not context.value:
        raise RuntimeError("CUDA unavailable: no current CUDA context")
    return int(context.value)


def capabilities() -> dict[str, Any]:
    return _string_call(_lib().cugeo_proj_capabilities)


def built_with_cuda() -> bool:
    """Return whether the loaded library was compiled with the CUDA backend.

    False means a host-only build: every CUDA entry point raises
    ``CudaUnavailableError``. True says nothing about a device, driver or
    context; CUDA execution can still raise ``CudaUnavailableError`` or
    ``CudaError``. Reads no CUDA state.
    """
    return bool(_lib().cugeo_proj_built_with_cuda())
