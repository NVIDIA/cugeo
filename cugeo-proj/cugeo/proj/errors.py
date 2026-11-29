# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public exceptions raised for cugeo-proj C application binary interface errors."""


class CugeoProjError(Exception):
    """Base class for errors returned by the cugeo-proj native library."""


class _CugeoProjValueError(CugeoProjError, ValueError):
    """Preserve the value-error behavior of existing native call failures."""


class InvalidArgumentError(_CugeoProjValueError):
    """A native call received an invalid argument or descriptor."""


class InvalidCrsError(_CugeoProjValueError):
    """The runtime PROJ refuses a CRS definition."""


class UnsupportedError(_CugeoProjValueError):
    """A valid request cugeo-proj does not execute: an unimplemented operation
    or option, a CRS definition PROJ accepts that the entry point cannot take,
    or a resolution record or recorded grid that the current PROJ database and
    resources do not reproduce."""


class MissingResourceError(_CugeoProjValueError):
    """An implemented operation needs a grid absent from the resource directory,
    including one removed after resolution."""


class ProjVersionRequiredError(_CugeoProjValueError):
    """CUDA preparation needs a newer runtime PROJ for exact semantics."""


class ProjError(_CugeoProjValueError):
    """PROJ failed unexpectedly or its database is unavailable."""


class BufferError(_CugeoProjValueError):
    """A native buffer descriptor is invalid or too small."""


class WorkspaceBusyError(_CugeoProjValueError):
    """The selected workspace still belongs to another execution."""


class CudaUnavailableError(CugeoProjError, RuntimeError):
    """The requested CUDA execution lane is unavailable."""


class CudaError(_CugeoProjValueError):
    """CUDA reported a launch or asynchronous execution failure."""


class CaptureError(_CugeoProjValueError):
    """CUDA stream capture is incompatible with the requested operation."""


class OutOfMemoryError(CugeoProjError, MemoryError):
    """Device memory is exhausted: the device resource reported exhaustion,
    or CUDA reported an out-of-memory error. Other CUDA failures raise
    ``CudaError``."""


class ResourceLimitError(CugeoProjError, MemoryError):
    """Known host preparation storage exceeds its explicit admission budget."""


class InternalError(_CugeoProjValueError):
    """The native library contained a panic or internal I/O failure."""
