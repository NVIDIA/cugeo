# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exception types shared by the Python/native boundary."""

from __future__ import annotations

import ctypes as ct
import enum
import sys
import warnings
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from copy import deepcopy
from typing import Any

from .structures import _Error


class ErrorCode(enum.IntEnum):
    """The native ``cugeo_raster_error_code`` values of ``raster.h``."""

    SUCCESS = 0
    INVALID_ARGUMENT = 1
    UNSUPPORTED = 2
    BUFFER_ERROR = 3
    IO_ERROR = 4
    CUDA_UNAVAILABLE = 5
    CUDA_ERROR = 6
    WOULD_BLOCK = 7
    RESOURCE_LIMIT = 8
    INTERNAL_ERROR = 255


class CugeoRasterError(RuntimeError):
    """Raster failure with native/binding code, owned diagnostics and optional receipt."""

    code: int | None = None

    def __init__(self, *args: Any, code: int | None = None,
                 context: Mapping[str, Any] | None = None) -> None:
        super().__init__(*args)
        if code is not None:
            self.code = code
        self.context = deepcopy(dict(context or {}))


class UnsupportedError(CugeoRasterError):
    pass


class RasterioError(CugeoRasterError):
    pass


class RasterIOError(RasterioError, OSError):
    pass


RasterioIOError = RasterIOError


class CRSError(CugeoRasterError, ValueError):
    pass


class RPCError(CugeoRasterError, ValueError):
    pass


class WindowError(CugeoRasterError):
    """Window syntax or geometry failure; native failures retain ``code``."""


class WindowEvaluationError(CugeoRasterError, ValueError):
    pass


class DatasetIOShapeError(RasterioError):
    pass


class UnsupportedOperation(UnsupportedError, RasterioError):
    pass


class WarpOptionsError(RasterioError):
    pass


class WarpOperationError(RasterioError):
    pass


class DriverCapabilityError(UnsupportedError, RasterioError, ValueError):
    pass


class ResourceLimitError(CugeoRasterError):
    pass


class NotGeoreferencedWarning(UserWarning):
    pass


class NodataShadowWarning(UserWarning):
    pass


def warn_nodata_shadow(count: int) -> None:
    """Present each admitted dataset-band flag at the ordinary caller's site."""
    if not count:
        return
    level, frame = 1, sys._getframe()
    while frame is not None:
        module = frame.f_globals.get("__name__", "")
        if not (module.startswith("cugeo.raster.") or module == "contextlib"):
            break
        level += 1
        frame = frame.f_back
    del frame
    for _ in range(count):
        warnings.warn("The dataset's nodata masks shadow its alpha band.",
                      NodataShadowWarning, stacklevel=level)


class OrthorectifyFileError(CugeoRasterError):
    """File execution failure carrying the native partial receipt."""

    def __init__(self, message: str, receipt: dict[str, Any]) -> None:
        super().__init__(message)
        self.receipt = receipt


class _UnsupportedFileError(OrthorectifyFileError, UnsupportedError):
    pass


class _ResourceFileError(OrthorectifyFileError, ResourceLimitError):
    pass


class ReadBatchError(CugeoRasterError):
    """Runtime batch failure carrying typed partial results and receipt."""

    def __init__(self, message: str, batch: Any) -> None:
        super().__init__(message)
        self.batch = batch
        self.outputs = batch.outputs
        self.results = batch.results
        self.receipt = batch.receipt


class _UnsupportedReadBatchError(ReadBatchError, UnsupportedError):
    pass


class _ResourceReadBatchError(ReadBatchError, ResourceLimitError):
    pass


class Jpeg2000RejectedError(CugeoRasterError):
    """Direct-route rejection with a machine-readable native receipt."""

    def __init__(self, message: str, receipt: Any) -> None:
        super().__init__(message)
        self.receipt = receipt


class _UnsupportedJpeg2000Error(Jpeg2000RejectedError, UnsupportedError):
    pass


class _ResourceJpeg2000Error(Jpeg2000RejectedError, ResourceLimitError):
    pass


class DeviceReadSubmissionError(CugeoRasterError):
    """Submission failure with the complete ordered normalized result array."""

    def __init__(self, message: str, results: tuple[Any, ...]) -> None:
        super().__init__(message)
        self.results = results


class _UnsupportedSubmissionError(DeviceReadSubmissionError, UnsupportedError):
    pass


class _ResourceSubmissionError(DeviceReadSubmissionError, ResourceLimitError):
    pass


@contextmanager
def operation_context(operation: str, *, invalid=None, buffer=None, unsupported=None,
                      io=None, cuda=None):
    """Present established raster causes at their semantic operation boundary."""
    try:
        yield
    except CugeoRasterError as failure:
        failure.context.setdefault("operation", operation)
        selected = None
        if "error_record_code" in failure.context:
            raise
        if type(failure) in (CugeoRasterError, RasterIOError):
            selected = {1: invalid, 3: buffer, 4: io, 6: cuda}.get(failure.code)
        elif type(failure) is UnsupportedError:
            selected = unsupported
        if selected is None or selected is type(failure):
            raise
        refined = selected(str(failure))
        refined.__dict__.update(failure.__dict__)
        if getattr(failure, "errno", None) is not None:
            refined.errno = failure.errno
        cause = failure.__cause__
        if cause is None and not failure.__suppress_context__:
            cause = failure
        raise refined.with_traceback(failure.__traceback__) from cause


def close_preserving_primary(close: Callable[[], Any], primary: BaseException | None) -> bool:
    """Run cleanup; preserve a primary's identity/cause and retain cleanup facts.

    Return whether cleanup succeeded. Without a primary, propagate its failure.
    cleanup_error names the latest secondary; cleanup_errors retains all of them.
    """
    try:
        close()
    except BaseException as cleanup:
        if primary is None:
            raise
        if cleanup is not primary:
            primary.cleanup_error = cleanup
            previous = getattr(primary, "cleanup_errors", ())
            if not any(error is cleanup for error in previous):
                primary.cleanup_errors = (*previous, cleanup)
                primary.add_note(f"resource cleanup also failed: {cleanup}")
                for note in tuple(getattr(cleanup, "__notes__", ())):
                    primary.add_note(note)
        return False
    return True


def error_record() -> _Error:
    value = _Error()
    value.abi_size = ct.sizeof(_Error)
    return value


def native_failure(
    result: int,
    error: _Error,
    build: Callable[[str], CugeoRasterError] | None = None,
) -> CugeoRasterError:
    """Translate a native result, retaining its integer and any supplied payload."""
    message = bytes(error.message).split(b"\0", 1)[0].decode("utf-8", "replace")
    if build is None:
        build = {2: UnsupportedError, 8: ResourceLimitError}.get(result, CugeoRasterError)
    failure = build(message)
    consistent = error.abi_size == ct.sizeof(_Error) and error.code == result
    if not consistent or result not in ErrorCode._value2member_map_:
        unexpected = CugeoRasterError(message, code=result)
        unexpected.__dict__.update(failure.__dict__)
        unexpected.code = result
        if getattr(failure, "errno", None) is not None:
            unexpected.errno = failure.errno
        unexpected.context = deepcopy(getattr(failure, "context", {}))
        if not consistent:
            unexpected.context.update(error_record_code=int(error.code),
                                      error_record_size=int(error.abi_size))
        return unexpected
    payload_types = {
        OrthorectifyFileError: ("receipt", _UnsupportedFileError, _ResourceFileError),
        ReadBatchError: ("batch", _UnsupportedReadBatchError, _ResourceReadBatchError),
        Jpeg2000RejectedError: ("receipt", _UnsupportedJpeg2000Error, _ResourceJpeg2000Error),
        DeviceReadSubmissionError: ("results", _UnsupportedSubmissionError, _ResourceSubmissionError),
    }
    if type(failure) in payload_types:
        field, unsupported, resource = payload_types[type(failure)]
        selected = {2: unsupported, 5: unsupported, 8: resource}.get(result)
        if selected is not None:
            failure = selected(message, getattr(failure, field))
    failure.code = result
    return failure


def check_result(result: int, error: _Error) -> None:
    if result != ErrorCode.SUCCESS:
        raise native_failure(result, error)


def check_cuda_result(result: int, error: _Error, unavailable: str) -> None:
    """Raise for nonzero native ``result`` from a CUDA entry point.

    ``CUDA_UNAVAILABLE`` raises ``UnsupportedError`` with the native message,
    or ``unavailable`` when that message is empty; any other nonzero code
    raises as ``check_result``.
    """
    if result == ErrorCode.CUDA_UNAVAILABLE:
        raise native_failure(
            result, error, lambda message: UnsupportedError(message or unavailable)
        )
    check_result(result, error)
