# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host NumPy and CUDA Array Interface descriptor validation."""

from __future__ import annotations

import ctypes as ct
import operator
import sys
from collections.abc import Mapping
from typing import Any, Sequence

from .errors import UnsupportedError
from .structures import _COMPOSITE_DTYPES, _DTYPES, _NATIVE_SAMPLE_TYPES, _Raster, _NativeRasterV1


def _admit_read_dtype(actual: Any, expected: Any) -> None:
    import numpy as np

    expected = np.dtype(expected)
    if actual == expected and actual.isnative:
        return
    if actual.name not in (
        "uint8", "uint16", "uint32", "uint64", "int8", "int16", "int32", "int64",
        "float32", "float64", "complex64", "complex128",
    ):
        raise ValueError("output dtype is not a raster sample type")
    raise UnsupportedError(f"output dtype conversion from {expected.name} is unavailable",
                           context={"origin": "binding"})


def _normalize_shape(shape: Sequence[int]) -> tuple[int, int, int]:
    values = tuple(operator.index(value) for value in shape)
    if any(value <= 0 or value > ct.c_size_t(-1).value for value in values):
        raise ValueError("image dimensions must be positive and fit size_t")
    if len(values) == 2:
        return values[0], values[1], 1
    if len(values) == 3:
        bands, height, width = values
        return height, width, bands
    raise ValueError("shape must be (height, width) or (bands, height, width)")

def _image_strides(shape: Sequence[int], strides: Sequence[int] | None,
                   itemsize: int) -> tuple[int, int, int]:
    if strides is None:
        pixel = itemsize
        row = shape[-1] * pixel
        band = shape[-2] * row if len(shape) == 3 else itemsize
    else:
        if len(strides) != len(shape):
            raise ValueError("device raster strides do not match its rank")
        row, pixel = (operator.index(value) for value in strides[-2:])
        band = itemsize if len(shape) == 2 else operator.index(strides[0])
    if min(row, pixel, band) <= 0:
        raise ValueError("negative and zero device strides are not supported")
    return row, pixel, band


def _shape(array: Any) -> tuple[int, int, int]:
    return _normalize_shape(array.shape)


def _physical_layout(raster: Any, *, itemsize: int | None = None) -> str:
    item = (itemsize if itemsize is not None else
            {1: 1, 2: 2, 3: 4}[int(raster.dtype)] if hasattr(raster, "dtype") else
            {1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 8}[int(raster.sample_type)])
    if raster.bands == 1:
        return "single-band" if raster.pixel_stride_bytes == item and raster.row_stride_bytes >= raster.width * item else "general-strided"
    if raster.band_stride_bytes == item and raster.pixel_stride_bytes == raster.bands * item:
        return "bip"
    if raster.pixel_stride_bytes == item:
        if raster.band_stride_bytes >= raster.height * raster.row_stride_bytes:
            return "bsq"
        if raster.row_stride_bytes >= raster.bands * raster.band_stride_bytes:
            return "bil"
    return "general-strided"


def _backing_owners(array: Any):
    owner = array
    seen = set()
    while owner is not None and id(owner) not in seen:
        seen.add(id(owner))
        yield owner
        owner = owner.obj if isinstance(owner, memoryview) else getattr(owner, "base", None)


def _backing_bytes(array: Any, device: bool) -> int | None:
    if device:
        cupy = sys.modules.get("cupy")
        return int(array.data.mem.size) if cupy is not None and isinstance(array, cupy.ndarray) else None
    import numpy as np

    owner = None
    for owner in _backing_owners(array):
        pass
    if isinstance(owner, np.ndarray) and owner.flags.owndata:
        bounds = getattr(np, "byte_bounds", None) or np.lib.array_utils.byte_bounds
        low, high = bounds(owner)
        return int(high - low)
    try:
        with memoryview(owner) as buffer:
            return buffer.nbytes if buffer.contiguous else None
    except TypeError:
        return None


def _validate_forward_extent(array: Any, extent: int) -> None:
    import numpy as np

    address = int(array.ctypes.data)
    if extent <= 0 or address + extent > ct.c_size_t(-1).value:
        raise OverflowError("raster forward extent overflows address space")
    backing = array
    for owner in _backing_owners(array):
        if isinstance(owner, np.ndarray):
            backing = owner
    bounds = getattr(np, "byte_bounds", None)
    if bounds is None:
        bounds = np.lib.array_utils.byte_bounds
    lower, upper = bounds(backing)
    if address < lower or address + extent > upper:
        raise ValueError("raster addressed samples exceed the backing storage")


def _raster(array: Any, *, writable: bool) -> _Raster:
    import numpy as np

    if not isinstance(array, np.ndarray):
        raise TypeError("raster must be a NumPy array")
    height, width, bands = _shape(array)
    if str(array.dtype) not in _DTYPES:
        raise UnsupportedError("dtype must be uint8, uint16, or float32")
    if not array.dtype.isnative:
        raise UnsupportedError("non-native-endian arrays are not supported")
    if any(stride <= 0 for stride in array.strides):
        raise ValueError("negative and zero raster strides are not supported")
    if writable and not array.flags.writeable:
        raise ValueError("destination array is not writable")
    row_stride, pixel_stride = array.strides[-2:]
    band_stride = array.dtype.itemsize if array.ndim == 2 else array.strides[0]
    extent = (
        (height - 1) * row_stride
        + (width - 1) * pixel_stride
        + (bands - 1) * band_stride
        + array.dtype.itemsize
    )
    _validate_forward_extent(array, extent)
    return _Raster(
        ct.sizeof(_Raster),
        _DTYPES[str(array.dtype)],
        int(array.ctypes.data),
        extent,
        width,
        height,
        bands,
        row_stride,
        pixel_stride,
        band_stride,
    )


def _layout_copy_raster(array: Any, *, writable: bool) -> tuple[_Raster, tuple[int, int, int]]:
    descriptor = _raster(array, writable=writable)
    return descriptor, (descriptor.height, descriptor.width, descriptor.bands)


def _composite_raster(array: Any, *, writable: bool) -> _Raster:
    """Describe a host composite raster without coercing or copying it."""
    import numpy as np

    if not isinstance(array, np.ndarray):
        raise TypeError("composite raster must be a NumPy array")
    height, width, bands = _shape(array)
    if str(array.dtype) not in _COMPOSITE_DTYPES or not array.dtype.isnative:
        raise UnsupportedError(
            "composite raster dtype must be native uint8, uint16, float32, or float64"
        )
    if any(stride <= 0 for stride in array.strides):
        raise ValueError("negative and zero composite raster strides are not supported")
    if writable and not array.flags.writeable:
        raise ValueError("composite output array is not writable")
    row_stride, pixel_stride = array.strides[-2:]
    band_stride = array.dtype.itemsize if array.ndim == 2 else array.strides[0]
    extent = (
        (height - 1) * row_stride
        + (width - 1) * pixel_stride
        + (bands - 1) * band_stride
        + array.dtype.itemsize
    )
    _validate_forward_extent(array, extent)
    return _Raster(
        ct.sizeof(_Raster),
        _COMPOSITE_DTYPES[str(array.dtype)],
        int(array.ctypes.data),
        extent,
        width,
        height,
        bands,
        row_stride,
        pixel_stride,
        band_stride,
    )


def _bitmap(validity: Any, expected_shape: tuple[int, int]) -> Any:
    import numpy as np

    validity = np.asarray(validity, dtype=np.bool_)
    if validity.shape != expected_shape:
        raise ValueError(f"validity must have shape {expected_shape}")
    bits = np.zeros((validity.size + 7) // 8, dtype=np.uint8)
    convert_validity(validity, bits, pack=True)
    return bits


def _validity_bits(validity: Any | None, expected_shape: tuple[int, int]) -> Any | None:
    import numpy as np

    if validity is None:
        return None
    if not isinstance(validity, np.ndarray):
        raise TypeError("validity must be a NumPy bool raster or packed uint8 bitmap")
    pixels = expected_shape[0] * expected_shape[1]
    if validity.dtype == np.dtype(np.bool_):
        if validity.shape != expected_shape:
            raise ValueError(f"validity must have shape {expected_shape}")
        # Bitmap packing is the sole convenience conversion. Candidate imagery
        # and scalar rasters are always borrowed directly without coercion.
        return np.packbits(validity.reshape(-1), bitorder="little")
    if (
        validity.dtype != np.dtype(np.uint8)
        or validity.ndim != 1
        or not validity.flags.c_contiguous
        or validity.size != (pixels + 7) // 8
    ):
        raise ValueError(
            "packed validity must be contiguous uint8 with the exact bitmap extent"
        )
    return validity


def _packed_host_array(
    value: Any | None,
    dtype: Any,
    elements: int,
    name: str,
    *,
    writable: bool = False,
) -> Any | None:
    import numpy as np

    if value is None:
        return None
    if not isinstance(value, np.ndarray):
        raise TypeError(f"{name} must be a NumPy array")
    expected_dtype = np.dtype(dtype)
    if value.dtype != expected_dtype or not value.dtype.isnative:
        raise ValueError(f"{name} dtype must be native {expected_dtype}")
    if value.size != elements or not value.flags.c_contiguous:
        raise ValueError(f"{name} must be contiguous with exactly {elements} elements")
    if writable and not value.flags.writeable:
        raise ValueError(f"{name} is not writable")
    return value


def _typed_pointer(value: Any | None, ctype: Any) -> Any:
    if value is None:
        return ct.POINTER(ctype)()
    return ct.cast(int(value.ctypes.data), ct.POINTER(ctype))


def _unmasked_cuda_interface(array: Any, name: str) -> dict[str, Any]:
    try:
        interface = array.__cuda_array_interface__
    except AttributeError as error:
        raise TypeError(f"{name} must expose __cuda_array_interface__") from error
    if not isinstance(interface, Mapping):
        raise TypeError(f"{name} must expose a CUDA Array Interface mapping")
    if interface.get("mask") is not None:
        raise UnsupportedError(f"{name} CUDA Array Interface masks are not supported")
    return interface


def _cuda_interface(array: Any, *, writable: bool, _byte_plane: bool = False,
                    _native: bool = False, _native_source: bool = False):
    import numpy as np

    interface = _unmasked_cuda_interface(array, "device raster")
    if interface.get("version", 0) < 2:
        raise UnsupportedError("CUDA Array Interface version 2 or newer is required")
    shape = tuple(int(value) for value in interface["shape"])
    height, width, bands = _normalize_shape(shape)
    dtype = np.dtype(interface["typestr"])
    if _byte_plane:
        if len(shape) != 2:
            raise TypeError("byte plane must have HW shape")
        if dtype not in (np.dtype(bool), np.dtype("uint8")):
            raise UnsupportedError("device byte plane must be bool or uint8")
    elif _native_source:
        if not dtype.isnative or dtype.name not in _NATIVE_SAMPLE_TYPES:
            raise UnsupportedError("source sample type is unavailable")
    elif _native:
        from ..io._dtype import admit
        admit(dtype)
    elif str(dtype) not in _DTYPES or not dtype.isnative:
        raise UnsupportedError("device dtype must be native uint8, uint16, or float32")
    pointer, read_only = interface["data"]
    if not pointer:
        raise ValueError("device raster pointer is null")
    if writable and read_only:
        raise ValueError("destination device array is read-only")
    row_stride, pixel_stride, band_stride = _image_strides(
        shape, interface.get("strides"), dtype.itemsize
    )
    if int(pointer) % dtype.itemsize or any(
        stride % dtype.itemsize for stride in (row_stride, pixel_stride, band_stride)
    ):
        raise ValueError("device pointer and strides must be sample-aligned")
    extent = (
        (height - 1) * row_stride
        + (width - 1) * pixel_stride
        + (bands - 1) * band_stride
        + dtype.itemsize
    )
    if extent > ct.c_size_t(-1).value or int(pointer) + extent > ct.c_size_t(-1).value:
        raise OverflowError("device raster forward extent overflows address space")
    _validate_cupy_extent(array, int(pointer), extent)
    if _native or _native_source:
        result = _NativeRasterV1()
        result.abi_size = ct.sizeof(result)
        result.sample_type = _NATIVE_SAMPLE_TYPES[dtype.name]
        result.residency = 3
        for name, value in (("data", pointer), ("extent_bytes", extent), ("width", width),
                ("height", height), ("bands", bands), ("row_stride_bytes", row_stride),
                ("pixel_stride_bytes", pixel_stride), ("band_stride_bytes", band_stride)):
            setattr(result, name, value)
        return result, interface
    return (
        _Raster(
            ct.sizeof(_Raster),
            1 if _byte_plane else _DTYPES[str(dtype)],
            pointer,
            extent,
            width,
            height,
            bands,
            row_stride,
            pixel_stride,
            band_stride,
        ),
        interface,
    )


def _cuda_byte_plane(array: Any, *, writable: bool) -> tuple[_Raster, dict[str, Any]]:
    """Borrow HW bool/uint8 storage as native bytes without casting or copying."""
    return _cuda_interface(array, writable=writable, _byte_plane=True)


def _validate_cupy_extent(array: Any, pointer: int, extent: int) -> None:
    cupy = sys.modules.get("cupy")
    if cupy is not None and isinstance(array, cupy.ndarray):
        memory = array.data.mem
        if pointer < memory.ptr or pointer + extent > memory.ptr + memory.size:
            raise ValueError("device raster addressed samples exceed the backing storage")


def _device_byte_buffer_info(
    array: Any, minimum_bytes: int, name: str, *, writable: bool = True
) -> tuple[Any, int, int, dict[str, Any]]:
    """Borrow a flat CUDA byte allocation and its admitted descriptor."""
    import numpy as np

    interface = _unmasked_cuda_interface(array, name)
    dtype = np.dtype(interface["typestr"])
    if dtype != np.dtype(np.uint8):
        raise ValueError(f"{name} must have dtype uint8")
    if interface.get("strides") not in (None, (1,)):
        raise ValueError(f"{name} must be contiguous")
    size = 1
    for extent in interface["shape"]:
        size *= int(extent)
    if size < minimum_bytes:
        raise ValueError(f"{name} needs at least {minimum_bytes} bytes")
    pointer, read_only = interface["data"]
    if not pointer or (writable and read_only):
        raise ValueError(f"{name} is null or read-only")
    return array, int(pointer), size, interface


def _cuda_stream(stream: Any, operation: str = "CUDA operation") -> tuple[int, Any]:
    """Resolve an execution stream and return its handle and retained owner.

    None selects CuPy's current stream on the calling thread. Explicit values
    require no CuPy: version-0 ``__cuda_stream__()`` takes precedence over
    integer handles and ``.ptr``; legacy ``ctypes.c_void_p`` is accepted directly
    or in ``.ptr``. Execution tokens 0/1 select legacy default and 2
    selects the calling thread's default. Booleans and malformed protocols
    are invalid. The caller retains the returned owner through completion and
    failure drain; a raw integer does not own its stream or context.
    """
    import numpy as np

    if stream is None:
        try:
            import cupy as cp
        except ImportError as error:
            raise UnsupportedError(
                f"{operation}: selecting the current CUDA stream requires CuPy; supply an explicit stream",
                code=2,
            ) from error
        cp.cuda.runtime.getDevice()
        stream = cp.cuda.get_current_stream()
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
        try:
            version = operator.index(version)
        except TypeError as error:
            raise TypeError("__cuda_stream__ version must be an integer") from error
        if version != 0:
            raise ValueError("__cuda_stream__ version must be 0")
    if isinstance(raw, (bool, np.bool_)):
        raise TypeError("CUDA stream handle must be an integer, excluding bool")
    try:
        value = operator.index(raw)
    except TypeError as error:
        raise TypeError(
            "stream must implement __cuda_stream__, be an integer handle, or expose an integer ptr"
        ) from error
    if value < 0:
        raise ValueError("CUDA stream handle must be nonnegative")
    if value > ct.c_size_t(-1).value:
        raise ValueError("CUDA stream handle exceeds uintptr_t")
    return value, stream


def _cuda_array_producer_stream(
    interface: Mapping[str, Any], name: str
) -> int | None:
    """Return the CUDA Array Interface v3 producer ``stream`` of ``name``.

    ``None`` (or an absent key) means the data needs no ordering; ``1`` is
    the legacy default stream, ``2`` the per-thread default stream and any
    larger integer a ``cudaStream_t`` handle. Raises ``ValueError`` for ``0``,
    which CAI v3 forbids because it cannot tell the two default streams
    apart, and for a negative, oversized or non-integer value.
    """
    producer = interface.get("stream")
    if producer is None:
        return None
    try:
        value = operator.index(producer)
    except TypeError as error:
        raise ValueError(
            f"{name} CUDA Array Interface stream must be None or an integer"
        ) from error
    if value == 0:
        raise ValueError(
            f"{name} advertises CUDA Array Interface stream 0, which version 3 "
            "forbids as ambiguous; publish None, 1, 2 or a stream handle"
        )
    if value < 0 or value > ct.c_size_t(-1).value:
        raise ValueError(f"{name} CUDA Array Interface stream is not a stream handle")
    return value


def _require_cuda_array_ready(
    interface: Mapping[str, Any], stream: int, name: str
) -> None:
    """Require ``name`` to be ready for work enqueued on ``stream``.

    The producer stream must be ``None`` or ``stream`` itself; CAI 1 also
    matches execution 0. No event or
    synchronization is inserted, so the caller establishes readiness for any
    other producer, the default streams ``1`` and ``2`` included. Raises
    ``ValueError`` as ``_cuda_array_producer_stream`` does and for any other
    producer.
    """
    producer = _cuda_array_producer_stream(interface, name)
    if producer not in (None, 1 if stream == 0 else stream):
        raise ValueError(
            f"{name} was produced on another or default stream; establish readiness "
            "before enqueue"
        )


def convert_validity(
    booleans: Any, bitmap: Any, *, pack: bool, context: int = 0, stream: int = 0
) -> None:
    """Borrow a positive-stride HW boolean field and native LSB-first bitmap.

    Host completes synchronously. Device work queues on stream; callers retain
    both owners through completion, including the last unpack launch.
    """
    import numpy as np
    from .facade import library, check
    from .errors import error_record
    from .structures import _ValidityIo

    device = hasattr(booleans, "__cuda_array_interface__")
    if device:
        interface = _unmasked_cuda_interface(booleans, "validity")
        if np.dtype(interface["typestr"]) != np.dtype(bool):
            raise TypeError("validity must be an HW boolean field")
        descriptor, interface = _cuda_byte_plane(booleans, writable=not pack)
        shape = tuple(interface["shape"])
        dtype = np.dtype(interface["typestr"])
        strides = (descriptor.row_stride_bytes, descriptor.pixel_stride_bytes)
        pointer, readonly = interface["data"]
        _, bitmap_pointer, bitmap_bytes, _ = _device_byte_buffer_info(
            bitmap, (shape[0] * shape[1] + 7) // 8, "validity bitmap", writable=pack
        )
    else:
        if type(booleans) is not np.ndarray:
            raise TypeError("validity must be an exact NumPy ndarray")
        shape, dtype, strides = booleans.shape, booleans.dtype, booleans.strides
        pointer, readonly = booleans.ctypes.data, not booleans.flags.writeable
        bitmap_pointer, bitmap_bytes = bitmap.ctypes.data, bitmap.nbytes
    if dtype != np.dtype(bool) or len(shape) != 2:
        raise TypeError("validity must be an HW boolean field")
    if not pack and readonly:
        raise ValueError("destination validity is read-only")
    if len(strides) != 2 or min(strides) <= 0:
        raise ValueError("validity strides must be positive")
    extent = (shape[0] - 1) * strides[0] + (shape[1] - 1) * strides[1] + 1
    if not device:
        _validate_forward_extent(booleans, extent)
    else:
        _validate_cupy_extent(booleans, int(pointer), extent)
    io = _ValidityIo(
        ct.sizeof(_ValidityIo),
        0 if pack else 1,
        3 if device else 1,
        0,
        ct.cast(pointer, ct.POINTER(ct.c_uint8)),
        extent,
        shape[1],
        shape[0],
        *strides,
        ct.cast(bitmap_pointer, ct.POINTER(ct.c_uint8)),
        bitmap_bytes,
        context,
        stream,
    )
    error = error_record()
    check(library().cugeo_raster_validity_convert(ct.byref(io), ct.byref(error)), error)


def unpack_validity(bits: Any, shape: tuple[int, int]) -> Any:
    import numpy as np

    result = np.empty(shape, dtype=bool)
    convert_validity(result, bits, pack=False)
    return result


def _geolocation_field(array: Any):
    """Describe borrowed native Float32/64 coordinate storage; never read nodes."""
    import numpy as np
    from .structures import _GeolocationField

    device = hasattr(array, "__cuda_array_interface__")
    if device:
        interface = _unmasked_cuda_interface(array, "geolocation coordinate")
        if interface.get("version", 0) < 2:
            raise UnsupportedError("CUDA Array Interface version 2 or newer is required")
        shape = tuple(operator.index(v) for v in interface["shape"])
        dtype = np.dtype(interface["typestr"])
        strides = interface.get("strides")
        pointer = int(interface["data"][0] or 0)
        _cuda_array_producer_stream(interface, "geolocation coordinate")
    else:
        if type(array) is not np.ndarray:
            raise TypeError("coordinates must be exact NumPy arrays or CUDA Array Interface fields")
        shape, dtype, strides = array.shape, array.dtype, array.strides
        pointer, interface = int(array.ctypes.data), None
    if not dtype.isnative or dtype not in (np.dtype("float32"), np.dtype("float64")):
        raise UnsupportedError("coordinates require native Float32 or Float64")
    if len(shape) not in (1, 2) or any(v <= 0 for v in shape):
        raise ValueError("coordinate shape must be nonempty N or HW")
    height, width = (1, shape[0]) if len(shape) == 1 else shape
    if strides is None:
        row, column = width * dtype.itemsize, dtype.itemsize
    elif len(strides) == len(shape):
        column = operator.index(strides[-1])
        row = dtype.itemsize if len(shape) == 1 else operator.index(strides[-2])
    else:
        raise ValueError("coordinate strides differ from rank")
    if not pointer or pointer % dtype.itemsize or min(row, column) <= 0 or row % dtype.itemsize or column % dtype.itemsize:
        raise ValueError("coordinate pointer and positive strides must be sample aligned")
    extent = (height - 1) * row + (width - 1) * column + dtype.itemsize
    if max(height, width, row, column, extent, pointer + extent) > ct.c_size_t(-1).value:
        raise OverflowError("coordinate metadata overflows size_t")
    if device:
        _validate_cupy_extent(array, pointer, extent)
    else:
        _validate_forward_extent(array, extent)
    return _GeolocationField(ct.sizeof(_GeolocationField), 0 if dtype.itemsize == 4 else 1,
                             3 if device else 1, 0, pointer, extent, width, height, row, column), interface
