# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ordinary mask argument presentation over native source and sampling owners."""

import ctypes as ct
from dataclasses import replace
import time

from .. import _core, _read_geometry
from .._ffi.errors import ErrorCode, warn_nodata_shadow
from .._ffi.structures import _NativeRasterV1, _ReadGeometryRequest, _ReadPolicyV1
from .._operations.read_requests import _native_read_descriptor, _resolve_read_policy
from .._resampling import admit, imagery_id
from ._types import DType, MaskFlags, Resampling
from ._presentation import (_indexes, _window, _rasterio_out_shape, _overview_policy,
                            _infer_output_layout, _validate_host_output, _host_receipt)


class _MaskSource(ct.Structure):
    _fields_ = [("abi_size", ct.c_uint32), ("flags", ct.c_uint32),
                ("kind", ct.c_uint32), ("mask_flags", ct.c_uint32),
                ("storage_image", ct.c_uint64), ("storage_band", ct.c_uint64),
                ("has_nodata", ct.c_uint32), ("reserved0", ct.c_uint32),
                ("nodata", ct.c_double)]


def _library():
    library = _core._lib()
    library.cugeo_raster_dataset_mask_source.argtypes = [ct.c_void_p, ct.c_uint64, ct.c_uint64, ct.POINTER(_MaskSource), ct.POINTER(_core._Error)]
    library.cugeo_raster_dataset_mask_source.restype = ct.c_uint32
    host_arguments = [ct.c_void_p, ct.c_uint64, ct.POINTER(_ReadGeometryRequest), ct.c_uint32, ct.POINTER(ct.c_uint32), ct.c_uint64, ct.c_uint32, ct.POINTER(_NativeRasterV1), ct.POINTER(_ReadPolicyV1), ct.c_void_p, ct.POINTER(_core._Error)]
    library.cugeo_raster_dataset_read_masks_host.argtypes = host_arguments
    library.cugeo_raster_dataset_read_masks_host.restype = ct.c_uint32
    library.cugeo_raster_dataset_masks_host_admit.argtypes = host_arguments
    library.cugeo_raster_dataset_masks_host_admit.restype = ct.c_uint32
    return library


def unsupported(message):
    error = _core.UnsupportedError("missing capability: " + message)
    error.code = ErrorCode.UNSUPPORTED
    raise error


def validate_masked(masked, out):
    if not isinstance(masked, bool):
        raise TypeError("masked must be a bool")
    if masked:
        unsupported("masked-array reads")
    import numpy as np
    if isinstance(out, np.ma.MaskedArray):
        unsupported("MaskedArray output")


def mask_sources(source, image, bands):
    library, error = _library(), _core._error()
    result = []
    for band in range(bands):
        info = _MaskSource()
        info.abi_size = ct.sizeof(info)
        _core._check(library.cugeo_raster_dataset_mask_source(source._source, image, band, ct.byref(info), ct.byref(error)), error)
        result.append([flag for flag in MaskFlags if info.mask_flags & flag.value])
    return tuple(result)


def nodata_shadow_count(source, image, info):
    """Project only native RGBA color meaning and resolved dataset-band flags."""
    flags = mask_sources(source, image, info.bands)
    if tuple(band.color_interpretation for band in info.band_info) != ("red", "green", "blue", "alpha"):
        return 0
    return sum(MaskFlags.nodata in band for band in flags)


def read_masks(reader, indexes, out, out_shape, window, boundless, resampling, *,
               overview_policy, image, policy, memory_budget_bytes, backend,
               allow_sub_batches, max_workers, cancellation, stream, context,
               return_receipt, dataset, discard_levels=None, max_compressed_bytes=None,
               device_scratch_bytes=None, pinned_scratch_bytes=None,
               decoder_partitions="auto", jpeg2000_pool=None):
    import numpy as np
    started = time.perf_counter_ns()
    source = reader._require_open("dataset.read")
    validate_masked(False, out)
    if out is not None and out_shape is not None:
        raise ValueError("out and out_shape are mutually exclusive")
    codec_options = {}
    if reader._format == "jpeg2000":
        codec_options = dict(discard_levels=discard_levels, max_compressed_bytes=max_compressed_bytes,
                             device_scratch_bytes=device_scratch_bytes, pinned_scratch_bytes=pinned_scratch_bytes,
                             decoder_partitions=decoder_partitions, jpeg2000_pool=jpeg2000_pool)
    elif (any(value is not None for value in (discard_levels, max_compressed_bytes,
                                             device_scratch_bytes, pinned_scratch_bytes, jpeg2000_pool))
          or decoder_partitions != "auto"):
        raise ValueError("JPEG2000 mask controls apply only to JPEG2000")
    info = reader._image_info(image)
    selected, scalar = _indexes(1 if dataset else indexes, info.bands)
    method = admit(resampling, "mask read", (Resampling.nearest,))
    overview_policy = _overview_policy(overview_policy)
    if not isinstance(boundless, bool):
        raise TypeError("boundless must be a bool")
    boundless = boundless if window is not None else False
    window = (_core.Window(0, 0, info.width, info.height) if window is None else
              _window(window, height=info.height, width=info.width, boundless=boundless))
    requested = _rasterio_out_shape(out_shape, band_count=len(selected), scalar_index=scalar)
    if out is None or hasattr(out, "__cuda_array_interface__"):
        from . import _masks_cuda
        if reader._format == "jpeg2000":
            from . import _jpeg2000_masks_cuda
        return _masks_cuda.read_masks(
            reader, source, info, selected, scalar, out, requested, window,
            boundless, method, overview_policy, image, policy=policy,
            memory_budget_bytes=memory_budget_bytes, backend=backend,
            allow_sub_batches=allow_sub_batches, max_workers=max_workers,
            cancellation=cancellation, stream=stream, context=context,
            return_receipt=return_receipt, dataset=dataset, **codec_options)
    if reader._format != "tiff":
        unsupported("host masks for this container")
    if stream is not None or context is not None:
        raise ValueError("stream and context require device mask output")
    if type(out) is not np.ndarray:
        raise TypeError("host out must be an exact NumPy ndarray")
    if out.dtype != np.dtype("uint8"):
        raise ValueError("mask out must use uint8")
    layout, size = _infer_output_layout(out, dtype=DType.UINT8, band_count=len(selected), scalar_index=scalar, requested_size=requested)
    _validate_host_output(out, dtype=DType.UINT8, shape=((size[0], size[1]) if scalar else (len(selected), *size)), layout=layout)
    geometry = _read_geometry.request(window, info, size, boundless=boundless, fill_value=None)
    normalized = _read_geometry.normalize(window, info, size, boundless=boundless, fill_value=None)
    selected_policy = _resolve_read_policy(policy, memory_budget_bytes=memory_budget_bytes,
                                          backend=backend, allow_sub_batches=allow_sub_batches,
                                          max_workers=max_workers)
    if cancellation is not None:
        if not isinstance(cancellation, _core.ReadCancellation):
            raise TypeError("cancellation must be a ReadCancellation")
        if cancellation.closed:
            raise ValueError("read cancellation is closed")
    native_policy = _ReadPolicyV1()
    native_policy.abi_size = ct.sizeof(native_policy)
    native_policy.backend = int(selected_policy.backend)
    native_policy.allow_sub_batches = selected_policy.allow_sub_batches
    native_policy.max_workers = selected_policy.max_workers
    native_policy.memory_budget_bytes = selected_policy.memory_budget_bytes
    destination = _native_read_descriptor(out, len(selected))
    selection = None if dataset else (ct.c_uint32 * len(selected))(*selected)
    arguments = (source._source, image, ct.byref(geometry), imagery_id(method), selection,
                 0 if dataset else len(selected), dataset, ct.byref(destination), ct.byref(native_policy),
                 None if cancellation is None else cancellation._handle)
    library, error = _library(), _core._error()
    count = nodata_shadow_count(source, image, info)
    if count:
        _core._check(library.cugeo_raster_dataset_masks_host_admit(*arguments, ct.byref(error)), error)
        warn_nodata_shadow(count)
    _core._check(library.cugeo_raster_dataset_read_masks_host(*arguments, ct.byref(error)), error)
    if not return_receipt:
        return out
    receipt = _host_receipt(info, window, selected, out, layout, method, overview_policy, None,
                            route="native-tiff-host-masks", hidden_copy_bytes=0,
                            transient_extra_bytes=0, operation_extra_allocations=0,
                            started=started, memory_accounting="unmeasured-native-mask-workspace",
                            resampling_executed=True)
    receipt = replace(receipt, codec="native-mask-sources",
                      source_bands=tuple(range(1, info.bands+1)) if dataset else selected,
                      storage_read_bytes=None, decoded_bytes=None,
                      transient_host_bytes=None, operation_allocation_count=None,
                      hidden_copy_bytes=None, requested_window=tuple(normalized.requested),
                      effective_window=tuple(normalized.effective), coverage_window=tuple(normalized.coverage),
                      destination_to_source=tuple(normalized.destination_to_source))
    return out, receipt
