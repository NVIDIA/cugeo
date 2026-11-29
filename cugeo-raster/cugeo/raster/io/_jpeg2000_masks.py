# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native JPEG2000 validity facts shared with ordinary CUDA mask adapters."""

import ctypes as ct

from .. import _core
from ._masks import _MaskSource


class _Jpeg2000RecordCost(ct.Structure):
    _fields_ = [("abi_size", ct.c_uint32), ("flags", ct.c_uint32),
                ("source_identity", ct.c_size_t), ("plan_identity", ct.c_size_t),
                ("sampling_plan_identity", ct.c_size_t),
                ("source_payload_bytes", ct.c_uint64), ("plan_payload_bytes", ct.c_uint64),
                ("sampling_plan_payload_bytes", ct.c_uint64),
                ("prepared_payload_bytes", ct.c_uint64), ("execution_payload_bytes", ct.c_uint64)]


def record_cost(source, prepared=None):
    """Copy known native payload costs, optionally for a source without warming it."""
    from ._jpeg2000_prepared import Jpeg2000AffinePrepared
    from ._nvtiff_convert import _locked
    from .._ffi.lifecycle import require_creator_process

    library = _core._lib()
    library.cugeo_raster_jpeg2000_source_record_cost.argtypes = [
        ct.c_void_p, ct.POINTER(_Jpeg2000RecordCost), ct.POINTER(_core._Error)]
    library.cugeo_raster_jpeg2000_source_record_cost.restype = ct.c_uint32
    signature = [ct.c_void_p, ct.c_void_p, ct.POINTER(_Jpeg2000RecordCost), ct.POINTER(_core._Error)]
    library.cugeo_raster_jpeg2000_prepared_record_cost.argtypes = signature
    library.cugeo_raster_jpeg2000_prepared_record_cost.restype = ct.c_uint32
    library.cugeo_raster_jpeg2000_affine_record_cost.argtypes = signature
    library.cugeo_raster_jpeg2000_affine_record_cost.restype = ct.c_uint32
    with _locked(source, *(() if prepared is None else (prepared,))):
        source._require_creator_process()
        if prepared is not None:
            require_creator_process(prepared._creator_pid, "JPEG2000 prepared owner")
        if source.closed or (prepared is not None and prepared.closed):
            raise ValueError("JPEG2000 source or prepared owner is closed")
        value = _Jpeg2000RecordCost()
        value.abi_size = ct.sizeof(value)
        error = _core._error()
        if prepared is None:
            _core._check(library.cugeo_raster_jpeg2000_source_record_cost(
                source._source, ct.byref(value), ct.byref(error)), error)
            return value
        query = (library.cugeo_raster_jpeg2000_affine_record_cost
                 if isinstance(prepared, Jpeg2000AffinePrepared)
                 else library.cugeo_raster_jpeg2000_prepared_record_cost)
        _core._check(query(source._source, prepared._prepared, ct.byref(value), ct.byref(error)), error)
        return value


def record_payload_bytes(costs):
    """Sum distinct live lane costs, deduplicating their shared native payloads."""
    shared = {}
    lanes = 0
    for cost in costs:
        lanes += cost.prepared_payload_bytes + cost.execution_payload_bytes
        for prefix in ("source", "plan", "sampling_plan"):
            identity = getattr(cost, prefix + "_identity")
            size = getattr(cost, prefix + "_payload_bytes")
            if not identity:
                if size:
                    raise ValueError("native record cost has bytes without an owner identity")
                continue
            key = (prefix, identity)
            if key in shared and shared[key] != size:
                raise ValueError("native shared record cost changed while retained")
            shared[key] = size
    return lanes + sum(shared.values())


def mask_source(source, band):
    library = _core._lib()
    library.cugeo_raster_jpeg2000_mask_source.argtypes = [
        ct.c_void_p, ct.c_uint64, ct.POINTER(_MaskSource), ct.POINTER(_core._Error)]
    library.cugeo_raster_jpeg2000_mask_source.restype = ct.c_uint32
    with source._lifecycle_lock:
        source._require_creator_process()
        if source.closed:
            raise ValueError("JPEG2000 source is closed")
        value = _MaskSource()
        value.abi_size = ct.sizeof(value)
        error = _core._error()
        _core._check(library.cugeo_raster_jpeg2000_mask_source(
            source._source, band, ct.byref(value), ct.byref(error)), error)
        return value


def sample_spec(source, geometry, band, *, discard_levels=0, interpolation=1):
    from ._masks_cuda import _MaskSampleSpec
    from .._ffi.structures import _ReadGeometryRequest
    library = _core._lib()
    library.cugeo_raster_jpeg2000_mask_sample_spec.argtypes = [
        ct.c_void_p, ct.POINTER(_ReadGeometryRequest), ct.c_uint32,
        ct.c_uint32, ct.c_uint64, ct.POINTER(_MaskSampleSpec), ct.POINTER(_core._Error)]
    library.cugeo_raster_jpeg2000_mask_sample_spec.restype = ct.c_uint32
    with source._lifecycle_lock:
        source._require_creator_process()
        if source.closed:
            raise ValueError("JPEG2000 source is closed")
        value = _MaskSampleSpec()
        value.abi_size = ct.sizeof(value)
        error = _core._error()
        _core._check(library.cugeo_raster_jpeg2000_mask_sample_spec(
            source._source, ct.byref(geometry), interpolation, discard_levels,
            band, ct.byref(value), ct.byref(error)), error)
        return value


def coverage_spec(source, geometry, *, discard_levels=0, interpolation=1):
    from ._masks_cuda import _MaskSampleSpec
    from .._ffi.structures import _ReadGeometryRequest
    library = _core._lib()
    library.cugeo_raster_jpeg2000_coverage_sample_spec.argtypes = [
        ct.c_void_p, ct.POINTER(_ReadGeometryRequest), ct.c_uint32,
        ct.c_uint32, ct.POINTER(_MaskSampleSpec), ct.POINTER(_core._Error)]
    library.cugeo_raster_jpeg2000_coverage_sample_spec.restype = ct.c_uint32
    with source._lifecycle_lock:
        source._require_creator_process()
        if source.closed:
            raise ValueError("JPEG2000 source is closed")
        value = _MaskSampleSpec()
        value.abi_size = ct.sizeof(value)
        error = _core._error()
        _core._check(library.cugeo_raster_jpeg2000_coverage_sample_spec(
            source._source, ct.byref(geometry), interpolation, discard_levels,
            ct.byref(value), ct.byref(error)), error)
        return value


def prepared_spec(source, prepared, band, *, discard_levels=0, window=None, coverage=False):
    """Copy native validity/coverage from this actual source-associated lane."""
    import operator
    from .._ffi.lifecycle import require_creator_process
    from ._jpeg2000_prepared import Jpeg2000AffinePrepared, _selection
    from ._masks_cuda import _MaskSampleSpec
    from ._nvtiff_convert import _locked

    flag = operator.index(coverage)
    if flag not in (0, 1):
        raise ValueError("coverage must be 0 or 1")
    library = _core._lib()
    library.cugeo_raster_jpeg2000_prepared_mask_sample_spec.argtypes = [
        ct.c_void_p, ct.c_void_p, ct.POINTER(_core._Jpeg2000SelectionV1), ct.c_uint64,
        ct.c_uint32, ct.POINTER(_MaskSampleSpec), ct.POINTER(_core._Error)]
    library.cugeo_raster_jpeg2000_prepared_mask_sample_spec.restype = ct.c_uint32
    library.cugeo_raster_jpeg2000_affine_mask_sample_spec.argtypes = [
        ct.c_void_p, ct.c_void_p, ct.c_uint64, ct.c_uint32,
        ct.POINTER(_MaskSampleSpec), ct.POINTER(_core._Error)]
    library.cugeo_raster_jpeg2000_affine_mask_sample_spec.restype = ct.c_uint32
    with _locked(source, prepared):
        source._require_creator_process()
        require_creator_process(prepared._creator_pid, "JPEG2000 prepared owner")
        if source.closed or prepared.closed:
            raise ValueError("JPEG2000 source or prepared owner is closed")
        value = _MaskSampleSpec()
        value.abi_size = ct.sizeof(value)
        error = _core._error()
        if isinstance(prepared, Jpeg2000AffinePrepared):
            if discard_levels != 0 or window is not None:
                raise ValueError("affine selection is fixed by its preparation")
            code = library.cugeo_raster_jpeg2000_affine_mask_sample_spec(
                source._source, prepared._prepared, band, flag, ct.byref(value), ct.byref(error))
        else:
            selection = _selection(discard_levels, window)
            code = library.cugeo_raster_jpeg2000_prepared_mask_sample_spec(
                source._source, prepared._prepared, ct.byref(selection), band, flag,
                ct.byref(value), ct.byref(error))
        _core._check(code, error)
        return value


def mask_sources(source):
    from ._types import MaskFlags
    values = (mask_source(source, band) for band in range(source.info.components))
    return tuple([flag for flag in MaskFlags if value.mask_flags & flag.value] for value in values)


def admit_output(source, geometry, bands, dataset, maximum, output, options):
    from ._masks_cuda import _MaskCudaOptions
    from .._ffi.structures import _NativeRasterV1, _ReadGeometryRequest
    library = _core._lib()
    library.cugeo_raster_jpeg2000_masks_cuda_admit.argtypes = [
        ct.c_void_p, ct.POINTER(_ReadGeometryRequest), ct.c_uint64, ct.c_uint32, ct.c_uint64,
        ct.POINTER(_NativeRasterV1), ct.POINTER(_MaskCudaOptions), ct.POINTER(_core._Error)]
    library.cugeo_raster_jpeg2000_masks_cuda_admit.restype = ct.c_uint32
    with source._lifecycle_lock:
        source._require_creator_process()
        if source.closed:
            raise ValueError("JPEG2000 source is closed")
        error = _core._error()
        _core._check(library.cugeo_raster_jpeg2000_masks_cuda_admit(
            source._source, ct.byref(geometry), bands, dataset, maximum, ct.byref(output), ct.byref(options), ct.byref(error)), error)
