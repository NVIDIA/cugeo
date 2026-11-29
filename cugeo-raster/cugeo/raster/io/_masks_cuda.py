# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CUDA mask descriptors and dispatch over native source/grid/execution owners."""

import ctypes as ct
from dataclasses import dataclass
from enum import IntEnum
import os
import operator

from .. import _core, _read_geometry
from .._ffi import cuda_driver
from .._ffi.errors import ResourceLimitError, close_preserving_primary
from .._ffi.arrays import _physical_layout, _cuda_byte_plane
from .._ffi.lifecycle import HandleLifecycle, require_creator_process
from .._ffi.structures import _NativeRasterV1, _ReadGeometryRequest, _ReadGeometry, _Window
from .._resampling import imagery_id
from ._masks import _MaskSource, unsupported
from ._presentation import _indexes


class _PlanProjection(IntEnum):
    SOURCE = 0
    COVERAGE = 1
    SAMPLED_BYTE_RESULT = 2


class _MaskPresentation(IntEnum):
    BANDS = 0
    DATASET_DIRECT = 1
    DATASET_OR = 2


class _MaskGrid(ct.Structure):
    _fields_ = [("abi_size", ct.c_uint32), ("flags", ct.c_uint32),
                ("width", ct.c_size_t), ("height", ct.c_size_t),
                ("scale", ct.c_double * 2), ("has_source", ct.c_uint32),
                ("reserved0", ct.c_uint32), ("source_window", _Window)]


class _MaskSamplingGrid(ct.Structure):
    _fields_ = [("abi_size", ct.c_uint32), ("flags", ct.c_uint32),
                ("has_source", ct.c_uint32), ("reserved0", ct.c_uint32),
                ("image_width", ct.c_size_t), ("image_height", ct.c_size_t),
                ("output_height", ct.c_size_t), ("output_width", ct.c_size_t),
                ("destination_origin", ct.c_size_t * 2),
                ("destination_to_source", ct.c_double * 6),
                ("physical_bounds", ct.c_double * 4)]


class _MaskSampleSpec(ct.Structure):
    _fields_ = [("abi_size", ct.c_uint32), ("flags", ct.c_uint32),
                ("source", _MaskSource), ("grid", _MaskGrid),
                ("sampling", _MaskSamplingGrid)]


class _MaskPlanInfo(ct.Structure):
    _fields_ = [("abi_size", ct.c_uint32), ("flags", ct.c_uint32),
                ("selection_count", ct.c_size_t), ("retained_host_bytes", ct.c_size_t),
                ("presentation", ct.c_uint32), ("reserved0", ct.c_uint32),
                ("geometry", _ReadGeometry)]


class _MaskStorageRequirements(ct.Structure):
    _fields_ = [("abi_size", ct.c_uint32), ("flags", ct.c_uint32),
                ("device_bytes", ct.c_size_t), ("pinned_bytes", ct.c_size_t),
                ("retained_host_bytes", ct.c_size_t)]


class _MaskPixelFinishSpec(ct.Structure):
    _fields_ = [("abi_size", ct.c_uint32), ("flags", ct.c_uint32),
                ("mode", ct.c_uint32), ("reserved0", ct.c_uint32),
                ("indexes", ct.POINTER(ct.c_uint32)), ("index_count", ct.c_uint64),
                ("fills", ct.POINTER(ct.c_double)), ("fill_count", ct.c_uint64)]


class _MaskCudaOptions(ct.Structure):
    _fields_ = [("abi_size", ct.c_uint32), ("flags", ct.c_uint32),
                ("context", ct.c_size_t), ("stream", ct.c_size_t),
                ("memory_budget_bytes", ct.c_size_t),
                ("retained_device_bytes", ct.c_size_t)]


class _MaskCudaReceipt(ct.Structure):
    _fields_ = [("abi_size", ct.c_uint32), ("flags", ct.c_uint32),
                ("operation", ct.c_uint32), ("device_complete", ct.c_uint32),
                ("output_bytes", ct.c_uint64), ("output_extent_bytes", ct.c_uint64),
                ("retained_device_bytes", ct.c_uint64), ("retained_host_bytes", ct.c_uint64),
                ("kernel_launches", ct.c_uint64), ("host_waits", ct.c_uint64),
                ("storage_read_bytes", ct.c_uint64), ("decoded_bytes", ct.c_uint64),
                ("host_to_device_bytes", ct.c_uint64), ("device_to_host_bytes", ct.c_uint64),
                ("pinned_resource_host_waits_total", ct.c_uint64), ("pinned_host_bytes", ct.c_uint64),
                ("retained_pinned_host_bytes", ct.c_uint64),
                ("storage_read_calls", ct.c_uint64), ("device_to_device_bytes", ct.c_uint64),
                ("device_scratch_bytes", ct.c_uint64), ("allocation_count", ct.c_uint64),
                ("storage_image", ct.c_uint64), ("has_storage_image", ct.c_uint32),
                ("reserved0", ct.c_uint32),
                ("context", ct.c_size_t), ("stream", ct.c_size_t)]


def _library():
    lib = _core._lib()
    err = ct.POINTER(_core._Error)
    raster = ct.POINTER(_NativeRasterV1)
    options = ct.POINTER(_MaskCudaOptions)
    slot = ct.POINTER(ct.c_void_p)
    geometry = ct.POINTER(_ReadGeometryRequest)
    indexes = ct.POINTER(ct.c_uint32)
    lib.cugeo_raster_dataset_prepare_nvtiff.argtypes = [ct.c_void_p, ct.c_uint64, ct.POINTER(ct.c_uint64), ct.c_size_t, ct.c_void_p, ct.c_void_p, slot, ct.POINTER(_core._Raster), err]
    lib.cugeo_raster_dataset_prepare_nvtiff.restype = ct.c_uint32
    lib.cugeo_raster_dataset_prepare_mask_plan.argtypes = [ct.c_void_p, ct.c_uint64, geometry, ct.c_uint32, indexes, ct.c_uint64, ct.c_uint32, ct.c_void_p, ct.c_size_t, slot, err]
    lib.cugeo_raster_dataset_prepare_mask_plan.restype = ct.c_uint32
    lib.cugeo_raster_mask_plan_info_get.argtypes = [ct.c_void_p, ct.POINTER(_MaskPlanInfo), err]
    lib.cugeo_raster_mask_plan_info_get.restype = ct.c_uint32
    lib.cugeo_raster_mask_plan_sample_spec.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_uint32, ct.POINTER(ct.c_uint64), ct.POINTER(_MaskSampleSpec), err]
    lib.cugeo_raster_mask_plan_sample_spec.restype = ct.c_uint32
    lib.cugeo_raster_mask_plan_admit_source.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.POINTER(ct.c_uint32), err]
    lib.cugeo_raster_mask_plan_admit_source.restype = ct.c_uint32
    lib.cugeo_raster_mask_plan_storage_requirements.argtypes = [ct.c_void_p, ct.c_size_t, raster, ct.c_size_t, ct.c_size_t, ct.POINTER(_MaskStorageRequirements), err]
    lib.cugeo_raster_mask_plan_storage_requirements.restype = ct.c_uint32
    lib.cugeo_raster_mask_plan_enqueue_storage.argtypes = [ct.c_void_p, ct.c_size_t, raster, ct.c_void_p, ct.c_void_p, options, slot, err]
    lib.cugeo_raster_mask_plan_enqueue_storage.restype = ct.c_uint32
    lib.cugeo_raster_mask_cuda_validate_view.argtypes = [raster, ct.c_size_t, ct.c_size_t, err]
    lib.cugeo_raster_mask_cuda_validate_view.restype = ct.c_uint32
    lib.cugeo_raster_mask_storage_resource_host_bytes.argtypes = [ct.c_size_t, ct.POINTER(ct.c_size_t), err]
    lib.cugeo_raster_mask_storage_resource_host_bytes.restype = ct.c_uint32
    lib.cugeo_raster_mask_plan_close.argtypes = [slot, err]
    lib.cugeo_raster_mask_plan_close.restype = ct.c_uint32
    lib.cugeo_raster_dataset_masks_cuda_admit.argtypes = [ct.c_void_p, ct.c_uint64, geometry, ct.c_uint32, indexes, ct.c_uint64, ct.c_uint32, ct.c_void_p, ct.c_size_t, err]
    lib.cugeo_raster_dataset_masks_cuda_admit.restype = ct.c_uint32
    lib.cugeo_raster_dataset_read_masks_cuda.argtypes = [ct.c_void_p, ct.c_uint64, geometry, ct.c_uint32, indexes, ct.c_uint64, ct.c_uint32, ct.c_void_p, raster, options, slot, err]
    lib.cugeo_raster_dataset_read_masks_cuda.restype = ct.c_uint32
    lib.cugeo_raster_mask_cuda_sample.argtypes = [ct.POINTER(_MaskSampleSpec), raster, raster, options, slot, err]
    lib.cugeo_raster_mask_cuda_sample.restype = ct.c_uint32
    lib.cugeo_raster_mask_cuda_pack.argtypes = [raster, raster, options, slot, err]
    lib.cugeo_raster_mask_cuda_pack.restype = ct.c_uint32
    lib.cugeo_raster_mask_cuda_download_packed.argtypes = [ct.c_void_p, ct.c_void_p, ct.POINTER(ct.c_uint8), ct.c_size_t, ct.c_size_t, ct.c_size_t, err]
    lib.cugeo_raster_mask_cuda_download_packed.restype = ct.c_uint32
    lib.cugeo_raster_mask_cuda_packed_bytes.argtypes = [ct.c_void_p, ct.POINTER(ct.POINTER(ct.c_uint8)), ct.POINTER(ct.c_size_t), err]
    lib.cugeo_raster_mask_cuda_packed_bytes.restype = ct.c_uint32
    lib.cugeo_raster_mask_cuda_any_valid.argtypes = [raster, raster, options, slot, err]
    lib.cugeo_raster_mask_cuda_any_valid.restype = ct.c_uint32
    lib.cugeo_raster_mask_cuda_unpack.argtypes = [raster, ct.c_size_t, ct.c_uint32, raster, options, slot, err]
    lib.cugeo_raster_mask_cuda_unpack.restype = ct.c_uint32
    lib.cugeo_raster_mask_cuda_primitive_host_bytes.argtypes = [ct.POINTER(ct.c_size_t), err]
    lib.cugeo_raster_mask_cuda_primitive_host_bytes.restype = ct.c_uint32
    lib.cugeo_raster_mask_cuda_finish_host_bytes.argtypes = [ct.POINTER(_MaskPixelFinishSpec), raster, raster, raster, raster, options, ct.POINTER(ct.c_size_t), err]
    lib.cugeo_raster_mask_cuda_finish_host_bytes.restype = ct.c_uint32
    lib.cugeo_raster_mask_cuda_finish_pixels.argtypes = [ct.POINTER(_MaskPixelFinishSpec), raster, raster, raster, raster, options, slot, err]
    lib.cugeo_raster_mask_cuda_finish_pixels.restype = ct.c_uint32
    lib.cugeo_raster_mask_cuda_query.argtypes = [ct.c_void_p, ct.POINTER(ct.c_int), err]
    lib.cugeo_raster_mask_cuda_query.restype = ct.c_uint32
    lib.cugeo_raster_mask_cuda_wait.argtypes = [ct.c_void_p, err]
    lib.cugeo_raster_mask_cuda_wait.restype = ct.c_uint32
    lib.cugeo_raster_mask_cuda_get_receipt.argtypes = [ct.c_void_p, ct.POINTER(_MaskCudaReceipt), err]
    lib.cugeo_raster_mask_cuda_get_receipt.restype = ct.c_uint32
    lib.cugeo_raster_mask_cuda_close.argtypes = [slot, err]
    lib.cugeo_raster_mask_cuda_close.restype = ct.c_uint32
    lib.cugeo_raster_mask_cuda_release.argtypes = [ct.c_void_p]
    lib.cugeo_raster_mask_cuda_release.restype = None
    return lib


def _cancellation_handle(cancellation):
    if cancellation is None:
        return None
    if not isinstance(cancellation, _core.ReadCancellation):
        raise TypeError("cancellation must be a ReadCancellation")
    if cancellation.closed:
        raise ValueError("read cancellation is closed")
    return cancellation._handle


_plan_lifecycle = HandleLifecycle("_handle")


class _MaskPlan:
    """One native immutable mask plan, retaining the original source snapshot."""
    def __init__(self, source, image, geometry, *, indexes=None, dataset_mask=False,
                 interpolation=0, memory_budget_bytes, cancellation=None):
        self._handle = ct.c_void_p()
        self._pid = os.getpid()
        selected = None if indexes is None else (ct.c_uint32 * len(indexes))(*indexes)
        error = _core._error()
        _core._check(_library().cugeo_raster_dataset_prepare_mask_plan(
            source, image, ct.byref(geometry), imagery_id(interpolation), selected,
            0 if selected is None else len(selected), dataset_mask,
            _cancellation_handle(cancellation), _budget_bytes(memory_budget_bytes), ct.byref(self._handle), ct.byref(error)), error)

    def info(self):
        require_creator_process(self._pid, "mask plan")
        value, error = _MaskPlanInfo(), _core._error()
        value.abi_size = ct.sizeof(value)
        _core._check(_library().cugeo_raster_mask_plan_info_get(
            self._handle, ct.byref(value), ct.byref(error)), error)
        return value

    def sample_spec(self, position, *, projection=_PlanProjection.SOURCE):
        require_creator_process(self._pid, "mask plan")
        value, band, error = _MaskSampleSpec(), ct.c_uint64(), _core._error()
        value.abi_size = ct.sizeof(value)
        _core._check(_library().cugeo_raster_mask_plan_sample_spec(
            self._handle, position, projection, ct.byref(band), ct.byref(value), ct.byref(error)), error)
        return band.value, value

    def admit_source(self, position, *, cancellation=None):
        require_creator_process(self._pid, "mask plan")
        value, error = ct.c_uint32(), _core._error()
        _core._check(_library().cugeo_raster_mask_plan_admit_source(
            self._handle, position, _cancellation_handle(cancellation), ct.byref(value), ct.byref(error)), error)
        return value.value

    def storage_requirements(self, position, out, *, retained_device_bytes,
                             memory_budget_bytes):
        require_creator_process(self._pid, "mask plan")
        destination, _ = _descriptor(out, writable=True)
        value, error = _MaskStorageRequirements(), _core._error()
        value.abi_size = ct.sizeof(value)
        _core._check(_library().cugeo_raster_mask_plan_storage_requirements(
            self._handle, position, ct.byref(destination), retained_device_bytes,
            _budget_bytes(memory_budget_bytes), ct.byref(value), ct.byref(error)), error)
        return value

    def enqueue_storage(self, position, out, *, device_resource, pinned_resource,
                        stream, context, memory_budget_bytes):
        require_creator_process(self._pid, "mask plan")
        destination, interface = _descriptor(out, writable=True)
        options = _options(context, stream, [(out, destination)], memory_budget_bytes)
        need = self.storage_requirements(position, out,
            retained_device_bytes=options.retained_device_bytes,
            memory_budget_bytes=memory_budget_bytes)
        for resource in (device_resource, pinned_resource):
            resource._require_creator_process()
        controls = sum(storage_resource_host_bytes(resource.info().record_capacity)
                       for resource in (device_resource, pinned_resource))
        if any(not hasattr(resource, "_preallocated_extent_bytes")
               for resource in (device_resource, pinned_resource)):
            unsupported("mask storage requires retained preallocated binding provenance")
        backings = sum(resource._preallocated_extent_bytes
                       for resource in (device_resource, pinned_resource))
        if (options.retained_device_bytes + backings + need.retained_host_bytes + controls
                > options.memory_budget_bytes):
            failure = ResourceLimitError("mask storage backings/records exceed budget", context={"origin": "binding"})
            failure.code = 8
            raise failure
        options.memory_budget_bytes -= controls
        execution = _Execution((self, out, stream, device_resource, pinned_resource), context)
        execution._storage_control_bytes = controls
        execution._events = _join_producers(options.context, options.stream, [interface])
        error = _core._error()
        _core._check(_library().cugeo_raster_mask_plan_enqueue_storage(
            self._handle, position, ct.byref(destination), device_resource._handle,
            pinned_resource._handle, ct.byref(options), ct.byref(execution._handle),
            ct.byref(error)), error)
        return execution

    def close(self):
        require_creator_process(self._pid, "mask plan")
        _plan_lifecycle.close(self, _library().cugeo_raster_mask_plan_close, _core._error, _core._check)

    def __enter__(self):
        return self

    def __exit__(self, kind, exception, traceback):
        close_preserving_primary(self.close, exception)

    def __del__(self):
        _plan_lifecycle.finalize(self, _core._abort_process)


def validate_view(array, *, context, stream):
    descriptor, _ = _descriptor(array, writable=True)
    error = _core._error()
    _core._check(_library().cugeo_raster_mask_cuda_validate_view(ct.byref(descriptor),
        context, _core._cuda_stream(stream, "CUDA mask view")[0],
        ct.byref(error)), error)


def storage_resource_host_bytes(record_capacity):
    record_capacity = operator.index(record_capacity)
    if record_capacity < 0 or record_capacity > ct.c_size_t(-1).value:
        failure = ResourceLimitError("mask storage record capacity overflows size_t", context={"origin": "binding"})
        failure.code = 8
        raise failure
    value, error = ct.c_size_t(), _core._error()
    _core._check(_library().cugeo_raster_mask_storage_resource_host_bytes(
        record_capacity, ct.byref(value), ct.byref(error)), error)
    return value.value


def _budget_bytes(value):
    value = operator.index(value)
    if value < 0 or value > ct.c_size_t(-1).value:
        failure = ResourceLimitError("mask memory budget exceeds size_t range", context={"origin": "binding"})
        failure.code = 8
        raise failure
    return value


def _preallocated_storage_resource(backing, *, pinned, context, device_ordinal,
                                   record_capacity, memory_budget_bytes):
    """Bind a complete real CuPy allocation through the shared native resource."""
    from .. import _memory_resource as resources
    from .._layout_cuda import _python_owner
    memory_budget_bytes = _budget_bytes(memory_budget_bytes)
    context = operator.index(getattr(context, "ptr", context))
    controls = storage_resource_host_bytes(record_capacity)
    if pinned:
        memory = backing.mem
        base, capacity = int(memory.ptr), int(memory.size)
    else:
        memory = backing.data.mem
        base, capacity = int(memory.ptr), int(memory.size)
    if capacity + controls > memory_budget_bytes:
        failure = ResourceLimitError("mask storage resource backing/controls exceed budget", context={"origin": "binding"})
        failure.code = 8
        raise failure
    options = resources._resource_options(kind=resources.MemoryResourceKind.PREALLOCATED,
        residency=2 if pinned else 3, cuda_context=context, device_ordinal=device_ordinal,
        alignment_bytes=1, capacity_bytes=capacity, record_capacity=record_capacity)
    current = cuda_driver.current_context(cuda_driver.driver)
    if current != context:
        failure = _core.CugeoRasterError("mask storage resource context is not current")
        failure.code = 1
        raise failure
    return resources.MemoryResource._bind_preallocated(options, _python_owner(memory),
        pointer=base, extent_bytes=capacity, allocation_alignment_bytes=1,
        retained_owners=(backing, memory))


def _descriptor(array, *, writable, byte_plane=False):
    if not byte_plane:
        return _core._cuda_interface(array, writable=writable, _native=True)
    parser = _cuda_byte_plane if byte_plane else _core._cuda_interface
    raster, interface = parser(array, writable=writable)
    result = _NativeRasterV1()
    result.abi_size = ct.sizeof(result)
    result.sample_type = {1: 1, 2: 2, 3: 5}[raster.dtype]
    result.residency = 3
    result.data = raster.data
    for name in ("extent_bytes", "width", "height", "bands", "row_stride_bytes", "pixel_stride_bytes", "band_stride_bytes"):
        setattr(result, name, getattr(raster, name))
    return result, interface


@dataclass(frozen=True)
class _Backing:
    base: int
    capacity: int
    provenance: str

    def __post_init__(self):
        limit = ct.c_size_t(-1).value
        if self.base <= 0 or self.capacity <= 0:
            failure = _core.CugeoRasterError("backing base and capacity must be positive")
            failure.code = 1
            raise failure
        if self.base > limit or self.capacity > limit - self.base:
            failure = _core.CugeoRasterError("whole backing address range overflows size_t")
            failure.code = 3
            raise failure

    @property
    def end(self):
        return self.base + self.capacity


def _backing(array, descriptor):
    memory = getattr(getattr(array, "data", None), "mem", None)
    if memory is not None and hasattr(memory, "size") and hasattr(memory, "ptr"):
        return _Backing(operator.index(memory.ptr), operator.index(memory.size), "cupy")
    driver = cuda_driver.driver()
    driver.cuMemGetAddressRange_v2.argtypes = [ct.POINTER(ct.c_uint64), ct.POINTER(ct.c_size_t), ct.c_uint64]
    driver.cuMemGetAddressRange_v2.restype = ct.c_int
    base, size = ct.c_uint64(), ct.c_size_t()
    cuda_driver.check_status(driver.cuMemGetAddressRange_v2(ct.byref(base), ct.byref(size), descriptor.data), "cuMemGetAddressRange_v2")
    return _Backing(base.value, size.value, "cuda-range")


def _output_budget_credit(array, descriptor, *, separate_output):
    """Offset the native backing charge when CuPy governs result capacity."""
    return _backing_bytes(array, descriptor) if separate_output else 0


def _backing_bytes(array, descriptor):
    return _backing(array, descriptor).capacity


def _view_key(descriptor):
    return tuple(int(getattr(descriptor, name)) for name in (
        "data", "extent_bytes", "width", "height", "bands", "sample_type",
        "row_stride_bytes", "pixel_stride_bytes", "band_stride_bytes"))


class _BackingLedger:
    """Checked coverage of observed whole regions; owns no arrays or allocations."""
    def __init__(self, facts=()):
        self.facts = set(facts)
        self.views = {}
        self._rebuild()

    def _rebuild(self):
        components = []
        for fact in sorted(self.facts, key=lambda v: (v.base, v.end)):
            if components and fact.base < components[-1][1]:
                components[-1] = (components[-1][0], max(components[-1][1], fact.end))
            else:
                components.append((fact.base, fact.end))
        total = sum(end - base for base, end in components)
        if total > ct.c_size_t(-1).value:
            failure = ResourceLimitError("retained backing coverage overflows size_t", context={"origin": "binding"})
            failure.code = 8
            raise failure
        self.components = tuple(components)
        self.total = total
        self.mapping = {fact: next(i for i, (base, end) in enumerate(components)
                                  if base <= fact.base and fact.end <= end)
                        for fact in self.facts}

    def allocation_lower_bound(self, requested_bytes, *, output_credit=0):
        """Necessary device coverage before allocation; placement remains unknown."""
        return output_credit + max(self.total - output_credit, _budget_bytes(requested_bytes))

    def observe(self, array, descriptor):
        key = _view_key(descriptor)
        memory = getattr(getattr(array, "data", None), "mem", None)
        if memory is not None and hasattr(memory, "size") and hasattr(memory, "ptr"):
            fact = _Backing(operator.index(memory.ptr), operator.index(memory.size), "cupy")
        else:
            known = [v for v in self.views.get(key, ()) if v.provenance == "cuda-range"]
            fact = known[0] if known else _backing(array, descriptor)
        self.views.setdefault(key, set()).add(fact)
        if fact not in self.facts:
            self.facts.add(fact)
            self._rebuild()
        return fact

    def fact(self, array, descriptor):
        key = _view_key(descriptor)
        memory = getattr(getattr(array, "data", None), "mem", None)
        if memory is not None and hasattr(memory, "size") and hasattr(memory, "ptr"):
            fact = _Backing(operator.index(memory.ptr), operator.index(memory.size), "cupy")
            if fact in self.facts:
                return fact
        else:
            matches = [v for v in self.views.get(key, ()) if v.provenance == "cuda-range"]
            if len(matches) == 1:
                return matches[0]
            from ._mask_views_cuda import _ArrayView
            parent = array
            while isinstance(parent, _ArrayView):
                parent = parent.owner
                parent_descriptor, _ = _descriptor(parent, writable=False)
                matches = [v for v in self.views.get(_view_key(parent_descriptor), ())
                           if v.base <= descriptor.data and descriptor.data + descriptor.extent_bytes <= v.end]
                if len(matches) == 1:
                    return matches[0]
        failure = _core.CugeoRasterError("stage view has no observed whole backing fact")
        failure.code = 1
        raise failure

    def project(self, arrays):
        return _BackingLedger(self.fact(array, descriptor) for array, descriptor in arrays)

    def additional_regions(self, output):
        return sum(base < output.base or end > output.end for base, end in self.components)


def _backing_ledger(arrays):
    ledger = _BackingLedger()
    for array, descriptor in arrays:
        ledger.observe(array, descriptor)
    return ledger


def _retained_backing_bytes(arrays):
    return _backing_ledger(arrays).total


def _options(context, stream, arrays, budget, *, backings=None):
    budget = _budget_bytes(budget)
    value = _MaskCudaOptions()
    value.abi_size = ct.sizeof(value)
    value.context = operator.index(getattr(context, "ptr", context))
    value.stream, stream = _core._cuda_stream(stream, "CUDA masks")
    value.memory_budget_bytes = budget
    retained = (_backing_ledger(arrays) if backings is None else backings.project(arrays)).total
    if retained > min(budget, ct.c_size_t(-1).value):
        error = ResourceLimitError("mask retained device backing exceeds resource budget", context={"origin": "binding"})
        error.code = 8
        raise error
    value.retained_device_bytes = retained
    return value


def _join_producers(context, stream, interfaces):
    stream, stream_owner = _core._cuda_stream(stream, "CUDA masks")
    events = []
    try:
        for interface in interfaces:
            producer = _core._cuda_array_producer_stream(interface, "mask array")
            if producer is None or producer == (1 if stream == 0 else stream):
                continue
            event = cuda_driver.RecordedCudaEvent(context, producer, _core._lib)
            events.append(event)
            lib = _core._lib()
            lib.cudaStreamWaitEvent.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_uint]
            lib.cudaStreamWaitEvent.restype = ct.c_int
            cuda_driver.check_status(lib.cudaStreamWaitEvent(ct.c_void_p(stream), event.ptr, 0), "cudaStreamWaitEvent")
        return tuple(events)
    except BaseException:
        for event in events:
            event.close()
        raise


_lifecycle = HandleLifecycle("_handle", retained=(("_owners", ()), ("_events", ())))


class _Execution:
    def __init__(self, owners, context):
        self._handle = ct.c_void_p()
        self._owners = owners
        self._events = ()
        self._context = context
        self._pid = os.getpid()

    def query(self):
        require_creator_process(self._pid, "mask execution")
        return _lifecycle.query(self, _library().cugeo_raster_mask_cuda_query, _core._error, _core._check)

    def wait(self):
        require_creator_process(self._pid, "mask execution")
        _lifecycle.wait(self, _library().cugeo_raster_mask_cuda_wait, _core._error, _core._check)

    def download_packed(self, resource, destination, *, extent_bytes, retained_backing_bytes, memory_budget_bytes):
        """Borrow native writer staging; its active lease remains caller-owned."""
        require_creator_process(self._pid, "mask execution")
        resource._require_creator_process()
        pointer = operator.index(getattr(destination, "ptr", destination))
        error = _core._error()
        with resource._lifecycle_lock:
            _core._check(_library().cugeo_raster_mask_cuda_download_packed(self._handle,
                resource._handle, ct.cast(pointer, ct.POINTER(ct.c_uint8)), extent_bytes,
                retained_backing_bytes, memory_budget_bytes, ct.byref(error)), error)

    def packed_bytes(self):
        """Copy completed encoded bytes; native pinned storage remains owned here."""
        require_creator_process(self._pid, "mask execution")
        data, size = ct.POINTER(ct.c_uint8)(), ct.c_size_t()
        error = _core._error()
        _core._check(_library().cugeo_raster_mask_cuda_packed_bytes(self._handle,
            ct.byref(data), ct.byref(size), ct.byref(error)), error)
        return ct.string_at(data, size.value)

    def explain(self):
        require_creator_process(self._pid, "mask execution")
        value = _MaskCudaReceipt()
        value.abi_size = ct.sizeof(value)
        error = _core._error()
        _core._check(_library().cugeo_raster_mask_cuda_get_receipt(self._handle, ct.byref(value), ct.byref(error)), error)
        facts = {name: int(getattr(value, name)) for name, _ in value._fields_ if name not in ("abi_size", "flags", "reserved0")}
        if value.operation == 6:
            facts["retained_host_bytes"] += self._storage_control_bytes
            facts["storage_resource_control_bytes"] = self._storage_control_bytes
        return facts

    def close(self):
        require_creator_process(self._pid, "mask execution")
        events = self._events
        _lifecycle.close(self, _library().cugeo_raster_mask_cuda_close, _core._error, _core._check)
        for event in events:
            event.close()

    def __del__(self):
        _lifecycle.finalize(self, _core._abort_process)


def sample(spec, decoded, out, *, stream, context, memory_budget_bytes, owners=(), _backings=None):
    """Enqueue native source-domain sampling; retain decoded/foreign owners."""
    destination, interface = _descriptor(out, writable=True)
    source, producer = (None, None) if decoded is None else _descriptor(decoded, writable=False)
    arrays = [(out, destination)] + ([] if source is None else [(decoded, source)])
    options = _options(context, stream, arrays, memory_budget_bytes, backings=_backings)
    execution = _Execution((spec, decoded, out, stream, *owners), context)
    execution._events = _join_producers(options.context, options.stream, [interface] + ([] if producer is None else [producer]))
    error = _core._error()
    _core._check(_library().cugeo_raster_mask_cuda_sample(ct.byref(spec), None if source is None else ct.byref(source), ct.byref(destination), ct.byref(options), ct.byref(execution._handle), ct.byref(error)), error)
    return execution


def _finish_spec(bands, indexes, fills, mode):
    spec = _MaskPixelFinishSpec()
    spec.abi_size = ct.sizeof(spec)
    mode = operator.index(mode)
    if mode < 0 or mode > 2:
        raise ValueError("pixel fill mode must be 0, 1 or 2")
    spec.mode = mode
    selected, _ = _indexes(indexes, bands)
    selection = None if indexes is None else (ct.c_uint32 * len(selected))(*selected)
    values = (ct.c_double * len(fills))(*fills)
    spec.indexes = selection
    spec.index_count = 0 if selection is None else len(selection)
    spec.fills = values
    spec.fill_count = len(values)
    return spec, selection, values


def primitive_host_bytes():
    """Return native primitive record charge without initializing CUDA."""
    value, error = ct.c_size_t(), _core._error()
    _core._check(_library().cugeo_raster_mask_cuda_primitive_host_bytes(ct.byref(value), ct.byref(error)), error)
    return value.value


def finish_host_bytes(source, masks, coverage, out, *, indexes=None, fills=(), mode=0,
                      retained_device_bytes, memory_budget_bytes):
    """Validate typed descriptors and query native records without CUDA calls.

    Complete backing bytes come from the caller's retained allocation facts.
    This query performs no backing discovery, producer joins or submission.
    """
    raw, _ = _descriptor(source, writable=False)
    destination, _ = _descriptor(out, writable=True)
    mask = None if masks is None else _descriptor(masks, writable=False)[0]
    cover = None if coverage is None else _descriptor(coverage, writable=False)[0]
    spec, selection, values = _finish_spec(raw.bands, indexes, fills, mode)
    options = _MaskCudaOptions()
    options.abi_size = ct.sizeof(options)
    for name, value in (("retained_device_bytes", retained_device_bytes),
                        ("memory_budget_bytes", memory_budget_bytes)):
        value = operator.index(value)
        if not 0 <= value <= ct.c_size_t(-1).value:
            raise ValueError(f"{name} exceeds size_t")
        setattr(options, name, value)
    value, error = ct.c_size_t(), _core._error()
    _core._check(_library().cugeo_raster_mask_cuda_finish_host_bytes(ct.byref(spec), ct.byref(raw),
        None if mask is None else ct.byref(mask), None if cover is None else ct.byref(cover),
        ct.byref(destination), ct.byref(options), ct.byref(value), ct.byref(error)), error)
    return value.value


def finish_pixels(source, masks, coverage, out, *, indexes=None, fills=(), mode=0,
                  stream, context, memory_budget_bytes, owners=(), _backings=None):
    """Finish native sampled pixels using resolved masks/coverage and exact fills."""
    raw, source_interface = _descriptor(source, writable=False)
    spec, selection, values = _finish_spec(raw.bands, indexes, fills, mode)
    destination, output_interface = _descriptor(out, writable=True)
    mask, mask_interface = (None, None) if masks is None else _descriptor(masks, writable=False)
    cover, cover_interface = (None, None) if coverage is None else _descriptor(coverage, writable=False)
    arrays = [(out, destination), (source, raw)]
    interfaces = [output_interface, source_interface]
    for value, descriptor, interface in ((masks, mask, mask_interface), (coverage, cover, cover_interface)):
        if descriptor is not None:
            arrays.append((value, descriptor))
            interfaces.append(interface)
    options = _options(context, stream, arrays, memory_budget_bytes, backings=_backings)
    execution = _Execution((spec, selection, values, source, masks, coverage, out, stream, *owners), context)
    execution._events = _join_producers(options.context, options.stream, interfaces)
    error = _core._error()
    _core._check(_library().cugeo_raster_mask_cuda_finish_pixels(ct.byref(spec), ct.byref(raw),
        None if mask is None else ct.byref(mask), None if cover is None else ct.byref(cover),
        ct.byref(destination), ct.byref(options), ct.byref(execution._handle), ct.byref(error)), error)
    return execution


def pack(source, out, *, stream, context, memory_budget_bytes, owners=()):
    """Enqueue MSB-first packed rows; retain source/output through completion."""
    raw, producer = _descriptor(source, writable=False, byte_plane=True)
    destination, consumer = _descriptor(out, writable=True)
    if len(producer["shape"]) != 2 or len(consumer["shape"]) != 2:
        raise ValueError("mask packing requires HW planes")
    options = _options(context, stream, [(source, raw), (out, destination)], memory_budget_bytes)
    execution = _Execution((source, out, stream, *owners), context)
    execution._events = _join_producers(options.context, options.stream, (producer, consumer))
    error = _core._error()
    _core._check(_library().cugeo_raster_mask_cuda_pack(ct.byref(raw), ct.byref(destination),
        ct.byref(options), ct.byref(execution._handle), ct.byref(error)), error)
    return execution


def any_valid(sampled, out, *, stream, context, memory_budget_bytes, owners=(), _backings=None):
    """Combine native sampled band masks, retaining all input/output owners."""
    source, source_interface = _descriptor(sampled, writable=False)
    destination, destination_interface = _descriptor(out, writable=True)
    options = _options(context, stream, [(sampled, source), (out, destination)], memory_budget_bytes, backings=_backings)
    execution = _Execution((sampled, out, stream, *owners), context)
    execution._events = _join_producers(options.context, options.stream, (source_interface, destination_interface))
    error = _core._error()
    _core._check(_library().cugeo_raster_mask_cuda_any_valid(ct.byref(source), ct.byref(destination), ct.byref(options), ct.byref(execution._handle), ct.byref(error)), error)
    return execution


def unpack(packed, out, *, source_bit_offset=0, fill_order=1, stream, context, memory_budget_bytes, owners=()):
    """Expand native packed TIFF rows on device through the common bridge."""
    source, source_interface = _descriptor(packed, writable=False)
    destination, destination_interface = _descriptor(out, writable=True)
    options = _options(context, stream, [(packed, source), (out, destination)], memory_budget_bytes)
    execution = _Execution((packed, out, stream, *owners), context)
    execution._events = _join_producers(options.context, options.stream, (source_interface, destination_interface))
    error = _core._error()
    _core._check(_library().cugeo_raster_mask_cuda_unpack(ct.byref(source), source_bit_offset, fill_order, ct.byref(destination), ct.byref(options), ct.byref(execution._handle), ct.byref(error)), error)
    return execution


def _read_tiff_masks(reader, source, info, selected, scalar, out, requested, window, boundless, method, overview_policy, image, *, policy, memory_budget_bytes, backend, allow_sub_batches, max_workers, cancellation, stream, context, return_receipt, dataset):
    from ._tiff_pixels_cuda import read_masks
    return read_masks(reader, source, info, selected, scalar, out, requested, window,
        boundless, method, overview_policy, image, policy=policy,
        memory_budget_bytes=memory_budget_bytes, backend=backend,
        allow_sub_batches=allow_sub_batches, max_workers=max_workers,
        cancellation=cancellation, stream=stream, context=context,
        return_receipt=return_receipt, dataset=dataset)


_readers = {}

def _register_reader(container, implementation):
    if container in _readers:
        raise ValueError(f"CUDA mask reader already registered for {container}")
    _readers[container] = implementation

def read_masks(reader, *args, **kwargs):
    implementation = _readers.get(reader._format)
    if implementation is None:
        unsupported("CUDA mask adapter for this container")
    return implementation(reader, *args, **kwargs)

_register_reader("tiff", _read_tiff_masks)


def prepare_tiff_source(source, *, image=0, mask_band=None, stream, device_resource=None, pinned_resource=None):
    """Bind one retained native TIFF image or resolved external mask source.

    ``mask_band`` is zero-based or omitted for pixels. The native owner validates
    selection, source profile and optional resource pair. The returned existing
    prepared decoder owns the source and source-dtype shape; no decode is queued.
    """
    from .._operations.codec_handles import NvTiffPrepared
    stream_value, stream = _core._cuda_stream(stream, "retained TIFF source")
    image = operator.index(image)
    mask_band = None if mask_band is None else operator.index(mask_band)
    if not 0 <= image < 1 << 64 or (mask_band is not None and not 0 <= mask_band < 1 << 64):
        raise ValueError("TIFF image and mask band must fit uint64")
    selected = None if mask_band is None else ct.c_uint64(mask_band)
    shape = _core._Raster()
    shape.abi_size = ct.sizeof(shape)
    handle = ct.c_void_p()
    error = _core._error()
    library = _library()
    _core._check(library.cugeo_raster_dataset_prepare_nvtiff(
        source._source, image, None if selected is None else ct.byref(selected), stream_value,
        None if device_resource is None else device_resource._handle,
        None if pinned_resource is None else pinned_resource._handle,
        ct.byref(handle), ct.byref(shape), ct.byref(error)), error)
    try:
        info = {"width": int(shape.width), "height": int(shape.height),
                "bands": int(shape.bands), "dtype": {1: "uint8", 2: "uint16", 3: "float32"}[shape.dtype]}
        return NvTiffPrepared(handle, source, stream_value, stream, info)
    except BaseException:
        _core._close_raw_handle_or_abort(library.cugeo_raster_nvtiff_prepared_close_v1, handle, error)
        raise
