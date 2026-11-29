# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Borrowed registered ground-coordinate grids and native CUDA array execution."""

from __future__ import annotations

import ctypes as ct
import os
import threading

from ._crs import CRS, encode, transport_bytes, normalize, preparation_bytes
from ._ffi import arrays, cuda_driver
from ._ffi.errors import error_record, check_result, CugeoRasterError, close_preserving_primary
from ._ffi.facade import library as _lib
from ._ffi.lifecycle import HandleLifecycle
from ._ffi.library import _abort_process
from ._ffi.structures import _GeolocationOptions, _GeolocationPlanningOptions, _GeolocationPlanningReceipt, _Grid
from ._grid import _count, _override, _result
from ._core import _json_call


def _planning_facts(receipt):
    facts = {name: getattr(receipt, name) for name, _ in receipt._fields_
             if name not in ("abi_size", "reserved")}
    if facts['budget_scope']:
        if not facts['retained_output_known']:
            facts['retained_output_bytes'] = None
        facts.update(foreign_host_bytes=None, foreign_device_bytes=None,
                     foreign_pinned_bytes=None, opaque_sort_kernel_launches=None)
    return facts


class _Owner:
    _lifecycle = HandleLifecycle("_handle", retained=(("_owners", ()), ("_fields", ())))

    def _initialize(self, kind, owners=()):
        self._kind = kind
        self._handle = ct.c_void_p()
        self._owners = owners
        self._fields = ()
        self._creator = (os.getpid(), threading.get_ident())

    def _require(self):
        if self._creator != (os.getpid(), threading.get_ident()):
            failure = CugeoRasterError("geolocation owner belongs to another thread or process")
            failure.code = 1
            raise failure
        if not self._handle:
            failure = CugeoRasterError("geolocation owner is closed")
            failure.code = 1
            raise failure
        return self._handle

    def close(self):
        if getattr(self, "_handle", None):
            self._require()
        self._lifecycle.close(self, {
            "grid": _lib().cugeo_raster_geolocation_grid_close,
            "plan": _lib().cugeo_raster_geolocation_plan_close,
            "prepared": _lib().cugeo_raster_geolocation_prepared_close,
            "execution": _lib().cugeo_raster_geolocation_execution_close,
            "file_execution": _lib().cugeo_raster_file_warp_execution_close,
        }[self._kind], error_record, check_result)

    def __enter__(self):
        self._require()
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self, _abort=_abort_process):
        self._lifecycle.finalize(self, _abort)


class GeolocationGrid(_Owner):
    """Retain borrowed X/Y Float32/64 fields and their complete literal CRS.

    ``source_shape`` is HW. Dense X/Y have equal HW shape. ``separable=True``
    accepts N or 1xN X/Y axes without expansion. Offsets and signed nonzero steps
    are source pixel/line units; ``convention='center'`` adds half a lattice step.
    Only X has exact-equality geometry nodata. Admission reads metadata only.
    Fields must remain unchanged after declared production while any consumer
    retains them. Each field keeps its dtype, positive strides and residency.
    Handles and their completion/close are confined to their creating thread
    and process. Host fields upload explicitly; image execution requires CUDA.
    """

    def __init__(self, x, y, *, source_shape, crs, offsets=(0., 0.), steps=(1., 1.),
                 convention="corner", separable=False, x_nodata=None):
        self._construct(x, y, source_shape, crs, offsets, steps, convention,
                        1 if separable else 0, x_nodata)

    def _construct(self, x, y, source_shape, crs, offsets, steps, convention, form, x_nodata,
                   host_memory_budget_bytes=None, retained_input_bytes=0):
        shape = tuple(source_shape)
        if len(shape) != 2:
            raise ValueError("source_shape must be HW")
        height, width = (_count(v, "source dimension") for v in shape)
        xf, xi = arrays._geolocation_field(x)
        yf, yi = arrays._geolocation_field(y)
        rank = lambda a: len(a.__cuda_array_interface__["shape"] if hasattr(a, "__cuda_array_interface__") else a.shape)
        if form != 1 and (rank(x) != 2 or rank(y) != 2):
            raise ValueError("dense and raw-pair coordinates require HW shape")
        if convention not in ("corner", "center"):
            raise ValueError("convention must be corner or center")
        if len(offsets) != 2 or len(steps) != 2:
            raise ValueError("offsets and steps must have two components")
        controls = ct.sizeof(xf)+ct.sizeof(yf)+ct.sizeof(_GeolocationOptions)+ct.sizeof(ct.c_size_t)
        self._crs, self._crs_preparation = normalize(crs, memory_budget_bytes=host_memory_budget_bytes,
            retained_input_bytes=retained_input_bytes+controls)
        crs_bytes = preparation_bytes(self._crs_preparation)
        capacity = None if host_memory_budget_bytes is None else host_memory_budget_bytes-retained_input_bytes-controls-crs_bytes
        definition = encode(self._crs, capacity_bytes=capacity)
        options = _GeolocationOptions(ct.sizeof(_GeolocationOptions), form, width, height, xf, yf,
            definition, (ct.c_double * 2)(*offsets), (ct.c_double * 2)(*steps),
            int(convention == "center"), int(x_nodata is not None), 0 if x_nodata is None else x_nodata,
            0 if host_memory_budget_bytes is None else _count(host_memory_budget_bytes, "host memory budget"),
            0 if host_memory_budget_bytes is None else _count(retained_input_bytes, "retained input bytes", zero=True)+transport_bytes(definition)+controls+crs_bytes)
        self._initialize("grid", (x, y, self._crs))
        error = error_record()
        retained = ct.c_size_t()
        check_result(_lib().cugeo_raster_geolocation_grid_create(ct.byref(options), ct.byref(self._handle), ct.byref(retained), ct.byref(error)), error)
        self._file_retained_bytes = retained.value+crs_bytes
        self._source_shape = shape
        self._fields = (x, y)

    def _field_interfaces(self):
        return tuple((interface, name) for field, name in zip(self._fields, ("X coordinate", "Y coordinate"))
                     if (interface := arrays._geolocation_field(field)[1]) is not None)

    @classmethod
    def from_pair(cls, x, y, *, source_shape, crs):
        """Borrow the Rasterio equal-HW pair with native dimension-ratio defaults.

        Offsets are zero, steps are source/array dimensions, and convention is
        corner. A one-row pair supplies separable axes; no samples are expanded.
        """
        result = cls.__new__(cls)
        result._construct(x, y, source_shape, crs, (0., 0.), (0., 0.), "corner", 2, None)
        return result

    @property
    def crs(self):
        """Complete coordinate CRS, retaining native axes, units and chart."""
        return self._crs

    @property
    def source_shape(self):
        """Source HW dimensions, independent of node dimensions."""
        return self._source_shape

    @property
    def metadata(self):
        """Native registration, source/node shapes, field storage and CRS facts."""
        return _json_call(_lib().cugeo_raster_geolocation_grid_metadata, self._require())

    def suggested_output(self, destination_crs, *, resolution=None, dst_width=None, dst_height=None,
                         context=None, stream=None, workspace_budget_bytes=0, memory_budget_bytes=None,
                         return_receipt=False, _retained_input_bytes=0, _retained_output_bytes=0):
        """Complete geometry-only GDAL-shaped planning on a resolved CUDA stream.

        This mapping can extrapolate source edges and selects the reference
        planning branch; its coordinates grant no pixel coverage or global
        uniqueness. A zero budget selects available-memory/work bounds.
        Host/device coordinate fields retain their owners through completion.
        memory_budget_bytes selects owned planning payload admission, including
        uploads, host state and growth; it is exclusive with a positive workspace
        budget. Opaque provider/driver storage remains unknown.
        """
        handle = self._require()
        options = _GeolocationPlanningOptions()
        options.abi_size = ct.sizeof(options)
        options.budget_bytes = _count(workspace_budget_bytes, "workspace_budget_bytes", zero=True)
        if memory_budget_bytes is not None:
            if options.budget_bytes:
                raise ValueError("planning memory and workspace budgets are mutually exclusive")
            options.budget_scope = 1
            options.budget_bytes = _count(memory_budget_bytes, "memory_budget_bytes")
            options.retained_input_bytes = _count(_retained_input_bytes, "retained input bytes", zero=True)
            if _retained_output_bytes is not None:
                options.retained_output_known = 1
                options.retained_output_bytes = _count(_retained_output_bytes, "retained output bytes", zero=True)
        stream_value, stream_owner = arrays._cuda_stream(stream, "geolocation planning")
        if context is None:
            context = cuda_driver.current_context(cuda_driver.driver)
        cuda_driver.require_uncaptured(stream_value, _lib)
        dependencies = cuda_driver.handoff(self._field_interfaces(), stream_value)
        receipt = _GeolocationPlanningReceipt()
        receipt.abi_size = ct.sizeof(receipt)
        output = _Grid()
        output.abi_size = ct.sizeof(_Grid)
        request = _override(resolution, dst_width, dst_height)
        controls = ct.sizeof(options)+ct.sizeof(receipt)+ct.sizeof(output)+ct.sizeof(request)+ct.sizeof(ct.c_size_t)*len(dependencies)
        capacity = None if memory_budget_bytes is None else (options.budget_bytes
            - options.retained_input_bytes - (options.retained_output_bytes if options.retained_output_known else 0)
            - self._file_retained_bytes - controls)
        if memory_budget_bytes is not None:
            receipt.budget_scope, receipt.budget_bytes = 1, options.budget_bytes
            receipt.retained_input_bytes = options.retained_input_bytes+self._file_retained_bytes
            receipt.retained_output_bytes = options.retained_output_bytes
            receipt.retained_output_known = options.retained_output_known
            receipt.control_bytes, receipt.work_counts_complete = controls, 1
            receipt.known_peak_bytes = receipt.retained_input_bytes+receipt.retained_output_bytes+controls
        error = error_record()
        primary = None
        try:
            target_crs, preparation = normalize(destination_crs, memory_budget_bytes=memory_budget_bytes,
                retained_input_bytes=receipt.known_peak_bytes)
            crs_bytes = preparation_bytes(preparation)
            target = encode(target_crs, capacity_bytes=None if capacity is None else capacity-crs_bytes)
            if memory_budget_bytes is not None:
                options.retained_input_bytes += transport_bytes(target)+controls+crs_bytes
            event_values = (ct.c_size_t * len(dependencies))(*(event.ptr.value for event in dependencies))
            check_result(_lib().cugeo_raster_geolocation_grid_suggested_output(handle, target, ct.byref(request), context, stream_value,
                ct.byref(options), event_values, len(dependencies), ct.byref(output), ct.byref(receipt), ct.byref(error)), error)
            result = _result(output)
            facts = _planning_facts(receipt)
            if preparation is not None:
                facts['coordinate_preparation'] = dict(preparation)
                facts['known_peak_bytes'] = max(facts['known_peak_bytes'], preparation['known_peak_bytes'])
            return (result, facts) if return_receipt else result
        except BaseException as failure:
            primary = failure
            if options.budget_scope:
                failure.receipt = {**getattr(failure, 'receipt', {}),
                    'complete': False, 'geometry_planning': _planning_facts(receipt)}
            raise
        finally:
            for event in dependencies:
                close_preserving_primary(event.close, primary)

    def prepare(self, destination_shape, dtype, destination_transform, *, destination_crs,
                resampling=None, source_nodata=None, output_fill=0, nodata_policy=0,
                invalid_output_policy=0, context=None, stream=None, maximum_pixels=None,
                workspace_budget_bytes=0):
        """Prepare native nearest/bilinear CUDA sampling with explicit lifecycle.

        Returned preparation enqueues borrowed imagery/status buffers and returns
        a query/wait/close owner. Coordinate arrays survive early grid closure.
        Native source/status/nodata rules apply; specialist default is any-band.
        """
        from ._operations.geolocation import _Plan
        from ._resampling import Resampling
        plan = _Plan(self, destination_shape, dtype, destination_transform, destination_crs,
                     resampling=Resampling.nearest if resampling is None else resampling,
                     source_nodata=source_nodata, output_fill=output_fill,
                     nodata_policy=nodata_policy, invalid_output_policy=invalid_output_policy)
        primary = None
        try:
            return plan.prepare_cuda(context=context, stream=stream, maximum_pixels=maximum_pixels,
                                     workspace_budget_bytes=workspace_budget_bytes)
        except BaseException as failure:
            primary = failure
            raise
        finally:
            close_preserving_primary(plan.close, primary)

    def enqueue_file(self, source, destination, status, destination_transform, *,
                     destination_crs, memory_budget_bytes, indexes=None,
                     destination_validity=None, cancellation=None, stream=None,
                     preferred_shape=(256, 256), minimum_shape=(1, 1),
                     resampling=None, source_nodata=None, output_fill=0,
                     nodata_policy=0, invalid_output_policy=0, trace=False):
        """Submit bounded TIFF/JPEG2000 waves into caller-owned CUDA buffers.

        source is a lowlevel.RasterSource or io.jpeg2000.Jpeg2000Source;
        JPEG2000 requires nvJPEG2000 and is unqualified. Indexes are ordered one-based bands.
        status has one UInt8 per destination pixel; destination_validity is an
        optional packed LSB bitmap. Execution retains borrowed arrays, source,
        producers and stream through query/wait/close. No destination is
        initialized outside submitted waves. ReadCancellation stops new waves,
        drains submitted work and returns a cancelled file_receipt; unsubmitted
        pixels, statuses and bits stay untouched. Ordinary reproject has no
        cancellation argument. Opaque foreign storage remains unknown.
        """
        from ._operations.geolocation import enqueue_file
        return enqueue_file(self, source, destination, status, destination_transform,
            destination_crs=destination_crs, memory_budget_bytes=memory_budget_bytes,
            indexes=indexes, destination_validity=destination_validity,
            cancellation=cancellation, stream=stream, preferred_shape=preferred_shape,
            minimum_shape=minimum_shape, resampling=resampling, source_nodata=source_nodata,
            output_fill=output_fill, nodata_policy=nodata_policy,
            invalid_output_policy=invalid_output_policy, trace=trace)


def _source_grid(value, source_shape, src_crs, *, host_memory_budget_bytes=None, retained_input_bytes=0):
    if isinstance(value, GeolocationGrid):
        value._require()
        if value.source_shape != tuple(source_shape[-2:]):
            raise ValueError("geolocation source dimensions differ from imagery")
        if src_crs is not None:
            explicit, _ = normalize(src_crs, memory_budget_bytes=host_memory_budget_bytes,
                retained_input_bytes=retained_input_bytes+value._file_retained_bytes)
            if not value.crs.equals(explicit):
                raise ValueError("explicit src_crs conflicts with registered geolocation CRS")
        return value, False
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise TypeError("src_geoloc_array must be a GeolocationGrid or X/Y pair")
    if src_crs is None:
        raise ValueError("raw geolocation pairs require src_crs")
    grid = GeolocationGrid.__new__(GeolocationGrid)
    grid._construct(*value, source_shape[-2:], src_crs, (0., 0.), (0., 0.), "corner", 2, None,
        host_memory_budget_bytes=host_memory_budget_bytes, retained_input_bytes=retained_input_bytes)
    return grid, True


__all__ = ["GeolocationGrid"]
