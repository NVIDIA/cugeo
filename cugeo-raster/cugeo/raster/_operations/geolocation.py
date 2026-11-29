# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Thin native geolocation plan/prepared/execution adaptation."""

import ctypes as ct
import sys
from dataclasses import replace

from .._affine import to_native
from .._crs import CRS, encode, transport_bytes, normalize, preparation_bytes
from .._ffi import arrays, cuda_driver
from .._ffi.errors import error_record, check_result, UnsupportedError, close_preserving_primary
from .._ffi.facade import library as _lib
from .._ffi.structures import _GeolocationPlanOptions, _Grid, _DTYPES, _WarpIo
from .._resampling import admit, imagery_id
from .._core import _compute_receipt, _json_call
from ..geolocation import _Owner
from .._grid import _count


class _Plan(_Owner):
    completion_before_return = True

    def __init__(self, grid, destination_shape, dtype, destination_transform, destination_crs, *,
                 resampling, source_nodata, output_fill, nodata_policy, invalid_output_policy,
                 host_memory_budget_bytes=None, retained_input_bytes=0):
        import numpy as np

        handle = grid._require()
        self.source_shape = grid.source_shape
        self.destination_shape = tuple(destination_shape)
        height, width, bands = arrays._normalize_shape(self.destination_shape)
        self.dtype = np.dtype(dtype)
        if str(self.dtype) not in _DTYPES or not self.dtype.isnative:
            raise UnsupportedError("geolocation imagery requires native UInt8, UInt16 or Float32")
        capacity = None if host_memory_budget_bytes is None else (
            host_memory_budget_bytes - retained_input_bytes - grid._file_retained_bytes - ct.sizeof(_Grid) - ct.sizeof(_GeolocationPlanOptions) - ct.sizeof(ct.c_size_t))
        target_crs, preparation = normalize(destination_crs, memory_budget_bytes=host_memory_budget_bytes,
            retained_input_bytes=retained_input_bytes+grid._file_retained_bytes
                +ct.sizeof(_Grid)+ct.sizeof(_GeolocationPlanOptions)+ct.sizeof(ct.c_size_t))
        crs_bytes = preparation_bytes(preparation)
        target = encode(target_crs, capacity_bytes=None if capacity is None else capacity-crs_bytes)
        destination = _Grid(ct.sizeof(_Grid), 0, width, height, (ct.c_double * 6)(*to_native(destination_transform)))
        options = _GeolocationPlanOptions(ct.sizeof(_GeolocationPlanOptions), _DTYPES[str(self.dtype)], bands, destination, target,
            imagery_id(admit(resampling, "geolocation warp")), nodata_policy, invalid_output_policy,
            int(source_nodata is not None), 0 if source_nodata is None else source_nodata, output_fill,
            0 if host_memory_budget_bytes is None else _count(host_memory_budget_bytes, "host memory budget"),
            0 if host_memory_budget_bytes is None else _count(retained_input_bytes, "retained input bytes", zero=True)
                + transport_bytes(target)+ct.sizeof(_Grid)+ct.sizeof(_GeolocationPlanOptions)+ct.sizeof(ct.c_size_t)+crs_bytes)
        self._initialize("plan", (*grid._owners, target_crs))
        self.coordinate_preparation = () if preparation is None else (preparation,)
        self._fields = grid._fields
        self._dimensions = height, width, bands
        error = error_record()
        retained = ct.c_size_t()
        check_result(_lib().cugeo_raster_geolocation_plan_create(handle, ct.byref(options), ct.byref(self._handle), ct.byref(retained), ct.byref(error)), error)
        self._file_retained_bytes = retained.value+crs_bytes

    def cuda_scratch_bytes(self):
        self._require()
        return 0

    def file_interfaces(self):
        self._require()
        return [(interface, name) for field, name in zip(self._fields, ("X coordinate", "Y coordinate"))
                if (interface := arrays._geolocation_field(field)[1]) is not None]

    def enqueue_file(self, source, indexes, options, io, retained, stream, dependencies, execution, error, *, cancellation=None):
        from .io import ReadCancellation
        token = None
        if cancellation is not None:
            if not isinstance(cancellation, ReadCancellation):
                raise TypeError("cancellation must be a ReadCancellation")
            if cancellation.closed:
                raise ValueError("read cancellation is closed")
            token = cancellation._handle
        events = (ct.c_size_t * len(dependencies))(*(event.ptr.value for event in dependencies))
        return _lib().cugeo_raster_geolocation_file_warp_cuda(self._require(), ct.byref(source),
            0, indexes, 0 if indexes is None else len(indexes), ct.byref(options), ct.byref(io), int(retained is not None),
            0 if retained is None else retained, token, stream, events, len(events), ct.byref(execution), ct.byref(error))

    def prepare_cuda(self, *, context=None, stream=None, maximum_pixels=None, workspace_budget_bytes=0):
        handle = self._require()
        stream_value, stream_owner = arrays._cuda_stream(stream, "geolocation preparation")
        if context is None:
            context = cuda_driver.current_context(cuda_driver.driver)
        if maximum_pixels is None:
            maximum_pixels = self._dimensions[0] * self._dimensions[1]
        result = _Prepared.__new__(_Prepared)
        result._initialize("prepared", (self._owners, stream_owner))
        result._fields = self._fields
        result.context = context
        result.destination_shape = self.destination_shape
        result.dtype = self.dtype
        error = error_record()
        check_result(_lib().cugeo_raster_geolocation_prepare_cuda(handle, context,
            _count(maximum_pixels, "maximum_pixels"), _count(workspace_budget_bytes, "workspace_budget_bytes", zero=True), stream_value,
            ct.byref(result._handle), ct.byref(error)), error)
        return result


def enqueue_file(grid, source, destination, status, destination_transform, *,
                 destination_crs, memory_budget_bytes, indexes, destination_validity,
                 cancellation, stream, preferred_shape, minimum_shape, resampling,
                 source_nodata, output_fill, nodata_policy, invalid_output_policy, trace):
    from .io import RasterSource
    from ..io.jpeg2000 import Jpeg2000Source
    from .._file_warp import (_FileCudaExecution, controls, _retained_output_charge,
                             _binding_controls, _source_capacity, _source_guard)
    from .._ffi.structures import _FileWarpOptions, _Raster, _FileSourceFacts
    from .._resampling import Resampling

    if not isinstance(source, (RasterSource, Jpeg2000Source)):
        raise TypeError("source must be a native TIFF or JPEG2000 source")
    if not source._source:
        raise ValueError("RasterSource is closed")
    output, interface = arrays._cuda_interface(destination, writable=True)
    count = output.width * output.height
    _, status_pointer, status_bytes, status_interface = arrays._device_byte_buffer_info(status, count, "file status")
    interfaces = [*grid._field_interfaces(), (interface, "file destination"), (status_interface, "file status")]
    bits_pointer, bits_bytes = ct.POINTER(ct.c_uint8)(), 0
    if destination_validity is not None:
        _, pointer, bits_bytes, bits_interface = arrays._device_byte_buffer_info(destination_validity, (count+7)//8, "file validity")
        bits_pointer = ct.cast(pointer, ct.POINTER(ct.c_uint8))
        interfaces.append((bits_interface, "file validity"))
    budget, preferred, minimum = controls(dict(memory_budget_bytes=memory_budget_bytes,
        preferred_shape=preferred_shape, minimum_shape=minimum_shape))
    binding_bytes = (_binding_controls()+ct.sizeof(_FileSourceFacts)
        +(0 if indexes is None else ct.sizeof(ct.c_uint32)*output.bands))
    auxiliary_bytes = (_retained_output_charge(status, addressed_bytes=status_bytes)
        + _retained_output_charge(destination_validity, addressed_bytes=bits_bytes))
    memory = source._file_facts()
    _source_capacity(destination, budget, binding_bytes, memory.retained_bytes, auxiliary_bytes)
    native_indexes = None
    if indexes is not None:
        native_indexes = (ct.c_uint32*output.bands)()
        iterator = iter(indexes)
        for band in range(output.bands):
            try:
                value = _count(next(iterator), "band index")
            except StopIteration as error:
                raise ValueError("file index count differs from destination bands") from error
            if value > 0xffffffff:
                raise ValueError("band index exceeds UInt32")
            native_indexes[band] = value
        for _ in iterator:
            raise ValueError("file index count differs from destination bands")
    options = _FileWarpOptions(ct.sizeof(_FileWarpOptions), int(bool(trace)), budget,
        preferred[1], preferred[0], minimum[1], minimum[0], 0)
    io = _WarpIo(ct.sizeof(_WarpIo), 0, _Raster(), output, None, 0,
        bits_pointer, bits_bytes, ct.cast(status_pointer, ct.POINTER(ct.c_uint8)), status_bytes, 0, 0)
    backings = [arrays._backing_bytes(value, True) for value in (destination, status, destination_validity)
                if value is not None]
    retained = None if None in backings else sum(backings)
    options.retained_auxiliary_bytes = binding_bytes
    options.retained_creation_bytes = (binding_bytes+_retained_output_charge(destination)
        + auxiliary_bytes)
    stream_value, stream_owner = arrays._cuda_stream(stream, "geolocation file enqueue")
    cuda_driver.require_uncaptured(stream_value, _lib)
    dependencies = cuda_driver.handoff(interfaces, stream_value)
    plan = None
    result = _FileCudaExecution(_lib(),thread_confined=True)
    result._owners = (grid._owners, source, destination, status, destination_validity,
                      cancellation, stream_owner, dependencies)
    retention_bytes = sys.getsizeof(())+(len(result._owners)+1)*ct.sizeof(ct.c_void_p)
    primary = None
    try:
        plan = _Plan(grid, interface['shape'], interface['typestr'], destination_transform, destination_crs,
            resampling=Resampling.nearest if resampling is None else resampling,
            source_nodata=source_nodata, output_fill=output_fill,
            nodata_policy=nodata_policy, invalid_output_policy=invalid_output_policy,
            host_memory_budget_bytes=budget,
            retained_input_bytes=memory.retained_bytes+binding_bytes
                + _retained_output_charge(destination)
                + _retained_output_charge(status, addressed_bytes=status_bytes)
                + _retained_output_charge(destination_validity, addressed_bytes=bits_bytes)+retention_bytes)
        _source_capacity(destination, budget, binding_bytes+retention_bytes,
            memory.retained_bytes, auxiliary_bytes+plan._file_retained_bytes)
        created_crs_bytes = sum(preparation_bytes(facts) for facts in plan.coordinate_preparation)
        options.retained_auxiliary_bytes += created_crs_bytes+retention_bytes
        options.retained_creation_bytes += created_crs_bytes+retention_bytes
        result._coordinate_preparation = plan.coordinate_preparation
        result._owners += (plan._owners,)
        error = error_record()
        with _source_guard(source):
            code = plan.enqueue_file(source._file_input(), native_indexes, options, io, retained,
                stream_value, dependencies, result._handle, error, cancellation=cancellation)
        if code:
            from .._ffi.errors import native_failure
            failure = native_failure(code, error)
            if result._handle:
                failure.receipt = result.file_receipt
            raise failure
        return result
    except BaseException as failure:
        primary = failure
        close_preserving_primary(result.close, primary)
        raise
    finally:
        if plan is not None:
            close_preserving_primary(plan.close, primary)


class _Prepared(_Owner):
    def memory(self):
        return _json_call(_lib().cugeo_raster_geolocation_prepared_memory, self._require())

    def enqueue(self, source, destination, status, scratch=None, *, stream=None, destination_origin=(0, 0),
                source_validity=None, destination_validity=None, producer_handoff=False):
        handle = self._require()
        if scratch is not None:
            raise ValueError("geolocation workspace belongs to preparation; external scratch is not accepted")
        source_raster, source_interface = arrays._cuda_interface(source, writable=False)
        destination_raster, destination_interface = arrays._cuda_interface(destination, writable=True)
        pixels = destination_raster.width * destination_raster.height
        status, status_pointer, status_bytes, status_interface = arrays._device_byte_buffer_info(status, pixels, "status")
        interfaces = [*((interface, name) for field, name in zip(self._fields, ("X coordinate", "Y coordinate"))
                       if (interface := arrays._geolocation_field(field)[1]) is not None), (source_interface, "source"), (destination_interface, "destination"), (status_interface, "status")]
        def bitmap(value, size, name, writable):
            if value is None:
                return ct.POINTER(ct.c_uint8)(), 0
            _, pointer, count, interface = arrays._device_byte_buffer_info(value, size, name, writable=writable)
            interfaces.append((interface, name))
            return ct.cast(pointer, ct.POINTER(ct.c_uint8)), count
        source_pointer, source_bytes = bitmap(source_validity, (source_raster.width * source_raster.height + 7) // 8, "source_validity", False)
        destination_pointer, destination_bytes = bitmap(destination_validity, (pixels + 7) // 8, "destination_validity", True)
        if len(destination_origin) != 2:
            raise ValueError("destination_origin must have two coordinates")
        origin = tuple(_count(v, "destination_origin", zero=True) for v in destination_origin)
        stream_value, stream_owner = arrays._cuda_stream(stream, "geolocation enqueue")
        cuda_driver.require_uncaptured(stream_value, _lib)
        dependencies = cuda_driver.handoff(interfaces, stream_value) if producer_handoff else ()
        if not producer_handoff:
            for interface, name in interfaces:
                arrays._require_cuda_array_ready(interface, stream_value, name)
        values = (ct.c_size_t * len(dependencies))(*(event.ptr.value for event in dependencies))
        io = _WarpIo(ct.sizeof(_WarpIo), 0, source_raster, destination_raster, source_pointer, source_bytes,
                     destination_pointer, destination_bytes, ct.cast(status_pointer, ct.POINTER(ct.c_uint8)), status_bytes, *origin)
        result = _Execution.__new__(_Execution)
        result._initialize("execution", (source, destination, status, source_validity, destination_validity, self._owners, stream_owner, dependencies))
        result._dependencies = dependencies
        result._memory = self.memory()
        result._result = destination, destination_validity, status
        error = error_record()
        try:
            check_result(_lib().cugeo_raster_geolocation_enqueue_cuda(handle, ct.byref(io), stream_value, values, len(dependencies), ct.byref(result._handle), ct.byref(error)), error)
        except BaseException:
            for event in dependencies:
                event.close()
            raise
        return result


class _Execution(_Owner):
    def query(self):
        handle = self._require()
        result = ct.c_int32()
        error = error_record()
        check_result(_lib().cugeo_raster_geolocation_execution_query(handle, ct.byref(result), ct.byref(error)), error)
        return bool(result.value)

    def wait(self):
        error = error_record()
        check_result(_lib().cugeo_raster_geolocation_execution_wait(self._require(), ct.byref(error)), error)
        return self._result

    @property
    def compute_receipt(self):
        self.wait()
        receipt = _compute_receipt(_lib().cugeo_raster_geolocation_execution_receipt, self._require())
        memory = self._memory
        return replace(receipt, host_to_device_transfer_bytes=receipt.host_to_device_transfer_bytes + memory["uploaded_coordinate_bytes"])

    def close(self):
        primary = None
        try:
            super().close()
        except BaseException as failure:
            primary = failure
            raise
        finally:
            if not self._handle:
                for event in getattr(self, "_dependencies", ()):
                    close_preserving_primary(event.close, primary)
                self._dependencies = ()
                self._result = None
                self._lifecycle._clear_retained(self)

    def finish_checked(self, receipt_requested):
        return _finish_checked(self, receipt_requested)


def _finish_checked(self, receipt_requested):
    receipt = None
    primary = None
    try:
        self.wait()
        if receipt_requested:
            receipt = self.compute_receipt
    except BaseException as failure:
        primary = failure
    try:
        self.close()
    except BaseException as failure:
        if self._handle:
            raise
        if primary is None:
            primary = failure
        elif primary is not failure:
            primary.add_note(f"geolocation completion close also reported: {failure}")
    return receipt, primary
