# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ordinary file references over the native bounded map/decode/sampling owner."""

import contextlib
import ctypes as ct
from dataclasses import dataclass, asdict, replace
import os
import sys

from . import _core
from ._ffi import arrays
from ._ffi.errors import (UnsupportedError, error_record, check_result,
                          native_failure, close_preserving_primary, operation_context,
                          WarpOperationError, ResourceLimitError, CugeoRasterError)
from ._ffi.lifecycle import require_creator_process
from ._ffi.library import _lib
from ._ffi.structures import _FileWarpOptions, _Raster, _WarpIo, _ComputeReceiptV1
from ._grid import _count
from .geolocation import _Owner


@dataclass(frozen=True, slots=True)
class FileWarpReceipt(_core.ComputeReceipt):
    """File execution counters and windows, with separate geometry planning facts."""

    file: dict | None = None


def _source_input(source):
    from ._ffi.structures import _FileSource
    from .io.jpeg2000 import Jpeg2000Source
    if isinstance(source, _core.RasterSource):
        kind = 1
    elif isinstance(source, Jpeg2000Source):
        kind = 2
    else:
        raise TypeError("file source must be a native TIFF or JPEG2000 source")
    if source.closed:
        raise ValueError("file source is closed")
    return _FileSource(ct.sizeof(_FileSource), kind, source._source)


@contextlib.contextmanager
def _source_guard(source):
    require_process = getattr(source, '_require_creator_process', None)
    if require_process is not None:
        require_process()
    with getattr(source, '_lifecycle_lock', contextlib.nullcontext()):
        if source.closed:
            raise ValueError("file source is closed")
        yield


def _source_facts(source):
    from ._ffi.structures import _FileSourceFacts
    facts = _FileSourceFacts()
    facts.abi_size = ct.sizeof(facts)
    error = error_record()
    with _source_guard(source):
        descriptor = _source_input(source)
        check_result(_lib().cugeo_raster_file_source_get_facts(ct.byref(descriptor),
            ct.byref(facts), None, 0, ct.byref(error)), error)
    return facts


def _binding_controls():
    from ._ffi.structures import _Error, _FileSource
    return (ct.sizeof(_FileWarpOptions)+ct.sizeof(_WarpIo)+2*ct.sizeof(_Raster)
            +2*ct.sizeof(_Error)+ct.sizeof(_FileSource)+4*ct.sizeof(ct.c_size_t))


@dataclass(slots=True)
class _Reference:
    source: object
    reader: object
    indexes: tuple | None
    scalar: bool
    file_controls: tuple
    owned: bool
    facts: object
    control_bytes: int
    source_input: object
    created_crs: tuple = ()
    coordinate_preparation: tuple = ()

    @property
    def native_source(self):
        if self.reader is not None:
            return self.reader._require_open("dataset.read")
        if self.source.closed:
            from ._ffi.errors import RasterIOError
            raise RasterIOError("RasterSource is closed")
        return self.source

    @property
    def native_input(self):
        self.source_input.handle = self.native_source._source
        return self.source_input

    @property
    def retained_source_bytes(self):
        return self.facts.retained_bytes + self.control_bytes

    @property
    def shape(self):
        hw = self.facts.height, self.facts.width
        return hw if self.scalar else (self.facts.bands if self.indexes is None else len(self.indexes), *hw)

    @property
    def dtype(self):
        import numpy as np
        from types import SimpleNamespace
        from .io._metadata import _ordinary_dtype, _SAMPLE_TYPES, DType
        return np.dtype(_ordinary_dtype(SimpleNamespace(dtype=_SAMPLE_TYPES.get(self.facts.sample_type, DType.UNSUPPORTED))))

    def normalize_crs(self, value, destination, *, temporary_bytes=0):
        from ._crs import normalize, preparation_bytes

        budget = self.file_controls[0]
        tuple_storage = 2*(sys.getsizeof(())+(len(self.created_crs)+1)*ct.sizeof(ct.c_void_p))
        retained = self.retained_source_bytes+_retained_output_charge(destination)+temporary_bytes+tuple_storage
        result, facts = normalize(value, memory_budget_bytes=budget, retained_input_bytes=retained)
        if facts is not None:
            owned = preparation_bytes(facts)
            _source_capacity(destination, budget, self.control_bytes+tuple_storage,
                self.facts.retained_bytes, owned+temporary_bytes)
            previous = (sys.getsizeof(self.created_crs)+sys.getsizeof(self.coordinate_preparation)
                        if self.created_crs else 0)
            self.control_bytes += owned+tuple_storage-previous
            self.created_crs += (result,)
            self.coordinate_preparation += (facts,)
        return result

    def defaults(self, *, transform, crs, nodata, destination=None):
        from ._affine import from_native
        from .io._metadata import _ordinary_nodata, _SAMPLE_TYPES, DType
        from types import SimpleNamespace
        affine = self.reader._coordinate_transform() if self.reader is not None and transform else None
        if transform and self.reader is None:
            if not self.facts.has_transform:
                raise UnsupportedError("missing capability: dataset has no stored affine transform", code=2)
            affine = from_native(tuple(self.facts.transform))
        definition = self.reader.crs if self.reader is not None and crs else None
        if crs and self.reader is None:
            self.facts.flags |= 4
            self.facts.budget_bytes = self.file_controls[0]
            function = _lib().cugeo_raster_file_source_get_facts
            error = error_record()
            check_result(function(ct.byref(self.native_input), ct.byref(self.facts), None, 0, ct.byref(error)), error)
            peak = self.facts.query_peak_bytes
            if self.facts.crs_bytes:
                count = self.facts.crs_bytes
                buffer_bytes = sys.getsizeof(bytearray())+count+1+ct.sizeof(ct.c_char)+sys.getsizeof(ct.c_char())
                decoded_bytes = sys.getsizeof(b'')+count+sys.getsizeof('')+4*count
                _source_capacity(destination, self.file_controls[0], self.control_bytes,
                    self.facts.retained_bytes, buffer_bytes+decoded_bytes+ct.sizeof(error))
                self.facts.retained_input_bytes = (self.control_bytes+_retained_output_charge(destination)
                    +buffer_bytes+ct.sizeof(error))
                buffer = bytearray(count)
                storage = ct.c_char.from_buffer(buffer)
                check_result(function(ct.byref(self.native_input), ct.byref(self.facts), ct.byref(storage), len(buffer), ct.byref(error)), error)
                text = ct.string_at(ct.byref(storage), count-1).decode('utf-8')
                definition = self.normalize_crs(text, destination,
                    temporary_bytes=buffer_bytes+decoded_bytes+ct.sizeof(error))
                self.facts.query_peak_bytes = max(peak, self.facts.query_peak_bytes)
        value = _ordinary_nodata(SimpleNamespace(dtype=_SAMPLE_TYPES.get(self.facts.sample_type, DType.UNSUPPORTED),
            nodata=self.facts.nodata if self.facts.has_nodata else None)) if nodata else None
        return affine, definition, value

    def native_indexes(self):
        return None if self.indexes is None else (ct.c_uint32*len(self.indexes))(*self.indexes)


def _retained_output_charge(destination, *, addressed_bytes=None):
    if destination is None:
        return 0
    device = hasattr(destination, '__cuda_array_interface__')
    known = arrays._backing_bytes(destination, device)
    if known is not None:
        return known
    if addressed_bytes is not None:
        return addressed_bytes
    return (arrays._cuda_interface(destination, writable=True)[0].extent_bytes
            if device else arrays._raster(destination, writable=True).extent_bytes)


def _source_capacity(destination, budget, controls_bytes, source_bytes=0, auxiliary_bytes=0):
    retained = _retained_output_charge(destination)
    required = controls_bytes+source_bytes+retained+auxiliary_bytes
    if required > budget:
        known = 0 if destination is None else arrays._backing_bytes(
            destination, hasattr(destination, '__cuda_array_interface__'))
        failure = ResourceLimitError("file source presentation exceeds capacity", code=8)
        failure.receipt = dict(complete=False, source_admission=dict(
            budget_bytes=budget, required_bytes=required,
            retained_output_bytes=known, retained_input_bytes=retained if known is None else 0,
            source_bytes=source_bytes, control_bytes=controls_bytes,
            retained_auxiliary_bytes=auxiliary_bytes))
        raise failure
    return retained


@contextlib.contextmanager
def source_reference(source, options, destination, *, need_transform=False, need_nodata=False):
    from .io import DatasetReader, Band
    from .io._presentation import _indexes
    from .io._metadata import _container_kind
    from ._ffi.structures import _FileSource, _FileSourceFacts, _Error

    if not isinstance(source, (Band, DatasetReader, str, os.PathLike)):
        yield None
        return
    file_controls = controls(options)
    budget = file_controls[0]
    controls_bytes = _binding_controls()+ct.sizeof(_FileSourceFacts)+ct.sizeof(ct.c_void_p)*(len(_Reference.__slots__)+8)
    retained = _source_capacity(destination, budget, controls_bytes+ct.sizeof(_Error))
    reader = source.ds if isinstance(source, Band) else source if isinstance(source, DatasetReader) else None
    selection = source.bidx if isinstance(source, Band) else None
    owned = reader is None
    native = None
    kind = 1
    primary = None
    try:
        if owned:
            if _container_kind(source) != 'tiff':
                raise UnsupportedError("missing capability: native TIFF source required by file warp", code=2)
            native = _core.RasterSource(source, memory_budget_bytes=budget,
                retained_input_bytes=retained+controls_bytes+ct.sizeof(_Error))
        else:
            native = reader._require_open("dataset.read")
            try:
                kind = {'tiff': 1, 'jpeg2000': 2}[reader._format]
            except KeyError:
                raise UnsupportedError("missing capability: file warp source codec", code=2) from None
            if kind == 2 and destination is not None and not hasattr(destination, '__cuda_array_interface__'):
                raise UnsupportedError("missing capability: JPEG2000 file warp requires CUDA output", code=2)
        facts = _FileSourceFacts()
        facts.abi_size = ct.sizeof(facts)
        facts.flags = int(need_nodata) | (2*int(need_transform))
        facts.retained_input_bytes = retained+controls_bytes+ct.sizeof(_Error)
        error = error_record()
        with _source_guard(native):
            source_input = _source_input(native)
            check_result(_lib().cugeo_raster_file_source_get_facts(ct.byref(source_input), ct.byref(facts), None, 0, ct.byref(error)), error)
        selection_stride = ct.sizeof(ct.c_uint32)+2*ct.sizeof(ct.c_void_p)
        if selection is not None:
            import operator
            try:
                operator.index(selection)
                selected_count = 1
            except TypeError:
                selected_count = len(selection)
            _source_capacity(destination, budget,
                selected_count*selection_stride+controls_bytes+ct.sizeof(_Error), facts.retained_bytes)
        indexes, scalar = (None, False) if selection is None else _indexes(selection, facts.bands)
        selection_bytes = 0 if indexes is None else len(indexes)*selection_stride
        controls_bytes += selection_bytes
        _source_capacity(destination, budget, controls_bytes+ct.sizeof(_Error), facts.retained_bytes)
        del error
        reference = _Reference(native, reader, indexes, scalar, file_controls, owned, facts, controls_bytes, source_input)
        if isinstance(source, Band) and (reference.dtype != source.dtype or (facts.height, facts.width) != source.shape):
            raise ValueError("Band metadata differs from its native dataset")
        yield reference
    except BaseException as error:
        primary = error
        raise
    finally:
        if owned and native is not None:
            close_preserving_primary(native.close, primary)


def controls(options):
    budget = _count(options.pop("memory_budget_bytes", _core.ReadPolicy().memory_budget_bytes), "memory_budget_bytes")
    def shape(name, default):
        value = options.pop(name, default)
        try:
            value = tuple(value)
        except TypeError as error:
            raise TypeError(f"{name} must contain height and width") from error
        if len(value) != 2:
            raise ValueError(f"{name} must contain height and width")
        return tuple(_count(v, name) for v in value)
    preferred = shape("preferred_shape", (256, 256))
    minimum = shape("minimum_shape", (1, 1))
    return budget, preferred, minimum


def _close(library, name, handle):
    error = error_record()
    check_result(getattr(library, name)(ct.byref(handle), ct.byref(error)), error)


def _coordinate_receipt(facts, preparation):
    if preparation:
        facts['crs_preparation'] = tuple(dict(value) for value in preparation)
        facts['known_peak_bytes'] = max(facts['known_peak_bytes'],
            *(value['known_peak_bytes'] for value in preparation))


def _preparation_receipt(facts, reference, plan):
    _coordinate_receipt(facts, (*reference.coordinate_preparation, *getattr(plan, 'coordinate_preparation', ())))
    if reference.owned:
        facts['known_peak_bytes'] = max(facts['known_peak_bytes'],
            reference.facts.opening_peak_bytes, reference.facts.query_peak_bytes)


@operation_context("warp.execute", io=WarpOperationError, cuda=WarpOperationError)
def execute(plan, reference, destination, *, transform, device, stream,
            return_status, return_receipt, allocated_output, file_controls):
    if device:
        return _device_execute(plan, reference, destination, transform=transform,
            stream=stream, return_status=return_status, return_receipt=return_receipt,
            allocated_output=allocated_output, file_controls=file_controls)
    from .warp import WarpResult
    import numpy as np

    library = _lib()
    owner, execution = ct.c_void_p(), ct.c_void_p()
    primary = None
    try:
        if stream is not None:
            raise ValueError("stream is valid only for CUDA imagery")
        budget, preferred, minimum = file_controls
        count = plan.destination_shape[-2]*plan.destination_shape[-1]
        auxiliary = count+(count+(count+7)//8 if return_status else 0)
        _source_capacity(destination, budget, reference.control_bytes,
            reference.facts.retained_bytes, auxiliary+getattr(plan, '_file_retained_bytes', 0)
            +(int(np.prod(plan.destination_shape))*plan.dtype.itemsize if destination is None else 0))
        if destination is None:
            destination = np.empty(plan.destination_shape, dtype=plan.dtype)
        output = arrays._raster(destination, writable=True)
        hw = tuple(destination.shape[-2:])
        count = hw[0] * hw[1]
        status = np.empty(hw, dtype=np.uint8)
        bits = np.zeros((count + 7) // 8, dtype=np.uint8) if return_status else None
        validity = np.empty(hw, dtype=bool) if return_status else None
        options = _FileWarpOptions(ct.sizeof(_FileWarpOptions), int(return_receipt), budget,
            preferred[1], preferred[0], minimum[1], minimum[0], reference.control_bytes,
            reference.control_bytes+_retained_output_charge(destination)+status.nbytes
            +(0 if bits is None else bits.nbytes+validity.nbytes))
        indexes = reference.native_indexes()
        error = error_record()
        source = reference.native_source
        with _source_guard(source):
            check_result(library.cugeo_raster_file_warp_create(plan._plan, ct.byref(reference.native_input),
                0, indexes, 0 if indexes is None else len(indexes), ct.byref(options), ct.byref(owner), ct.byref(error)), error)
        io = _WarpIo(ct.sizeof(_WarpIo), 0, _Raster(), output,
            None, 0, None if bits is None else bits.ctypes.data_as(ct.POINTER(ct.c_uint8)),
            0 if bits is None else bits.nbytes, status.ctypes.data_as(ct.POINTER(ct.c_uint8)), count, 0, 0)
        backing = arrays._backing_bytes(destination, False)
        retained = None if backing is None else backing + status.nbytes + (0 if bits is None else bits.nbytes + validity.nbytes)
        code = library.cugeo_raster_file_warp_host(owner, ct.byref(io), int(retained is not None),
            0 if retained is None else retained, ct.byref(execution), ct.byref(error))
        if code:
            failure = native_failure(code, error)
            if execution.value:
                try:
                    failure.receipt = _core._json_call(library.cugeo_raster_file_warp_execution_receipt, execution)
                except BaseException as receipt_error:
                    raise failure from receipt_error
            raise failure
        if return_status:
            arrays.convert_validity(validity, bits, pack=False)
        receipt = None
        if return_receipt:
            native = _ComputeReceiptV1()
            native.abi_size = ct.sizeof(native)
            error = error_record()
            check_result(library.cugeo_raster_file_warp_execution_compute(execution, ct.byref(native), ct.byref(error)), error)
            compute = _core._compute_receipt_value(native)
            facts = _core._json_call(library.cugeo_raster_file_warp_execution_receipt, execution)
            _preparation_receipt(facts, reference, plan)
            compute = replace(compute, retained_destination_bytes=backing,
                scratch_bytes=facts["working_peak_bytes"]+status.nbytes
                    +(0 if bits is None else bits.nbytes+validity.nbytes),
                allocated_bytes=compute.allocated_bytes + status.nbytes
                    + (0 if bits is None else bits.nbytes + validity.nbytes)
                    + (destination.nbytes if allocated_output else 0),
                allocation_count=compute.allocation_count + 1 + 2 * int(bits is not None) + int(allocated_output))
            receipt = FileWarpReceipt(**asdict(compute), file=facts)
        if return_status or return_receipt:
            return WarpResult(destination, transform, validity, status if return_status else None, receipt)
        return destination, transform
    except BaseException as error:
        primary = error
        raise
    finally:
        try:
            close_preserving_primary(lambda: _close(library, "cugeo_raster_file_warp_execution_close", execution), primary)
        finally:
            try:
                close_preserving_primary(lambda: _close(library, "cugeo_raster_file_warp_close", owner), primary)
            finally:
                close_preserving_primary(plan.close, primary)


class _NativeFileHandle:
    def __init__(self,library,close):
        self.library,self.close_function = library,close
        self._handle = ct.c_void_p()

    def close(self):
        _close(self.library,self.close_function,self._handle)


class _FileCudaExecution(_Owner):
    def __init__(self,library,*,thread_confined):
        self._initialize('file_execution')
        self._thread_confined = thread_confined
        self.library = library
        self.facts = None
        self._coordinate_preparation = ()

    def _require(self):
        if self._thread_confined:
            return super()._require()
        require_creator_process(self._creator[0], 'file execution')
        if not self._handle:
            failure = CugeoRasterError('file execution is closed')
            failure.code = 1
            raise failure
        return self._handle

    def wait(self):
        error = error_record()
        check_result(self.library.cugeo_raster_file_warp_execution_wait(self._require(),ct.byref(error)),error)

    def query(self):
        complete = ct.c_uint32()
        error = error_record()
        check_result(self.library.cugeo_raster_file_warp_execution_query(
            self._require(), ct.byref(complete), ct.byref(error)), error)
        return bool(complete.value)

    @property
    def file_receipt(self):
        facts = _core._json_call(self.library.cugeo_raster_file_warp_execution_receipt, self._require())
        _coordinate_receipt(facts, self._coordinate_preparation)
        return facts

    def finish_checked(self, receipt_requested):
        from ._operations.geolocation import _finish_checked
        return _finish_checked(self, receipt_requested)

    @property
    def compute_receipt(self):
        self._require()
        error = error_record()
        check_result(self.library.cugeo_raster_file_warp_execution_wait(self._handle,ct.byref(error)),error)
        native = _ComputeReceiptV1()
        native.abi_size = ct.sizeof(native)
        check_result(self.library.cugeo_raster_file_warp_execution_compute(self._handle,ct.byref(native),ct.byref(error)),error)
        self.facts = self.file_receipt
        return _core._compute_receipt_value(native)


def _device_execute(plan,reference,destination,*,transform,stream,
                    return_status,return_receipt,allocated_output,file_controls):
    import numpy as np
    from .warp import WarpResult
    from ._ordinary_compute import _cuda_scope
    from ._ffi import cuda_driver

    library = _lib()
    with _cuda_scope(plan,stream,allocated_output,lambda:library) as operation:
        operation.retain(destination,reference,operation.stream,operation.scope)
        budget,preferred,minimum = file_controls
        external = 0 if destination is None else arrays._backing_bytes(destination,True)
        external_charge = _retained_output_charge(destination)
        def allocate(shape, dtype=None, *, zero=False):
            available = (budget - external_charge - operation.native_retained_bytes
                - reference.retained_source_bytes - getattr(plan, '_file_retained_bytes', 0))
            if available <= 0:
                raise ResourceLimitError('file output storage exceeds capacity',code=8)
            return operation.allocate(shape,dtype,zero=zero,capacity_bytes=available)
        if destination is None:
            destination = allocate(plan.destination_shape,plan.dtype)
        output,output_interface = arrays._cuda_interface(destination,writable=True)
        hw = tuple(output_interface['shape'][-2:]);count = hw[0]*hw[1]
        status = allocate(hw)
        bits = allocate(((count+7)//8,),zero=True) if return_status else None
        validity = allocate(hw,bool) if return_status else None
        _,status_pointer,_,status_interface = arrays._device_byte_buffer_info(status,count,'file status')
        bits_pointer = 0
        interfaces = [(output_interface,'file destination'),(status_interface,'file status')]
        if bits is not None:
            _,bits_pointer,_,bits_interface = arrays._device_byte_buffer_info(bits,(count+7)//8,'file validity')
            interfaces.append((bits_interface,'file validity'))
        if hasattr(plan, "file_interfaces"):
            interfaces.extend(plan.file_interfaces())
        operation.dependencies = cuda_driver.handoff(interfaces,operation.stream_value)
        backing = arrays._backing_bytes(destination,True)
        ancillary = count+(count+(count+7)//8 if bits is not None else 0)
        retained = None if external is None else external + operation.native_retained_bytes - operation.native_control_bytes
        auxiliary = operation.native_control_bytes + reference.control_bytes + (count if retained is None and bits is not None else 0)
        options = _FileWarpOptions(ct.sizeof(_FileWarpOptions),int(return_receipt),budget,
            preferred[1],preferred[0],minimum[1],minimum[0],auxiliary,
            external_charge + operation.native_retained_bytes)
        indexes = reference.native_indexes()
        owner = None
        error = error_record()
        source = reference.native_source
        if not hasattr(plan, "enqueue_file"):
            owner = _NativeFileHandle(library,'cugeo_raster_file_warp_close')
            operation.prepared = owner
            with _source_guard(source):
                check_result(library.cugeo_raster_file_warp_create(plan._plan,ct.byref(reference.native_input),0,indexes,
                    0 if indexes is None else len(indexes),ct.byref(options),ct.byref(owner._handle),ct.byref(error)),error)
        io = _WarpIo(ct.sizeof(_WarpIo),0,_Raster(),output,None,0,
            ct.cast(bits_pointer,ct.POINTER(ct.c_uint8)),0 if bits is None else (count+7)//8,
            ct.cast(status_pointer,ct.POINTER(ct.c_uint8)),count,0,0)
        execution = _FileCudaExecution(library,thread_confined=owner is None)
        operation.execution = execution
        operation.submitted = True
        if owner is None:
            with _source_guard(source):
                code = plan.enqueue_file(reference.native_input,indexes,options,io,retained,
                    operation.stream_value,operation.dependencies,execution._handle,error)
        else:
            code = library.cugeo_raster_file_warp_cuda(owner._handle,ct.byref(io),int(retained is not None),
                0 if retained is None else retained,operation.stream_value,ct.byref(execution._handle),ct.byref(error))
        if code:
            failure = native_failure(code,error)
            if execution._handle.value:
                try:
                    failure.receipt = _core._json_call(library.cugeo_raster_file_warp_execution_receipt,execution._handle)
                except BaseException as receipt_error:
                    raise failure from receipt_error
            raise failure
        if bits is not None:
            arrays.convert_validity(validity,bits,pack=False,context=operation.context,stream=operation.stream_value)
        operation.record_tail()
        receipt = None
        if return_receipt:
            native = operation.finish(receipt_requested=True)
            facts = dict(execution.facts)
            _preparation_receipt(facts, reference, plan)
            for phase in ('grid_creation', 'geometry_creation'):
                creation = facts.get(phase)
                if creation is not None:
                    facts['known_peak_bytes'] = max(facts['known_peak_bytes'], creation['known_peak_bytes'])
            planning = getattr(plan, 'geometry_planning', None)
            planning_scratch = 0
            if planning is not None:
                facts['geometry_planning'] = planning
                facts['execution_known_peak_bytes'] = facts['known_peak_bytes']
                facts['known_peak_bytes'] = max(facts['known_peak_bytes'], planning['known_peak_bytes'])
                planning_scratch = planning['known_peak_bytes'] - (planning['retained_output_bytes'] or 0)
            compute = replace(native,retained_destination_bytes=backing,
                geometry_planning=planning,
                scratch_bytes=max(facts['working_peak_bytes']+ancillary, planning_scratch),wait_count=facts['host_wait_count']+2,
                allocation_count=native.allocation_count+1+2*int(bits is not None)+int(allocated_output),
                allocated_bytes=native.allocated_bytes+ancillary+
                    (int(np.prod(plan.destination_shape))*plan.dtype.itemsize if allocated_output else 0))
            receipt = FileWarpReceipt(**asdict(compute),file=facts)
        elif getattr(plan,"completion_before_return",False):
            operation.finish()
        else:
            operation.retire()
        if return_status or return_receipt:
            return WarpResult(destination,transform,validity,status if return_status else None,receipt)
        return destination,transform
