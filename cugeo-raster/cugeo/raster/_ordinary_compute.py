# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Borrowed ordinary compute adaptation and completion over prepared owners."""

from __future__ import annotations

import contextlib
import threading
from dataclasses import replace
from typing import Any

from . import _core
from ._ffi import arrays, cuda_driver
from ._ffi.facade import library
from ._ffi.retirement import retire_operation
from ._ffi.errors import (UnsupportedError, operation_context, WarpOperationError,
                          close_preserving_primary)


def imagery(value: Any, name: str, *, writable: bool = False):
    import numpy as np

    if type(value) is np.ndarray:
        arrays._raster(value, writable=writable)
        return value.shape, value.dtype, False
    if isinstance(value, np.ndarray) or not hasattr(value, "__cuda_array_interface__"):
        raise TypeError(
            f"{name} must be an exact NumPy ndarray or CUDA Array Interface imagery"
        )
    raster, interface = arrays._cuda_interface(value, writable=writable)
    return tuple(interface["shape"]), np.dtype(interface["typestr"]), True


@operation_context("warp.execute", io=WarpOperationError, cuda=WarpOperationError)
def execute(
    plan,
    source,
    destination,
    *,
    transform,
    device,
    stream,
    return_status,
    return_receipt,
    source_validity=None,
    affine=False,
    allocated_output=False,
):
    from .warp import WarpResult

    if not device:
        primary = None
        try:
            if stream is not None:
                raise ValueError("stream is valid only for CUDA imagery")
            if destination is None:
                import numpy as np

                destination = np.empty(plan.destination_shape, dtype=plan.dtype)
            if source_validity is not None:
                import numpy as np

                if type(
                    source_validity
                ) is not np.ndarray or source_validity.dtype != np.dtype(bool):
                    raise TypeError(
                        "source_validity must be an exact HW NumPy boolean field"
                    )
                if source_validity.shape != source.shape[-2:]:
                    raise ValueError("source_validity shape differs from source HW")
            data, validity, status, receipt = plan.warp_into(
                source,
                destination,
                source_validity=source_validity,
                return_status=True,
                return_receipt=True,
            )
            n = status.size
            ancillary = n * 2 + (n + 7) // 8
            allocations = 3
            if allocated_output:
                allocations += 1
            if source_validity is not None:
                ancillary += (source_validity.size + 7) // 8
                allocations += 1
            receipt = replace(
                receipt,
                allocation_count=receipt.allocation_count + allocations,
                allocated_bytes=receipt.allocated_bytes
                + ancillary
                + (destination.nbytes if allocated_output else 0),
                scratch_bytes=receipt.allocated_bytes + ancillary,
                retained_source_bytes=arrays._backing_bytes(source, False),
                retained_destination_bytes=arrays._backing_bytes(destination, False),
            )
        except BaseException as error:
            primary = error
            raise
        finally:
            close_preserving_primary(plan.close, primary)
        if return_status or return_receipt:
            return WarpResult(
                destination,
                transform,
                validity if return_status else None,
                status if return_status else None,
                receipt if return_receipt else None,
            )
        return destination if affine else (destination, transform)
    return _device_execute(
        plan,
        source,
        destination,
        transform,
        stream,
        return_status,
        return_receipt,
        source_validity,
        affine,
        allocated_output,
    )


class _CudaOperation:
    def __init__(self,plan,resolve):
        self.plan,self.resolve = plan,resolve
        self.prepared = self.execution = self.tail = None
        self.buffers,self.native_owners,self.owners = [],[],[]
        self.native_retained_bytes = self.native_control_bytes = 0
        self.dependencies = ()
        self.context,self.stream_value = 0,None
        self.submitted = self.done = self.retired = False
        self.drained = False
        self.lock = threading.Lock()

    def start(self,stream,allocated_output):
        try:
            import cupy as cp
        except ImportError:
            cp = None
        self.cp = cp
        if allocated_output and cp is None:
            raise UnsupportedError("missing capability: allocating CUDA warp requires CuPy; supply output instead",code=2)
        if cp is not None:
            cp.cuda.runtime.getDevice()
        self.stream_value,self.stream = arrays._cuda_stream(stream,"ordinary warp")
        self.context = cuda_driver.current_context(cuda_driver.driver)
        cuda_driver.require_uncaptured(self.stream_value,self.resolve)
        value = self.stream_value
        class Stream:
            def __cuda_stream__(self):
                return 0,value
        self.scope = cp.cuda.Stream.from_external(Stream()) if cp is not None else contextlib.nullcontext()

    def allocate(self,shape,dtype=None,*,zero=False,capacity_bytes=None):
        import numpy as np
        dtype = np.dtype(np.uint8 if dtype is None else dtype)
        self.submitted = True
        if self.cp is not None and capacity_bytes is None:
            result = self.cp.empty(shape,dtype=dtype)
        else:
            from ._layout_cuda import _allocate_bip
            from .io._abi import _FlatCudaByteAllocation
            size = int(np.prod(shape))*dtype.itemsize
            owner = _allocate_bip((1,1,size),np.dtype(np.uint8),self.context,
                row_pitch_alignment_bytes=1,capacity_bytes=size if capacity_bytes is None else capacity_bytes,
                include_control=capacity_bytes is not None)
            self.native_owners.append(owner)
            self.native_control_bytes += owner.info.control_budget_bytes
            self.native_retained_bytes += size + owner.info.control_budget_bytes
            result = _FlatCudaByteAllocation(owner,size,shape=shape,dtype=dtype,stream=self.stream_value)
            if self.cp is not None:
                result = self.cp.asarray(result)
        self.buffers.append(result)
        if zero:
            interface = result.__cuda_array_interface__
            cuda_driver.zero_bytes(self.context,int(interface['data'][0]),
                int(np.prod(shape))*dtype.itemsize,self.stream_value,self.resolve)
        return result

    def retain(self,*owners):
        self.owners.extend(owners)

    def record_tail(self):
        self.submitted = True
        self.tail = cuda_driver.RecordedCudaEvent(self.context,self.stream_value,self.resolve)

    def drain(self):
        if self.drained or not self.submitted:
            return
        if self.tail is not None:
            self.tail.wait()
        else:
            cuda_driver.synchronize_stream(self.context,self.stream_value,self.resolve)
        self.drained = True

    def finish(self,*,receipt_requested=False):
        with self.lock:
            if self.done:
                return None
            self.drain()
            receipt = None
            completion_failure = None
            if self.execution is not None:
                if getattr(self.plan, "completion_before_return", False):
                    receipt, completion_failure = self.execution.finish_checked(receipt_requested)
                    self.execution = None
                elif receipt_requested:
                    receipt = self.execution.compute_receipt
            if self.tail is not None:
                self.tail.close()
                self.tail = None
            while self.dependencies:
                self.dependencies[0].close()
                self.dependencies = self.dependencies[1:]
            for name in ("execution","prepared","plan"):
                owner = getattr(self,name)
                if owner is not None:
                    self.drained = False
                    owner.close()
                    self.drained = True
                    setattr(self,name,None)
            self.drain()
            self.buffers.clear()
            self.native_owners.clear()
            self.owners.clear()
            self.done = True
            if completion_failure is not None:
                raise completion_failure
            return receipt

    def retire(self):
        self.retired = True
        retire_operation(self.finish)


@contextlib.contextmanager
def _cuda_scope(plan,stream,allocated_output,resolve):
    operation = _CudaOperation(plan,resolve)
    try:
        operation.start(stream,allocated_output)
        with operation.scope:
            yield operation
        if not (operation.done or operation.retired):
            raise RuntimeError("ordinary CUDA execution lacks a completion owner")
    except BaseException as primary:
        try:
            operation.finish()
        except BaseException as cleanup:
            try:
                operation.drain()
            except BaseException:
                _core._abort_process()
            primary.cleanup_error = cleanup
        raise


def _device_execute(plan,source,destination,transform,stream,return_status,
                    return_receipt,source_validity,affine,allocated_output):
    import numpy as np
    from .warp import WarpResult

    with _cuda_scope(plan,stream,allocated_output,library) as operation:
        operation.retain(source,destination,source_validity,operation.stream,operation.scope)
        scratch_bytes = 0 if affine else plan.cuda_scratch_bytes()
        if destination is None:
            destination = operation.allocate(plan.destination_shape,plan.dtype)
        operation.submitted = True
        operation.prepared = plan.prepare_cuda(context=operation.context, stream=operation.stream)
        prepared = operation.prepared
        memory = prepared.memory() if not affine else dict(workspace_bytes=0,
            execution_close_wait_count=2,coordinate_preparation=None)
        interface = destination.__cuda_array_interface__
        hw = tuple(interface['shape'][-2:])
        pixels = hw[0]*hw[1]
        status = operation.allocate((pixels,))
        bits = operation.allocate(((pixels+7)//8,),zero=True) if return_status else None
        validity = operation.allocate(hw,bool) if return_status else None
        scratch = operation.allocate((scratch_bytes,)) if scratch_bytes else None
        source_bits = None
        if source_validity is not None:
            if not hasattr(source_validity,'__cuda_array_interface__'):
                raise TypeError("source_validity must be a same-residency HW boolean field")
            interface = arrays._unmasked_cuda_interface(source_validity, "source_validity")
            expected_shape = tuple(source.__cuda_array_interface__['shape'][-2:])
            if tuple(interface['shape']) != expected_shape:
                raise ValueError("source_validity shape differs from source HW")
            operation.dependencies = cuda_driver.handoff([(interface,'source_validity')],operation.stream_value)
            source_bits = operation.allocate(((int(np.prod(expected_shape))+7)//8,),zero=True)
            arrays.convert_validity(source_validity,source_bits,pack=True,
                context=operation.context,stream=operation.stream_value)
        args = (source,destination,status) if affine else (source,destination,status,scratch)
        operation.execution = prepared.enqueue(*args,stream=operation.stream,
            source_validity=source_bits,destination_validity=bits,producer_handoff=True)
        if return_status:
            arrays.convert_validity(validity,bits,pack=False,context=operation.context,stream=operation.stream_value)
        operation.record_tail()
        receipt = None
        if return_receipt:
            buffer_count = len(operation.buffers)
            ancillary = sum(int(np.prod(value.__cuda_array_interface__['shape']))*
                np.dtype(value.__cuda_array_interface__['typestr']).itemsize for value in operation.buffers)
            receipt = operation.finish(receipt_requested=True)
            preparation = memory['coordinate_preparation'] or {}
            pre_count = int(preparation.get('preparation_allocation_count',0))
            pre_bytes = int(preparation.get('preparation_allocated_bytes',0))
            workspace = int(memory['workspace_bytes'])
            upload_bytes = int(memory.get('retained_coordinate_bytes',0))
            upload_count = int(memory.get('preparation_uploads',0))
            planning = getattr(plan,'geometry_planning',None) or {}
            receipt = replace(receipt,allocation_count=receipt.allocation_count+buffer_count+pre_count+int(workspace!=0)+upload_count+int(planning.get('allocation_count',0)),
                allocated_bytes=receipt.allocated_bytes+ancillary+pre_bytes+workspace+upload_bytes+int(planning.get('allocated_bytes',0)),
                preparation_allocation_count=pre_count+upload_count+int(planning.get('allocation_count',0)),
                preparation_allocated_bytes=pre_bytes+upload_bytes+int(planning.get('allocated_bytes',0)),workspace_bytes=workspace,
                host_to_device_transfer_bytes=receipt.host_to_device_transfer_bytes+int(preparation.get('preparation_host_to_device_transfer_bytes',0))+int(planning.get('host_to_device_bytes',0)),
                device_to_host_transfer_bytes=receipt.device_to_host_transfer_bytes+int(planning.get('device_to_host_bytes',0)),
                geometry_planning=planning or None,
                scratch_bytes=receipt.scratch_bytes+ancillary-(destination.nbytes if allocated_output else 0),
                wait_count=receipt.wait_count+1+int(memory['execution_close_wait_count'])+int(memory.get('preparation_waits',0))+int(planning.get('wait_count',0))+int(preparation.get('preparation_wait_count',0)),
                retained_source_bytes=arrays._backing_bytes(source,True),retained_destination_bytes=arrays._backing_bytes(destination,True))
        elif getattr(plan,'completion_before_return',False):
            operation.finish()
        else:
            operation.retire()
        status_field = status.reshape(hw) if operation.cp is not None else status
        if operation.cp is None:
            status_field._shape = hw
        if return_status or return_receipt:
            return WarpResult(destination,transform,validity if return_status else None,
                              status_field if return_status else None,receipt)
        return destination if affine else (destination,transform)
