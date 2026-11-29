# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Chip scheduling, chip iteration and the device batches they submit."""

from __future__ import annotations

import contextlib
import ctypes as ct
import dataclasses
import operator
import sys
from collections.abc import Iterator, Sequence
from typing import Any

from .. import _core
from .._memory_resource import MemoryAdmission
from ._presentation import (
    _batch_output_presentation,
    _indexes,
    _requested_output_bytes,
    _requests,
)
from ._reader_cuda import _JPEG2000_DEFAULT_MAX_COMPRESSED_BYTES, _current_read_stream
from .._ffi.errors import ResourceLimitError, close_preserving_primary
from ._types import ChipBatch, DType, ImageInfo


def _chip_shape(value: int | Sequence[int]) -> tuple[int, int]:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        if len(value) != 2:
            raise ValueError("chip_size must be an integer or (height, width)")
        height, width = (operator.index(item) for item in value)
    else:
        height = width = operator.index(value)
    if height <= 0 or width <= 0:
        raise ValueError("chip dimensions must be positive")
    return height, width


def _chip_axis_starts(start: int, stop: int, total: int, size: int) -> tuple[int, ...]:
    if total < size:
        raise ValueError(
            f"the {total}-pixel source axis cannot contain a {size}-pixel chip"
        )
    if stop - start < size:
        return (min(max(start, 0), total - size),)
    values = list(range(start, stop - size + 1, size))
    if values[-1] != stop - size:
        values.append(stop - size)
    return tuple(values)


def _clear_exception_frames(error: BaseException | None) -> None:
    import traceback

    failures = [error]
    seen = set()
    while failures:
        failure = failures.pop()
        if failure is None or id(failure) in seen:
            continue
        seen.add(id(failure))
        traceback.clear_frames(failure.__traceback__)
        failures.extend((failure.__cause__, failure.__context__))
        if isinstance(failure, BaseExceptionGroup):
            failures.extend(failure.exceptions)


def _chip_budget(value: int) -> int:
    budget = operator.index(value)
    maximum = min((1 << 64) - 1, (1 << (ct.sizeof(ct.c_size_t) * 8)) - 1)
    if not 0 < budget <= maximum:
        raise ValueError("memory_budget_bytes must be a positive uint64/size_t")
    return budget


def _check_chip_capacity(budget: int, chip_bytes: int) -> None:
    if chip_bytes >= budget or chip_bytes > sys.maxsize:
        failure = ResourceLimitError("one chip leaves no native capacity", context={"origin": "binding"})
        failure.code = 8
        raise failure


def _chip_schedule(max_windows: int, budget: int, chip_bytes: int) -> tuple[int, int]:
    wave = min(max_windows, budget // 2 // chip_bytes // 2, sys.maxsize // chip_bytes)
    banks = 2 if wave else 1
    return max(1, wave), banks


def _chip_capacities(budget: int, banks: int, wave: int, chip_bytes: int) -> tuple[int, int]:
    output_capacity = banks * wave * chip_bytes
    return output_capacity, budget - output_capacity


def _chip_receipt_fields(
    budget: int, output_capacity: int, requested: int, pending_bytes: int, output_peak: int,
) -> dict[str, int]:
    return dict(
        iterator_budget_bytes=budget,
        iterator_output_capacity_bytes=output_capacity,
        iterator_output_retained_bytes=requested + pending_bytes,
        iterator_output_peak_bytes=output_peak,
    )


def _allocate_batch_output(
    cp: Any, shape: tuple[int, ...], dtype: Any, context: int,
) -> Any:
    import numpy as np
    from .._layout_cuda import CudaLayoutCopy

    requested = _requested_output_bytes(shape, dtype.itemsize)
    allocation = None
    try:
        with CudaLayoutCopy((1, requested, 1), np.dtype("uint8"), context=context) as plan:
            allocation = plan.allocate_bip(row_pitch_alignment_bytes=1, capacity_bytes=requested)
        info = allocation.info
        memory = cp.cuda.UnownedMemory(
            info.device_pointer, requested, allocation, device_id=info.device_ordinal,
        )
        return cp.ndarray(shape, dtype=dtype, memptr=cp.cuda.MemoryPointer(memory, 0))
    except BaseException as error:
        if allocation is not None:
            close_preserving_primary(allocation.close, error)
        raise


def _close_chip_pending(pending: list, active: BaseException | None) -> None:
    cleanup_failures = []
    for _, _, owner in pending:
        try:
            owner.close()
        except BaseException as error:
            cleanup_failures.append(error)
    pending[:] = [entry for entry in pending if not entry[2].closed]
    owner = None
    for failure in cleanup_failures:
        _clear_exception_frames(failure)
    _clear_exception_frames(active)
    if cleanup_failures:
        if active is None or isinstance(active, GeneratorExit):
            raise cleanup_failures[0]
        active.add_note(f"chip iterator cleanup also failed: {cleanup_failures[0]}")


def _jpeg2000_chip_batches(
    info: Any,
    chip_shape: tuple[int, int],
    batch_size: int,
) -> tuple[tuple[_core.Window, ...], ...]:
    chip_height, chip_width = chip_shape
    per_tile: list[tuple[_core.Window, ...]] = []
    seen: set[tuple[int, int, int, int]] = set()
    for tile_y in range(info.tiles_y):
        tile_top = info.tile_y_origin + tile_y * info.tile_height
        top = max(0, tile_top)
        bottom = min(info.height, tile_top + info.tile_height)
        if bottom <= top:
            continue
        ys = _chip_axis_starts(top, bottom, info.height, chip_height)
        for tile_x in range(info.tiles_x):
            tile_left = info.tile_x_origin + tile_x * info.tile_width
            left = max(0, tile_left)
            right = min(info.width, tile_left + info.tile_width)
            if right <= left:
                continue
            xs = _chip_axis_starts(left, right, info.width, chip_width)
            windows: list[_core.Window] = []
            for y in ys:
                for x in xs:
                    values = (x, y, chip_width, chip_height)
                    if values not in seen:
                        seen.add(values)
                        windows.append(_core.Window(*values))
            if windows:
                per_tile.append(tuple(windows))

    batches: list[tuple[_core.Window, ...]] = []
    pending: list[_core.Window] = []
    for index, tile in enumerate(per_tile):
        pending.extend(tile)
        complete = (
            len(pending) if index == len(per_tile) - 1
            else len(pending) // batch_size * batch_size
        )
        if complete:
            batches.append(tuple(pending[:complete]))
            pending = pending[complete:]
    return tuple(batches)



class _TiffChipView:
    def __init__(self, output: Any, index: int, layout: str, stream: int) -> None:
        interface = dict(output.__cuda_array_interface__)
        shape = tuple(interface["shape"])
        strides = interface.get("strides")
        if strides is None:
            import numpy as np
            values = [np.dtype(interface["typestr"]).itemsize]
            for size in reversed(shape[1:]):
                values.insert(0, values[0] * size)
            strides = tuple(values)
        if len(strides) != 4 or any(operator.index(value) <= 0 for value in strides):
            raise ValueError("TIFF batch output requires positive four-dimensional strides")
        row, pixel = (2, 3)
        interface.update(
            shape=(shape[row], shape[pixel]),
            strides=(strides[row], strides[pixel]),
            data=(interface["data"][0] + index * strides[0], interface["data"][1]),
            stream=1 if stream == 0 else stream,
        )
        self._owner = output
        self.__cuda_array_interface__ = interface


def _tiff_batch_key(context: int, stream: Any, device_bytes: Any, pinned_bytes: Any, threads: int) -> tuple:
    return (
        context,
        _core._cuda_stream(stream, "TIFF batch")[0],
        (1 << 30) if device_bytes is None else operator.index(device_bytes),
        (512 << 20) if pinned_bytes is None else operator.index(pinned_bytes),
        operator.index(threads),
    )


class _TiffDatasetPending:
    def __init__(self, pending: Any, output: Any) -> None:
        self._pending = pending
        self._output = output
        self._result = None

    @property
    def closed(self) -> bool:
        return self._pending.closed

    def query(self) -> bool:
        return self._pending.query()

    def complete(self) -> tuple[Any, Any]:
        if self._result is None:
            receipt = self._pending.complete()
            self._pending.close()
            self._result = (self._output, receipt)
        return self._result

    def close(self) -> None:
        self._pending.close()

    def __enter__(self) -> "_TiffDatasetPending":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self) -> None:
        if getattr(self, "_pending", None) is not None:
            try:
                self.close()
            except BaseException:
                _core._abort_process()


def _tiff_chip_waves(info: ImageInfo, shape: tuple[int, int], max_tiles: int) -> tuple[tuple[_core.Window, ...], ...]:
    if not info.tiled or not info.block_width or not info.block_height:
        raise _core.UnsupportedError("TIFF chip iteration requires tiled input")
    height, width = shape
    tile_width, tile_height = info.block_width, info.block_height
    windows = []
    footprints = []
    seen = set()
    parents = []
    first_consumer = {}

    def root(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for top in range(0, info.height, tile_height):
        for left in range(0, info.width, tile_width):
            ys = _chip_axis_starts(top, min(top + tile_height, info.height), info.height, height)
            xs = _chip_axis_starts(left, min(left + tile_width, info.width), info.width, width)
            for y in ys:
                for x in xs:
                    values = (x, y, width, height)
                    if values in seen:
                        continue
                    seen.add(values)
                    index = len(windows)
                    windows.append(_core.Window(*values))
                    parents.append(index)
                    tiles = {(tx, ty) for ty in range(y // tile_height, (y + height - 1) // tile_height + 1)
                             for tx in range(x // tile_width, (x + width - 1) // tile_width + 1)}
                    footprints.append(tiles)
                    for tile in tiles:
                        if tile in first_consumer:
                            parents[root(index)] = root(first_consumer[tile])
                        else:
                            first_consumer[tile] = index
    components = {}
    for index, window in enumerate(windows):
        group, tiles = components.setdefault(root(index), ([], set()))
        group.append(window)
        tiles.update(footprints[index])
    waves = []
    pending = []
    tile_count = 0
    for group, tiles in components.values():
        if len(tiles) > max_tiles:
            raise ValueError("connected TIFF chip windows exceed decode_tiles; increase the decode wave budget")
        if pending and tile_count + len(tiles) > max_tiles:
            waves.append(tuple(pending))
            pending, tile_count = [], 0
        pending.extend(group)
        tile_count += len(tiles)
    if pending:
        waves.append(tuple(pending))
    return tuple(waves)


def _device_batch_indexes(dataset: Any, indexes: Any, image: int = 0) -> tuple[int, ...]:
    info = dataset._image_info(image)
    selected, _ = _indexes(indexes, info.bands)
    if dataset._format == "tiff":
        if info.dtype != DType.UINT16 or info.bands != 1 or selected != (1,):
            raise _core.UnsupportedError("TIFF device batches require UInt16 C1 in source order")
    return selected


def _submit_tiff_many(
    dataset: Any, requests: Any, *, out: Any, out_dtype: Any, indexes: Any, stream: Any,
    context: Any, device_scratch_bytes: Any, pinned_scratch_bytes: Any, host_threads: int,
) -> Any:
    from .jpeg2000 import _current_cuda_context
    from .nvcomp import DeflateTiffReader, DeflateTiffRequest

    if stream is None:
        from ._reader_cuda import _current_read_stream
        stream = _current_read_stream()
    normalized = _requests(requests)
    for request in normalized:
        selected = _device_batch_indexes(dataset, indexes, request.image)
    selected_layout, shape = _batch_output_presentation(
        out, indexes=selected, windows=tuple(item.window for item in normalized),
    )
    import numpy as np
    from ._dtype import admit
    dtype = admit(np.dtype("uint16") if out_dtype is None else out_dtype) if out is None else admit(np.dtype(out.__cuda_array_interface__["typestr"]))
    _requested_output_bytes(shape, dtype.itemsize)
    if out is None:
        import cupy as cp
        with cp.cuda.ExternalStream(
                _core._cuda_stream(stream, "TIFF batch allocation")[0]):
            out = cp.empty(shape, dtype=dtype)
            interface = out.__cuda_array_interface__
    else:
        if not hasattr(out, "__cuda_array_interface__"):
            raise TypeError("TIFF device batch output requires CUDA Array Interface")
        interface = out.__cuda_array_interface__
    if tuple(interface["shape"]) != shape:
        raise ValueError(f"TIFF device batch output must have shape {shape}")
    context_value = _current_cuda_context()
    if context is not None and operator.index(getattr(context, "ptr", context)) != context_value:
        raise ValueError("TIFF batch context does not match the current CUDA context")
    key = _tiff_batch_key(context_value, stream, device_scratch_bytes, pinned_scratch_bytes, host_threads)
    _, stream_value, device_limit, pinned_limit, host_threads = key
    _retire_tiff_batch_session(dataset, key)
    session = getattr(dataset, "_tiff_batch_session", None)
    if session is None:
        stream_owner = stream
        reader = DeflateTiffReader(stream=stream_owner, host_threads=host_threads,
                                  max_device_bytes=device_limit, max_pinned_bytes=pinned_limit)
        dataset._tiff_batch_session = session = (key, reader, stream_owner)
    _core._require_cuda_array_ready(interface, stream_value, "CUDA batch out")
    stream_pointer = _core._cuda_stream(session[2], "TIFF batch execution")[0]
    native_requests = [
        DeflateTiffRequest(dataset._source, item.window,
                          _TiffChipView(out, index, selected_layout, stream_pointer), item.image)
        for index, item in enumerate(normalized)
    ]
    return _TiffDatasetPending(session[1].submit_many_into(native_requests), out)


def _retire_tiff_batch_session(dataset: Any, compatible_key: tuple | None = None) -> None:
    session = getattr(dataset, "_tiff_batch_session", None)
    if session is not None and (compatible_key is None or session[0] != compatible_key):
        if any(not pending.closed for pending in session[1]._pending):
            raise ValueError("complete pending TIFF batches before changing stream or resource limits")
        session[1].close()
        dataset._tiff_batch_session = None


def _iter_tiff_chips(
    dataset: Any, shape: tuple[int, int], target: int, decode_tiles: int, budget: int,
    indexes: tuple[int, ...], *, stream: Any | None, out_dtype: Any | None = None,
) -> Iterator[ChipBatch]:
    from collections import deque
    import numpy as np

    decode_tiles = operator.index(decode_tiles)
    if decode_tiles <= 0:
        raise ValueError("decode_tiles must be positive")
    dtype = np.dtype("uint16") if out_dtype is None else out_dtype
    chip_bytes = _requested_output_bytes((*shape, len(indexes)), dtype.itemsize)
    budget = _chip_budget(budget)
    waves = _tiff_chip_waves(dataset.metadata.images[0], shape, decode_tiles)
    _check_chip_capacity(budget, chip_bytes)
    wave, banks = _chip_schedule(max(map(len, waves)), budget, chip_bytes)
    try:
        import cupy as cp
    except ImportError as error:
        raise _core.UnsupportedError("TIFF chip iteration requires CuPy") from error
    from .jpeg2000 import _current_cuda_context

    _retire_tiff_batch_session(dataset)
    cp.cuda.runtime.free(0)
    stream = _current_read_stream() if stream is None else stream
    operation_stream = cp.cuda.ExternalStream(
        _core._cuda_stream(stream, "TIFF chip iteration")[0])
    context = _current_cuda_context()
    remaining, pending = deque(waves), []
    offset = 0
    data = out = owner = None
    output_capacity, native_capacity = _chip_capacities(budget, banks, wave, chip_bytes)
    output_peak = 0
    reduce_prefetch = False
    fresh_retry = True
    primary = None
    try:
        while remaining or pending:
            if reduce_prefetch and not pending:
                _retire_tiff_batch_session(dataset)
                banks = 1
                output_capacity, native_capacity = _chip_capacities(budget, banks, wave, chip_bytes)
                reduce_prefetch = False
                fresh_retry = True
            while remaining and len(pending) < banks:
                windows = remaining[0][offset:offset + wave]
                requested = len(windows) * chip_bytes
                retained = sum(item[1] for item in pending)
                retry = False
                try:
                    _retire_tiff_batch_session(
                        dataset, _tiff_batch_key(context, stream, native_capacity, None, 8),
                    )
                    with operation_stream:
                        out = _allocate_batch_output(
                            cp, (len(windows), len(indexes), *shape), dtype, context,
                        )
                        output_peak = max(output_peak, retained + requested)
                        owner = dataset.submit_many(
                            windows, out=out, backend="nvcomp", indexes=indexes,
                            stream=stream, context=context, device_scratch_bytes=native_capacity, max_workers=8,
                        )
                    pending.append((windows, requested, owner))
                except _core.CugeoRasterError as error:
                    if error.code != 8 or (not pending and fresh_retry and wave == banks == 1):
                        raise
                    _clear_exception_frames(error)
                    retry = True
                finally:
                    out = owner = None
                if retry:
                    if pending:
                        reduce_prefetch = True
                        break
                    _retire_tiff_batch_session(dataset)
                    if fresh_retry:
                        if wave > 1:
                            wave = max(1, wave // 2)
                        else:
                            banks = 1
                        output_capacity, native_capacity = _chip_capacities(budget, banks, wave, chip_bytes)
                    fresh_retry = True
                    continue
                fresh_retry = False
                offset += len(windows)
                if offset == len(remaining[0]):
                    remaining.popleft()
                    offset = 0
            windows, requested, owner = pending[0]
            data, receipt = owner.complete()
            pending.pop(0)
            owner = None
            receipt = dataclasses.replace(
                receipt, iterator_native_capacity_bytes=native_capacity,
                **_chip_receipt_fields(
                    budget, output_capacity, requested, sum(item[1] for item in pending), output_peak,
                ),
            )
            for start in range(0, len(windows), target):
                yield ChipBatch(data=data[start:start + target], windows=windows[start:start + target], receipt=receipt)
            data = None
    except BaseException as error:
        primary = error
        raise
    finally:
        data = out = owner = None
        _close_chip_pending(pending, primary)


def _jpeg2000_pool_reference(pool: Any | None) -> Any:
    from .._jpeg2000_pool import Jpeg2000Pool

    if pool is not None and not isinstance(pool, Jpeg2000Pool):
        raise TypeError("jpeg2000_pool must be a Jpeg2000Pool")
    return Jpeg2000Pool.lookup_default() if pool is None else pool.clone()


def _chip_resource_error(reason: str) -> _core.CugeoRasterError:
    failure = ResourceLimitError(reason, context={"origin": "binding"})
    failure.code = 8
    return failure


def _try_chip_output_admission(gate: Any, requested: int) -> Any | None:
    while True:
        lease = gate.try_admit(requested)
        if lease is not None:
            return lease
        facts = gate.info()
        if (facts.capacity_bytes - facts.current_bytes < requested
                or facts.live_leases >= facts.record_capacity):
            return None


class _Jpeg2000ChipPending:
    """One iterator backing charge, retained through native failure cleanup."""

    def __init__(self, pending: Any, lease: Any, result: Any = None) -> None:
        self.pending = pending
        self.lease = lease
        self.result = result
        if pending is not None:
            pending._iterator_output_lease = lease

    @property
    def closed(self) -> bool:
        return (self.pending is None or self.pending.closed) and self.lease is None

    def complete(self) -> tuple[Any, Any]:
        return self.result if self.pending is None else self.pending.complete()

    def close(self) -> None:
        try:
            if self.pending is not None:
                self.pending.close()
        finally:
            if self.pending is None or self.pending.closed:
                if self.lease is not None:
                    self.lease.close()
                    self.lease = None
                    if self.pending is not None:
                        self.pending._iterator_output_lease = None
                self.result = None


def _iter_jpeg2000_chips(
    dataset: Any, source: Any, shape: tuple[int, int], target: int,
    selected: tuple[int, ...], memory_budget_bytes: int | None,
    *, pool: Any | None, stream: Any | None, out_dtype: Any | None = None,
) -> Iterator[ChipBatch]:
    from collections import deque
    import numpy as np

    budget = (1 << 30) if memory_budget_bytes is None else _chip_budget(memory_budget_bytes)
    batches = _jpeg2000_chip_batches(source.info, shape, target)
    if not batches:
        raise ValueError("the source produced no complete chip batches")
    dtype = np.dtype(source.info.dtype.value) if out_dtype is None else out_dtype
    chip_bytes = _requested_output_bytes((*shape, len(selected)), dtype.itemsize)
    pending_limit = 2
    source._require_creator_process()
    if pool is not None:
        from .._jpeg2000_pool import Jpeg2000Pool
        if not isinstance(pool, Jpeg2000Pool):
            raise TypeError("jpeg2000_pool must be a Jpeg2000Pool")
        pool._require_creator_process()
    if chip_bytes > budget or chip_bytes > sys.maxsize:
        raise _chip_resource_error("one chip exceeds the iterator output budget")
    if stream is None:
        try:
            import cupy as cp
        except ImportError as error:
            raise _core.UnsupportedError("JPEG2000 chip iteration requires CuPy") from error
        cp.cuda.runtime.free(0)
        stream = _current_read_stream()
    retained_pool = _jpeg2000_pool_reference(pool)
    if retained_pool is None:
        from .._jpeg2000_pool import Jpeg2000Pool
        retained_pool = Jpeg2000Pool._lookup_default_wait()
    gate = None
    pending = []
    current = None
    data = out = owner = lease = None
    primary = None
    try:
        gate = MemoryAdmission(budget, record_capacity=pending_limit)
        try:
            import cupy as cp
        except ImportError as error:
            raise _core.UnsupportedError("JPEG2000 chip iteration requires CuPy") from error
        from .jpeg2000 import _current_cuda_context

        stream = _current_read_stream() if stream is None else stream
        stream_value, stream = _core._cuda_stream(stream, "JPEG2000 chip iteration")
        operation_stream = cp.cuda.ExternalStream(stream_value)
        context = _current_cuda_context()
        remaining = deque(batches)
        offset = 0
        wave = min(max(map(len, batches)), budget // chip_bytes,
                   sys.maxsize // chip_bytes)
        output_peak = 0
        while remaining or pending:
            while remaining and len(pending) < pending_limit:
                retained = sum(item[1] for item in pending)
                admission_info = gate.info()
                available = admission_info.capacity_bytes - admission_info.current_bytes
                take = min(wave, available // chip_bytes)
                if offset + take < len(remaining[0]) and take >= target:
                    take -= take % target
                if pending and wave >= target and take < min(target, len(remaining[0]) - offset):
                    break
                if take == 0:
                    if pending:
                        break
                    raise _chip_resource_error("output admission has insufficient available bytes")
                windows = remaining[0][offset:offset + take]
                requested = len(windows) * chip_bytes
                lease = _try_chip_output_admission(gate, requested)
                if lease is None:
                    if pending:
                        break
                    raise _chip_resource_error("output admission cannot make progress")
                retry = False
                native_failure = False
                try:
                    with operation_stream:
                        out = _allocate_batch_output(
                            cp, (len(windows), len(selected), *shape), dtype, context,
                        )
                        output_peak = max(output_peak, retained + requested)
                        native_failure = True
                        owner = dataset.submit_many(
                            windows, out=out, indexes=selected,
                            stream=stream, context=context,
                            max_compressed_bytes=max(1, dataset.metadata.file_size_bytes),
                            jpeg2000_pool=retained_pool,
                        )
                    native_failure = False
                    if owner is None:
                        out = None
                        lease.close()
                        lease = None
                        if pending:
                            break
                        lease = _try_chip_output_admission(gate, requested)
                        if lease is None:
                            raise _chip_resource_error("output admission cannot make progress")
                        with operation_stream:
                            out = _allocate_batch_output(
                                cp, (len(windows), len(selected), *shape), dtype, context,
                            )
                            native_failure = True
                            result = dataset.read_many(
                                windows, out=out, indexes=selected,
                                stream=stream, context=context,
                                max_compressed_bytes=max(1, dataset.metadata.file_size_bytes),
                                jpeg2000_pool=retained_pool, return_receipt=True,
                            )
                        native_failure = False
                        owner = _Jpeg2000ChipPending(None, lease, result)
                        result = None
                    else:
                        owner = _Jpeg2000ChipPending(owner, lease)
                    pending.append((windows, requested, owner))
                    lease = None
                except _core.CugeoRasterError as error:
                    if error.code != 8 or not native_failure or len(windows) == 1:
                        raise
                    _clear_exception_frames(error)
                    retry = True
                finally:
                    out = owner = None
                    if lease is not None:
                        lease.close()
                        lease = None
                if retry:
                    if pending:
                        break
                    wave = max(1, len(windows) // 2)
                    continue
                offset += len(windows)
                if offset == len(remaining[0]):
                    remaining.popleft()
                    offset = 0
            windows, requested, current = pending.pop(0)
            data, receipt = current.complete()
            receipt = dataclasses.replace(
                receipt, **_chip_receipt_fields(
                    budget, budget, requested, sum(item[1] for item in pending), output_peak,
                ),
            )
            for start in range(0, len(windows), target):
                yield ChipBatch(data=data[start:start + target], windows=windows[start:start + target], receipt=receipt)
            data = None
            current.close()
            current = None
    except BaseException as error:
        primary = error
        raise
    finally:
        data = out = owner = None
        if lease is not None:
            lease.close()
        if current is not None:
            pending.append(((), 0, current))
            current = None
        try:
            _close_chip_pending(pending, primary)
        finally:
            if gate is not None:
                gate.close()
            retained_pool.close()


@contextlib.contextmanager
def _batch_cuda_context(out: Any, stream: Any, context: Any) -> Iterator[tuple[Any, int, Any]]:
    from .jpeg2000 import _CudaContext, _current_cuda_context

    context_value = None if context is None else operator.index(getattr(context, "ptr", context))
    if context_value is not None and context_value <= 0:
        raise ValueError("context must be a non-null CUDA context handle")
    activate = contextlib.nullcontext() if context_value is None else _CudaContext(context_value)
    cp = None
    if out is None or stream is None:
        try:
            import cupy as cp
        except ImportError as error:
            raise _core.UnsupportedError("JPEG2000 batch read requires CuPy to allocate or select a stream") from error
    with activate:
        if stream is None:
            stream = _current_read_stream()
        operation_stream = (
            cp.cuda.ExternalStream(_core._cuda_stream(stream, "JPEG2000 batch read")[0])
            if out is None else contextlib.nullcontext()
        )
        with operation_stream:
            if out is None:
                cp.cuda.runtime.free(0)
            if context_value is None:
                context_value = _current_cuda_context()
            yield cp, context_value, stream


def _read_many_jpeg2000(
    dataset: Any, source: Any, requests: Sequence[_core.ReadRequest | _core.Window | Sequence[int]],
    *, out: Any | None, out_dtype: Any | None, indexes: int | Sequence[int] | None,
    policy: _core.ReadPolicy | None,
    backend: str | _core.ReadBackendPolicy | None,
    allow_sub_batches: bool | None, max_workers: int | None,
    cancellation: _core.ReadCancellation | None, stream: int | Any | None,
    context: int | Any | None, max_compressed_bytes: int | None,
    pool: Any | None, return_receipt: bool, submit: bool,
) -> Any:
    if isinstance(requests, _core.ReadBatchPlan):
        raise TypeError("JPEG2000 read_many accepts a sequence of windows")
    normalized = _requests(requests)
    if any(request.image != 0 for request in normalized):
        raise ValueError("JPEG2000 has one image and requires image=0")
    selected = _device_batch_indexes(dataset, indexes)
    if any(
        value is not None
        for value in (policy, allow_sub_batches, max_workers, cancellation)
    ):
        raise ValueError(
            "host read policy, cancellation, and worker options do not apply "
            "to JPEG2000 device batches"
        )
    if backend not in (None, "nvjpeg2k"):
        raise ValueError("JPEG2000 read_many requires backend='nvjpeg2k'")
    import numpy as np
    from ._dtype import admit

    _, shape = _batch_output_presentation(
        out, indexes=selected, windows=tuple(request.window for request in normalized),
    )
    if out is None:
        dtype = admit(np.dtype(dataset.metadata.images[0].dtype.value) if out_dtype is None else out_dtype)
    else:
        dtype = admit(np.dtype(out.__cuda_array_interface__["typestr"]))
    _requested_output_bytes(shape, dtype.itemsize)
    source._require_creator_process()
    if pool is not None:
        from .._jpeg2000_pool import Jpeg2000Pool
        if not isinstance(pool, Jpeg2000Pool):
            raise TypeError("jpeg2000_pool must be a Jpeg2000Pool")
        pool._require_creator_process()
    with _batch_cuda_context(out, stream, context) as (cp, context_value, stream):
        retained_pool = _jpeg2000_pool_reference(pool)
        if retained_pool is None:
            if submit:
                return None
            from .._jpeg2000_pool import Jpeg2000Pool
            retained_pool = Jpeg2000Pool._lookup_default_wait()
        primary = None
        try:
            return _read_many_jpeg2000_output(
                source, normalized, selected, shape, dtype, cp=cp, out=out, stream=stream,
                context=context_value, max_compressed_bytes=max_compressed_bytes,
                return_receipt=return_receipt, submit=submit, pool=retained_pool,
            )
        except BaseException as error:
            primary = error
            raise
        finally:
            close_preserving_primary(retained_pool.close, primary)


def _read_many_jpeg2000_output(
    source: Any, normalized: Any, selected: tuple[int, ...], shape: tuple[int, ...],
    dtype: Any,
    *, cp: Any, out: Any, stream: Any, context: Any, max_compressed_bytes: Any,
    return_receipt: bool, submit: bool, pool: Any,
) -> Any:
    if out is None:
        out = cp.empty(shape, dtype=dtype)
    read = source.submit_many_device_into if submit else source.read_many_device_into
    receipt = read(
        out,
        tuple(request.window for request in normalized),
        context=context,
        stream=stream,
        max_compressed_bytes=(
            _JPEG2000_DEFAULT_MAX_COMPRESSED_BYTES
            if max_compressed_bytes is None
            else operator.index(max_compressed_bytes)
        ),
        pool=pool,
        indexes=selected,
    )
    if submit:
        return receipt
    return (out, receipt) if return_receipt else out
