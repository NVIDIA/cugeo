# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Partitioned JPEG2000 reads: bounded tile jobs and managed decoder workers."""

from __future__ import annotations

from .._affine import Affine, to_native

import ctypes as ct
import operator
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import wraps
from typing import TYPE_CHECKING, Any

from .. import _core
from .._resampling import Resampling, admit
from . import jpeg2000
from ._abi import _FlatCudaByteAllocation

if TYPE_CHECKING:
    from .._ffi.cuda_driver import ManagedCudaStream
    from ._jpeg2000_prepared import (
        Jpeg2000AffineExecution,
        Jpeg2000AffinePrepared,
        Jpeg2000Execution,
        Jpeg2000Prepared,
    )


class _CudaPartitionView:
    def __init__(
        self,
        owner: Any,
        interface: dict[str, Any],
        stream: int,
        window: tuple[int, int, int, int],
    ) -> None:
        x, y, width, height = window
        shape = tuple(int(value) for value in interface["shape"])
        strides = interface.get("strides")
        typestr = interface["typestr"]
        import numpy as np

        element = int(np.dtype(typestr).itemsize)
        if strides is None:
            if len(shape) == 2:
                strides = (shape[1] * element, element)
            else:
                strides = (shape[1] * shape[2] * element, shape[2] * element, element)
        strides = tuple(int(value) for value in strides)
        pointer = int(interface["data"][0]) + y * strides[-2] + x * strides[-1]
        partition_shape = (
            (height, width)
            if len(shape) == 2
            else (shape[0], height, width)
        )
        self.owner = owner
        self.__cuda_array_interface__ = {
            "version": 3,
            "shape": partition_shape,
            "strides": strides,
            "typestr": typestr,
            "data": (pointer, False),
            "stream": stream,
        }


class _CudaReadyView:
    """Zero-copy CAI view after the facade synchronized its producer."""

    def __init__(self, owner: Any, stream: int) -> None:
        self.owner = owner
        interface = dict(owner.__cuda_array_interface__)
        interface["stream"] = stream
        self.__cuda_array_interface__ = interface


_PARTITION_GRIDS = {
    1: (1, 1),
    2: (1, 2),
    4: (2, 2),
    8: (2, 4),
    16: (4, 4),
    32: (4, 8),
}
_AUTO_PARTITION_THRESHOLDS = (
    (64 * 1024 * 1024, 8),
    (16 * 1024 * 1024, 4),
    (4 * 1024 * 1024, 2),
)


def _tile_bounds(tile_count: int, parts: int, tile_size: int, pixels: int) -> list[int]:
    quotient, remainder = divmod(tile_count, parts)
    sizes = [quotient + (index < remainder) for index in range(parts)]
    bounds = [0]
    for size in sizes:
        bounds.append(min(pixels, bounds[-1] + size * tile_size))
    bounds[-1] = pixels
    return bounds


def _reduced_tile_bounds(
    tile_count: int,
    parts: int,
    tile_size: int,
    pixels: int,
    discard_levels: int,
) -> list[int]:
    if discard_levels == 0:
        return _tile_bounds(tile_count, parts, tile_size, pixels)
    scale = 1 << discard_levels
    tile_offsets = [0]
    for tile in range(tile_count):
        start = min(pixels, tile * tile_size)
        end = min(pixels, start + tile_size)
        reduced_start = (start + scale - 1) // scale
        reduced_end = (end + scale - 1) // scale
        tile_offsets.append(tile_offsets[-1] + reduced_end - reduced_start)
    reduced_pixels = (pixels + scale - 1) // scale
    if tile_offsets[-1] != reduced_pixels:
        raise _core.UnsupportedError(
            "JPEG2000 reduced tile geometry does not form the selected grid"
        )
    quotient, remainder = divmod(tile_count, parts)
    tile_index = 0
    bounds = [0]
    for part in range(parts):
        tile_index += quotient + (part < remainder)
        bounds.append(tile_offsets[tile_index])
    return bounds


def _project_bounds(
    source_bounds: list[int], source_pixels: int, destination_pixels: int
) -> list[int]:
    """Project monotone source tile boundaries onto a destination axis."""
    bounds = [
        min(destination_pixels, (value * destination_pixels) // source_pixels)
        for value in source_bounds
    ]
    bounds[0] = 0
    bounds[-1] = destination_pixels
    return bounds


_SHARED_SCRATCH_FIELDS = {
    "device_scratch_capacity_bytes", "device_scratch_high_water_bytes",
    "pinned_scratch_capacity_bytes", "pinned_scratch_high_water_bytes",
    "foreign_device_capacity_bytes", "foreign_device_high_water_bytes",
    "foreign_pinned_capacity_bytes", "foreign_pinned_high_water_bytes",
}
_TRANSFER_FIELDS = {"compressed_h2d_bytes", "d2h_bytes", "d2d_bytes",
                    "host_controller_wait_ns"}


def _partition_serialized(method: Any) -> Any:
    @wraps(method)
    def call(self: Any, *args: Any, **kwargs: Any) -> Any:
        self._require_creator_process()
        with self._partition_lock:
            if self.closed:
                raise ValueError("Jpeg2000Source is closed")
            self._retry_failed_read_routes()
            return method(self, *args, **kwargs)
    return call


def _native_tile_jobs(info: Any) -> tuple[tuple[int, int, int, int], ...]:
    windows = (
        (x, y, min(info.tile_width, info.width - x),
         min(info.tile_height, info.height - y))
        for y in range(0, info.height, info.tile_height)
        for x in range(0, info.width, info.tile_width)
    )
    return tuple(sorted(windows, key=lambda window: -window[2] * window[3]))


class _PartitionWorkers:
    """One bounded source cache; submitted calls own their output views.

    A private preparation factory registers each preparation and auxiliary
    allocation in this group as it is created, then returns its preparation.
    Partial setup and failed close remain in the source cache for retry.
    """

    def __init__(self, source: Any, key: tuple[Any, ...], *, prepare: Any = None,
                 indexes: tuple[int, ...] | None = None) -> None:
        self.key = key
        self.indexes = indexes
        context, count, maximum, device, pinned, pool = key
        self.streams: list[Any] = []
        self.prepared: list[Any] = []
        self.allocations: list[Any] = []
        self.pending: list[Any] = [None] * count
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.failed = False
        self.storage_read_bytes = 0
        self.retained_compressed_bytes = 0
        try:
            for index in range(count):
                managed = jpeg2000._ManagedCudaStream(context)
                self.streams.append(managed)
                if prepare is None:
                    owner = source.prepare_device(
                        context=context, stream=managed, max_compressed_bytes=maximum,
                        device_scratch_bytes=device, pinned_scratch_bytes=pinned, pool=pool,
                        indexes=indexes,
                    )
                    self.prepared.append(owner)
                else:
                    owner = prepare(self, index, managed)
                facts = owner.explain()
                self.storage_read_bytes += facts["storage_read_bytes"]
                self.retained_compressed_bytes = max(
                    self.retained_compressed_bytes, facts["retained_compressed_bytes"])
        except BaseException as error:
            self.failed = True
            # The source retains partially constructed resources for retryable close.
            source._partition_workers = self
            try:
                source._close_partition_workers()
            except BaseException as cleanup:
                error.add_note(f"partition setup cleanup also failed: {cleanup}")
            raise

    def read(self, destination: Any, interface: dict[str, Any],
             windows: tuple[tuple[int, int, int, int], ...], discard: int, *,
             submit_lane: Any = None, retained: bool = False,
             completed_lane: Any = None) -> Any:
        from ._jpeg2000_queue import accumulate, decode_jobs
        from ._reader_cuda import _close_read, _wait_and_close

        if retained and submit_lane is None:
            raise ValueError("retained partition work requires its lane submitter")

        facts: dict[str, Any] = {}
        completed = 0

        def consume() -> Any:
            nonlocal completed
            with jpeg2000._CudaContext(self.key[0]):
                def submit(index: int, window: Any, wait: bool) -> Any:
                    stream = self.streams[index]
                    if submit_lane is not None:
                        return submit_lane(index, window, self.prepared[index], stream, wait)
                    view = _CudaPartitionView(destination, interface, stream.ptr, window)
                    return self.prepared[index].read_device_into(
                        view, window=_core.Window(*window), discard_levels=discard,
                        stream=stream, wait_for_slot=wait,
                    )

                def finish(window: Any, receipt: dict[str, Any]) -> None:
                    nonlocal completed
                    accumulate(facts, receipt)
                    for name in ("conversion_bytes", "intermediate_bytes", "band_map_upload_bytes"):
                        if name in receipt:
                            facts[name] = facts.get(name, 0) + receipt[name]
                    if completed_lane is not None:
                        completed_lane(window, receipt)
                    completed += 1

                return decode_jobs(windows, self.pending, submit, finish,
                    observe=_wait_and_close if retained else None,
                    ready=(lambda route: route.execution.query()) if retained else None,
                    close=(lambda route: _close_read(route.execution, route.resources)) if retained else None,
                    retain_tail=retained)

        try:
            # Per-thread default stream handles belong to the submitting thread.
            tail = consume() if retained else self.executor.submit(consume).result()
        except BaseException:
            self.failed = True
            raise
        if completed + len(tail) != len(windows):
            self.failed = True
            raise _core.CugeoRasterError("partitioned JPEG2000 submission was incomplete")
        facts.update(storage_read_bytes=self.storage_read_bytes,
                     retained_compressed_bytes=self.retained_compressed_bytes)
        if not retained:
            facts["wait_count"] = completed
        self.storage_read_bytes = 0
        return (facts, tail) if retained else facts

    def close(self) -> None:
        from ._reader_cuda import _DeviceRoute, _close_read

        self.failed = True
        self.executor.shutdown(wait=True)
        failure: BaseException | None = None
        with jpeg2000._CudaContext(self.key[0]):
            for index, execution in enumerate(self.pending):
                if execution is not None:
                    try:
                        if isinstance(execution, _DeviceRoute):
                            _close_read(execution.execution, execution.resources)
                        else:
                            execution.close()
                        self.pending[index] = None
                    except BaseException as error:
                        failure = failure or error
            if failure is not None:
                raise failure
            for owner in reversed(self.prepared):
                try:
                    owner.close()
                except BaseException as error:
                    failure = failure or error
            if failure is not None:
                raise failure
            for allocation in reversed(self.allocations):
                try:
                    allocation.close()
                except BaseException as error:
                    failure = failure or error
            if failure is not None:
                raise failure
            for managed in reversed(self.streams):
                try:
                    managed.close()
                except BaseException as error:
                    failure = failure or error
            if failure is not None:
                raise failure
        self.prepared.clear()
        self.allocations.clear()
        self.streams.clear()


class _Jpeg2000PartitionedReads:
    """Partitioned reads of :class:`~cugeo.raster.io.jpeg2000.Jpeg2000Source`."""

    def partition_plan(
        self,
        partitions: int | str,
        *,
        max_compressed_bytes: int,
        device_scratch_bytes: int | None,
        pinned_scratch_bytes: int | None,
        discard_levels: int = 0,
        _native_compressed_admission: bool = False,
    ) -> tuple[tuple[int, int, int, int], ...]:
        """Plan tile-aligned decoder windows at the selected resolution.

        ``"auto"`` is intentionally a qualified present-day policy, not a
        claim of portability: large tiled images use up to eight lanes and
        smaller images downshift. Explicit counts fail instead of silently
        changing the requested concurrency.
        """
        if self.closed:
            raise ValueError("Jpeg2000Source is closed")
        discard = operator.index(discard_levels)
        if discard < 0 or discard >= self.info.resolution_levels:
            raise ValueError("discard_levels is outside the JPEG2000 resolution ladder")
        if not _native_compressed_admission and max_compressed_bytes < os.path.getsize(self.path):
            raise ValueError(
                "max_compressed_bytes is smaller than the compressed source"
            )
        if partitions == "auto":
            pixels = self.info.width * self.info.height
            requested = next(
                (
                    count
                    for minimum_pixels, count in _AUTO_PARTITION_THRESHOLDS
                    if pixels >= minimum_pixels
                ),
                1,
            )
            automatic = True
        else:
            try:
                requested = operator.index(partitions)
            except TypeError as error:
                raise TypeError(
                    "decoder_partitions must be 'auto' or an integer"
                ) from error
            automatic = False
        if requested not in _PARTITION_GRIDS:
            raise ValueError(
                "decoder_partitions must be 'auto' or one of 1, 2, 4, 8, 16, 32"
            )
        if self.info.tile_width <= 0 or self.info.tile_height <= 0:
            requested = 1 if automatic else requested
            if requested != 1:
                raise _core.UnsupportedError(
                    "partitioned JPEG2000 decode requires native tile metadata"
                )
        if self.info.tile_x_origin != 0 or self.info.tile_y_origin != 0:
            requested = 1 if automatic else requested
            if requested != 1:
                raise _core.UnsupportedError(
                    "partitioned JPEG2000 decode currently requires a zero tile origin"
                )
        while True:
            rows, columns = _PARTITION_GRIDS[requested]
            eligible = (
                rows <= self.info.tiles_y
                and columns <= self.info.tiles_x
            )
            if eligible or requested == 1:
                break
            if not automatic:
                raise ValueError(
                    "decoder_partitions exceeds the tile grid"
                )
            requested //= 2
        rows, columns = _PARTITION_GRIDS[requested]
        xs = _reduced_tile_bounds(
            self.info.tiles_x,
            columns,
            self.info.tile_width,
            self.info.width,
            discard,
        )
        ys = _reduced_tile_bounds(
            self.info.tiles_y,
            rows,
            self.info.tile_height,
            self.info.height,
            discard,
        )
        return tuple(
            (xs[column], ys[row], xs[column + 1] - xs[column], ys[row + 1] - ys[row])
            for row in range(rows)
            for column in range(columns)
        )

    def _retain_failed_read_route(self, route: Any, context: Any) -> None:
        self._require_creator_process()
        # A controller can hold its partition lock while waiting for a codec claim.
        with self._lifecycle_lock:
            if not any(existing is route for existing, _ in self._failed_read_routes):
                self._failed_read_routes.append((route, context))

    def _retry_failed_read_routes(self) -> None:
        from ._reader_cuda import _close_read

        self._require_creator_process()
        with self._partition_lock:
            while True:
                with self._lifecycle_lock:
                    if not getattr(self, "_failed_read_routes", ()):
                        return
                    route, context = self._failed_read_routes[0]
                with jpeg2000._CudaContext(context):
                    _close_read(route.execution, route.resources)
                route.resources = ()
                route.completed_facts = None
                route.on_close_failure = None
                with self._lifecycle_lock:
                    self._failed_read_routes.pop(0)

    def _close_partition_workers(self) -> None:
        self._retry_failed_read_routes()
        workers = self._partition_workers
        if workers is not None:
            workers.close()
            self._partition_workers = None

    @_partition_serialized
    def read_partitioned_device_into(
        self,
        destination: Any,
        *,
        context: int,
        producer_stream: int | None,
        partitions: int | str,
        max_compressed_bytes: int,
        device_scratch_bytes: int | None,
        pinned_scratch_bytes: int | None,
        discard_levels: int = 0,
        pool: Any | None = None,
        indexes: Any = None,
        _retained: Any = None,
    ) -> Any:
        """Synchronously decode one selected-resolution image in parallel.

        Native zero-origin tiled images use area-ordered single-tile jobs.
        One source caches at most one compatible group of streams, preparations
        and one host controller. Reads and close serialize; caller output is borrowed
        only through completion. Reduced selections keep fixed rectangles.
        Cached preparations retain pool/resource/admission owners. The CUDA
        context is borrowed and must remain live through retirement or source
        close, including finalization.
        """
        import numpy as np
        from ._masks_cuda import _descriptor
        from ._presentation import _indexes
        selected = None if indexes is None else _indexes(indexes, self.info.components)[0]
        output_bands = self.info.components if selected is None else len(selected)
        raster, interface = (_core._cuda_interface(destination, writable=True) if _retained is None
                             else _descriptor(destination, writable=True))
        partitions_plan = self.partition_plan(
            partitions,
            max_compressed_bytes=max_compressed_bytes,
            device_scratch_bytes=device_scratch_bytes,
            pinned_scratch_bytes=pinned_scratch_bytes,
            discard_levels=discard_levels,
        )
        scale = 1 << discard_levels
        if (int(raster.width), int(raster.height)) != (
            (self.info.width + scale - 1) // scale,
            (self.info.height + scale - 1) // scale,
        ) or (_retained is None and int(raster.bands) != output_bands):
            raise ValueError("destination must match the full selected-resolution image")
        if jpeg2000._current_cuda_context() != context:
            failure = _core.CugeoRasterError("JPEG2000 read context is not current")
            failure.code = 1
            raise failure
        tiled = (
            discard_levels == 0 and len(partitions_plan) > 1
            and self.info.tile_width > 0 and self.info.tile_height > 0
            and self.info.tile_x_origin == 0 and self.info.tile_y_origin == 0
        )
        windows = _native_tile_jobs(self.info) if tiled else partitions_plan
        if pool is not None:
            from .._jpeg2000_pool import Jpeg2000Pool
            if not isinstance(pool, Jpeg2000Pool):
                raise TypeError("pool must be a Jpeg2000Pool")
            with pool._lifecycle_lock:
                pool._require_open()
        if _retained is None:
            jpeg2000._synchronize_stream(context, producer_stream)
        key = (context, len(partitions_plan), max_compressed_bytes,
               device_scratch_bytes, pinned_scratch_bytes, pool)
        workers = self._partition_workers
        if workers is not None and (workers.key != key or workers.indexes != selected or workers.failed):
            self._close_partition_workers()
            workers = None
        if workers is None:
            workers = _PartitionWorkers(self, key, indexes=selected)
            self._partition_workers = workers
        try:
            if _retained is None:
                facts = workers.read(destination, interface, windows, discard_levels)
            else:
                prepare_retained, finish_retained, completed_lane, admit_allocation = _retained
                submit_lane = prepare_retained(workers, windows)
                facts, tail = workers.read(destination, interface, windows, discard_levels,
                    submit_lane=submit_lane, retained=True, completed_lane=completed_lane)
        except BaseException as error:
            workers.failed = True
            try:
                self._close_partition_workers()
            except BaseException as cleanup:
                error.add_note(f"partition cleanup also failed: {cleanup}")
            raise
        logical = (
            int(raster.width) * int(raster.height) * int(raster.bands)
            * np.dtype(interface["typestr"]).itemsize
        )
        fixed = {
            **facts,
            "storage": "file",
            "parser": "native-jpeg2000",
            "backend": "direct-nvjpeg2000",
            "fallback": False,
            "device_completion": "complete" if _retained is None else "pending",
            "window": (0, 0, int(raster.width), int(raster.height)),
            "discard_levels": discard_levels,
            "source_resolution_shape": (int(raster.height), int(raster.width)),
            "logical_output_bytes": logical,
            "addressed_output_bytes": int(raster.extent_bytes),
            "caller_output_capacity_bytes": int(raster.extent_bytes),
            "output_allocation_calls": 0,
            "conversion_bytes": facts.get("conversion_bytes", 0),
            "allocator_calls_may_block_host": True,
            "allocator_calls_may_synchronize_device": True,
            "partition_count": len(partitions_plan),
            "partition_windows": windows,
            "job_count": len(windows),
            "compressed_snapshot_count": 1,
            "scratch_accounting_scope": "shared-resource-cumulative-through-observation",
        }
        if _retained is None:
            return fixed
        try:
            result = finish_retained(fixed, tail, workers)
        except BaseException as error:
            workers.failed = True
            try:
                self._close_partition_workers()
            except BaseException as cleanup:
                error.add_note(f"partition retained-tail cleanup also failed: {cleanup}")
            raise
        self._partition_workers = None
        return result

    def affine_partition_plan(
        self,
        destination_shape: tuple[int, int],
        destination_to_source: Affine,
        partitions: int | str,
        *,
        max_compressed_bytes: int,
        device_scratch_bytes: int | None,
        pinned_scratch_bytes: int | None,
        discard_levels: int = 0,
        _read_geometry: Any = None,
    ) -> tuple[
        tuple[tuple[int, int, int, int], Affine],
        ...,
    ]:
        """Schedule disjoint destination views from the source tile grid.

        Ordinary reads keep their global native request and destination indices.
        Advanced affine reads use translated local maps. Native preparation owns
        each lane's decode ROI and interpolation footprint.
        """
        try:
            height, width = (operator.index(value) for value in destination_shape)
        except (TypeError, ValueError) as error:
            raise TypeError("destination_shape must contain height and width") from error
        if height <= 0 or width <= 0:
            raise ValueError("destination_shape dimensions must be positive")
        transform = to_native(destination_to_source, "destination_to_source")
        c, a, b, f, d, e = transform
        if (b != 0.0 or d != 0.0 or a <= 0.0 or e <= 0.0
            or (_read_geometry is None and (c != 0.0 or f != 0.0 or discard_levels != 0))):
            raise _core.UnsupportedError(
                "partitioned JPEG2000 affine currently requires a positive axis-aligned full-source transform"
            )

        requested = partitions
        while True:
            source_windows = self.partition_plan(
                requested,
                max_compressed_bytes=max_compressed_bytes,
                device_scratch_bytes=device_scratch_bytes,
                pinned_scratch_bytes=pinned_scratch_bytes,
                discard_levels=discard_levels,
                _native_compressed_admission=_read_geometry is not None,
            )
            rows, columns = _PARTITION_GRIDS[len(source_windows)]
            source_x = sorted(
                {window[0] for window in source_windows}
                | {window[0] + window[2] for window in source_windows}
            )
            source_y = sorted(
                {window[1] for window in source_windows}
                | {window[1] + window[3] for window in source_windows}
            )
            destination_x = _project_bounds(source_x, source_x[-1], width)
            destination_y = _project_bounds(source_y, source_y[-1], height)
            nonempty = (
                len(destination_x) == columns + 1
                and len(destination_y) == rows + 1
                and all(right > left for left, right in zip(destination_x, destination_x[1:]))
                and all(bottom > top for top, bottom in zip(destination_y, destination_y[1:]))
            )
            if nonempty:
                break
            if partitions != "auto" or len(source_windows) == 1:
                raise ValueError(
                    "decoder_partitions exceeds the destination grid dimensions"
                )
            requested = len(source_windows) // 2

        planned = []
        for row in range(rows):
            for column in range(columns):
                x = destination_x[column]
                y = destination_y[row]
                lane_width = destination_x[column + 1] - x
                lane_height = destination_y[row + 1] - y
                lane_transform = (destination_to_source if _read_geometry is not None else
                                  destination_to_source @ Affine.translation(x, y))
                planned.append(
                    ((x, y, lane_width, lane_height), lane_transform)
                )
        return tuple(planned)

    def read_partitioned_affine_device_into(
        self,
        destination: Any,
        *,
        destination_shape: tuple[int, int],
        destination_to_source: Affine,
        resampling: Resampling,
        context: int,
        producer_stream: int | None,
        partitions: int | str,
        max_compressed_bytes: int,
        device_scratch_bytes: int | None,
        pinned_scratch_bytes: int | None,
        pool: Any | None = None,
        source_nodata: float | None = None,
        output_fill: float = 0.0,
        _retained: Any = None,
        _read_geometry: Any = None,
        discard_levels: int = 0,
        indexes: Any = None,
    ) -> Any:
        """Decode, sample full source bands, then gather indexes in each output lane."""
        resampling = admit(resampling, "JPEG2000 partitioned affine read")
        import numpy as np

        from .._layout_cuda import CudaLayoutCopy

        from ._masks_cuda import _descriptor
        raster, interface = (_core._cuda_interface(destination, writable=True) if _retained is None
                             else _descriptor(destination, writable=True))
        requested_shape = tuple(operator.index(value) for value in destination_shape)
        actual_shape = (int(raster.height), int(raster.width))
        if requested_shape != actual_shape:
            raise ValueError(
                "destination_shape must match the CUDA destination height and width"
            )
        if indexes is not None:
            from ._presentation import _indexes
            indexes, _ = _indexes(indexes, self.info.components)
            if int(raster.bands) != len(indexes):
                raise ValueError("destination band count must match indexes")
        plan = self.affine_partition_plan(
            actual_shape,
            destination_to_source,
            partitions,
            max_compressed_bytes=max_compressed_bytes,
            device_scratch_bytes=device_scratch_bytes,
            pinned_scratch_bytes=pinned_scratch_bytes,
            discard_levels=discard_levels,
            _read_geometry=_read_geometry,
        )
        if _retained is None:
            jpeg2000._synchronize_stream(context, producer_stream)
        streams: list[ManagedCudaStream] = []
        prepared: list[Jpeg2000AffinePrepared] = []
        scratch_owners: list[Any | None] = []
        sampled_owners: list[Any | None] = []
        status_owners: list[Any] = []
        executions: list[Jpeg2000AffineExecution | None] = [None] * len(plan)
        lane_facts: list[dict[str, Any] | None] = [None] * len(plan)
        failures: list[BaseException | None] = [None] * len(plan)

        admit_allocation = None if _retained is None else _retained[3]

        def prepare_lane(index, managed, owners):
            window, transform = plan[index]
            options = dict(
                destination_shape=(window[3], window[2]),
                context=context,
                stream=managed,
                max_compressed_bytes=max_compressed_bytes,
                resampling=resampling,
                source_nodata=source_nodata,
                discard_levels=discard_levels,
                device_scratch_bytes=device_scratch_bytes,
                pinned_scratch_bytes=pinned_scratch_bytes,
                pool=pool,
                indexes=indexes,
            )
            owner = (self.prepare_affine_device(destination_to_source=transform,
                        output_fill=output_fill, **options) if _read_geometry is None else
                     self._prepare_window_device(geometry=_read_geometry,
                        destination_window=_core._Window(ct.sizeof(_core._Window), 0, *window),
                        **options))
            owners.append(owner)
            return owner

        def allocate_lane(index, owner, owners, scratch, statuses, allocations=None):
            window = plan[index][0]
            decode_scratch = None
            if owner.scratch_shape:
                scratch_shape = (
                    (1, *owner.scratch_shape)
                    if len(owner.scratch_shape) == 2
                    else owner.scratch_shape
                )
                scratch_dtype = np.dtype(owner.scratch_dtype)
                scratch_plan = CudaLayoutCopy(
                    scratch_shape, scratch_dtype, context=context
                )
                try:
                    if admit_allocation is not None:
                        admit_allocation(owners, minimum=int(owner._receipt.scratch.extent_bytes))
                    decode_scratch = scratch_plan.allocate_bip(
                        row_pitch_alignment_bytes=scratch_dtype.itemsize,
                        capacity_bytes=int(owner._receipt.scratch.extent_bytes),
                    )
                    scratch.append(decode_scratch)
                    if allocations is not None:
                        allocations.append(decode_scratch)
                    if admit_allocation is not None:
                        admit_allocation(owners, array=decode_scratch)
                finally:
                    scratch_plan.close()
            if decode_scratch is None:
                scratch.append(None)
            sampled_bytes = int(owner._receipt.sampled_scratch.extent_bytes)
            sampled_owners.append(None)
            if sampled_bytes:
                with CudaLayoutCopy((1, sampled_bytes, 1), np.dtype("uint8"), context=context) as layout:
                    if admit_allocation is not None:
                        admit_allocation(owners, minimum=sampled_bytes)
                    sampled = layout.allocate_bip(row_pitch_alignment_bytes=1, capacity_bytes=sampled_bytes)
                    sampled_owners[-1] = sampled
                    if allocations is not None:
                        allocations.append(sampled)
                    if admit_allocation is not None:
                        admit_allocation(owners, array=sampled)
            status_pixels = window[2] * window[3]
            status_plan = CudaLayoutCopy(
                (1, status_pixels, 1), np.dtype("uint8"), context=context
            )
            try:
                if admit_allocation is not None:
                    admit_allocation(owners, minimum=status_pixels)
                allocation = status_plan.allocate_bip(
                    row_pitch_alignment_bytes=1,
                    capacity_bytes=status_pixels,
                )
                statuses.append(allocation)
                if allocations is not None:
                    allocations.append(allocation)
                if admit_allocation is not None:
                    admit_allocation(owners, array=allocation)
            finally:
                status_plan.close()

        if _retained is not None:
            self._require_creator_process()
            with self._partition_lock:
                if self.closed:
                    raise ValueError("Jpeg2000Source is closed")
                self._close_partition_workers()
                key = (context, len(plan), max_compressed_bytes,
                       device_scratch_bytes, pinned_scratch_bytes, pool)

                def prepare(group, index, managed):
                    return prepare_lane(index, managed, group.prepared)

                workers = _PartitionWorkers(self, key, prepare=prepare)
                self._partition_workers = workers
                try:
                    prepare_retained, finish_retained, completed_lane, admit_allocation = _retained
                    submit = prepare_retained(workers, plan, scratch_owners, status_owners, sampled_owners)
                    for index, owner in enumerate(workers.prepared):
                        allocate_lane(index, owner, workers.prepared,
                                      scratch_owners, status_owners, workers.allocations)
                    windows = tuple(lane[0] for lane in plan)
                    facts, tail = workers.read(destination, interface, windows, discard_levels,
                        submit_lane=submit, retained=True, completed_lane=completed_lane)
                    from ._jpeg2000_prepared import _sampling_grid_facts
                    sampling = (_sampling_grid_facts(workers.prepared[0]._receipt.sampling)
                                if _read_geometry is not None else {})
                    fixed = {**facts, **sampling,
                        "storage": "file", "parser": "native-jpeg2000",
                        "backend": "direct-nvjpeg2000",
                        "compute_backend": "cugeo-raster-cuda-affine", "fallback": False,
                        "device_completion": "pending", "partition_count": len(plan),
                        "partition_windows": windows, "compressed_snapshot_count": 1,
                        "source_resolution_shape": workers.prepared[0].explain()["source_resolution_shape"],
                        "discard_levels": discard_levels,
                        "scratch_accounting_scope": "shared-resource-cumulative-through-observation"}
                    result = finish_retained(fixed, tail, workers)
                except BaseException as error:
                    workers.failed = True
                    try:
                        self._close_partition_workers()
                    except BaseException as cleanup:
                        error.add_note(f"partition retained-tail cleanup also failed: {cleanup}")
                    raise
                self._partition_workers = None
                return result
        primary = None
        try:
            for index, _ in enumerate(plan):
                managed = jpeg2000._ManagedCudaStream(context)
                streams.append(managed)
                owner = prepare_lane(index, managed, prepared)
                allocate_lane(index, owner, prepared, scratch_owners, status_owners)

            views = [
                _CudaPartitionView(destination, interface, stream.ptr, lane[0])
                for stream, lane in zip(streams, plan, strict=True)
            ]
            statuses = [
                _FlatCudaByteAllocation(owner, lane[0][2] * lane[0][3])
                for owner, lane in zip(status_owners, plan, strict=True)
            ]
            barrier = threading.Barrier(len(plan) + 1)

            def submit(index: int) -> None:
                try:
                    with jpeg2000._CudaContext(context):
                        barrier.wait()
                        sampled = sampled_owners[index]
                        executions[index] = prepared[index].enqueue(
                            decode_scratch=scratch_owners[index],
                            sampled_scratch=(None if sampled is None else
                                _FlatCudaByteAllocation(sampled, sampled.info.capacity_bytes)),
                            destination=views[index],
                            status=statuses[index],
                            stream=streams[index], wait_for_slot=True,
                        )
                        from ._reader_cuda import _wait_and_close_execution

                        lane_facts[index] = _wait_and_close_execution(executions[index])
                except BaseException as error:
                    failures[index] = error
                    try:
                        barrier.abort()
                    except BaseException:
                        pass

            workers = [
                threading.Thread(target=submit, args=(index,), daemon=False)
                for index in range(len(plan))
            ]
            for worker in workers:
                worker.start()
            try:
                barrier.wait()
            except threading.BrokenBarrierError:
                pass
            for worker in workers:
                worker.join()
            roots = [
                error
                for error in failures
                if error is not None and not isinstance(error, threading.BrokenBarrierError)
            ]
            if roots:
                raise roots[0]
            if any(error is not None for error in failures):
                raise next(error for error in failures if error is not None)
            if any(facts is None for facts in lane_facts):
                raise _core.CugeoRasterError("partitioned JPEG2000 affine submission was incomplete")

            def total(name: str) -> int | None:
                values = [facts.get(name) for facts in lane_facts]
                if any(value is None for value in values):
                    return None
                if name in {
                    "device_scratch_capacity_bytes", "device_scratch_high_water_bytes",
                    "pinned_scratch_capacity_bytes", "pinned_scratch_high_water_bytes",
                    "foreign_device_capacity_bytes", "foreign_device_high_water_bytes",
                    "foreign_pinned_capacity_bytes", "foreign_pinned_high_water_bytes",
                }:
                    return max(int(value) for value in values)
                return sum(int(value) for value in values)

            logical = (
                int(raster.width)
                * int(raster.height)
                * int(raster.bands)
                * {1: 1, 2: 2}[int(raster.dtype)]
            )
            return {
                "storage": "file",
                "parser": "native-jpeg2000",
                "backend": "direct-nvjpeg2000",
                "compute_backend": "cugeo-raster-cuda-affine",
                "fallback": False,
                "device_completion": "complete",
                "window": (0, 0, self.info.width, self.info.height),
                "logical_output_bytes": logical,
                "decoded_bytes": total("decoded_bytes"),
                "addressed_output_bytes": int(raster.extent_bytes),
                "caller_output_capacity_bytes": int(raster.extent_bytes),
                "output_allocation_calls": 0,
                "storage_read_bytes": total("storage_read_bytes"),
                "retained_compressed_bytes": os.path.getsize(self.path),
                "device_scratch_capacity_bytes": total(
                    "device_scratch_capacity_bytes"
                ),
                "device_scratch_high_water_bytes": total(
                    "device_scratch_high_water_bytes"
                ),
                "pinned_scratch_capacity_bytes": total(
                    "pinned_scratch_capacity_bytes"
                ),
                "pinned_scratch_high_water_bytes": total(
                    "pinned_scratch_high_water_bytes"
                ),
                "foreign_device_capacity_bytes": total(
                    "foreign_device_capacity_bytes"
                ),
                "foreign_device_high_water_bytes": total(
                    "foreign_device_high_water_bytes"
                ),
                "foreign_pinned_capacity_bytes": total(
                    "foreign_pinned_capacity_bytes"
                ),
                "foreign_pinned_high_water_bytes": total(
                    "foreign_pinned_high_water_bytes"
                ),
                "compressed_h2d_bytes": total("compressed_h2d_bytes"),
                "d2h_bytes": total("d2h_bytes"),
                "d2d_bytes": total("d2d_bytes"),
                "conversion_bytes": total("conversion_bytes") or 0,
                "host_controller_wait_ns": total("host_controller_wait_ns"),
                "allocator_calls_may_block_host": True,
                "allocator_calls_may_synchronize_device": True,
                "intermediate_device_capacity_bytes": total(
                    "intermediate_device_capacity_bytes"
                ) or 0,
                "intermediate_device_allocation_count": (
                    len(status_owners) + sum(owner is not None for owner in scratch_owners)
                    + sum(owner is not None for owner in sampled_owners)
                ),
                "operation_allocation_count": None,
                "decoded_pixel_host_round_trip_bytes": 0,
                "partition_count": len(plan),
                "partition_windows": tuple(lane[0] for lane in plan),
                "decode_windows": tuple(facts.get("window") for facts in lane_facts),
                "compressed_snapshot_count": 1,
                "wait_count": len(plan),
                "scratch_accounting_scope": (
                    "shared-resource-cumulative-through-observation"
                ),
            }
        except BaseException as error:
            primary = error
            raise
        finally:
            cleanup_failure: BaseException | None = None
            for execution in executions:
                if execution is not None:
                    try:
                        execution.close()
                    except BaseException as error:
                        cleanup_failure = cleanup_failure or error
            for owner in reversed(prepared):
                try:
                    owner.close()
                except BaseException as error:
                    cleanup_failure = cleanup_failure or error
            for owner in reversed(status_owners):
                try:
                    owner.close()
                except BaseException as error:
                    cleanup_failure = cleanup_failure or error
            for owner in reversed(scratch_owners + sampled_owners):
                if owner is not None:
                    try:
                        owner.close()
                    except BaseException as error:
                        cleanup_failure = cleanup_failure or error
            for managed in reversed(streams):
                try:
                    managed.close()
                except BaseException as error:
                    cleanup_failure = cleanup_failure or error
            if cleanup_failure is not None:
                if primary is None:
                    raise cleanup_failure
                primary.cleanup_error = cleanup_failure
                primary.add_note(
                    f"partitioned affine cleanup also failed: {cleanup_failure}"
                )
