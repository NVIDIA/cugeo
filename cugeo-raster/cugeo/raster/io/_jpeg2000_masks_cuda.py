# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""JP2 mask admission/codec adapter over native geometry and shared CUDA owners."""

from dataclasses import replace
import operator
import time

from .. import _core, _read_geometry
from .._operations.read_requests import _read_memory_budget, _resolve_read_policy
from . import _masks_cuda as bridge
from ._mask_views_cuda import _ArrayView, _BandView, _resource_error
from ._jpeg2000_masks import admit_output, mask_source, record_cost, record_payload_bytes, sample_spec
from ._masks import unsupported
from ._presentation import (_host_receipt, _jpeg2000_auto_discard_level, _presented_shape,
                            _requested_output_bytes)
from ._reader_cuda import (_DeviceRoute, _current_read_stream, _device_read_receipt,
                          _retire_device_read, _wait_and_close)
from ._types import OverviewPolicy


def _read_masks(reader, source, info, selected, scalar, out, requested, window,
                boundless, method, overview_policy, image, *, policy, memory_budget_bytes,
                backend, allow_sub_batches, max_workers, cancellation, stream, context,
                return_receipt, dataset, discard_levels, max_compressed_bytes,
                device_scratch_bytes, pinned_scratch_bytes, decoder_partitions, jpeg2000_pool):
    import numpy as np
    started = time.perf_counter_ns()
    source._retry_failed_read_routes()
    if image != 0:
        unsupported("JPEG2000 mask image selection")
    if backend not in (None, "nvjpeg2k"):
        unsupported("JPEG2000 masks require native nvJPEG2000")
    if any(value is not None for value in (policy, allow_sub_batches, max_workers, cancellation)):
        unsupported("host policy/cancellation/worker controls on JPEG2000 CUDA masks")
    if decoder_partitions != "auto":
        from ._jpeg2000_partition import _PARTITION_GRIDS
        decoder_partitions = operator.index(decoder_partitions)
        if decoder_partitions not in _PARTITION_GRIDS:
            raise ValueError("decoder_partitions is outside the native partition choices")
    budget = (_resolve_read_policy(None, memory_budget_bytes=None, backend=None,
                                  allow_sub_batches=None, max_workers=None).memory_budget_bytes
              if memory_budget_bytes is None else _read_memory_budget(memory_budget_bytes))
    if max_compressed_bytes is None:
        from ._reader_cuda import _JPEG2000_DEFAULT_MAX_COMPRESSED_BYTES
        max_compressed_bytes = _JPEG2000_DEFAULT_MAX_COMPRESSED_BYTES
    if jpeg2000_pool is not None:
        from .._jpeg2000_pool import Jpeg2000Pool
        if not isinstance(jpeg2000_pool, Jpeg2000Pool):
            raise TypeError("jpeg2000_pool must be a Jpeg2000Pool")
        jpeg2000_pool._require_creator_process()
        if jpeg2000_pool.closed:
            raise ValueError("JPEG2000 pool is closed")
    maximum = operator.index(max_compressed_bytes)
    if maximum <= 0:
        raise ValueError("max_compressed_bytes must be positive")
    for name, value in (("device_scratch_bytes", device_scratch_bytes),
                        ("pinned_scratch_bytes", pinned_scratch_bytes)):
        if value is not None and operator.index(value) <= 0:
            raise ValueError(f"{name} must be positive")
    bands = tuple(range(1, info.bands + 1)) if dataset else selected
    facts = [mask_source(source, band - 1) for band in bands]
    size = requested
    descriptor, interface = None, None
    if out is not None:
        if np.dtype(out.__cuda_array_interface__["typestr"]) != np.dtype("uint8"):
            raise ValueError("mask output must have dtype uint8")
        descriptor, interface = bridge._descriptor(out, writable=True)
        expected = _presented_shape(height=descriptor.height, width=descriptor.width,
                                    bands=len(selected), scalar_index=scalar)
        if tuple(interface["shape"]) != expected:
            raise ValueError(f"mask output must have shape {expected}")
        size = (descriptor.height, descriptor.width)
    request = _read_geometry.request(window, info, size, boundless=boundless, fill_value=None)
    normalized = _read_geometry.normalize(window, info, size, boundless=boundless, fill_value=None)
    shape = _presented_shape(height=normalized.output_height, width=normalized.output_width,
                              bands=len(selected), scalar_index=scalar)
    if discard_levels is None:
        level = (_jpeg2000_auto_discard_level(normalized.effective[2], normalized.effective[3],
                                              normalized.output_width, normalized.output_height,
                                              source.info.resolution_levels)
                 if overview_policy is OverviewPolicy.AUTO and all(shape) else 0)
    else:
        level = operator.index(discard_levels)
        if level < 0 or level >= source.info.resolution_levels:
            raise ValueError("discard_levels is outside the JPEG2000 resolution ladder")
        if overview_policy is OverviewPolicy.BASE and level:
            raise ValueError("overview_policy='base' conflicts with nonzero discard_levels")
    specs = [sample_spec(source, request, band - 1, discard_levels=level) for band in bands] if all(shape) else []
    if not specs:
        capabilities = _core.capabilities()
        if not capabilities["cuda"]:
            failure = _core.CugeoRasterError("library was built without CUDA mask execution")
            failure.code = 5
            raise failure
        if not capabilities["nvjpeg2k"]:
            unsupported("library was built without nvJPEG2000")
    allocated = out is None
    separate_output = allocated and memory_budget_bytes is None
    payload = _requested_output_bytes(shape, 1) if all(shape) else 0
    charged_output = 0 if separate_output else payload
    common_host = bridge.primitive_host_bytes() * (len(specs) + int(dataset)) if specs else 0
    known_host = record_payload_bytes((record_cost(source),)) + common_host if specs else 0
    arrays = []
    backings = bridge._backing_ledger(arrays)
    if backings.allocation_lower_bound(charged_output) + known_host > budget:
        _resource_error("mask output/native records exceed resource budget")
    if stream is None:
        stream = _current_read_stream()
    stream_value, stream = _core._cuda_stream(stream, "JPEG2000 masks")
    current = bridge.cuda_driver.current_context(bridge.cuda_driver.driver)
    context_value = current if context is None else operator.index(getattr(context, "ptr", context))
    if context_value != current:
        failure = _core.CugeoRasterError("mask execution context is not current")
        failure.code = 5
        raise failure
    if not allocated:
        arrays.append((out, descriptor))
        backings.observe(out, descriptor)
        if backings.total + known_host > budget:
            _resource_error("JPEG2000 mask whole backings/native records exceed resource budget")
    import cupy as cp
    with cp.cuda.ExternalStream(stream_value):
        if allocated:
            out = cp.empty(shape, dtype="uint8")
        if not all(shape):
            if not return_receipt:
                return out
            receipt = _host_receipt(info, window, selected, out, "single-band" if scalar else "bsq", method,
                overview_policy, None, route="native-jpeg2000-cuda-masks", hidden_copy_bytes=0,
                transient_extra_bytes=0, operation_extra_allocations=int(allocated), started=started,
                memory_accounting="empty-mask-output", resampling_executed=False)
            return out, replace(receipt, parser="cugeo-raster-jpeg2000",
                output_residency="cuda-device", codec="none", storage="none")
        output_credit = 0
        if allocated:
            descriptor, interface = bridge._descriptor(out, writable=True)
            arrays.append((out, descriptor))
            backings.observe(out, descriptor)
            output_credit = bridge._output_budget_credit(out, descriptor, separate_output=separate_output)
            budget += output_credit
            if backings.total + known_host > budget:
                _resource_error("JPEG2000 mask whole backings/native records exceed resource budget")
        output_backing = backings.fact(out, descriptor)
        options = bridge._options(context_value, stream_value, arrays, budget, backings=backings)
        admit_output(source, request, len(selected), dataset, maximum, descriptor, options)
        grid = specs[0].grid
        roi = grid.source_window
        decode_needed = bool(grid.has_source and any(value.kind == 1 for value in facts))
        if decode_needed and decoder_partitions not in ("auto", 1):
            from ._jpeg2000_partition_cuda import partition_callbacks
            from ._reader_cuda import _jpeg2000_route
            output_view = _ArrayView(out, interface)

            def partitions(affine, discard, source_shape):
                return partition_callbacks(source, info, output_view, interface,
                    indexes=bands, fills=(), mode=1, stream=stream, context=context_value,
                    budget=budget, affine=affine, discard=discard, source_shape=source_shape,
                    owners=(reader._product_band,), finish_kind="dataset_mask" if dataset else "masks",
                    output_credit=output_credit)

            device = _jpeg2000_route(source, info, window, output_view, interface, shape[-2:],
                window_is_default=False, resampling=method, overview_policy=overview_policy,
                backend="nvjpeg2k", stream=stream, context=context_value,
                max_compressed_bytes=maximum, device_scratch_bytes=device_scratch_bytes,
                pinned_scratch_bytes=pinned_scratch_bytes, decoder_partitions=decoder_partitions,
                discard_levels=level, pool=jpeg2000_pool, source_nodata=None,
                geometry=normalized, composition=(None, None, partitions))
            if not return_receipt:
                _retire_device_read(device, reader._read_retirements)
                return out
            diagnostics = _wait_and_close(device)
            diagnostics.update(window=tuple(normalized.effective),
                decode_window=diagnostics.get("window"))
            receipt = _device_read_receipt(diagnostics, device, descriptor, shape, 1,
                selected, window, image, method, overview_policy, decoder_partitions, started,
                allocated_output=allocated)
            return out, replace(receipt, source_bands=bands,
                requested_window=tuple(normalized.requested), effective_window=tuple(normalized.effective),
                coverage_window=tuple(normalized.coverage), destination_to_source=tuple(normalized.destination_to_source))
        decode_bytes = (0 if not decode_needed else _requested_output_bytes(
            (roi.height, roi.width, info.bands), np.dtype(info.dtype.value).itemsize))
        mask_bytes = _requested_output_bytes((len(bands), *shape[-2:]), 1) if dataset else 0

        def allocate(shape, dtype, requested_bytes, *, bip=False):
            device_minimum = backings.allocation_lower_bound(requested_bytes, output_credit=output_credit)
            if device_minimum + known_host > budget:
                _resource_error("JPEG2000 mask workspace exceeds resource budget")
            array = cp.empty(shape, dtype=dtype)
            if bip:
                array = array.transpose(2, 0, 1)
            array_descriptor = bridge._descriptor(array, writable=True)[0]
            backings.observe(array, array_descriptor)
            if backings.total + known_host > budget:
                _resource_error("JPEG2000 mask whole backings exceed resource budget")
            arrays.append((array, array_descriptor))
            return array

        sampled = allocate((len(bands), *shape[-2:]), "uint8", mask_bytes) if dataset else out
        decoded = (allocate((roi.height, roi.width, info.bands), info.dtype.value, decode_bytes, bip=True)
                   if decode_needed else None)
        options = bridge._options(context_value, stream_value, arrays, budget, backings=backings)
        admit_output(source, request, len(selected), dataset, maximum, descriptor, options)
        prepared, decode, executions = None, None, []
        try:
            if decode_needed:
                prepared = source.prepare_device(context=context_value, stream=stream,
                    max_compressed_bytes=maximum, device_scratch_bytes=device_scratch_bytes,
                    pinned_scratch_bytes=pinned_scratch_bytes, pool=jpeg2000_pool)
            native_host = record_payload_bytes((record_cost(source, prepared),))
            if options.retained_device_bytes + native_host + common_host > budget:
                _resource_error("JPEG2000 mask native/common records exceed resource budget")
            if decode_needed:
                decode = prepared.read_device_into(decoded, discard_levels=level,
                    window=_core.Window(roi.x, roi.y, roi.width, roi.height), stream=stream, wait_for_slot=True)
                if decode is None:
                    raise RuntimeError("waiting JPEG2000 mask admission returned no execution")
            retained_host = native_host

            def stage_budget(arrays):
                stage = backings.project((array,
                    bridge._descriptor(array, writable=False)[0]) for array in arrays).total
                return budget - options.retained_device_bytes + stage - retained_host

            sampled_descriptor, sampled_interface = (bridge._descriptor(sampled, writable=True)
                if dataset else (descriptor, interface))
            for index, spec in enumerate(specs):
                output_band = _BandView(sampled, sampled_descriptor, sampled_interface, index)
                data = decoded if spec.source.kind == 1 else None
                executions.append(bridge.sample(spec, data, output_band, stream=stream,
                    context=context_value, memory_budget_bytes=stage_budget(
                        (output_band,) if data is None else (output_band, data)),
                    owners=(source, reader._product_band, prepared, decode), _backings=backings))
                retained_host += executions[-1].explain()["retained_host_bytes"]
            if dataset:
                output_view = _BandView(out, descriptor, interface, 0)
                executions.append(bridge.any_valid(sampled, output_view, stream=stream, context=context_value,
                    memory_budget_bytes=stage_budget((sampled, output_view)), owners=tuple(executions),
                    _backings=backings))
                retained_host += executions[-1].explain()["retained_host_bytes"]
        except BaseException as primary:
            pending = [*executions, *(() if decode is None else (decode,))]
            if pending or prepared is not None:
                try:
                    failed = _DeviceRoute("native-jpeg2000-cuda-masks", "nvjpeg2k",
                        "native-jpeg2000", None, True, level, (grid.height, grid.width), True,
                        execution=pending[0] if pending else None,
                        resources=(*pending[1:], *(() if prepared is None else (prepared,))),
                        on_close_failure=lambda route: source._retain_failed_read_route(route, context_value))
                    _wait_and_close(failed)
                except BaseException as cleanup:
                    if cleanup is not primary:
                        primary.add_note(f"JPEG2000 mask cleanup also failed: {cleanup}")
            raise
        resources = (*executions[:-1], *(() if decode is None else (decode,)), *(() if prepared is None else (prepared,)))
        def completed_facts(final):
            compute = []
            for execution in executions[:-1]:
                execution.wait()
                compute.append(execution.explain())
            compute.append(final)
            if decode is not None:
                decode.wait()
            codec = {} if decode is None else decode.explain()
            diagnostics = {key: value for key, value in codec.items()
                if key not in {"logical_output_bytes", "addressed_output_bytes",
                    "caller_output_capacity_bytes", "output_allocation_calls", "caller_output_allocation_calls"}}
            diagnostics.update(decoded_bytes=codec.get("logical_output_bytes", 0),
                output_allocation_calls=0, decode_required=decode_needed,
                partition_count=1 if decode_needed else 0,
                storage="none" if decode is None else diagnostics.get("storage"),
                codec="nvjpeg2k" if decode_needed else "none",
                wait_count=sum(row["host_waits"] for row in compute) + (0 if decode is None else 1),
                retained_host_bytes=native_host + sum(row["retained_host_bytes"] for row in compute),
                device_to_host_bytes=0 if decode is None else codec.get("d2h_bytes"),
                decoded_pixel_host_round_trip_bytes=0,
                physical_output_layout=bridge._physical_layout(descriptor, itemsize=1),
                intermediate_device_capacity_bytes=backings.total - output_backing.capacity,
                intermediate_device_allocation_count=backings.additional_regions(output_backing),
                allocator_calls_may_block_host=allocated or len(arrays) > 1,
                allocator_calls_may_synchronize_device=allocated or len(arrays) > 1,
                memory_accounting="whole retained device backings and known native snapshot/prepared/execution/common records; source metadata/reader/allocator/Arc/pool/SDK internals unexposed; waits=public-decode-and-common-mask; None-means-unknown")
            if decode is None:
                diagnostics.update(storage_read_bytes=0, decoded_bytes=0, host_to_device_bytes=0)
            return diagnostics

        device = _DeviceRoute("native-jpeg2000-cuda-masks", "nvjpeg2k" if decode_needed else "none",
            "cugeo-raster-jpeg2000", "nvjpeg2k" if decode_needed else None, True, level,
            (grid.height, grid.width), True, execution=executions[-1], resources=resources,
            completed_facts=completed_facts,
            on_close_failure=lambda failed: source._retain_failed_read_route(failed, context_value))
        if not return_receipt:
            _retire_device_read(device, reader._read_retirements)
            return out
        diagnostics = _wait_and_close(device)
        receipt = _device_read_receipt(diagnostics, device, descriptor, shape, 1, selected, window,
            image, method, overview_policy, decoder_partitions, started, allocated_output=allocated)
        return out, replace(receipt,
            requested_window=tuple(normalized.requested), effective_window=tuple(normalized.effective),
            coverage_window=tuple(normalized.coverage), destination_to_source=tuple(normalized.destination_to_source),
            source_bands=bands)


bridge._register_reader("jpeg2000", _read_masks)
