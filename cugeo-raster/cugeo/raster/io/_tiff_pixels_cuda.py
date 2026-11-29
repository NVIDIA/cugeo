# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ordinary TIFF composition over retained native source, grid and stage owners."""

import ctypes as ct
from dataclasses import replace
import operator
import time

from .. import _core, _read_geometry
from .._ffi import cuda_driver
from .._ffi.lifecycle import _close_resources
from .._ffi.errors import close_preserving_primary, warn_nodata_shadow
from .._operations.read_requests import _resolve_read_policy
from . import _masks_cuda as bridge
from ._mask_views_cuda import _ArrayView, _resource_error
from ._masks import nodata_shadow_count, unsupported
from ._presentation import _presented_shape, _requested_output_bytes, _host_receipt
from ._reader_cuda import (_DeviceRoute, _close_read, _current_read_stream,
                           _device_read_receipt, _notify_close_failure,
                           _retire_device_read, _wait_and_close)
from ._types import Resampling


def _failed(reader, context, route):
    with reader._read_queue_lock:
        routes = getattr(reader, "_tiff_mask_failed_routes", None)
        if routes is None:
            routes = reader._tiff_mask_failed_routes = []
        if all(previous is not route for _, previous in routes):
            routes.append((context, route))


def close_failed(reader):
    with reader._read_queue_lock:
        pending = tuple(getattr(reader, "_tiff_mask_failed_routes", ()))
    for context, route in pending:
        with cuda_driver.CudaContext(context, cuda_driver.driver):
            _close_read(route.execution, route.resources)
        with reader._read_queue_lock:
            reader._tiff_mask_failed_routes[:] = [
                item for item in reader._tiff_mask_failed_routes if item[1] is not route]


def _budget(policy, memory_budget_bytes, backend, allow_sub_batches, max_workers):
    if getattr(backend, "value", backend) not in (None, "nvtiff"):
        raise ValueError("TIFF CUDA reads require backend='nvtiff'")
    if allow_sub_batches is not None or max_workers is not None:
        raise ValueError("host sub-batch and worker options do not apply to TIFF CUDA reads")
    return _resolve_read_policy(policy, memory_budget_bytes=memory_budget_bytes,
        backend=None, allow_sub_batches=None, max_workers=None).memory_budget_bytes


def _cupy():
    try:
        import cupy as cp
    except ImportError as error:
        failure = _core.UnsupportedError("TIFF CUDA buffer allocation requires CuPy")
        failure.code = 2
        raise failure from error
    return cp


def _read_stream(stream):
    if stream is not None:
        return stream
    _cupy()
    return _current_read_stream()


def _window(spec):
    value = spec.grid.source_window
    return (int(value.x), int(value.y), int(value.width), int(value.height))


def _record_bytes(costs):
    shared = {}
    executions = 0
    for cost in costs:
        executions += int(cost.execution_bytes)
        for prefix in ("prepared", "sampling_plan"):
            identity = int(getattr(cost, prefix + "_identity"))
            size = int(getattr(cost, prefix + "_bytes"))
            if not identity:
                if size:
                    raise ValueError("native TIFF bytes have no retained record identity")
                continue
            key = prefix, identity
            if key in shared and shared[key] != size:
                raise ValueError("native TIFF record size changed while retained")
            shared[key] = size
    return executions + sum(shared.values())


def _sampling_facts(geometry, sampling):
    return {
        "requested_window": tuple(geometry.requested),
        "effective_window": tuple(geometry.effective),
        "coverage_window": tuple(geometry.coverage),
        "destination_to_source": tuple(geometry.destination_to_source),
        "window": tuple(geometry.effective),
        "sampling_destination_to_source": tuple(sampling.destination_to_source),
        "source_resolution_shape": (sampling.image_height, sampling.image_width),
        "executed_sampling": "nearest", "decode_window": None,
    }


def _generate(reader, source, plan, facts, selected, output, publication, *, context, stream, budget):
    from ._mask_views_cuda import _BandView
    from .._ffi.arrays import _physical_layout
    output = _ArrayView(output, publication)
    descriptor, interface = bridge._descriptor(output, writable=True)
    options = bridge._options(context, stream, [(output, descriptor)], budget)
    fixed = bridge.primitive_host_bytes()
    host = int(facts.retained_host_bytes)
    if options.retained_device_bytes + host + descriptor.bands * fixed > budget:
        _resource_error("generated TIFF masks exceed aggregate backing/record budget")
    jobs = []
    route = _DeviceRoute("native-tiff+cuda-masks", "nvtiff", "cugeo-raster-native-tiff",
        None, False, 0, (selected[0][1].sampling.image_height, selected[0][1].sampling.image_width),
        bool(selected[0][1].sampling.has_source),
        resources=(plan,), on_close_failure=lambda failed: _failed(reader, context, failed))
    sampling_facts = _sampling_facts(facts.geometry, selected[0][1].sampling)
    route.diagnostics = sampling_facts
    try:
        for band in range(descriptor.bands):
            position = band if facts.presentation == bridge._MaskPresentation.BANDS else 0
            view = _BandView(output, descriptor, interface, band)
            jobs.append(bridge.sample(selected[position][1], None, view, stream=stream,
                context=context, memory_budget_bytes=budget - host - (descriptor.bands - 1) * fixed,
                owners=(plan, source)))
        route.execution = jobs[-1]
        route.resources = (*jobs[:-1], plan)
        def completed(last):
            rows = []
            for job in jobs[:-1]:
                job.wait()
                rows.append(job.explain())
            rows.append(last)
            return {**sampling_facts, "backend": "none", "storage": "none", "fallback": False,
                "decode_required": False, "device_completion": "complete",
                "logical_output_bytes": last["output_bytes"] * descriptor.bands,
                "addressed_output_bytes": descriptor.extent_bytes,
                "caller_output_capacity_bytes": descriptor.extent_bytes,
                "physical_output_layout": _physical_layout(descriptor, itemsize=1),
                "retained_host_bytes": host + sum(row["retained_host_bytes"] for row in rows),
                "wait_count": sum(row["host_waits"] for row in rows),
                "storage_read_bytes": 0, "decoded_bytes": 0,
                "host_to_device_bytes": 0, "device_to_host_bytes": 0,
                "device_to_device_bytes": 0, "conversion_bytes": 0,
                "intermediate_device_capacity_bytes": 0, "intermediate_device_allocation_count": 0,
                "device_scratch_capacity_bytes": 0, "pinned_scratch_capacity_bytes": 0,
                "device_scratch_high_water_bytes": 0, "pinned_scratch_high_water_bytes": 0,
                "output_allocation_calls": 0, "operation_allocation_count": None,
                "memory_accounting": "native plan and actual generated mask records plus full output backing; source metadata/allocator/driver internals unexposed"}
        route.completed_facts = completed
        return route
    except BaseException as primary:
        route.execution = jobs[-1] if jobs else None
        route.resources = (*jobs[:-1], plan)
        if not _close_read(route.execution, route.resources, primary):
            _notify_close_failure(route, primary)
        raise


def _compose(reader, source, info, indexes, output, publication, request, *,
             image, stream, context, budget, mode, fills, presentation="pixels", plan=None,
             cancellation=None, separate_output=False):
    import numpy as np
    from ._tiff_sampling import _TiffWindowPrepared
    from ._pixels_cuda import finish_host_bytes, finish_read

    owners, executions, jobs, arrays, pinned_arrays = [], [], [], [], []
    transferred = False
    context_value = None
    raw_route = None
    source_shape, resampling_executed = (info.height, info.width), False
    def route():
        return _DeviceRoute("native-tiff+cuda-masks", "nvtiff", "cugeo-raster-native-tiff",
            None, False, 0, source_shape, resampling_executed,
            execution=executions[-1] if executions else None,
            resources=(*executions[:-1], *owners),
            on_close_failure=lambda failed: _failed(reader, context_value, failed))
    try:
        if plan is not None:
            owners.append(plan)
        if getattr(reader, "_tiff_mask_failed_routes", ()):
            close_failed(reader)
        if plan is None:
            plan = bridge._MaskPlan(source._source, image, request,
                indexes=None if presentation == "dataset_mask" else indexes,
                dataset_mask=presentation == "dataset_mask", memory_budget_bytes=budget,
                cancellation=cancellation)
            owners.append(plan)
        facts = plan.info()
        selected = [plan.sample_spec(position) for position in range(facts.selection_count)]
        for position in range(facts.selection_count):
            plan.admit_source(position, cancellation=cancellation)
        sampling = selected[0][1].sampling
        geometry_facts = _sampling_facts(facts.geometry, sampling)
        source_shape = geometry_facts["source_resolution_shape"]
        resampling_executed = bool(sampling.has_source)
        originals = tuple(band + 1 for band, _ in selected)
        specs = [spec for _, spec in selected] if presentation != "pixels" or mode == 1 else []
        cover = (plan.sample_spec(0, projection=bridge._PlanProjection.COVERAGE)[1]
                 if presentation == "pixels" and mode == 2 else None)
        finish_kind = presentation
        if presentation == "dataset_mask":
            if facts.presentation == bridge._MaskPresentation.DATASET_DIRECT:
                finish_kind = "masks"
            elif facts.presentation != bridge._MaskPresentation.DATASET_OR:
                raise ValueError("native dataset mask presentation is invalid")
        elif facts.presentation != bridge._MaskPresentation.BANDS:
            raise ValueError("native band-mask presentation is invalid")
        height, width = int(facts.geometry.output_height), int(facts.geometry.output_width)
        stream = _read_stream(stream)
        value, stream = _core._cuda_stream(stream, "TIFF mask composition")
        current = cuda_driver.current_context(cuda_driver.driver)
        context_value = current if context is None else operator.index(getattr(context, "ptr", context))
        if context_value != current:
            failure = _core.CugeoRasterError("TIFF composition context is not current")
            failure.code = 5
            raise failure
        output_view = _ArrayView(output, publication)
        descriptor, _ = bridge._descriptor(output_view, writable=True)
        if (descriptor.height, descriptor.width) != (height, width):
            raise ValueError("TIFF output shape disagrees with native geometry")
        output_credit = bridge._output_budget_credit(output_view, descriptor,
            separate_output=separate_output)
        budget += output_credit
        bridge._options(context_value, value, [(output_view, descriptor)], budget)
        bridge.validate_view(output_view, context=context_value, stream=stream)
        from .._ffi.arrays import _physical_layout
        conversion = np.dtype(publication["typestr"]) != np.dtype(info.dtype.value)
        if (presentation == "pixels" and mode == 0
                and originals == tuple(range(1, info.bands + 1))
                and (height, width) == (info.height, info.width)
                and tuple(sampling.destination_to_source) == (0, 1, 0, 0, 0, 1)
                and (conversion or _physical_layout(descriptor)
                    in ("bip", "single-band"))):
            prepared = bridge.prepare_tiff_source(source, image=image, stream=stream)
            owners.append(prepared)
            native_host = int(facts.retained_host_bytes) + _record_bytes([prepared.record_cost()])
            backings = bridge._backing_ledger([(output_view, descriptor)])
            if conversion:
                source_bytes = _requested_output_bytes((info.bands, height, width), np.dtype(info.dtype.value).itemsize)
                if backings.total + native_host + source_bytes > budget:
                    _resource_error("TIFF conversion source scratch exceeds aggregate budget")
                with _cupy().cuda.ExternalStream(value):
                    sampled = _cupy().empty((height, width, info.bands), dtype=info.dtype.value).transpose(2, 0, 1)
                sampled_descriptor, _ = bridge._descriptor(sampled, writable=False)
                backings.observe(sampled, sampled_descriptor)
                finish_host_bytes(sampled, None, None, output_view, indexes=indexes, fills=(), mode=0,
                    finish_kind="pixels", retained_device_bytes=backings.total,
                    memory_budget_bytes=budget - native_host)
            retained_device = backings.total
            if retained_device + native_host > budget:
                _resource_error("TIFF direct output/native records exceed aggregate budget")
            owners.extend(bridge._join_producers(context_value, value, (publication,)))
            destination = (_ArrayView(sampled, {**sampled.__cuda_array_interface__, "stream": 1 if value == 0 else value})
                           if conversion else _ArrayView(output, {**publication, "stream": 1 if value == 0 else value}))
            decode_descriptor, _ = bridge._descriptor(destination, writable=True)
            plan.admit_source(0, cancellation=cancellation)
            executions.append(prepared.decode_into(destination))
            raw_route = route()
            raw_route.route = "direct-nvtiff"
            raw_route.resampling_executed = False
            details = {**geometry_facts,
                "decode_window": (0, 0, info.width, info.height), "decode_required": True,
                "backend": "nvtiff", "storage": "file", "fallback": False,
                "logical_output_bytes": _requested_output_bytes(
                    (info.bands, height, width), np.dtype(info.dtype.value).itemsize),
                "addressed_output_bytes": decode_descriptor.extent_bytes,
                "caller_output_capacity_bytes": decode_descriptor.extent_bytes,
                "physical_output_layout": _physical_layout(decode_descriptor,
                    itemsize=np.dtype(info.dtype.value).itemsize),
                "retained_host_bytes": native_host,
                "retained_device_bytes": retained_device,
                "known_aggregate_retained_bytes": retained_device + native_host,
                "retained_pinned_host_bytes": 0, "output_allocation_calls": 0,
                "intermediate_device_capacity_bytes": 0,
                "intermediate_device_allocation_count": 0,
                "device_scratch_capacity_bytes": 0, "pinned_scratch_capacity_bytes": 0,
                "decoded_pixel_host_round_trip_bytes": 0,
                "memory_accounting": "native plan/decoder records and complete output backing; shared pool/SDK/allocator/source metadata internals unexposed"}
            raw_route.diagnostics = details
            raw_route.completed_facts = lambda completed: {**completed, **details,
                "device_complete": True, "device_completion": "complete"}
            transferred = True
            if conversion:
                return finish_read(raw_route, sampled, output_view, specs=(), mask_inputs=(), cover=None,
                    native_host=native_host, indexes=indexes, fills=(), mode=0, stream=stream,
                    producer_stream=stream, context=context_value, memory_budget_bytes=budget,
                    owners=(plan, source, stream)), originals
            return raw_route, originals
        if presentation != "pixels" and all(spec.source.kind == 0 for _, spec in selected):
            transferred = True
            generated = _generate(reader, source, plan, facts, selected, output_view, publication,
                context=context_value, stream=stream, budget=budget)
            return generated, originals
        cp = _cupy()
        arrays.append(output_view)
        device_records = bridge._backing_ledger([(output_view, descriptor)])
        costs = []
        storage_host = control = 0
        def retained_host_bytes():
            return int(facts.retained_host_bytes) + _record_bytes(costs) + storage_host
        def pinned_bytes():
            return sum(int(array.mem.size) for array in pinned_arrays)
        def admit_allocated():
            if device_records.total + pinned_bytes() + retained_host_bytes() > budget:
                _resource_error("TIFF actual backings/records exceed aggregate budget")
        def allocate(shape, dtype):
            required = _requested_output_bytes(shape, np.dtype(dtype).itemsize)
            device_minimum = device_records.allocation_lower_bound(required, output_credit=output_credit)
            if device_minimum + pinned_bytes() + retained_host_bytes() > budget:
                _resource_error("TIFF intermediate allocation exceeds aggregate budget")
            result = cp.empty(shape, dtype=dtype)
            arrays.append(result)
            device_records.observe(result, bridge._descriptor(result, writable=False)[0])
            admit_allocated()
            return result
        admit_allocated()
        data_cache = {}
        sampled = scratch = status = None
        raw_prepared = None
        with cp.cuda.ExternalStream(value):
            if presentation == "pixels":
                raw_prepared = _TiffWindowPrepared(source, request, Resampling.nearest,
                    stream, image=image, ordinary_read=True)
                owners.append(raw_prepared)
                costs.append(raw_prepared.record_cost())
                native = raw_prepared._receipt
                sample_type = np.dtype(info.dtype.value)
                sampled = allocate((height, width, info.bands), sample_type).transpose(2, 0, 1)
                arrays[-1] = sampled
                status = allocate((1, height * width), "uint8").reshape(-1)
                if native.scratch.extent_bytes:
                    s = native.scratch
                    scratch = allocate((s.height, s.width, s.bands), sample_type).transpose(2, 0, 1)
                    arrays[-1] = scratch
                    data_cache[("image", image, tuple(native.decode_window))] = scratch
                jobs.append({"kind": "pixels", "prepared": raw_prepared,
                    "data": sampled, "scratch": scratch, "status": status,
                    "decode_required": bool(native.decode_required)})
            mask_inputs = []
            for position, spec in enumerate(specs):
                if spec.source.kind == 0 or not spec.grid.has_source:
                    mask_inputs.append(None)
                    continue
                band = selected[position][0]
                strategy = plan.admit_source(position, cancellation=cancellation)
                rect = _window(spec)
                if strategy in (2, 3):
                    key = (strategy, spec.source.storage_image, spec.source.storage_band, rect)
                    if key not in data_cache:
                        shape = (height, width) if strategy == 3 else (rect[3], rect[2])
                        data = allocate(shape, "uint8")
                        need = plan.storage_requirements(position, data,
                            retained_device_bytes=data.data.mem.size, memory_budget_bytes=budget - output_credit)
                        if not control:
                            control = bridge.storage_resource_host_bytes(1)
                        storage_host += (int(need.retained_host_bytes)
                            - int(facts.retained_host_bytes) + 2 * control)
                        device = allocate((1, need.device_bytes), "uint8")
                        if device_records.total + pinned_bytes() + need.pinned_bytes + retained_host_bytes() > budget:
                            _resource_error("TIFF pinned allocation exceeds aggregate budget")
                        pinned = cp.cuda.alloc_pinned_memory(need.pinned_bytes)
                        pinned_arrays.append(pinned)
                        admit_allocated()
                        jobs.append({"kind": "storage", "position": position, "data": data,
                            "need": need, "device_backing": device, "pinned_backing": pinned})
                        data_cache[key] = data
                    data = data_cache[key]
                    if strategy == 3:
                        specs[position] = plan.sample_spec(position,
                            projection=bridge._PlanProjection.SAMPLED_BYTE_RESULT)[1]
                else:
                    external = strategy == 4
                    key = ("external" if external else "image", spec.source.storage_image, rect)
                    if key not in data_cache:
                        prepared = bridge.prepare_tiff_source(source,
                            image=image if external else spec.source.storage_image,
                            mask_band=band if external else None, stream=stream)
                        owners.append(prepared)
                        costs.append(prepared.record_cost())
                        meta = prepared._image_info
                        data = allocate((rect[3], rect[2], meta["bands"]), meta["dtype"]).transpose(2, 0, 1)
                        arrays[-1] = data
                        jobs.append({"kind": "decode", "prepared": prepared, "data": data,
                            "window": _core.Window(*rect)})
                        data_cache[key] = data
                    data = data_cache[key]
                mask_inputs.append(data)
            masks = allocate((len(specs), height, width), "uint8") if specs else None
            coverage = allocate((height, width), "uint8") if cover is not None else None
            if presentation != "pixels":
                sampled = masks
            native_host = retained_host_bytes()
            pinned_records = {int(array.mem.ptr): int(array.mem.size) for array in pinned_arrays}
            retained_device = device_records.total
            retained_pinned = sum(pinned_records.values())
            common = bridge.primitive_host_bytes() * (len(specs) + int(cover is not None))
            final_indexes = indexes if presentation == "pixels" else originals
            finish_budget = budget - retained_pinned - native_host - common
            if finish_budget < 0:
                _resource_error("TIFF aggregate retained backings/records exceed budget")
            finish_bytes = finish_host_bytes(sampled, masks, coverage, output_view,
                indexes=final_indexes, fills=fills, mode=mode, finish_kind=finish_kind,
                retained_device_bytes=retained_device,
                memory_budget_bytes=finish_budget)
            total = retained_device + retained_pinned + native_host + common + finish_bytes
            if total > budget:
                _resource_error("TIFF aggregate retained backings/records exceed budget")
            slack = budget - total
            for job in jobs:
                if job["kind"] == "storage":
                    device = job["device_backing"]
                    pinned = job["pinned_backing"]
                    job["device"] = bridge._preallocated_storage_resource(device, pinned=False,
                        context=context_value, device_ordinal=cp.cuda.runtime.getDevice(),
                        record_capacity=1, memory_budget_bytes=device.data.mem.size + control)
                    owners.append(job["device"])
                    job["pinned"] = bridge._preallocated_storage_resource(pinned, pinned=True,
                        context=context_value, device_ordinal=cp.cuda.runtime.getDevice(),
                        record_capacity=1, memory_budget_bytes=pinned.mem.size + control)
                    owners.append(job["pinned"])
            if presentation != "pixels":
                warn_nodata_shadow(nodata_shadow_count(source, image, info))
            for job in jobs:
                plan.admit_source(0, cancellation=cancellation)
                if job["kind"] == "pixels":
                    execution = job["prepared"].enqueue(job["scratch"], job["data"], job["status"])
                elif job["kind"] == "decode":
                    execution = job["prepared"].decode_into(job["data"], window=job["window"])
                else:
                    data = job["data"]
                    stage = (int(job["need"].retained_host_bytes) + 2 * control
                        + data.data.mem.size + job["device_backing"].data.mem.size
                        + job["pinned_backing"].mem.size)
                    execution = plan.enqueue_storage(job["position"], data,
                        device_resource=job["device"], pinned_resource=job["pinned"],
                        stream=stream, context=context_value, memory_budget_bytes=stage + slack)
                job["execution"] = execution
                executions.append(execution)
            if raw_prepared is not None:
                pixel_facts = next(job["execution"].explain() for job in jobs if job["kind"] == "pixels")
                geometry_facts = {name: pixel_facts[name] for name in geometry_facts}
                source_shape = pixel_facts["source_resolution_shape"]
                resampling_executed = bool(pixel_facts["decode_required"])
            raw_route = route()
            raw_route.diagnostics = {**geometry_facts,
                "backend": "nvtiff" if any(job["kind"] == "decode" or job.get("decode_required", False) for job in jobs) else "none",
                "storage": "file" if any(job["kind"] != "pixels" or job["decode_required"] for job in jobs) else "none", "fallback": False,
                "output_allocation_calls": 0,
                "device_completion": "pending" if jobs else "complete",
                "decode_required": any(job["kind"] == "decode" or job.get("decode_required", False) for job in jobs),
                "retained_source_host_bytes": native_host,
                "operation_allocation_count": None,
                "device_scratch_capacity_bytes": retained_device - device_records.fact(output_view, descriptor).capacity,
                "pinned_scratch_capacity_bytes": retained_pinned,
                "decoded_pixel_host_round_trip_bytes": 0,
                "allocator_calls_may_block_host": bool(arrays),
                "allocator_calls_may_synchronize_device": bool(arrays),
            }
            def completed(_):
                rows = []
                for job in jobs:
                    job["execution"].wait()
                    rows.append(job["execution"].explain())
                opaque = any(job["kind"] == "decode" or job.get("decode_required", False) for job in jobs)
                def total_fact(name):
                    if opaque and any(name not in row for row in rows):
                        return None
                    return sum(row.get(name, 0) for row in rows)
                return {**raw_route.diagnostics,
                    "device_completion": "complete", "retained_host_bytes": native_host,
                    "storage_read_bytes": total_fact("storage_read_bytes"),
                    "decoded_bytes": total_fact("decoded_bytes"),
                    "host_to_device_bytes": total_fact("host_to_device_bytes"),
                    "device_to_host_bytes": total_fact("device_to_host_bytes"),
                    "device_to_device_bytes": total_fact("device_to_device_bytes"),
                    "wait_count": sum(row.get("host_waits", row.get("wait_count", 0)) for row in rows),
                }
            raw_route.completed_facts = completed if executions else None
            if not executions:
                raw_route.diagnostics.update({name: 0 for name in ("storage_read_bytes",
                    "decoded_bytes", "host_to_device_bytes", "device_to_host_bytes",
                    "device_to_device_bytes", "wait_count")})
            plan.admit_source(0, cancellation=cancellation)
            transferred = True
            result = finish_read(raw_route, sampled, output_view, specs=specs,
                mask_inputs=tuple(mask_inputs), cover=cover, native_host=native_host,
                indexes=final_indexes, fills=fills, mode=mode, stream=stream,
                producer_stream=stream, context=context_value,
                memory_budget_bytes=budget - retained_pinned,
                owners=(plan, source, stream), workspace=(masks, coverage),
                retained_arrays=tuple(array for array in arrays if getattr(array, "ndim", 2) != 1),
                finish_kind=finish_kind)
            result.diagnostics["retained_pinned_host_bytes"] = retained_pinned
            result.diagnostics["known_aggregate_retained_bytes"] = total
            return result, originals
    except BaseException as primary:
        if not transferred:
            failed = route() if raw_route is None else raw_route
            if not _close_read(failed.execution, failed.resources, primary):
                _notify_close_failure(failed, primary)
        raise


def _admit_codec_controls(max_compressed_bytes, device_scratch_bytes,
                          pinned_scratch_bytes, discard_levels, pool, decoder_partitions):
    if any(value is not None for value in (max_compressed_bytes, device_scratch_bytes,
            pinned_scratch_bytes, discard_levels, pool)) or decoder_partitions != "auto":
        raise ValueError("codec partition/capacity options do not apply to TIFF CUDA reads")


def prepare_allocating(source, info, indexes, window, geometry, *, image, policy,
                       memory_budget_bytes, backend, allow_sub_batches, max_workers,
                       cancellation, max_compressed_bytes, device_scratch_bytes,
                       pinned_scratch_bytes, discard_levels, pool, decoder_partitions,
                       destination_dtype):
    import numpy as np
    _admit_codec_controls(max_compressed_bytes, device_scratch_bytes,
        pinned_scratch_bytes, discard_levels, pool, decoder_partitions)
    budget = _budget(policy, memory_budget_bytes, backend, allow_sub_batches, max_workers)
    size = int(geometry.output_height), int(geometry.output_width)
    request = _read_geometry.request(window, info, size if all(size) else None,
        boundless=bool(geometry.boundless), fill_value=None)
    plan = bridge._MaskPlan(source._source, image, request, indexes=indexes,
        memory_budget_bytes=budget, cancellation=cancellation)
    try:
        facts = plan.info()
        if all(size):
            for position in range(facts.selection_count):
                plan.admit_source(position, cancellation=cancellation)
        payload = (_requested_output_bytes((len(indexes), *size), destination_dtype.itemsize)
                   if all(size) else 0)
        charged_output = payload if policy is not None or memory_budget_bytes is not None else 0
        if charged_output + facts.retained_host_bytes > budget:
            _resource_error("TIFF output payload and retained plan exceed allocation budget")
        return plan
    except BaseException as primary:
        _close_resources((plan,), primary)
        raise


def read_composed(reader, source, info, indexes, output, publication, raster, window, *,
                  requested_size, geometry, image, policy, allow_sub_batches, max_workers,
                  cancellation, memory_budget_bytes, overview_policy, stream, context,
                  max_compressed_bytes, device_scratch_bytes, pinned_scratch_bytes,
                  decoder_partitions, discard_levels, pool, plan=None, separate_output=False):
    try:
        import numpy as np
        _admit_codec_controls(max_compressed_bytes, device_scratch_bytes,
            pinned_scratch_bytes, discard_levels, pool, decoder_partitions)
        size = (int(raster.height), int(raster.width))
        if raster.bands != len(indexes) or requested_size is not None and tuple(requested_size) != size:
            raise ValueError("TIFF output selection or shape mismatch")
        budget = _budget(policy, memory_budget_bytes, None, allow_sub_batches, max_workers)
        mode = 2 if geometry.boundless else 1 if geometry.has_fill_value else 0
        if mode == 0:
            fills = ()
        elif geometry.has_fill_value:
            fills = (geometry.fill_value,)
        else:
            from .._ffi.structures import _ReadSampleValues
            from ._metadata import _SAMPLE_TYPES
            sample_type = next(code for code, dtype in _SAMPLE_TYPES.items() if dtype is info.dtype)
            normalized_fills = []
            for band in info.band_info:
                value, error = _ReadSampleValues(), _core._error()
                value.abi_size = ct.sizeof(value)
                _core._check(_core._lib().cugeo_raster_normalize_read_sample_values(
                    sample_type, int(band.nodata is not None),
                    0.0 if band.nodata is None else band.nodata,
                    ct.byref(value), ct.byref(error)), error)
                normalized_fills.append(value.output_fill)
            fills = tuple(normalized_fills)
        request = _read_geometry.request(window, info, size,
            boundless=bool(geometry.boundless), fill_value=None)
    except BaseException as primary:
        if plan is not None:
            _close_resources((plan,), primary)
        raise
    result, _ = _compose(reader, source, info, indexes, output, publication, request,
        image=image, stream=stream, context=context, budget=budget, mode=mode, fills=fills,
        plan=plan, cancellation=cancellation, separate_output=separate_output)
    return result, np.dtype(publication["typestr"]).itemsize


def read_masks(reader, source, info, selected, scalar, out, requested, window, boundless,
               method, overview_policy, image, *, policy, memory_budget_bytes, backend,
               allow_sub_batches, max_workers, cancellation, stream, context, return_receipt,
               dataset):
    import numpy as np
    started = time.perf_counter_ns()
    if method is not Resampling.nearest:
        unsupported("TIFF CUDA mask interpolation")
    budget = _budget(policy, memory_budget_bytes, backend, allow_sub_batches, max_workers)
    size = requested
    if out is not None:
        raster, publication = _core._cuda_interface(out, writable=True)
        if np.dtype(publication["typestr"]) != np.dtype("uint8"):
            raise ValueError("mask output must have dtype uint8")
        size = (int(raster.height), int(raster.width))
        if requested is not None and tuple(requested) != size:
            raise ValueError("mask output does not match out_shape")
        shape = _presented_shape(height=size[0], width=size[1], bands=len(selected), scalar_index=scalar)
        if tuple(publication["shape"]) != shape:
            raise ValueError(f"mask output must have shape {shape}")
    normalized = _read_geometry.normalize(window, info, size, boundless=boundless, fill_value=None)
    size = (int(normalized.output_height), int(normalized.output_width))
    request = _read_geometry.request(window, info, size if all(size) else None, boundless=boundless, fill_value=None)
    plan = bridge._MaskPlan(source._source, image, request,
        indexes=None if dataset else selected, dataset_mask=dataset,
        memory_budget_bytes=budget, cancellation=cancellation)
    transferred = False
    primary = None
    try:
        facts = plan.info()
        for position in range(facts.selection_count):
            plan.admit_source(position, cancellation=cancellation)
        allocated = out is None
        stream = _read_stream(stream)
        value, stream = _core._cuda_stream(stream, "TIFF masks")
        shape = _presented_shape(height=size[0], width=size[1], bands=len(selected), scalar_index=scalar)
        separate_output = allocated and policy is None and memory_budget_bytes is None
        if allocated:
            payload = _requested_output_bytes(shape, 1) if all(shape) else 0
            charged_output = 0 if separate_output else payload
            if charged_output + facts.retained_host_bytes > budget:
                _resource_error("mask allocation and retained plan exceed resource budget")
            cp = _cupy()
            with cp.cuda.ExternalStream(value):
                out = cp.empty(shape, dtype="uint8")
            publication = {**out.__cuda_array_interface__, "stream": 1 if value == 0 else value}
        if not all(size):
            warn_nodata_shadow(nodata_shadow_count(source, image, info))
            if not return_receipt:
                return out
            receipt = _host_receipt(info, window, selected, out,
                "single-band" if scalar else "bsq", method, overview_policy, None,
                route="native-tiff+cuda-masks", hidden_copy_bytes=0, transient_extra_bytes=0,
                operation_extra_allocations=int(allocated), started=started,
                memory_accounting="empty-mask-output", resampling_executed=False)
            return out, replace(receipt, storage="none", codec="none", output_residency="cuda-device",
                synchronized=False, decoder_partitions_effective=0,
                requested_window=tuple(facts.geometry.requested),
                effective_window=tuple(facts.geometry.effective),
                coverage_window=tuple(facts.geometry.coverage))
        raster, _ = _core._cuda_interface(out, writable=True)
        transferred = True
        result, originals = _compose(reader, source, info, tuple(selected), out, publication, request,
            image=image, stream=stream, context=context, budget=budget, mode=0, fills=(),
            presentation="dataset_mask" if dataset else "masks", plan=plan,
            cancellation=cancellation, separate_output=separate_output)
        if not return_receipt:
            _retire_device_read(result, reader._read_retirements)
            return out
        diagnostics = _wait_and_close(result)
        receipt = _device_read_receipt(diagnostics, result, raster,
            tuple(publication["shape"]), 1, originals, window, image, method,
            overview_policy, 1, started, allocated_output=allocated)
        return out, replace(receipt,
            requested_window=tuple(normalized.requested), effective_window=tuple(normalized.effective),
            coverage_window=tuple(normalized.coverage), destination_to_source=tuple(normalized.destination_to_source))
    except BaseException as failure:
        primary = failure
        raise
    finally:
        if not transferred:
            close_preserving_primary(plan.close, primary)
