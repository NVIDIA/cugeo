# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""JP2 retained-controller callbacks with native grids and aggregate admission."""

from dataclasses import replace

from .. import _core
from . import _masks_cuda as bridge
from ._abi import _FlatCudaByteAllocation
from ._jpeg2000_masks import prepared_spec, record_cost, record_payload_bytes
from ._jpeg2000_partition import _CudaPartitionView, _CudaReadyView
from ._jpeg2000_pixels_cuda import finish_read
from ._jpeg2000_queue import accumulate
from ._mask_views_cuda import _ArrayView, _resource_error
from ._reader_cuda import _DeviceRoute, _wait_and_close
from ._pixels_cuda import finish_host_bytes


def partition_callbacks(source, info, output, publication, *, indexes, fills, mode,
                    stream, context, budget, affine, discard, source_shape, owners=(), finish_kind="pixels", output_credit=0):
    """Finish actual native controller jobs, retaining its one resource group.

    Query every future job's native specs and common record charge before any
    final caller write. Admit whole retained backings and the maximum live
    native/common records allowed by the actual shared codec state capacity.
    No planner geometry or decoded sample accumulation is performed here.
    """
    import cupy as cp

    active, totals = {}, {}
    state = {}
    descriptor = bridge._descriptor(output, writable=False)[0]
    backings = bridge._backing_ledger(((output, descriptor),))
    output_backing = backings.fact(output, descriptor)

    def admit(prepared, *, minimum=0, array=None):
        costs = [record_cost(source, owner) for owner in prepared]
        host = (record_payload_bytes(costs) - sum(c.execution_payload_bytes for c in costs)
                if costs else record_payload_bytes((record_cost(source),)))
        host = state.get("reserved_host", host)
        if array is not None:
            backings.observe(array, bridge._descriptor(array, writable=False)[0])
        if backings.allocation_lower_bound(minimum, output_credit=output_credit) + host > budget:
            _resource_error("JPEG2000 partition retained backings/native records exceed resource budget")
        if "reserved_host" in state:
            state.update(device_bytes=backings.total,
                intermediate_bytes=backings.total - output_backing.capacity,
                allocations=backings.additional_regions(output_backing),
                admitted_bytes=backings.total + host)

    admit(())
    sum_fields = ("decoded_bytes", "wait_count", "host_to_device_bytes",
                  "device_to_host_bytes", "device_to_device_bytes", "conversion_bytes")

    def completed(window, receipt):
        accumulate(totals, receipt)
        decoded = receipt.get("window")
        if decoded is not None:
            previous = totals.get("window", decoded)
            x, y = min(previous[0], decoded[0]), min(previous[1], decoded[1])
            right = max(previous[0] + previous[2], decoded[0] + decoded[2])
            bottom = max(previous[1] + previous[3], decoded[1] + decoded[3])
            totals["window"] = (x, y, right - x, bottom - y)
        for name in sum_fields:
            value = receipt.get(name)
            totals[name] = (None if value is None or (name in totals and totals[name] is None)
                            else totals.get(name, 0) + value)
        active.pop(window)

    def setup(workers, jobs, scratch=None, status=None, sampled_scratch=None):
        windows = tuple(job[0] for job in jobs) if affine else tuple(jobs)
        positions = {window: index for index, window in enumerate(windows)}
        costs = [record_cost(source, prepared) for prepared in workers.prepared]
        base_host = record_payload_bytes(costs) - sum(c.execution_payload_bytes for c in costs)
        roots = [output, *(a for a in workers.allocations
                           if hasattr(a, "__cuda_array_interface__"))]
        retained = [(array, bridge._descriptor(array, writable=False)[0]) for array in roots]
        for array, descriptor in retained:
            backings.observe(array, descriptor)
        if backings.total + base_host > budget:
            _resource_error("JPEG2000 partition retained backings exceed resource budget")

        def allocate(shape, dtype):
            import math
            import numpy as np
            minimum = math.prod(shape) * np.dtype(dtype).itemsize
            if backings.allocation_lower_bound(minimum, output_credit=output_credit) + base_host > budget:
                _resource_error("JPEG2000 partition workspace exceeds resource budget")
            array = cp.empty(shape, dtype=dtype)
            descriptor = bridge._descriptor(array, writable=False)[0]
            backings.observe(array, descriptor)
            if backings.total + base_host > budget:
                _resource_error("JPEG2000 partition retained backings exceed resource budget")
            roots.append(array)
            return array

        arrays, masks, coverage = [], [], []
        for index, managed in enumerate(workers.streams):
            height = windows[index][3] if affine else max(w[3] for w in windows)
            width = windows[index][2] if affine else max(w[2] for w in windows)
            with cp.cuda.ExternalStream(managed.ptr):
                arrays.append(allocate((height, width, info.bands),
                    info.dtype.value).transpose(2, 0, 1))
            with cp.cuda.ExternalStream(_core._cuda_stream(stream,
                    "JPEG2000 finishing")[0]):
                masks.append(allocate((len(indexes), height, width), "uint8")
                             if mode == 1 else None)
                coverage.append(allocate((height, width), "uint8") if mode == 2 else None)
        device_bytes = backings.total
        primitive = bridge.primitive_host_bytes() * (len(indexes) if mode == 1 else int(mode == 2))
        specs, charges = [], []
        for index, prepared in enumerate(workers.prepared):
            lane_specs, lane_charges = [], []
            for position, window in enumerate(windows):
                if affine and position != index:
                    lane_specs.append(None)
                    lane_charges.append(0)
                    continue
                native = tuple(prepared_spec(source, prepared, band - 1,
                    **({} if affine else dict(discard_levels=discard, window=_core.Window(*window))))
                    for band in indexes) if mode == 1 else ()
                cover = (prepared_spec(source, prepared, 0, coverage=True,
                    **({} if affine else dict(discard_levels=discard, window=_core.Window(*window))))
                    if mode == 2 else None)
                target = _ArrayView(output, _CudaPartitionView(output, publication,
                    publication.get("stream"), window).__cuda_array_interface__)
                sampled = arrays[index][:, :window[3], :window[2]]
                validity = None if masks[index] is None else masks[index][:, :window[3], :window[2]]
                covered = None if coverage[index] is None else coverage[index][:window[3], :window[2]]
                charge = primitive + finish_host_bytes(sampled, validity, covered, target,
                    indexes=indexes, fills=fills, mode=mode, finish_kind=finish_kind, retained_device_bytes=device_bytes,
                    memory_budget_bytes=budget - base_host)
                lane_specs.append((native, cover))
                lane_charges.append(charge)
            specs.append(lane_specs)
            charges.append(lane_charges)
        pool = workers.prepared[0]._pool_owner
        live = pool.info().state_capacity if pool is not None else len(costs)
        decode, no_decode = [], []
        for index, cost in enumerate(costs):
            required = cost.execution_payload_bytes + max(charges[index])
            (decode if not affine or workers.prepared[index]._receipt.decode_required
             else no_decode).append(required)
        reserved = base_host + sum(no_decode) + sum(sorted(decode, reverse=True)[:live])
        if device_bytes + reserved > budget:
            _resource_error("JPEG2000 partition future live records exceed resource budget")
        state.update(reserved_host=reserved, base_host=base_host, host_peak=base_host, device_bytes=device_bytes,
                     intermediate_bytes=device_bytes - output_backing.capacity,
                     allocations=backings.additional_regions(output_backing),
                     admitted_bytes=device_bytes + reserved)

        def submit(slot, window, prepared, managed, wait):
            index = positions[window] if affine else slot
            prepared, managed = workers.prepared[index], workers.streams[index]
            sampled = arrays[index][:, :window[3], :window[2]]
            validity = None if masks[index] is None else masks[index][:, :window[3], :window[2]]
            covered = None if coverage[index] is None else coverage[index][:window[3], :window[2]]
            ready = _CudaReadyView(sampled, managed.ptr)
            if affine:
                intermediate = sampled_scratch[index]
                execution = prepared.enqueue(decode_scratch=scratch[index], destination=ready,
                    sampled_scratch=(None if intermediate is None else
                        _FlatCudaByteAllocation(intermediate, intermediate.info.capacity_bytes)),
                    status=_FlatCudaByteAllocation(status[index], window[2] * window[3]),
                    stream=managed, wait_for_slot=wait)
            else:
                execution = prepared.read_device_into(ready, window=_core.Window(*window),
                    discard_levels=discard, stream=managed, wait_for_slot=wait)
            if execution is None:
                return None
            raw = _DeviceRoute("direct-nvjpeg2000", "direct-nvjpeg2000", "native-jpeg2000",
                "direct-nvjpeg2000", True, discard, source_shape, affine, execution=execution,
                on_close_failure=lambda failed: source._retain_failed_read_route(failed, context))
            target = _ArrayView(output, _CudaPartitionView(output, publication,
                publication.get("stream"), window).__cuda_array_interface__)
            auxiliary = () if not affine else tuple(
                a for a in (scratch[index], status[index], sampled_scratch[index]) if a is not None
            )
            local_arrays = (target, sampled, *(array for array in (validity, covered) if array is not None), *auxiliary)
            native_host = record_payload_bytes((costs[index],))
            result = finish_read(source, info, raw, sampled, target, None,
                indexes=indexes, fills=fills, mode=mode, stream=stream, context=context,
                memory_budget_bytes=backings.project((array,
                    bridge._descriptor(array, writable=False)[0]) for array in local_arrays).total + native_host +
                    charges[index][positions[window]] + budget - backings.total - reserved,
                owners=(*owners, *roots), native_records=lambda: (costs[index],),
                native_samples=lambda: specs[index][positions[window]],
                workspace=(validity, covered), retained_arrays=auxiliary, finish_kind=finish_kind)
            active[window] = (costs[index].execution_payload_bytes +
                result.diagnostics["retained_finishing_host_bytes"] - native_host)
            state["host_peak"] = max(state["host_peak"], base_host + sum(active.values()))
            return result
        return submit

    def finish(fixed, tail, workers):
        last = tail[-1][1]
        position = next(i for i, pending in enumerate(workers.pending) if pending is last)
        workers.pending[position] = replace(last, execution=None, completed_facts=None)
        caller, _ = bridge._descriptor(output, writable=True)
        from .._ffi.arrays import _physical_layout

        def facts(final):
            for window, route in tail:
                receipt = route.completed_facts(final) if route is last else _wait_and_close(route)
                completed(window, receipt)
                if route is not last:
                    index = next(i for i, pending in enumerate(workers.pending) if pending is route)
                    workers.pending[index] = None
            return {**fixed, **totals, "device_completion": "complete",
                "logical_output_bytes": caller.width * caller.height * caller.bands *
                    {1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 8}[caller.sample_type],
                "addressed_output_bytes": int(caller.extent_bytes),
                "caller_output_capacity_bytes": int(caller.extent_bytes),
                "physical_output_layout": _physical_layout(caller),
                "output_allocation_calls": 0,
                "retained_host_bytes": state["host_peak"],
                "intermediate_device_capacity_bytes": state["intermediate_bytes"],
                "intermediate_device_allocation_count": state["allocations"],
                "memory_accounting": "whole retained device backings plus known source/prepared/common native record peak; Python/allocator/shared-pointer/source-metadata/pool/SDK internals unexposed; waits=native-public-plus-common-mask; None-means-unknown"}

        return replace(last, route="direct-nvjpeg2000+cuda-mask-finish-partitioned",
            execution=last.execution, resources=(workers,), completed_facts=facts,
            diagnostics={**fixed, "admitted_known_bytes": state["admitted_bytes"]})

    return setup, finish, completed, admit
