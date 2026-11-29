# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Source-independent CUDA pixel finishing through common mask executions."""

from dataclasses import replace
import operator

from .. import _core
from . import _masks_cuda as bridge
from ._mask_views_cuda import _ArrayView, _BandView, _resource_error
from ._reader_cuda import _wait_and_close


def finish_host_bytes(sampled, masks, cover, output, *, indexes, fills, mode,
                      finish_kind, retained_device_bytes, memory_budget_bytes):
    """Query the native charge for the selected final presentation, without CUDA."""
    if finish_kind == "dataset_mask":
        charge = bridge.primitive_host_bytes()
        if retained_device_bytes + charge > memory_budget_bytes:
            _resource_error("dataset mask retained records exceed resource budget")
        return charge
    if finish_kind not in ("pixels", "masks"):
        raise ValueError("unknown CUDA finishing presentation")
    return bridge.finish_host_bytes(sampled if finish_kind == "pixels" else masks,
        masks if finish_kind == "pixels" else None, cover if finish_kind == "pixels" else None,
        output, indexes=indexes if finish_kind == "pixels" else None,
        fills=fills if finish_kind == "pixels" else (), mode=mode if finish_kind == "pixels" else 0,
        retained_device_bytes=retained_device_bytes, memory_budget_bytes=memory_budget_bytes)


def finish_read(raw_route, sampled, output, *, specs, mask_inputs, cover, native_host,
                indexes, fills, mode, stream, producer_stream, context, memory_budget_bytes,
                owners=(), workspace=None, retained_arrays=(), finish_kind="pixels", output_credit=0):
    """Consume a retained raw route and explicit native validity/coverage facts.

    Ownership transfers on entry, including failed preflight/submission drain.
    Source owners supply exact known native host payload bytes and validated
    original decode/sample views, without dtype conversion or filled samples.
    ``mask_inputs`` pairs each native spec with its already published original
    source/sidecar ROI, or None for a source requiring no decoded samples.
    ``producer_stream`` identifies the submitted raw views' actual producer.
    Writable output/workspaces must be disjoint from inputs and each other. ``owners``
    retains borrowed source/product/stream/allocation owners through completion.
    ``workspace`` optionally borrows (masks, coverage) with the exact job shape;
    ``retained_arrays`` adds borrowed auxiliary device backing charges.
    Neither option transfers responsibility for closing allocations.
    ``output_credit`` is the final backing's capacity included in
    ``memory_budget_bytes`` when the allocator governs that backing separately.
    The existing device route retains all submissions and gathers completed
    codec and common receipts before its existing completion owner closes them.
    ``finish_kind`` selects pixels, ordered band masks or a post-sampling
    dataset-mask OR. No wait occurs on successful return. Codec internals stay unknown.
    """
    import cupy as cp

    jobs = []
    try:
        native_host = operator.index(native_host)
        if native_host < 0:
            raise ValueError("native retained record charge must be nonnegative")
        destination, publication = bridge._descriptor(output, writable=True)
        raw, _ = bridge._descriptor(sampled, writable=False)
        if finish_kind not in ("pixels", "masks", "dataset_mask"):
            raise ValueError("unknown CUDA finishing presentation")
        if (destination.bands != (1 if finish_kind == "dataset_mask" else len(indexes))
            or (raw.height, raw.width) != (destination.height, destination.width)):
            raise ValueError("pixel finishing selection/output shape mismatch")
        producer_value = _core._cuda_stream(producer_stream,
            "pixel raw producer")[0]
        publication_stream = 1 if producer_value == 0 else producer_value
        sampled_view = _ArrayView(sampled, {**sampled.__cuda_array_interface__, "stream": publication_stream})
        if len(mask_inputs) != len(specs):
            raise ValueError("pixel finishing mask inputs/specifications disagree")

        retained = [(output, destination), (sampled, raw)]
        allocations = [allocation for resource in raw_route.resources
                       for allocation in getattr(resource, "allocations", (resource,))]
        for resource in (*mask_inputs, *allocations, *retained_arrays):
            if hasattr(resource, "__cuda_array_interface__"):
                retained.append((resource, bridge._descriptor(resource, writable=False)[0]))
        shape = (destination.height, destination.width)
        masks, coverage = (None, None) if workspace is None else workspace
        if workspace is not None:
            if (masks is None) != (not specs) or (coverage is None) != (cover is None):
                raise ValueError("pixel finishing workspace disagrees with its mask/coverage plan")
            for array, bands in ((masks, len(specs)), (coverage, 1)):
                if array is not None:
                    desc, _ = bridge._descriptor(array, writable=True)
                    if (desc.sample_type != 1 or desc.bands != bands
                        or (desc.height, desc.width) != shape):
                        raise ValueError("pixel finishing workspace shape or dtype mismatch")
                    retained.append((array, desc))
        requested = (len(specs) + (cover is not None)) * shape[0] * shape[1] if workspace is None else 0
        backings = bridge._backing_ledger(retained)
        primitive_bytes = bridge.primitive_host_bytes() * (len(specs) + (cover is not None))
        known_host = native_host + primitive_bytes
        if backings.allocation_lower_bound(requested, output_credit=output_credit) + known_host > memory_budget_bytes:
            _resource_error("pixel finishing backings exceed resource budget")
        stream_value, stream = _core._cuda_stream(stream, "pixel finishing")
        with cp.cuda.ExternalStream(stream_value):
            if workspace is None:
                def allocate(shape):
                    from ._presentation import _requested_output_bytes
                    required = _requested_output_bytes(shape, 1)
                    if backings.allocation_lower_bound(required, output_credit=output_credit) + known_host > memory_budget_bytes:
                        _resource_error("pixel finishing workspace exceeds resource budget")
                    array = cp.empty(shape, dtype="uint8")
                    descriptor, _ = bridge._descriptor(array, writable=True)
                    retained.append((array, descriptor))
                    backings.observe(array, descriptor)
                    if backings.total + known_host > memory_budget_bytes:
                        _resource_error("pixel finishing actual backings exceed resource budget")
                    return array
                masks = allocate((len(specs), *shape)) if specs else None
                coverage = allocate(shape) if cover is not None else None
            for array, desc in retained:
                backings.observe(array, desc)
            options = bridge._options(context, stream_value, retained, memory_budget_bytes, backings=backings)
            output_backing = backings.fact(output, destination)
            finish_budget = memory_budget_bytes - native_host - primitive_bytes
            if finish_budget < 0:
                _resource_error("pixel finishing retained records exceed resource budget")
            finish_host_bytes(sampled_view, masks, coverage, output,
                indexes=indexes, fills=fills, mode=mode, finish_kind=finish_kind,
                retained_device_bytes=options.retained_device_bytes,
                memory_budget_bytes=finish_budget)
            retained_host = native_host

            def stage_budget(arrays):
                stage_bytes = backings.project((array,
                    bridge._descriptor(array, writable=False)[0]) for array in arrays).total
                remaining = memory_budget_bytes - options.retained_device_bytes + stage_bytes - retained_host
                if remaining < 0:
                    _resource_error("pixel finishing retained records exceed resource budget")
                return remaining

            if masks is not None:
                descriptor, interface = bridge._descriptor(masks, writable=True)
                for band, (spec, data) in enumerate(zip(specs, mask_inputs)):
                    view = _BandView(masks, descriptor, interface, band)
                    jobs.append(bridge.sample(spec, data, view, stream=stream_value,
                        context=context, memory_budget_bytes=stage_budget((view,) if data is None else (view, data)),
                        owners=(*owners, raw_route.execution, *raw_route.resources), _backings=backings))
                    retained_host += jobs[-1].explain()["retained_host_bytes"]
            if coverage is not None:
                jobs.append(bridge.sample(cover, None, coverage, stream=stream_value,
                    context=context, memory_budget_bytes=stage_budget((coverage,)), owners=owners, _backings=backings))
                retained_host += jobs[-1].explain()["retained_host_bytes"]
            output_view = _ArrayView(output, publication)
            finishing_arrays = ((sampled_view, output_view,
                *(array for array in (masks, coverage) if array is not None))
                if finish_kind == "pixels" else (masks, output_view))
            finish_owners = (*owners, raw_route.execution, *raw_route.resources, *jobs)
            if finish_kind == "dataset_mask":
                jobs.append(bridge.any_valid(masks, output_view, stream=stream_value,
                    context=context, memory_budget_bytes=stage_budget(finishing_arrays),
                    owners=finish_owners, _backings=backings))
            else:
                jobs.append(bridge.finish_pixels(sampled_view if finish_kind == "pixels" else masks,
                    masks if finish_kind == "pixels" else None,
                    coverage if finish_kind == "pixels" else None, output_view,
                    indexes=indexes if finish_kind == "pixels" else None,
                    fills=fills if finish_kind == "pixels" else (), mode=mode if finish_kind == "pixels" else 0,
                    stream=stream_value, context=context, memory_budget_bytes=stage_budget(finishing_arrays),
                    owners=finish_owners, _backings=backings))
            retained_host += jobs[-1].explain()["retained_host_bytes"]
        resources = (*jobs[:-1], *(() if raw_route.execution is None else (raw_route.execution,)),
                     *raw_route.resources)
        diagnostics = {**raw_route.diagnostics,
                       "retained_finishing_device_bytes": options.retained_device_bytes,
                       "retained_finishing_host_bytes": retained_host,
                       "retained_source_host_bytes": native_host}
        def completed_facts(final):
            common = []
            for job in jobs[:-1]:
                job.wait()
                common.append(job.explain())
            common.append(final)
            if raw_route.execution is not None:
                raw_route.execution.wait()
                raw_facts = raw_route.execution.explain()
                codec = (raw_facts if raw_route.completed_facts is None else
                         raw_route.completed_facts(raw_facts))
            else:
                codec = raw_route.diagnostics
            from .._ffi.arrays import _physical_layout
            caller, _ = bridge._descriptor(output, writable=True)
            def transfer(common_key, *codec_keys):
                count = next((codec[key] for key in codec_keys if key in codec), None)
                return None if count is None else count + sum(row[common_key] for row in common)

            return {**codec, **diagnostics,
                "decoded_bytes": codec.get("decoded_bytes", codec.get("logical_output_bytes")),
                "logical_output_bytes": final["output_bytes"],
                "addressed_output_bytes": final["output_extent_bytes"],
                "caller_output_capacity_bytes": final["output_extent_bytes"],
                "physical_output_layout": _physical_layout(caller),
                "device_completion": "complete",
                "wait_count": codec.get("public_wait_count", codec.get("wait_count", 1 if raw_route.execution is not None else 0)) + sum(row["host_waits"] for row in common),
                "retained_host_bytes": native_host + sum(row["retained_host_bytes"] for row in common),
                "host_to_device_bytes": transfer("host_to_device_bytes",
                    "host_to_device_bytes", "h2d_bytes", "compressed_h2d_bytes"),
                "device_to_host_bytes": transfer("device_to_host_bytes", "device_to_host_bytes", "d2h_bytes"),
                "intermediate_device_capacity_bytes": backings.total - output_backing.capacity,
                "intermediate_device_allocation_count": backings.additional_regions(output_backing),
                "conversion_bytes": (final["output_bytes"] if finish_kind == "pixels"
                    and raw.sample_type != destination.sample_type else 0),
                "memory_accounting": "known device backings, common mask records and supplied source-owner payloads; allocator/shared-pointer/source-metadata/pool/SDK internals unexposed; waits=native-public-plus-common-mask; None-means-unknown"}

        return replace(raw_route, execution=jobs[-1], resources=resources,
                       diagnostics=diagnostics, completed_facts=completed_facts)
    except BaseException as primary:
        pending = [*jobs, *(() if raw_route.execution is None else (raw_route.execution,))]
        resources = (*pending[1:], *raw_route.resources)
        if pending or resources:
            try:
                _wait_and_close(replace(raw_route, execution=pending[0] if pending else None,
                    resources=resources, completed_facts=None))
            except BaseException as cleanup:
                if cleanup is not primary:
                    primary.add_note(f"pixel finishing cleanup also failed: {cleanup}")
        raise
