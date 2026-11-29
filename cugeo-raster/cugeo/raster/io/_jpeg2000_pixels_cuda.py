# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Finish retained native nearest JP2 pixels through the common mask engine."""

from .. import _core
from . import _masks_cuda as bridge
from ._jpeg2000_masks import (
    coverage_spec, mask_source, prepared_spec, record_cost, record_payload_bytes, sample_spec,
)
from ._mask_views_cuda import _ArrayView, _resource_error
from ._masks import unsupported
from ._presentation import _requested_output_bytes
from ._reader_cuda import _close_read, _notify_close_failure


def read_composed(reader, source, info, indexes, output, publication, raster, window, *,
                  requested_size, geometry, image, policy, allow_sub_batches, max_workers,
                  cancellation, memory_budget_bytes, overview_policy, stream, context,
                  max_compressed_bytes, device_scratch_bytes, pinned_scratch_bytes,
                  decoder_partitions, discard_levels, pool, separate_output=False):
    """Preflight final output and submit retained raw pixels and finishing."""
    import cupy as cp
    import numpy as np
    from .. import _read_geometry
    from .._operations.read_requests import _read_memory_budget, _resolve_read_policy
    from ._reader_cuda import _AllocatedReadOutput, _current_read_stream, _jpeg2000_route
    from ._types import Resampling
    from .jpeg2000 import _current_cuda_context

    if image != 0:
        unsupported("JPEG2000 pixel image selection")
    if any(value is not None for value in (policy, allow_sub_batches, max_workers, cancellation)):
        raise ValueError("host read policy, cancellation, and worker options do not apply to device decoders")
    dtype = np.dtype(publication["typestr"])
    size = (int(raster.height), int(raster.width))
    if raster.bands != len(indexes) or (requested_size is not None and size != requested_size):
        raise ValueError("CUDA output selection or shape mismatch")
    budget = (_resolve_read_policy(None, memory_budget_bytes=None, backend=None,
              allow_sub_batches=None, max_workers=None).memory_budget_bytes
              if memory_budget_bytes is None else _read_memory_budget(memory_budget_bytes))
    mode = 2 if geometry.boundless else 1 if geometry.has_fill_value else 0
    if mode == 1:
        for band in indexes:
            mask_source(source, band - 1)
    context = _current_cuda_context() if context is None else context
    stream = _current_read_stream() if stream is None else stream
    output_view = _ArrayView(output, publication)
    descriptor = bridge._descriptor(output_view, writable=True)[0]
    output_credit = bridge._output_budget_credit(output_view, descriptor,
        separate_output=separate_output)
    budget += output_credit
    bridge._options(context, stream, [(output_view, descriptor)], budget)
    fills = (() if mode == 0 else (geometry.fill_value,) if geometry.has_fill_value else
             tuple(band.nodata if band.nodata is not None else 0 for band in info.band_info))
    raw_geometry = _read_geometry.normalize(window, info, size,
        boundless=bool(geometry.boundless), fill_value=None)
    request = _read_geometry.request(window, info, size,
        boundless=bool(geometry.boundless), fill_value=None)
    value, stream = _core._cuda_stream(stream, "JPEG2000 pixel read")
    sampled = None

    def allocate_single():
        nonlocal sampled
        if separate_output and _requested_output_bytes(
                (*size, info.bands), np.dtype(info.dtype.value).itemsize) > budget - output_credit:
            _resource_error("JPEG2000 sampled pixels exceed workspace budget")
        with cp.cuda.ExternalStream(value):
            sampled = cp.empty((*size, info.bands), dtype=info.dtype.value).transpose(2, 0, 1)
        internal = _AllocatedReadOutput(sampled, stream)
        return internal, internal.__cuda_array_interface__

    def finish_single(raw):
        return finish_read(source, info, raw, sampled, output_view, request,
            indexes=indexes, fills=fills, mode=mode, stream=stream, context=context,
            memory_budget_bytes=budget, output_credit=output_credit, owners=(reader._product_band,),
            native_records=lambda: (record_cost(source, raw.execution._prepared_owner),),
            native_samples=lambda: (
                [prepared_spec(source, raw.execution._prepared_owner, band - 1)
                 for band in indexes] if mode == 1 else [],
                prepared_spec(source, raw.execution._prepared_owner, 0, coverage=True)
                if mode == 2 else None))

    def partitions(affine, discard, source_shape):
        from ._jpeg2000_partition_cuda import partition_callbacks
        return partition_callbacks(source, info, output_view, publication, indexes=indexes,
            fills=fills, mode=mode, stream=stream, context=context, budget=budget,
            affine=affine, discard=discard, source_shape=source_shape,
            owners=(reader._product_band,), output_credit=output_credit)

    final = _jpeg2000_route(source, info, window, output_view, publication, size,
        window_is_default=False, resampling=Resampling.nearest, overview_policy=overview_policy,
        backend="nvjpeg2k", stream=stream, context=context, max_compressed_bytes=max_compressed_bytes,
        device_scratch_bytes=device_scratch_bytes, pinned_scratch_bytes=pinned_scratch_bytes,
        decoder_partitions=decoder_partitions, discard_levels=discard_levels, pool=pool,
        source_nodata=None, geometry=raw_geometry,
        composition=(allocate_single, finish_single, partitions))
    return final, dtype.itemsize


def finish_read(source, info, raw_route, sampled, output, geometry, *, indexes,
                fills, mode, stream, context, memory_budget_bytes, owners=(), native_records=None,
                native_samples=None, workspace=None, retained_arrays=(), finish_kind="pixels", output_credit=0):
    """Validate native JP2 source facts and transfer its raw route to finishing.

    Ownership transfers on entry, including native-fact/preflight failure.
    Optional callbacks query the actual retained prepared source and grid.
    Omitted record facts leave native payload accounting explicitly unexposed.
    """
    from ._pixels_cuda import finish_read as finish_pixels
    import numpy as np

    raw_route.on_close_failure = lambda failed: source._retain_failed_read_route(failed, context)
    try:
        if raw_route.expected_backend != "direct-nvjpeg2000":
            unsupported("JPEG2000 finishing requires the native nvJPEG2000 route")
        native_host = record_payload_bytes(native_records()) if native_records is not None else 0
        raw, _ = bridge._descriptor(sampled, writable=False)
        destination, publication = bridge._descriptor(output, writable=True)
        dtype = info.dtype.value if finish_kind == "pixels" else "uint8"
        if finish_kind != "pixels" and np.dtype(publication["typestr"]) != np.dtype(dtype):
            raise ValueError("mask output requires uint8")
        if raw.bands != info.bands:
            raise ValueError("JPEG2000 finishing requires all decoded source bands")
        if native_samples is None:
            specs = [sample_spec(source, geometry, band - 1,
                discard_levels=raw_route.discard_levels) for band in indexes] if mode == 1 else []
            cover = coverage_spec(source, geometry,
                discard_levels=raw_route.discard_levels) if mode == 2 else None
        else:
            specs, cover = native_samples()
        decoded = getattr(raw_route.execution, "decode_scratch", sampled)
        producer = getattr(raw_route.execution, "_stream_owner", stream)
        if (raw_route.resampling_executed
            and not hasattr(raw_route.execution, "decode_scratch")
            and any(spec.source.kind == 1 and spec.grid.has_source for spec in specs)):
            unsupported("resampled JPEG2000 route does not retain its original decode ROI")
        producer_value = _core._cuda_stream(producer, "JPEG2000 raw producer")[0]
        publication_stream = 1 if producer_value == 0 else producer_value
        decoded_view = None if decoded is None else _ArrayView(decoded,
            {**decoded.__cuda_array_interface__, "stream": publication_stream})
    except BaseException as primary:
        try:
            if raw_route.execution is not None:
                raw_route.execution.wait()
        except BaseException as observation:
            if observation is not primary:
                primary.add_note(f"JPEG2000 raw observation also failed: {observation}")
        if not _close_read(raw_route.execution, raw_route.resources, primary):
            _notify_close_failure(raw_route, primary)
        raise
    result = finish_pixels(raw_route, sampled, output, specs=specs,
        mask_inputs=tuple(decoded_view if spec.source.kind == 1 else None for spec in specs), cover=cover,
        native_host=native_host, indexes=indexes, fills=fills, mode=mode,
        stream=stream, producer_stream=producer, context=context, memory_budget_bytes=memory_budget_bytes,
        owners=(source, *owners), workspace=workspace, retained_arrays=(*retained_arrays, *(() if decoded is None else (decoded,))),
        finish_kind=finish_kind, output_credit=output_credit)
    result.diagnostics["retained_native_lane_host_bytes"] = native_host if native_records is not None else None
    return result
