# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""File-reading drivers for on-demand experiments; processing accepts GPU arrays."""

import time
from contextlib import ExitStack, contextmanager
from dataclasses import asdict

import cupy as cp
from cugeo.raster import open as raster_open
from operation import _Operation
from resource_identity import FileIdentities


@contextmanager
def read_band(configuration, *, stream):
    """Yield decoded source, quality and read receipts on one explicit stream.

    Source is UInt16 HW; quality is UInt8 CHW with interleaved backing storage.
    This driver drains its stream before releasing its decoded buffers/readers.
    Failed drainage retains those driver resources in its cleanup owner for retry.
    That owner does not close resources retained by nested processing operations.
    """
    shape = tuple(configuration["source_shape"])
    identities = FileIdentities()
    for name in ("source", "quality"):
        identities.identity(configuration["paths"][name], configuration["hashes"][name])
    with stream, _Operation(stream) as operation:
        source = operation.empty(shape, cp.uint16)
        quality = operation.empty((*shape, 9), cp.uint8).transpose(2, 0, 1)
        image = operation.enter_context(raster_open(configuration["paths"]["source"]))
        _, source_receipt = image.read(
            1,
            out=source,
            stream=stream.ptr,
            overview_policy="base",
            return_receipt=True,
        )
        operation.release(image)
        image = operation.enter_context(raster_open(configuration["paths"]["quality"]))
        _, quality_receipt = image.read(
            out=quality,
            stream=stream.ptr,
            overview_policy="base",
            return_receipt=True,
        )
        operation.release(image)
        yield (
            source,
            quality,
            {
                "read": asdict(source_receipt),
                "quality_read": asdict(quality_receipt),
            },
        )


def run_file(configuration, *, stream, **options):
    """Decode one band, process arrays and add file-read evidence to its receipt."""
    from run import DEFAULT_OUTPUT_DEMAND, run, validate_demand

    validate_demand(
        options.get("output_demand", DEFAULT_OUTPUT_DEMAND),
        options.get("correction", "flat"),
        options.get("ordering", "ortho-first"),
    )
    tick = time.monotonic()
    with read_band(configuration, stream=stream) as (source, quality, reads):
        outputs, grid, receipt = run(
            configuration, source=source, quality=quality, stream=stream, **options
        )
    receipt.update(reads)
    receipt["file_processing_seconds"] = time.monotonic() - tick
    return outputs, grid, receipt


def run_multiband_files(configurations, *, stream, **options):
    """Decode selected bands outside multiband processing; retain inputs to completion."""
    from multiband import DEFAULT_OUTPUT_DEMAND, run_multiband, validate

    configs = tuple(configurations)
    validate(
        configs,
        options.get("output_demand", DEFAULT_OUTPUT_DEMAND),
        options.get("correction", "sequential"),
        options.get("ordering", "ortho-first"),
    )
    tick = time.monotonic()
    with ExitStack() as inputs:
        decoded, reads = {}, {}
        for c in configs:
            band = c["calibration"]["band"]
            source, quality, reads[band] = inputs.enter_context(
                read_band(c, stream=stream)
            )
            decoded[band] = (source, quality)
        outputs, grids, receipt = run_multiband(
            configs, decoded_bands=decoded, stream=stream, **options
        )
    receipt["file_processing_seconds"] = time.monotonic() - tick
    for band, read in reads.items():
        receipt["band_receipts"][band].update(read)
    return outputs, grids, receipt
