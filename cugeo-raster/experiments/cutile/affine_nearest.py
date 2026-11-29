# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""cuTile Python T1 experiment; not imported by the shipping package."""

import cuda.tile as ct


TILE_PIXELS = 256


@ct.kernel
def affine_nearest_u16(
    source,
    destination,
    source_validity,
    destination_validity,
    status,
    source_width,
    source_height,
    destination_width,
    destination_height,
    bands: ct.Constant[int],
    c,
    a,
    b,
    f,
    d,
    e,
    has_nodata: ct.Constant[bool],
    nodata,
    output_fill,
):
    """Nearest affine sampling for packed interleaved UInt16 arrays."""
    nodata_value = ct.astype(nodata, ct.uint16)
    fill_value = ct.astype(output_fill, ct.uint16)
    offset = ct.arange(TILE_PIXELS, dtype=ct.int32)
    destination_pixel = ct.bid(0) * TILE_PIXELS + offset
    destination_pixels = destination_width * destination_height
    destination_row = destination_pixel // destination_width
    destination_column = destination_pixel % destination_width
    x = ct.astype(destination_column, ct.float64) + 0.5
    y = ct.astype(destination_row, ct.float64) + 0.5
    source_x_float = ct.floor(c + a * x + b * y)
    source_y_float = ct.floor(f + d * x + e * y)
    in_bounds = (
        (destination_pixel < destination_pixels)
        & (source_x_float >= 0.0)
        & (source_y_float >= 0.0)
        & (source_x_float < source_width)
        & (source_y_float < source_height)
    )
    source_x = ct.astype(ct.where(in_bounds, source_x_float, 0.0), ct.int32)
    source_y = ct.astype(ct.where(in_bounds, source_y_float, 0.0), ct.int32)
    source_pixel = source_y * source_width + source_x

    validity_byte = ct.gather(
        source_validity,
        source_pixel // 8,
        mask=in_bounds,
        padding_value=0,
    )
    validity_shift = ct.astype(source_pixel % 8, ct.uint8)
    pixel_valid = in_bounds & (((validity_byte >> validity_shift) & 1) != 0)
    if has_nodata:
        for band in range(bands):
            sample = ct.gather(
                source,
                source_pixel * bands + band,
                mask=in_bounds,
                padding_value=fill_value,
            )
            pixel_valid = pixel_valid & (sample != nodata_value)

    pixel_status = ct.where(in_bounds, ct.where(pixel_valid, 0, 2), 1)
    ct.store(status, (ct.bid(0),), ct.astype(pixel_status, ct.uint8))
    for band in range(bands):
        sample = ct.gather(
            source,
            source_pixel * bands + band,
            mask=pixel_valid,
            padding_value=fill_value,
        )
        ct.scatter(
            destination,
            destination_pixel * bands + band,
            sample,
            mask=destination_pixel < destination_pixels,
        )

    active = destination_pixel < destination_pixels
    weights = ct.reshape(
        ct.astype(1 << ct.arange(8, dtype=ct.int32), ct.uint16), (1, 8)
    )
    valid_rows = ct.reshape(ct.astype(pixel_valid & active, ct.uint16), (32, 8))
    active_rows = ct.reshape(ct.astype(active, ct.uint16), (32, 8))
    valid_bits = ct.astype(ct.sum(valid_rows * weights, axis=1), ct.uint8)
    active_bits = ct.astype(ct.sum(active_rows * weights, axis=1), ct.uint8)
    destination_bytes = (destination_pixels + 7) // 8
    destination_byte = ct.bid(0) * 32 + ct.arange(32, dtype=ct.int32)
    byte_in_bounds = destination_byte < destination_bytes
    previous = ct.gather(
        destination_validity,
        destination_byte,
        mask=byte_in_bounds,
        padding_value=0,
    )
    merged = (previous & ct.bitwise_not(active_bits)) | valid_bits
    ct.scatter(
        destination_validity,
        destination_byte,
        merged,
        mask=byte_in_bounds,
    )
