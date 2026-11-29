# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""cuTile Python bilinear T1 experiment; not imported by the package."""

import cuda.tile as ct


TILE_PIXELS = 256


@ct.kernel
def affine_bilinear_u16(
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
    """Bilinear affine sampling for packed interleaved UInt16 arrays."""
    nodata_value = ct.astype(nodata, ct.uint16)
    fill_value = ct.astype(output_fill, ct.uint16)
    offset = ct.arange(TILE_PIXELS, dtype=ct.int32)
    destination_pixel = ct.bid(0) * TILE_PIXELS + offset
    destination_pixels = destination_width * destination_height
    destination_row = destination_pixel // destination_width
    destination_column = destination_pixel % destination_width
    x = ct.astype(destination_column, ct.float64) + 0.5
    y = ct.astype(destination_row, ct.float64) + 0.5
    source_x = c + a * x + b * y - 0.5
    source_y = f + d * x + e * y - 0.5
    x0_float = ct.floor(source_x)
    y0_float = ct.floor(source_y)
    wx = source_x - x0_float
    wy = source_y - y0_float
    x1_float = ct.where(wx == 0.0, x0_float, x0_float + 1.0)
    y1_float = ct.where(wy == 0.0, y0_float, y0_float + 1.0)
    in_bounds = (
        (destination_pixel < destination_pixels)
        & (x0_float >= 0.0)
        & (y0_float >= 0.0)
        & (x1_float < source_width)
        & (y1_float < source_height)
    )
    x0 = ct.astype(ct.where(in_bounds, x0_float, 0.0), ct.int32)
    y0 = ct.astype(ct.where(in_bounds, y0_float, 0.0), ct.int32)
    x1 = ct.astype(ct.where(in_bounds, x1_float, 0.0), ct.int32)
    y1 = ct.astype(ct.where(in_bounds, y1_float, 0.0), ct.int32)
    pixel00 = y0 * source_width + x0
    pixel01 = y0 * source_width + x1
    pixel10 = y1 * source_width + x0
    pixel11 = y1 * source_width + x1

    validity00 = ct.gather(
        source_validity, pixel00 // 8, mask=in_bounds, padding_value=0
    )
    validity01 = ct.gather(
        source_validity, pixel01 // 8, mask=in_bounds, padding_value=0
    )
    validity10 = ct.gather(
        source_validity, pixel10 // 8, mask=in_bounds, padding_value=0
    )
    validity11 = ct.gather(
        source_validity, pixel11 // 8, mask=in_bounds, padding_value=0
    )
    valid00 = ((validity00 >> ct.astype(pixel00 % 8, ct.uint8)) & 1) != 0
    valid01 = ((validity01 >> ct.astype(pixel01 % 8, ct.uint8)) & 1) != 0
    valid10 = ((validity10 >> ct.astype(pixel10 % 8, ct.uint8)) & 1) != 0
    valid11 = ((validity11 >> ct.astype(pixel11 % 8, ct.uint8)) & 1) != 0
    pixel_valid = in_bounds & valid00 & valid01 & valid10 & valid11

    if has_nodata:
        for band in range(bands):
            nodata00 = ct.gather(
                source,
                pixel00 * bands + band,
                mask=in_bounds,
                padding_value=fill_value,
            )
            nodata01 = ct.gather(
                source,
                pixel01 * bands + band,
                mask=in_bounds,
                padding_value=fill_value,
            )
            nodata10 = ct.gather(
                source,
                pixel10 * bands + band,
                mask=in_bounds,
                padding_value=fill_value,
            )
            nodata11 = ct.gather(
                source,
                pixel11 * bands + band,
                mask=in_bounds,
                padding_value=fill_value,
            )
            pixel_valid = (
                pixel_valid
                & (nodata00 != nodata_value)
                & (nodata01 != nodata_value)
                & (nodata10 != nodata_value)
                & (nodata11 != nodata_value)
            )

    pixel_status = ct.where(in_bounds, ct.where(pixel_valid, 0, 2), 1)
    ct.store(status, (ct.bid(0),), ct.astype(pixel_status, ct.uint8))
    for band in range(bands):
        sample00 = ct.astype(
            ct.gather(
                source,
                pixel00 * bands + band,
                mask=pixel_valid,
                padding_value=fill_value,
            ),
            ct.float64,
        )
        sample01 = ct.astype(
            ct.gather(
                source,
                pixel01 * bands + band,
                mask=pixel_valid,
                padding_value=fill_value,
            ),
            ct.float64,
        )
        sample10 = ct.astype(
            ct.gather(
                source,
                pixel10 * bands + band,
                mask=pixel_valid,
                padding_value=fill_value,
            ),
            ct.float64,
        )
        sample11 = ct.astype(
            ct.gather(
                source,
                pixel11 * bands + band,
                mask=pixel_valid,
                padding_value=fill_value,
            ),
            ct.float64,
        )
        top = sample00 * (1.0 - wx) + sample01 * wx
        bottom = sample10 * (1.0 - wx) + sample11 * wx
        value = top * (1.0 - wy) + bottom * wy
        value = ct.minimum(65535.0, ct.maximum(0.0, value))
        value = ct.where(pixel_valid, value, ct.astype(fill_value, ct.float64))
        ct.scatter(
            destination,
            destination_pixel * bands + band,
            ct.astype(value, ct.uint16),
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
