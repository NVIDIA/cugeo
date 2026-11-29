# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""cuTile Python raster-layout experiment; not imported by the package."""

import cuda.tile as ct


TILE_PIXELS = 256


@ct.kernel
def interleaved_to_planar_u16(
    source,
    destination,
    pixel_count,
    bands: ct.Constant[int],
):
    """Convert packed pixel-interleaved UInt16 to packed band-planar storage."""
    offset = ct.arange(TILE_PIXELS, dtype=ct.int32)
    pixel = ct.bid(0) * TILE_PIXELS + offset
    active = pixel < pixel_count
    for band in range(bands):
        value = ct.gather(
            source,
            pixel * bands + band,
            mask=active,
            padding_value=0,
        )
        ct.scatter(
            destination,
            band * pixel_count + pixel,
            value,
            mask=active,
        )
