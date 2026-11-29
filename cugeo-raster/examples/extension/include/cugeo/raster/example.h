/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0 */
#ifndef CUGEO_RASTER_EXAMPLE_H
#define CUGEO_RASTER_EXAMPLE_H
#include <cugeo/raster/raster.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Synchronous host UInt16 layout copy into scratch, followed by nearest affine
 * sampling at (column+1,row), fill0. Images must be nonempty with matching
 * width/height/bands/dtype. Core validates each stage's ABI/strides/extents.
 * All descriptors and error/status/data storage must be addressable, correctly
 * aligned and mutually disjoint; writable logical samples may not alias.
 * Extents are forward bytes from each logical origin. Caller retains storage
 * through return. status_capacity covers width*height bytes. A null error is
 * allowed. Scratch can change before a later failure; no rollback is promised.
 * Core errors pass unchanged, including malformed1, unsupported2, buffer3,
 * ResourceLimit8 and Internal255.
 * Example domain mismatch returns1; admitted non-UInt16 core types return2.
 * No CUDA, resource acquisition, CRS, validity bitmap, receipt or handle
 * escapes. */
cugeo_raster_error_code cugeo_raster_example_copy_shift_host(
    const cugeo_raster_raster *source, const cugeo_raster_raster *scratch,
    const cugeo_raster_raster *destination, uint8_t *status,
    size_t status_capacity, cugeo_raster_error *error);
#ifdef __cplusplus
}
#endif
#endif
