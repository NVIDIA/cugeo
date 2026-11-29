// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUGEO_RASTER_EXPERIMENTAL_NPP_H
#define CUGEO_RASTER_EXPERIMENTAL_NPP_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Experimental comparison surface, not part of the stable cugeo-raster C ABI.
 * Accepts packed UInt16 C1/C3/C4 input without masks, nodata, status, or tile
 * origins. The return value is a raw NppStatus (zero is success). */
int cugeo_raster_npp_affine_u16(
    const uint16_t *source, size_t source_width, size_t source_height,
    size_t source_row_stride, uint16_t *destination,
    size_t destination_width, size_t destination_height,
    size_t destination_row_stride, size_t bands,
    const double destination_to_source[6], uint32_t interpolation,
    uintptr_t stream);

#ifdef __cplusplus
}
#endif
#endif
