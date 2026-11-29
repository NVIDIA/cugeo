// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUGEO_PROJ_CONVERGENCE_H
#define CUGEO_PROJ_CONVERGENCE_H
#include <cugeo/proj/proj.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Borrowed FP64 positive-stride longitude/latitude degrees and convergence
 * degrees. Counts match status; writable ranges are disjoint from all other
 * ranges. Nonfinite input: INVALID_INPUT; outside [-180,180] x [-80,84]:
 * OUT_OF_DOMAIN. PROJ-factor derivative/domain rejection is OUT_OF_DOMAIN.
 * Successful angles use PROJ's [-180,180] branch. The oracle converts each
 * degree ordinate as (ordinate * pi) / 180 before proj_factors; absolute
 * comparison preserves its signed angular branch.
 * Failed rows write NaN. No validity bitmap is inferred. */
typedef struct cugeo_proj_convergence_io {
  uint32_t abi_size;
  uint32_t reserved;
  cugeo_proj_buffer longitude;
  cugeo_proj_buffer latitude;
  cugeo_proj_buffer convergence;
  cugeo_proj_status_buffer status;
} cugeo_proj_convergence_io;
/* Explicit WGS84 UTM zone 1..60 and south=0/1. PROJ-factor tolerance 1e-7 deg. */
uint32_t cugeo_proj_utm_convergence_host(
  uint32_t zone, uint32_t south, const cugeo_proj_convergence_io *io,
  cugeo_proj_error *error);
/* Borrow one single fixed WGS84 UTM prepared stage; either projection direction
 * supplies its zone, hemisphere, context and resolved arithmetic. Unrelated or
 * composed plans return UNSUPPORTED before submission. Preparation preloads the
 * convergence kernel. Enqueue on a nondefault stream in the bound current
 * context, without allocation, file/network access, compilation, coordinate
 * transfer or synchronization. Keep prepared and all buffers ready/live through
 * caller-owned stream completion, including graph replay. Graph capture is
 * allowed. No CPU fallback; host builds return CUDA_UNAVAILABLE. */
uint32_t cugeo_proj_utm_convergence_enqueue(
  const cugeo_proj_prepared *prepared, const cugeo_proj_convergence_io *io,
  uintptr_t stream, cugeo_proj_error *error);

#ifdef __cplusplus
}
#endif
#endif
