// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Status: 0 success, 1 invalid input, 2 unsupported, 3 resource limit, 4 CUDA.
 * Host pointers are copied before return. Context and stream must be current,
 * nonzero and non-default. Output allocations remain borrowed until completion.
 */
typedef struct {
  const double *raw, *geoid;
  const int64_t *rows, *cols;
  const double *wr, *wc;
  int64_t size, geoid_height, geoid_width;
  int32_t west, south;
} CugeoTerrainTile;
int cugeo_terrain_build(uintptr_t context, uintptr_t stream,
                        const CugeoTerrainTile *tiles, size_t count,
                        void **atlas, char *error, size_t error_size);
int cugeo_terrain_compute(void *atlas, uintptr_t stream, const double *rows,
                          size_t row_count, const double *raw, size_t raw_count,
                          const double *pixels, size_t columns,
                          size_t max_samples, uint64_t output,
                          uint64_t unresolved, void **execution, char *error,
                          size_t error_size);
/* Query sets ready to 0 for incomplete work. Close drains owned work and
 * remains retryable after failure; success destroys the handle. No device-wide
 * waits.
 */
int cugeo_terrain_query(void *execution, int *ready, char *error,
                        size_t error_size);
int cugeo_terrain_wait(void *execution, char *error, size_t error_size);
int cugeo_terrain_execution_close(void *execution, char *error,
                                  size_t error_size);
int cugeo_terrain_close(void *atlas, char *error, size_t error_size);
#ifdef __cplusplus
}
#endif

#ifdef __cplusplus
extern "C" {
#endif
/* Explicit persistent tile admission. Capacity/live/high-water count charged
 * device extents, including outstanding leases after retention is cleared.
 * Atlas bytes returns own device extent and pinned staging payload, excluding
 * leased tiles. Budget close preserves all charges held by tiles/executions.
 */
int cugeo_terrain_budget_create(uintptr_t context, size_t capacity, void **output,
                               char *error, size_t error_size);
int cugeo_terrain_budget_close(void *owner, char *error, size_t error_size);
int cugeo_terrain_budget_info(void *owner, size_t output[3], char *error, size_t error_size);
int cugeo_terrain_atlas_bytes(void *atlas, size_t output[2], char *error, size_t error_size);
/* Read-only host query: direct C++ shared owners beyond the immutable tile handle.
 * Execution ownership keeps its atlas/tile lease live. No CUDA context or waits.
 * Caller serializes handle acquisition/release with its publication lock.
 */
int cugeo_terrain_tile_leases(void *tile, size_t *output, char *error, size_t error_size);
int cugeo_terrain_build_retained(void *budget, uintptr_t context, uintptr_t stream,
    const CugeoTerrainTile *tiles, size_t count, void **output, char *error, size_t error_size);
/* Every input is a single contiguous immutable tile from this library/context.
 * Assembly queues producer waits and leases tiles through the last execution.
 */
int cugeo_terrain_assemble(uintptr_t context, uintptr_t stream, void *const *tiles,
    size_t count, void **output, char *error, size_t error_size);
#ifdef __cplusplus
}
#endif
