// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUGEO_LOCAL_WARP_H
#define CUGEO_LOCAL_WARP_H
#include <stddef.h>
#include <stdint.h>

/* Private blocking API. Host descriptors and foreign allocations remain live
 * through return. Context must be the current primary context; stream must be
 * an explicit stream in it. No handle is safe for concurrent entry. All calls
 * drain submitted work on that stream before returning. Status: 0 success,
 * 2 invalid, 3 runtime, 4 resource limit, 6 busy, 7 unsupported meaning.
 * Open/grid return null on failure. Close nulls a consumed handle even on
 * cleanup error; a nonnull slot on failure remains owned. Failed execution
 * may modify outputs. All descriptor buffers are borrowed through return.
 */
typedef struct { uintptr_t pointer; size_t bytes; } CugeoLocalBuffer;
typedef struct {
    size_t size, width, height, source_width, source_height;
    const double *longitude, *latitude;
    size_t longitude_bytes, latitude_bytes;
    double offset[2], step[2];
    uint32_t epsg, center, has_nodata, device;
    double x_nodata;
} CugeoLocalGrid;
/* Successful preparation reports requested bytes: retained cells/index,
 * temporary device axes/scratch/discarded spatial nodes, host cells/axes and
 * actual H2D copies. Coordinate
 * downloads in the Python host route are reported separately by that adapter.
 * indexed is 0/1; stream_synchronizations counts explicit completion waits.
 * Allocator overhead and implicit allocation synchronization are excluded. */
typedef struct {
    size_t size;
    uint64_t device_bytes, temporary_device_bytes, host_cell_bytes, host_axis_bytes;
    uint64_t h2d_bytes, stream_synchronizations, indexed;
} CugeoLocalGridReceipt;
typedef struct {
    CugeoLocalBuffer pixels, status, validity;
} CugeoLocalPlane;
typedef struct {
    size_t size, source_width, source_height, width, height;
    CugeoLocalBuffer source;
    const char *jp2;
    size_t jp2_bytes;
    double transform[6];
    uint32_t epsg, modes, has_nodata, reserved;
    double nodata, fill;
    uintptr_t producer_event;
    CugeoLocalPlane output[2];
} CugeoLocalWarp;
/* Successful calls report map_reused as 0/1 and actual projected/inverted points.
 * Hits have zero projection/inverse times. inverse_counts describes geometry,
 * including on hits. workspace_bytes is retained requested coordinate workspace;
 * retained_map_bytes is its logical coordinate/status/counter subset.
 * Foreign storage, decoded source planes, allocator overhead, grid cells and
 * outputs are excluded. */
typedef struct {
    size_t size;
    double preparation_seconds, processing_seconds, device_seconds[4], decode_seconds;
    uint64_t inverse_counts[7];
    uint64_t map_reused, projection_points, inverse_points;
    uint64_t workspace_bytes, retained_map_bytes;
} CugeoLocalReceipt;

int cugeo_local_warp_open(uintptr_t context, uintptr_t stream,
    const char *inverse, size_t inverse_bytes, const char *helpers,
    size_t helper_bytes, void **owner, char *error, size_t error_bytes);
int cugeo_local_warp_grid(void *owner, const CugeoLocalGrid *grid,
    void **prepared, CugeoLocalGridReceipt *receipt, char *error, size_t error_bytes);
int cugeo_local_warp_run(void *owner, void *grid, const CugeoLocalWarp *request,
    CugeoLocalReceipt *receipt, char *error, size_t error_bytes);
int cugeo_local_warp_grid_close(void **grid, char *error, size_t error_bytes);
int cugeo_local_warp_close(void **owner, char *error, size_t error_bytes);
#endif
