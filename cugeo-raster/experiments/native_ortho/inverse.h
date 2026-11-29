// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUGEO_LOCAL_ORTHO_INVERSE_H
#define CUGEO_LOCAL_ORTHO_INVERSE_H

#include <stddef.h>
#include <stdint.h>
#include "warp.h"

#ifdef __cplusplus
extern "C" {
#endif

enum cugeo_local_inverse_status {
  CUGEO_LOCAL_INVERSE_UNIQUE = 0,
  CUGEO_LOCAL_INVERSE_OUTSIDE = 1,
  CUGEO_LOCAL_INVERSE_COORDINATE_FAILURE = 3,
  CUGEO_LOCAL_INVERSE_AMBIGUOUS = 4,
  CUGEO_LOCAL_INVERSE_UNRESOLVED = 5
};

enum cugeo_local_inverse_cell_kind {
  CUGEO_LOCAL_CELL_FINITE = 0,
  CUGEO_LOCAL_CELL_EMPTY = 1,
  CUGEO_LOCAL_CELL_HOLE = 2,
  CUGEO_LOCAL_CELL_UNRESOLVED = 3
};

/* All coordinates are binary64. Nodes are P00,P10,P01,P11 in the literal
 * geolocation CRS and units. Parameter/world bounds are closed outward bounds
 * matching the admitted Cells/Bounds contract. Source coordinates
 * are offset + step*(index + center + parameter), in pixel-corner units.
 * center is 0 or 1 (representing 0 or 0.5). Indices identify the original lattice;
 * extents are physical source width/height, without integer narrowing.
 * Empty and hole cells require no readable node/bound values. Unresolved cells
 * conservatively prevent a unique/absent answer unless ambiguity is established.
 */
typedef struct cugeo_local_inverse_cell {
  double nodes[4][2];
  double parameter_lo[2];
  double parameter_hi[2];
  double world_lo[2];
  double world_hi[2];
  double source_offset[2];
  double source_step[2];
  uint64_t index[2];
  uint64_t source_extent[2];
  uint32_t center;
  uint32_t kind;
} cugeo_local_inverse_cell;

typedef struct cugeo_local_inverse_grid cugeo_local_inverse_grid;

enum cugeo_local_inverse_strategy {
  CUGEO_LOCAL_INVERSE_AUTO = 0,
  CUGEO_LOCAL_INVERSE_SCAN = 1
};

/* Snapshots host cells and prepares immutable device cells and a conservative
 * candidate index in the current context on an explicit nondefault stream.
 * AUTO uses an ordered full scan if optional index storage cannot be allocated;
 * SCAN requests that strategy directly. No supported cell count is refused.
 * Preparation completes its stream before returning, including partial failure.
 * out is cleared on failure. Returns a CUDA runtime error code. Serial access
 * and the creating context/stream are required for execution and release.
 */
int cugeo_local_ortho_inverse_prepare(const cugeo_local_inverse_cell* cells,
                                    size_t cell_count, uint32_t strategy,
                                    void* stream, cugeo_local_inverse_grid** out);

typedef struct {
  double lo, hi;
  uint32_t kind, padding;
} CugeoLocalInverseAxis;

/* Device-lattice preparation with the same cell and inverse semantics. Coordinates
 * are contiguous Float64 device arrays in the creating context; grid.device=1.
 * axes is a borrowed host array of width-1 X spans followed by height-1 Y spans,
 * produced by the shared exact clipping authority (kind 0 finite, 1 empty,
 * 3 unresolved). Copies these O(width+height) spans, builds cells and an ordered
 * bounding hierarchy on stream, and completes it before returning or failure.
 * No coordinate download or cell upload. Inputs live through this blocking call.
 * Optional hierarchy allocation failure selects a full device scan. out is
 * cleared on failure; returns a CUDA runtime error code, as host preparation.
 */
int cugeo_local_ortho_inverse_prepare_device(const CugeoLocalGrid* grid,
    const CugeoLocalInverseAxis* axes, void* stream, cugeo_local_inverse_grid** out);

/* Completes the creating stream and releases the snapshot and index. A null
 * handle is a no-op. On failure the handle remains owned by the caller.
 */
int cugeo_local_ortho_inverse_release(cugeo_local_inverse_grid** grid);

/* Reports retained device storage (including cells), index use, temporary device
 * payload allocated during preparation, and explicit preparation stream waits.
 * Temporary payload includes axes, spatial/selection scratch and discarded index
 * storage, excludes allocator overhead, and is not measured peak memory.
 * Outputs are host pointers. This does not submit work or synchronize.
 */
int cugeo_local_ortho_inverse_info(const cugeo_local_inverse_grid* grid,
                                 size_t* device_bytes, uint32_t* indexed,
                                 size_t* temporary_device_bytes,
                                 size_t* stream_synchronizations);

/* Device arrays are caller-owned and live until completion on stream. x/y hold
 * query coordinates on entry and pixel-corner source coordinates on UNIQUE exit;
 * other exits write NaNs. status contains projection status on entry (zero is
 * success) and inverse status on exit. No query or map host transfers occur.
 * x and y must be disjoint; their in-place transformation is supported. grid
 * retains immutable cells and index until release after all uses complete.
 * stream is an explicit non-null cudaStream_t, passed as void* for C consumers.
 * Zero queries are a successful no-op. The return is a CUDA runtime error code
 * for validation/submission only; asynchronous errors belong to caller completion.
 * No allocation, hidden stream, CPU inverse, or synchronization is performed.
 * UNIQUE establishes the local numerical solver's classification, not the
 * production CPU implementation's exact algebraic certificate.
 */
int cugeo_local_ortho_inverse(const cugeo_local_inverse_grid* grid,
                            double* x, double* y,
                            uint8_t* status, size_t query_count, void* stream);

#ifdef __cplusplus
}
#endif
#endif
