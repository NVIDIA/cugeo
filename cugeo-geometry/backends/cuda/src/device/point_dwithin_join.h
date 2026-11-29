// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "../runtime/runtime.h"

// Owns: the device side of the keyless Point x Point ST_DWithin join
// (contracts/point-dwithin-join.md): the cell grid over one Point window
// (cell keys, CUB radix sort, sorted rows and coordinates) and the probe
// passes (per-probe exact match counts, CUB exclusive scan, page fit,
// emission, and the single-probe partial emission that splits a probe whose
// matches exceed a page).
// Does not own: radius/CRS admission, allocation, cursor continuation or
// result publication (providers/point_dwithin_join.cpp).


#include <stdint.h>

enum {
    CUGEO_GEOMETRY_CUDA_POINT_GRID_MODE_NONE = 0,
    CUGEO_GEOMETRY_CUDA_POINT_GRID_MODE_CELLS = 1,
    CUGEO_GEOMETRY_CUDA_POINT_GRID_MODE_ALL = 2,
};

// Facts of one Point window: the largest finite |x| or |y| of a nonempty
// Point (as binary64 bits; nonnegative doubles order as their bits), the
// non-NULL, nonempty and nonempty finite Point counts, and the non-NULL
// SRID bounds encoded as uint32(label) ^ 0x80000000.
struct cugeo_geometry_cuda_point_grid_scan {
    uint64_t span_bits;
    uint64_t nonnull;
    uint64_t nonempty;
    uint64_t finite;
    uint32_t srid_min_key, srid_max_key;
};

// The immutable grid: `active` Points sorted by cell key, with their
// original rows and X/Y coordinates (xy[2j], xy[2j+1]).
struct cugeo_geometry_cuda_point_grid_view {
    const uint64_t* keys;
    const uint64_t* rows;
    const double* xy;
    uint64_t active;
    double cell;
    double radius;
    uint32_t mode;
    uint32_t reserved;
};

// Probe-pass control words, downloaded once per pass.
struct cugeo_geometry_cuda_point_dwithin_control {
    uint64_t fit;           // whole probes of the tile that fit the room
    uint64_t fit_pairs;     // their pairs
    uint64_t candidates;    // exact evaluations
    uint64_t partial_pairs; // pairs the partial emission wrote
    uint64_t partial_next;  // candidate position after the last one written
    uint64_t partial_total; // the probe's candidate count
};

extern "C" int cugeo_geometry_cuda_cpp_point_dwithin_ready();
// With coordinates=false, reads only authoritative states (no coordinates).
extern "C" int cugeo_geometry_cuda_cpp_point_grid_scan(const cugeo_geometry_cuda_rt_points *points, uint64_t first_row,
                                         uint64_t row_count, bool coordinates, cugeo_geometry_cuda_point_grid_scan *out,
                                         void *stream);
// Bytes of sort scratch for a window of `row_count` Points.
extern "C" int cugeo_geometry_cuda_cpp_point_grid_sort_bytes(uint64_t row_count, uint64_t* bytes);
// Sorts the window's candidate Points by cell and writes the first
// `active` (exactly the candidate count of `mode`) to keys/rows/xy.
extern "C" int cugeo_geometry_cuda_cpp_point_grid_build(const cugeo_geometry_cuda_rt_points* points, uint64_t first_row,
                                          uint64_t row_count, uint32_t mode, double cell,
                                          uint64_t active, void* scratch,
                                          uint64_t scratch_bytes, uint64_t* keys,
                                          uint64_t* rows, double* xy, void* stream);
// Bytes of probe-pass scratch for tiles of up to `tile_rows` probes.
extern "C" int cugeo_geometry_cuda_cpp_point_dwithin_scratch_bytes(uint64_t tile_rows, uint64_t* bytes);
// Counts the exact matches of probes [first_row, first_row+row_count) (the
// first from candidate position `skip`), scans them and writes the largest
// fitting prefix for `room` pairs to control->fit / fit_pairs.
extern "C" int cugeo_geometry_cuda_cpp_point_dwithin_count(const cugeo_geometry_cuda_point_grid_view* grid,
                                             const cugeo_geometry_cuda_rt_points* probe, uint64_t first_row,
                                             uint64_t row_count, uint64_t skip, uint64_t room,
                                             void* scratch, uint64_t scratch_bytes,
                                             cugeo_geometry_cuda_point_dwithin_control* control,
                                             void* stream);
// Emits the pairs of the first `row_count` probes of the last count pass
// (same first_row/skip) to grid_out/probe_out.
extern "C" int cugeo_geometry_cuda_cpp_point_dwithin_emit(const cugeo_geometry_cuda_point_grid_view* grid,
                                            const cugeo_geometry_cuda_rt_points* probe, uint64_t first_row,
                                            uint64_t row_count, uint64_t skip,
                                            const void* scratch, uint64_t* grid_out,
                                            uint64_t* probe_out, void* stream);
// Emits up to `room` pairs of probe `row` from candidate position `skip`.
extern "C" int cugeo_geometry_cuda_cpp_point_dwithin_emit_partial(const cugeo_geometry_cuda_point_grid_view* grid,
                                                    const cugeo_geometry_cuda_rt_points* probe, uint64_t row,
                                                    uint64_t skip, uint64_t room,
                                                    uint64_t* grid_out, uint64_t* probe_out,
                                                    cugeo_geometry_cuda_point_dwithin_control* control,
                                                    void* stream);
