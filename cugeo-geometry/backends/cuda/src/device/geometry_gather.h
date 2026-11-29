// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "../runtime/runtime.h"
#include "../io/wkb_states.h"
#include "../io/geometry_export.h"

// Owns: the private bridge for normalized and private WKB gather device passes.
// Does not own: descriptor, identity or span validation, allocation sizing
// or publication (providers/geometry_gather.cpp).


#include <stdint.h>

// cub::DeviceScan keeps its tile count in int at the CCCL floor; this 24-byte
// struct scan has at least 32 items per tile (as the WKB region scan).
#define CUGEO_GEOMETRY_CUDA_CPP_GATHER_SCAN_COUNT_LIMIT ((uint64_t)2147483647u * 32u)

// Threads per block of every gather pass.
constexpr unsigned cugeo_geometry_cuda_cpp_gather_block_threads = 256;

// Blocks of cugeo_geometry_cuda_cpp_gather_block_threads for n items in normalized gather
// launches: ceil(n / threads), at least 1 and at most 4096, for every n up to
// UINT64_MAX (the ceiling takes no n + threads - 1, which wraps).
constexpr unsigned cugeo_geometry_cuda_cpp_gather_blocks(uint64_t n) {
    const uint64_t blocks = n / cugeo_geometry_cuda_cpp_gather_block_threads +
                            (n % cugeo_geometry_cuda_cpp_gather_block_threads != 0);
    return static_cast<unsigned>(blocks < 1 ? 1 : blocks > 4096 ? 4096 : blocks);
}

// Per-row structure counts; after the exclusive scan, row i's output bases
// and, at index count, the totals.
struct cugeo_geometry_cuda_cpp_gather_counts {
    uint64_t parts, rings, vertices;
};

// Written by the row pass (and, for regions, empty_parts by the part pass),
// read back once. invalid_position is the earliest selection position whose
// source index or row is out of range (UINT64_MAX when none); family_mask and
// axes_mask are the families and dimensions of every output row as
// registration reports them (a CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW output row is an XY
// Polygon, a Point-layout row a Point of its dimension), but for the family of
// a NULL row of a Point-layout source, which is decided after the pass from
// present_families: the families of the output rows that are not NULL,
// whose dimensions are the low four bits of present_axes; a region gather's
// next four bits are those of the Points among them.
// null_points is nonzero when the output holds such a NULL row. empty_parts is
// the number of ringless parts of the output rows. non_point_position is the
// earliest position of a Point-layout output whose row is neither NULL nor a
// Point (UINT64_MAX when none). nonfinite_position is the earliest position
// of a region-layout output whose row is a NONEMPTY row of a Point-layout
// source with one NaN or an infinite X or Y (UINT64_MAX when none).
// The positions that start at UINT64_MAX lead and every field after them
// starts at zero, so a pass resets the record with two fills.
struct cugeo_geometry_cuda_cpp_gather_control {
    uint64_t invalid_position;
    uint64_t non_point_position;
    uint64_t nonfinite_position;
    uint32_t family_mask, axes_mask;
    uint32_t present_families, null_points;
    uint32_t present_axes, reserved;
    uint64_t empty_parts;
    uint64_t serialization_failure;
};

// One source geometry as the device passes read it: `points` when `point`
// (a Point-layout source), else `zones`. Source row IDs pass through that
// view's operand_rows map before reading metadata, offsets or coordinates.
// The region passes read a Point-layout
// row as the region row of its Point: family Point and its dimension, one part
// of one one-vertex sequence when NONEMPTY and X or Y is not NaN, else EMPTY
// with no part; a NULL row has no part, the XY dimension and the family the
// fill pass is given.
struct cugeo_geometry_cuda_cpp_gather_source {
    cugeo_geometry_cuda_rt_points points;
    cugeo_geometry_cuda_rt_zones zones;
    uint32_t point;
};

// Selection: row `rows[i]` of `sources[source_of ? source_of[i] : 0]`,
// CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW for a NULL output row. `sources` is device memory.
struct cugeo_geometry_cuda_cpp_gather_selection {
    const cugeo_geometry_cuda_cpp_gather_source* sources;
    uint32_t source_count;
    const uint64_t* rows;
    const uint32_t* source_of;
    uint64_t count;
};

extern "C" int cugeo_geometry_cuda_cpp_geometry_gather_ready();

// Points: one pass validates every row and writes coordinates, states and
// dimensions (NULL rows: state NULL, zero XY, XY dimension). A row of a
// region-layout source is read as a Point: its one vertex when NONEMPTY, zero
// coordinates when EMPTY; a row of another family is recorded in
// control->non_point_position.
extern "C" int cugeo_geometry_cuda_cpp_gather_points(
    cugeo_geometry_cuda_cpp_gather_selection selection, double* coordinates, uint8_t* states,
    uint8_t* dimensions, int32_t* row_srid, cugeo_geometry_cuda_cpp_gather_control* control, void* stream,
    uint64_t* launches);

// Regions, pass one: validates every row and writes counts[0..count]
// (counts[count] zero) for the scan.
extern "C" int cugeo_geometry_cuda_cpp_gather_region_counts(
    cugeo_geometry_cuda_cpp_gather_selection selection, cugeo_geometry_cuda_cpp_gather_counts* counts,
    cugeo_geometry_cuda_cpp_gather_control* control, void* stream, uint64_t* launches, uint64_t* unique_count);

// Scratch for the exclusive scan of count + 1 counts and the coordinate
// copy of count rows (the larger of the two; they run in sequence).
extern "C" int cugeo_geometry_cuda_cpp_gather_region_scratch(
    cugeo_geometry_cuda_cpp_gather_selection selection, uint64_t* bytes, void* stream);

extern "C" int cugeo_geometry_cuda_cpp_gather_region_scan(
    cugeo_geometry_cuda_cpp_gather_counts* counts, uint64_t count, void* scratch,
    uint64_t scratch_bytes, void* stream, uint64_t* primitive_calls);

// Regions, after the scan: adds the ringless parts of the output parts
// [0, bases[count].parts) to control->empty_parts, one thread per part.
// parts_bound >= bases[count].parts sizes the grid; zero launches nothing.
extern "C" int cugeo_geometry_cuda_cpp_gather_region_empty_parts(
    cugeo_geometry_cuda_cpp_gather_selection selection, const cugeo_geometry_cuda_cpp_gather_counts* bases,
    uint64_t parts_bound, cugeo_geometry_cuda_cpp_gather_control* control, void* stream,
    uint64_t* launches);

// Per-row output bytes of a region gather. source_families, when non-null,
// receives each row's GeometryColumn::source_families byte: the source's, or
// the row's own family where the source has none.
struct cugeo_geometry_cuda_cpp_gather_rows {
    uint8_t* states;
    uint8_t* families;
    uint8_t* dimensions;
    uint8_t* source_families = nullptr;
    int32_t* row_srid=nullptr;
};

// Regions, pass two (after the scan and a successful validation): row bytes,
// the rebased offsets and the coordinates of every selected row
// (CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW rows: state NULL, Polygon family, XY, no parts; NULL
// rows of a Point-layout source: family null_family, in [1, 6]).
extern "C" int cugeo_geometry_cuda_cpp_gather_region_fill(
    cugeo_geometry_cuda_cpp_gather_selection selection, const cugeo_geometry_cuda_cpp_gather_counts* bases,
    cugeo_geometry_cuda_cpp_gather_counts totals, cugeo_geometry_cuda_cpp_gather_rows rows, uint8_t null_family,
    uint64_t* row_parts, uint64_t* part_rings,
    uint64_t* ring_coordinates, double* coordinates, void* scratch,
    uint64_t scratch_bytes, void* stream, uint64_t* launches,
    uint64_t* primitive_calls, const cugeo_geometry_cuda_cpp_gather_counts* device_totals,
    uint32_t* fault);

struct cugeo_geometry_cuda_cpp_wkb_gather_selection {
    const cugeo_geometry_cuda_cpp_export_geometry* sources;
    uint32_t source_count;
    const uint64_t* rows;
    const uint32_t* source_of;
    uint64_t count;
    int32_t srid;
};
struct cugeo_geometry_cuda_cpp_wkb_gather_control {
    cugeo_geometry_cuda_cpp_gather_control selection;
    cugeo_geometry_cuda_cpp_wkb_validation facts;
};
struct cugeo_geometry_cuda_cpp_wkb_gather_counts { uint64_t bytes,exceptions,rings,vertices; };

// An associative saturating sum retains overflow evidence through CUB scans;
// 2^63 is the first nonrepresentable Int64 payload extent, never a valid base.
struct cugeo_geometry_cuda_cpp_wkb_gather_sum {
#if defined(__CUDACC__)
    __host__ __device__
#endif
    static uint64_t add(uint64_t a,uint64_t b) {
        constexpr uint64_t limit=uint64_t(1)<<63;
        return a>=limit || b>=limit-a ? limit : a+b;
    }
#if defined(__CUDACC__)
    __host__ __device__
#endif
    cugeo_geometry_cuda_cpp_wkb_gather_counts operator()(cugeo_geometry_cuda_cpp_wkb_gather_counts a,cugeo_geometry_cuda_cpp_wkb_gather_counts b) const {
        return {add(a.bytes,b.bytes),add(a.exceptions,b.exceptions),
                add(a.rings,b.rings),add(a.vertices,b.vertices)};
    }
};

extern "C" int cugeo_geometry_cuda_cpp_wkb_gather_scratch(cugeo_geometry_cuda_cpp_wkb_gather_selection selection,uint64_t* bytes,void* stream);
extern "C" int cugeo_geometry_cuda_cpp_wkb_gather_counts_scan(cugeo_geometry_cuda_cpp_wkb_gather_selection selection,
    cugeo_geometry_cuda_cpp_wkb_gather_counts* counts,cugeo_geometry_cuda_cpp_wkb_gather_control* control,
    void* scratch,uint64_t scratch_bytes,void* stream,uint64_t* launches,uint64_t* primitives);
// Writes selected WKB rows and, when nonnull, source_families[selection.count]
// with original family codes (zero for NULL rows).
extern "C" int cugeo_geometry_cuda_cpp_wkb_gather_fill(cugeo_geometry_cuda_cpp_wkb_gather_selection selection,
    const cugeo_geometry_cuda_cpp_wkb_gather_counts* bases,cugeo_geometry_cuda_cpp_wkb_view output,uint8_t* source_families,
    uint64_t* ring_bytes,uint64_t vertices,
    void* scratch,uint64_t scratch_bytes,void* stream,uint64_t* launches,uint64_t* primitives);
