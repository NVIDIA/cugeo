// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <stdint.h>
#include "wkb_states.h"

/* Private CUDA bridge for geometry export (WKB, WKT, native GeoArrow, per-row
 * bbox) from the provider's normalized layout: four binary64 slots per vertex
 * (x, y, z, m), uint64 row_parts/part_rings/ring_coordinates offsets, one
 * state, dimension and (regions) WKB family code per row. Every pointer is
 * device-resident in the current context and every operation is submitted to
 * stream. Every export covers rows [first, first+count) of the geometry.
 *
 * The protocol is plan, one readback, write:
 *   1. cugeo_geometry_cuda_cpp_export_plan_rows writes the range plan and, for WKB, count+1 row
 *      byte sizes (sizes[count] = 0); cugeo_geometry_cuda_cpp_export_scan turns the sizes
 *      into exclusive offsets in place. The plan block immediately follows
 *      sizes[count], so one read returns the payload total and the plan.
 *   2. The provider sizes and allocates the output from the plan.
 *   3. The write entry points fill the output.
 * A stream-ordered WKB export reads nothing back: it allocates for a bound
 * the provider computes from the geometry's counts, and the WKB write's row
 * pass publishes its outcome (cugeo_geometry_cuda_cpp_export_publication) and decides on
 * the device whether the writes run. The write entry points read the range's
 * extent from the device plan and size their grids from host bounds. */
enum {
    CUGEO_GEOMETRY_CUDA_CPP_EXPORT_WKB = 1,
    CUGEO_GEOMETRY_CUDA_CPP_EXPORT_GEOARROW = 2,
    CUGEO_GEOMETRY_CUDA_CPP_EXPORT_BBOX = 3,
    CUGEO_GEOMETRY_CUDA_CPP_EXPORT_ORDER_KEY = 4, /* binary like WKB (geometry_order_key.cuh) */
    CUGEO_GEOMETRY_CUDA_CPP_EXPORT_WKT = 5        /* text (geometry_wkt.cuh, geometry_wkt.cu) */
};

/* Failure codes. The failure slot holds the complement of (row << 8 | code)
 * combined with atomicMax, so zero means none and the lowest row wins. */
enum {
    CUGEO_GEOMETRY_CUDA_CPP_EXPORT_WKB_COUNT = 1, /* a WKB count exceeds UINT32_MAX */
    CUGEO_GEOMETRY_CUDA_CPP_EXPORT_FAMILY = 2,    /* a row's family or dimension code is invalid */
    CUGEO_GEOMETRY_CUDA_CPP_EXPORT_INT32_PAYLOAD = 3, /* the payload exceeds Int32 offsets (row 0) */
    CUGEO_GEOMETRY_CUDA_CPP_EXPORT_PAYLOAD_BOUND = 4, /* the payload exceeds its allocation (row 0) */
    CUGEO_GEOMETRY_CUDA_CPP_EXPORT_CAPACITY = 5 /* private certified output exceeds its size domain */
};
/* A stream failure word carries an export code as code + this base, so it is
 * told apart from the GeoArrow import's codes (io/geoarrow_import.h). */
#define CUGEO_GEOMETRY_CUDA_CPP_EXPORT_FAILURE_BASE 16u

typedef struct {
    uint32_t kind;       /* CUGEO_GEOMETRY_CUDA_POINT, CUGEO_GEOMETRY_CUDA_REGION, or CUGEO_GEOMETRY_CUDA_WKB */
    uint32_t reserved;
    cugeo_geometry_cuda_cpp_wkb_view wkb; /* private completed storage when kind is CUGEO_GEOMETRY_CUDA_WKB */
    uint64_t rows;       /* rows of the whole geometry */
    uint64_t empty_parts; /* ringless parts of the whole geometry (cugeo_geometry_cuda_geometry_info) */
    const double* coordinates;
    const uint8_t* states;
    const uint8_t* dimensions;
    const uint8_t* families;          /* regions only */
    const uint64_t* row_parts;        /* regions only: rows+1 */
    const uint64_t* part_rings;       /* regions only: parts+1 */
    const uint64_t* ring_coordinates; /* regions only: rings+1 */
    const uint8_t* source_families;   /* optional original Intersects families: rows */
    const int32_t* row_srid;          /* natural source labels, null for uniform */
    int32_t srid;
} cugeo_geometry_cuda_cpp_export_geometry;

typedef struct {
    uint64_t null_count, empty_count;
    /* Normalized extent of the range: [begin, end) parts, rings and vertices
     * (for Points, vertices are the range rows). */
    uint64_t parts_begin, parts_end, rings_begin, rings_end, vertices_begin, vertices_end;
    uint64_t failure; /* complemented packed failure, 0 = none */
    uint32_t type_mask, reserved;
} cugeo_geometry_cuda_cpp_export_plan;

typedef struct { double xmin, ymin, xmax, ymax; } cugeo_geometry_cuda_cpp_export_box;

/* WKB options. */
typedef struct {
    uint32_t ewkb;
    int32_t srid;         /* EWKB root SRID; 0 omits it */
    uint32_t offset_width; /* 4 or 8 */
    uint32_t big_endian;   /* XDR: byte order 0 and big-endian words */
    const int32_t* effective_srids; /* local export-row labels, null for uniform srid */
} cugeo_geometry_cuda_cpp_export_wkb;

/* WKT options. */
typedef struct {
    uint32_t extended;     /* ST_AsEWKT's extended WKT instead of ST_AsText's ISO WKT */
    int32_t srid;          /* the extended prefix's SRID; 0 omits it */
    uint32_t places;       /* at most this many digits after an ordinate's point */
    uint32_t offset_width; /* 4 or 8 */
} cugeo_geometry_cuda_cpp_export_wkt;

/* Plan pass. sizes is null unless encoding is WKB, ORDER_KEY or WKT, when it
 * receives count+1 u64 row sizes (for WKT, each row's text without its
 * vertex text, which cugeo_geometry_cuda_cpp_export_wkt_size adds). plan must directly
 * follow sizes[count] then (the caller lays it out). wkt and
 * ring_dimensions are null unless encoding is WKT; then ring_dimensions
 * receives the dimension of every sequence of the range's region rows, at
 * its index less the range's first sequence. */
extern "C" int cugeo_geometry_cuda_cpp_export_plan_rows(
    const cugeo_geometry_cuda_cpp_export_geometry* geometry, uint64_t first, uint64_t count,
    uint32_t encoding, const cugeo_geometry_cuda_cpp_export_wkb* wkb, const cugeo_geometry_cuda_cpp_export_wkt* wkt,
    uint64_t* sizes, uint8_t* ring_dimensions, cugeo_geometry_cuda_cpp_export_plan* plan, void* stream,
    uint64_t* launches);
extern "C" int cugeo_geometry_cuda_cpp_export_scan_scratch(uint64_t count, uint64_t* bytes, void* stream);
/* In-place exclusive CUB sum over count u64 items. */
extern "C" int cugeo_geometry_cuda_cpp_export_scan(uint64_t* values, uint64_t count, void* scratch,
                                     uint64_t scratch_bytes, void* stream,
                                     uint64_t* primitive_calls);

/* The bytes of a validity bitmap of count rows: whole 64-byte blocks, as
 * libcudf allocates a bitmask (cudf::bitmask_allocation_size_bytes) and
 * reads it, padding included. */
static inline uint64_t cugeo_geometry_cuda_cpp_export_validity_bytes(uint64_t count) { return (count + 511) / 512 * 64; }

/* Top-level validity: count bits (LSB first) of state != NULL (state ==
 * NONEMPTY with nonempty_only), and zero bits after them, written as 32-bit
 * words through cugeo_geometry_cuda_cpp_export_validity_bytes(count) bytes. */
extern "C" int cugeo_geometry_cuda_cpp_export_validity(
    const cugeo_geometry_cuda_cpp_export_geometry* geometry, uint64_t first, uint64_t count,
    uint32_t nonempty_only, uint32_t* bitmap, void* stream, uint64_t* launches);

/* The outcome of a stream-ordered WKB write: failure, the word its passes
 * read as abort, and outcome[CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_*]. failure is *gate when
 * gate (a pending geometry's import failure word) is nonzero, else the plan's
 * failure, else CUGEO_GEOMETRY_CUDA_CPP_EXPORT_PAYLOAD_BOUND when sizes[count] exceeds
 * capacity, else CUGEO_GEOMETRY_CUDA_CPP_EXPORT_INT32_PAYLOAD when the offsets are 4 bytes
 * and sizes[count] exceeds INT32_MAX, else 0; export codes are offset by
 * CUGEO_GEOMETRY_CUDA_CPP_EXPORT_FAILURE_BASE. */
typedef struct {
    uint64_t capacity;
    const uint64_t* gate; /* may be null */
    uint64_t* failure;
    uint64_t* outcome;    /* CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_WORDS words */
} cugeo_geometry_cuda_cpp_export_publication;

/* WKB write. plan is the device plan. offsets receives count+1 offsets of
 * wkb->offset_width bytes from the scanned sizes. ring_bytes (rings_end -
 * rings_begin elements, may be null when that is zero or for Points) is
 * scratch. vertex_bound >= vertices_end - vertices_begin sizes the vertex
 * pass's grid. When publication is not null, the row pass writes it from
 * the scanned sizes and the plan before any output, and neither pass writes
 * when its failure is nonzero. A ringless part is written as a Point of quiet-NaN ordinates, a
 * LineString of count 0 or a Polygon of 0 rings, except that ISO WKB writes
 * an EMPTY Multi row with no member; the plan sizes rows the same way. Both
 * passes take this path only when geometry->empty_parts is nonzero. */
extern "C" int cugeo_geometry_cuda_cpp_export_wkb_write(
    const cugeo_geometry_cuda_cpp_export_geometry* geometry, uint64_t first, uint64_t count,
    const cugeo_geometry_cuda_cpp_export_wkb* wkb, const cugeo_geometry_cuda_cpp_export_plan* plan, uint64_t vertex_bound,
    const uint64_t* sizes, void* offsets, uint8_t* payload, uint64_t* ring_bytes,
    const cugeo_geometry_cuda_cpp_export_publication* publication, void* stream, uint64_t* launches);

/* The NONEMPTY Points whose XY are both NaN in the WKB write of the same
 * range and options, the facts a cugeo_geometry_cuda_cpp_wkb_view carries as nan_points.
 * With claims null, counts receives count+1 entries: row i's number of such
 * Points, then 0, for cugeo_geometry_cuda_cpp_export_scan. With claims, counts is that
 * scan, sizes the WKB write's scanned sizes, and claims receives each such
 * Point's payload offset, sorted. */
extern "C" int cugeo_geometry_cuda_cpp_export_nan_points(
    const cugeo_geometry_cuda_cpp_export_geometry* geometry, uint64_t first, uint64_t count,
    const cugeo_geometry_cuda_cpp_export_wkb* wkb, const uint64_t* sizes, uint64_t* counts, uint64_t* claims,
    void* stream, uint64_t* launches);

/* The vertex pass of a WKB or ORDER_KEY write over the device plan's range:
 * each region vertex's ordinates at its ring's destination in ring_bytes
 * ((byte position << 2) | dimension, written by the row pass), big-endian
 * when big_endian is nonzero. No-op for Points; vertex_bound as for
 * cugeo_geometry_cuda_cpp_export_wkb_write. When abort is not null and *abort is nonzero
 * nothing is written. */
extern "C" int cugeo_geometry_cuda_cpp_export_ring_vertices(
    const cugeo_geometry_cuda_cpp_export_geometry* geometry, const cugeo_geometry_cuda_cpp_export_plan* plan,
    uint64_t vertex_bound, const uint64_t* ring_bytes, uint8_t* payload, const uint64_t* abort,
    uint32_t big_endian, void* stream, uint64_t* launches);
extern "C" int cugeo_geometry_cuda_cpp_export_order_key_write(
    const cugeo_geometry_cuda_cpp_export_geometry* geometry, uint64_t first, uint64_t count, int32_t srid,
    uint32_t offset_width, const cugeo_geometry_cuda_cpp_export_plan* plan, uint64_t vertex_bound,
    const uint64_t* sizes, void* offsets, uint8_t* payload, uint64_t* ring_bytes, void* stream,
    uint64_t* launches);
// Record-backed text uses one sequence descriptor per coordinate span. Row
// prefixes partition the nesting stack and span slots; capacity is the
// completed storage's field inventory. Vertex prefixes and destinations let
// the same parallel number writer serve packed records and normalized rows.
struct cugeo_geometry_cuda_cpp_export_wkt_span { uint64_t source; uint32_t dimension,order; };
struct cugeo_geometry_cuda_cpp_export_wkt_frame { uint32_t remaining,family,first; };
struct cugeo_geometry_cuda_cpp_export_wkt_records {
    uint64_t capacity;
    uint64_t *row_fields,*row_spans,*vertices,*positions;
    cugeo_geometry_cuda_cpp_export_wkt_frame* frames;
    cugeo_geometry_cuda_cpp_export_wkt_span* spans;
};

/* WKT sizes, before the scan of sizes. Normalized storage follows the plan
 * pass. WKB storage instead fills the zero-initialized plan here; records
 * partitions its nesting stack and coordinate spans on the device. Its
 * row_fields/row_spans have count+1 entries, vertices capacity+1, and frames,
 * spans and positions capacity entries. capacity is the storage's fields
 * inventory. No fixed nesting limit is imposed. records is null for a
 * normalized layout. vertex_text
 * (vertex_bound+1 u64, vertex_bound at least the range's vertices: count
 * for a Point layout) receives each vertex's text bytes (its ordinates and,
 * before the next vertex of its sequence, a comma), zero past the range, and
 * is scanned in place (scan scratch as for cugeo_geometry_cuda_cpp_export_scan over
 * vertex_bound+1 items); then each present row's vertex text is added to
 * sizes[row - first]. plan is the device plan and ring_dimensions the plan
 * pass's. */
extern "C" int cugeo_geometry_cuda_cpp_export_wkt_size(
    const cugeo_geometry_cuda_cpp_export_geometry* geometry, uint64_t first, uint64_t count,
    const cugeo_geometry_cuda_cpp_export_wkt* wkt, cugeo_geometry_cuda_cpp_export_plan* plan, uint64_t vertex_bound,
    const uint8_t* ring_dimensions, uint64_t* vertex_text, uint64_t* sizes,
    const cugeo_geometry_cuda_cpp_export_wkt_records* records, void* scan_scratch,
    uint64_t scan_bytes, void* stream, uint64_t* launches, uint64_t* primitive_calls);
/* WKT write from the scanned sizes and vertex_text of
 * cugeo_geometry_cuda_cpp_export_wkt_size: offsets (offset_width bytes, count+1) and each
 * row's text, its region sequences' vertex text by a vertex pass that reads
 * the destinations the row pass writes to ring_positions (rings_end -
 * rings_begin u64; may be null for a Point layout or when that is zero).
 * WKB storage reuses records from the size pass; the row pass writes its
 * span positions instead. The source and prefixes remain immutable. */
extern "C" int cugeo_geometry_cuda_cpp_export_wkt_write(
    const cugeo_geometry_cuda_cpp_export_geometry* geometry, uint64_t first, uint64_t count,
    const cugeo_geometry_cuda_cpp_export_wkt* wkt, const cugeo_geometry_cuda_cpp_export_plan* plan, uint64_t vertex_bound,
    const uint64_t* sizes, const uint64_t* vertex_text, const uint8_t* ring_dimensions, void* offsets,
    uint8_t* payload, uint64_t* ring_positions, const cugeo_geometry_cuda_cpp_export_wkt_records* records,
    void* stream, uint64_t* launches);
/* GeoArrow write of one list level: out[i] = chain(start + i) - base for
 * i in [0, n], where chain applies arrays[0..chain_length) in turn to the
 * index (chain_length 0 is the index itself). width is 4 or 8. */
extern "C" int cugeo_geometry_cuda_cpp_export_offsets(
    const uint64_t* const* arrays, uint32_t chain_length, uint64_t start, uint64_t n,
    uint64_t base, void* out, uint32_t width, void* stream, uint64_t* launches);
/* GeoArrow coordinates of a list type: ordinate k of vertex v is written to
 * ordinates[k][v - begin] from slot slots[k], for v in [begin, end). */
extern "C" int cugeo_geometry_cuda_cpp_export_coordinates(
    const cugeo_geometry_cuda_cpp_export_geometry* geometry, uint64_t begin, uint64_t end,
    uint32_t ordinates, const uint32_t* slots, double* const* out, void* stream,
    uint64_t* launches);
/* GeoArrow MultiPoint coordinates, one per part of the region layout:
 * ordinate k of part p is written to out[k][p - begin], for p in
 * [begin, end), from slot slots[k] of the part's vertex, or as quiet NaN for
 * a ringless part (an EMPTY member). */
extern "C" int cugeo_geometry_cuda_cpp_export_part_points(
    const cugeo_geometry_cuda_cpp_export_geometry* geometry, uint64_t begin, uint64_t end,
    uint32_t ordinates, const uint32_t* slots, double* const* out, void* stream,
    uint64_t* launches);
/* GeoArrow Point coordinates, one per row of [first, first+count) of either
 * kind: ordinate k of row first+i is written to out[k][i] from slot slots[k]
 * of the row's vertex (in the region layout, the first vertex of its first
 * ring, every row in the range being a Point). An EMPTY row (no ring in the
 * region layout) writes NaN, a NULL row +0. */
extern "C" int cugeo_geometry_cuda_cpp_export_point_rows(
    const cugeo_geometry_cuda_cpp_export_geometry* geometry, uint64_t first, uint64_t count,
    uint32_t ordinates, const uint32_t* slots, double* const* out, void* stream,
    uint64_t* launches);

/* Per-row bbox. boxes (count elements) is scratch; for regions it is filled by
 * a CUB segmented reduction over each row's vertices. The children receive
 * the boxes, +0 under NULL/EMPTY rows, and total the reduction of every box
 * (the identity box +inf/-inf when none is nonempty). */
extern "C" int cugeo_geometry_cuda_cpp_export_bbox_scratch(uint64_t count, uint64_t* segmented_bytes,
                                             uint64_t* reduce_bytes, void* stream);
extern "C" int cugeo_geometry_cuda_cpp_export_bbox(
    const cugeo_geometry_cuda_cpp_export_geometry* geometry, uint64_t first, uint64_t count,
    cugeo_geometry_cuda_cpp_export_box* boxes, double* xmin, double* ymin, double* xmax, double* ymax,
    cugeo_geometry_cuda_cpp_export_box* total, void* segmented_scratch, uint64_t segmented_bytes,
    void* reduce_scratch, uint64_t reduce_bytes, void* stream, uint64_t* launches,
    uint64_t* primitive_calls);

#ifdef __CUDACC__
#include "cugeo/geometry/cuda/api.h"
#include <cuda_runtime.h>
namespace cugeo_geometry_cuda_export_wkb {
__device__ __forceinline__ uint32_t type_word(uint32_t family, unsigned dimension,
                                              const cugeo_geometry_cuda_cpp_export_wkb& wkb, bool root) {
    const bool z = dimension == CUGEO_GEOMETRY_CUDA_XYZ || dimension == CUGEO_GEOMETRY_CUDA_XYZM;
    const bool m = dimension == CUGEO_GEOMETRY_CUDA_XYM || dimension == CUGEO_GEOMETRY_CUDA_XYZM;
    if (!wkb.ewkb) return family + (z ? 1000u : 0u) + (m ? 2000u : 0u);
    return family | (z ? 0x80000000u : 0u) | (m ? 0x40000000u : 0u) |
           (root && wkb.srid ? 0x20000000u : 0u);
}
__device__ __forceinline__ uint64_t header_bytes(const cugeo_geometry_cuda_cpp_export_wkb& wkb, bool root) {
    return 5 + (root && wkb.ewkb && wkb.srid ? 4 : 0);
}
// WKB is byte-packed. The device is little-endian, so NDR words are copied
// as they are and XDR words byte-reversed.
__device__ __forceinline__ void put_u32(uint8_t* out, uint64_t& pos, uint32_t value, bool big_endian = false) {
    if (big_endian) value = __byte_perm(value, 0, 0x0123);
    memcpy(out + pos, &value, 4); pos += 4;
}
__device__ __forceinline__ void put_f64(uint8_t* out, uint64_t& pos, double value, bool big_endian = false) {
    auto bits = static_cast<unsigned long long>(__double_as_longlong(value));
    if (big_endian) {
        const auto low = static_cast<uint32_t>(bits), high = static_cast<uint32_t>(bits >> 32);
        bits = (static_cast<unsigned long long>(__byte_perm(low, 0, 0x0123)) << 32) | __byte_perm(high, 0, 0x0123);
    }
    memcpy(out + pos, &bits, 8); pos += 8;
}
__device__ __forceinline__ void put_header(uint8_t* out, uint64_t& pos, uint32_t family, unsigned dimension,
                                           const cugeo_geometry_cuda_cpp_export_wkb& wkb, bool root) {
    out[pos++] = wkb.big_endian ? 0 : 1;
    put_u32(out, pos, type_word(family, dimension, wkb, root), wkb.big_endian);
    if (root && wkb.ewkb && wkb.srid) put_u32(out, pos, uint32_t(wkb.srid), wkb.big_endian);
}

}
#endif

// Operation-local certified byte work; no pointers or semantic tree in an item.
// operation: 1 a header, 2 a count, 3 coordinates copied, 4 the count 0 of an
// ISO collection with no nonempty leaf, whose extent spans its count word and
// members.
struct cugeo_geometry_cuda_cpp_wkb_item {
    uint64_t source,destination,extent;
    uint8_t literal[9],operation,order,length,reserved[4];
};
static_assert(sizeof(cugeo_geometry_cuda_cpp_wkb_item)==40 && alignof(cugeo_geometry_cuda_cpp_wkb_item)==8);
struct cugeo_geometry_cuda_cpp_wkb_pair { uint64_t bytes,items; };
static_assert(sizeof(cugeo_geometry_cuda_cpp_wkb_pair)==16);
struct cugeo_geometry_cuda_cpp_wkb_evidence {
    cugeo_geometry_cuda_cpp_export_plan plan;
    uint64_t bytes,items,words,endian,completed;
};
struct cugeo_geometry_cuda_cpp_wkb_program {
    cugeo_geometry_cuda_cpp_wkb_pair* rows;
    cugeo_geometry_cuda_cpp_wkb_item* items;
    uint64_t *words,*endian;
    cugeo_geometry_cuda_cpp_wkb_evidence* evidence;
    cugeo_geometry_cuda_cpp_wkb_pair* carry;
    void* scratch;
    uint64_t scratch_bytes,capacity;
};
// All semantic/range/program/work checks complete before the caller downloads
// evidence once. Scratch stays live through execution. Execution reads only
// certified immutable items/prefixes and checked live payload bases; it performs
// no parsing or late semantic verdict. Caller checks launch/Drain and publishes
// nothing on failure. Only optional pre-dispatch copy workspace may decline.
int cugeo_geometry_cuda_cpp_wkb_prepare_scratch(uint64_t rows,uint64_t capacity,uint64_t* bytes,void* stream);
int cugeo_geometry_cuda_cpp_wkb_prepare(cugeo_geometry_cuda_cpp_wkb_view view,uint64_t first,uint64_t count,int32_t srid,
    cugeo_geometry_cuda_cpp_export_wkb encoding,cugeo_geometry_cuda_cpp_wkb_program program,void* stream,
    uint64_t* launches,uint64_t* primitives);
int cugeo_geometry_cuda_cpp_wkb_copy_scratch(cugeo_geometry_cuda_cpp_wkb_program program,cugeo_geometry_cuda_cpp_wkb_evidence evidence,
    uint64_t* bytes,void* stream);
int cugeo_geometry_cuda_cpp_wkb_execute(cugeo_geometry_cuda_cpp_wkb_view view,uint64_t count,cugeo_geometry_cuda_cpp_wkb_program program,
    cugeo_geometry_cuda_cpp_wkb_evidence evidence,int64_t* offsets,uint8_t* payload,void* copy_scratch,
    uint64_t copy_bytes,bool big_endian,void* stream,uint64_t* launches,uint64_t* primitives);

int cugeo_geometry_cuda_cpp_wkb_execute_ordered(cugeo_geometry_cuda_cpp_wkb_view view,uint64_t count,cugeo_geometry_cuda_cpp_wkb_program program,
    uint64_t capacity,int64_t* offsets,uint8_t* payload,bool big_endian,uint64_t* outcome,
    void* stream,uint64_t* launches);
