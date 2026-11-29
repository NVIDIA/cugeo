// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <stdint.h>

/* Private CUDA implementation bridge. Every pointer is device-resident in the
 * current context and every operation is submitted to stream.
 *
 * offsets are rows+1 signed byte offsets of offset_width bytes (4 or 8). Every
 * size, offset and count below is 64-bit; the only narrower domain is the
 * packed ring source (payload bytes < 2^CUGEO_GEOMETRY_CUDA_CPP_WKB_RING_OFFSET_BITS),
 * which the provider checks.
 *
 * Validation is per row: every pass writes a CUGEO_GEOMETRY_CUDA_WKB_ROW_* status byte per
 * row (row_status, rows entries). A row the structural scan rejects
 * contributes no parts, rings or vertices and is skipped by the decode passes
 * exactly like a NULL row, so the full pipeline runs over any column and
 * every row status is final after decode. cugeo_geometry_cuda_cpp_wkb_summarize_failures
 * then reduces the statuses (CUB) to the failed-row count and the lowest
 * failing row. */
typedef struct {
    uint64_t parts, rings, vertices;
} cugeo_geometry_cuda_cpp_wkb_counts;

/* Column facts OR/min/max-reduced by the structural scan over decoded rows
 * (warp-aggregated atomics). Regions place this block immediately after
 * counts[rows], the scanned total, so a single 64-byte read returns the
 * totals and the column facts. axes_mask also holds XY for a NULL row;
 * present_axes_mask holds the decoded rows' dimensions only, and
 * present_point_axes_mask those of the decoded Point rows.
 * first_point_row/first_region_row are the lowest decoded Point row and the
 * lowest decoded row of any other family (UINT64_MAX when none). Initialize
 * with cugeo_geometry_cuda_cpp_wkb_status_init. */
typedef struct {
    // Axes, occupancy and the decoded rows' dimensions share one reduction
    // word to keep the control read fixed-size: bits 0-3 every row's axes (a
    // NULL row XY), bit 4 a nonempty MultiPolygon, bits 8-11 the decoded
    // rows' axes and bits 12-15 those of the decoded Points.
    uint32_t family_mask, dimension_facts;
    int32_t srid_min, srid_max;
    uint64_t first_point_row, first_region_row;
    uint32_t axes_mask() const { return dimension_facts & 15u; }
    bool nonempty_multipolygon() const { return (dimension_facts & 16u) != 0; }
    uint32_t present_axes_mask() const { return dimension_facts >> 8 & 15u; }
    uint32_t present_point_axes_mask() const { return dimension_facts >> 12 & 15u; }
} cugeo_geometry_cuda_cpp_wkb_status;

/* Reduction of the per-row statuses. first_row is UINT64_MAX when no row
 * failed; first_family is the WKB family of that row for FAMILY_NOT_REQUESTED
 * and GEOMETRY_COLLECTION statuses, else 0. */
typedef struct {
    uint64_t failed_rows, first_row;
    uint32_t first_status, first_family;
} cugeo_geometry_cuda_cpp_wkb_failures;

/* Complete private scan metadata, contiguous with the Region total. Point
 * reads this packet after copy; Region reads total+packet before allocation. */
struct cugeo_geometry_cuda_cpp_wkb_operand_metadata {
    cugeo_geometry_cuda_cpp_wkb_status facts;
    cugeo_geometry_cuda_cpp_wkb_failures failure;
    uint64_t empty_parts, selected_rows;
};

enum { CUGEO_GEOMETRY_CUDA_CPP_WKB_RING_OFFSET_BITS = 60 };
enum { CUGEO_GEOMETRY_CUDA_CPP_WKB_PER_VALUE_SRID = 1u << 31 };
/* Largest item count (rows+1) the {parts,rings,vertices} CUB scan admits:
 * INT_MAX tiles of at least 32 items (see wkb_decode.cu). */
#define CUGEO_GEOMETRY_CUDA_CPP_WKB_SCAN_COUNT_LIMIT ((uint64_t)2147483647u * 32u)

/* Clears family/axes masks, sets srid_min/max to INT32_MAX/INT32_MIN and
 * both first rows to UINT64_MAX. */
extern "C" int cugeo_geometry_cuda_cpp_wkb_status_init(cugeo_geometry_cuda_cpp_wkb_status* status,void* stream,uint64_t* launches);
/* Structural validation. CUGEO_GEOMETRY_CUDA_REGION writes rows+1 counts (counts[rows] = 0,
 * the exclusive-scan endpoint). CUGEO_GEOMETRY_CUDA_POINT never needs counts: pass NULL.
 * CUGEO_GEOMETRY_CUDA_ANY accepts Point and region records, writes counts like CUGEO_GEOMETRY_CUDA_REGION
 * (a nonempty Point row contributes one part, ring and vertex, its image in
 * the region layout of a mixed column) and ORs only the families of decoded
 * rows into family_mask; NULL rows contribute nothing. A record without an
 * EWKB SRID inherits column_srid unless flags selects POSTGIS_SRID (0).
 * EXPLICIT_SRID always uses column_srid; otherwise a differing record SRID
 * is SRID_MISMATCH. flags uses the public cugeo_geometry_cuda_wkb_flags bits. row_srid is
 * optional (NULL). */
extern "C" int cugeo_geometry_cuda_cpp_wkb_scan_rows(
    const uint8_t* payload,uint64_t payload_bytes,const void* offsets,
    uint32_t offset_width,const uint8_t* validity,uint64_t validity_bit_offset,
    uint64_t rows,uint32_t kind,int32_t column_srid,uint32_t flags,cugeo_geometry_cuda_cpp_wkb_counts* counts,
    cugeo_geometry_cuda_cpp_wkb_status* status,uint8_t* row_status,int32_t* row_srid,
    void* stream,uint64_t* launches);
/* One in-place CUB exclusive scan over the {parts,rings,vertices} struct.
 * count must not exceed CUGEO_GEOMETRY_CUDA_CPP_WKB_SCAN_COUNT_LIMIT. */
extern "C" int cugeo_geometry_cuda_cpp_wkb_scan_scratch(uint64_t count,uint64_t* bytes,void* stream);
extern "C" int cugeo_geometry_cuda_cpp_wkb_exclusive_scan(
    cugeo_geometry_cuda_cpp_wkb_counts* values,uint64_t count,void* scratch,uint64_t scratch_bytes,
    void* stream,uint64_t* primitive_calls);
/* Requires the structural scan of the same immutable column: row_status
 * (not validity) identifies NULL and rejected rows. With project_xy nonzero
 * (CUGEO_GEOMETRY_CUDA_WKB_DECODE_PROJECT_XY) both decoders leave z/m zero and report every
 * dimension as CUGEO_GEOMETRY_CUDA_XY; validation is unchanged. */
extern "C" int cugeo_geometry_cuda_cpp_wkb_decode_points(
    const uint8_t* payload,uint64_t payload_bytes,const void* offsets,
    uint32_t offset_width,uint64_t rows,double* coordinates,uint8_t* states,uint8_t* dimensions,
    uint8_t* row_status,uint32_t project_xy,void* stream,uint64_t* launches);
/* Requires the structural scan and the exclusive scan of counts. A row pass
 * writes states/families/row_parts/part_rings/ring_coordinates (a Point row
 * of a mixed CUGEO_GEOMETRY_CUDA_ANY column is family 1 with one single-vertex part), records one
 * packed payload source per ring (ring_sources: rings elements of scratch)
 * and checks ring closure; a vertex-parallel pass then copies XYZM and checks
 * XY finiteness. A NULL row (and a row the structural scan rejected) holds no
 * part, is XY and takes family null_family: pass null_family
 * (geometry/region_layout.h) of the present rows' or declared families and
 * the family the column publishes without either. */
extern "C" int cugeo_geometry_cuda_cpp_wkb_decode_regions(
    const uint8_t* payload,uint64_t payload_bytes,const void* offsets,
    uint32_t offset_width,uint64_t rows,const cugeo_geometry_cuda_cpp_wkb_counts* counts,double* coordinates,
    uint8_t* states,uint8_t* dimensions,uint8_t* families,uint64_t* row_parts,
    uint64_t* part_rings,uint64_t parts,uint64_t* ring_coordinates,uint64_t rings,
    uint64_t vertices,uint64_t* ring_sources,uint8_t* row_status,uint32_t project_xy,
    uint8_t null_family,void* stream,uint64_t* launches);
/* WKB storage (cugeo_geometry_cuda_cpp_wkb_view) of a CUGEO_GEOMETRY_CUDA_ANY column whose structural
 * scan decoded a GeometryCollection row. Requires that scan's row_status.
 * carrier_rows walks every decoded row's record, nested members included,
 * marks a row whose rings are not closed (RING_NOT_CLOSED) or whose XY is not
 * finite outside an all-NaN EMPTY Point (NONFINITE_COORDINATE) in row_status,
 * and writes sizes[rows+1] (the record's bytes less its root SRID word; zero
 * for NULL and failed rows; sizes[rows] = 0) and the view's states,
 * dimensions and families (NULL: CUGEO_GEOMETRY_CUDA_NULL, XY, 0). After an exclusive scan
 * of sizes into positions, carrier_copy writes each present record at
 * positions[row] of output with the EWKB SRID flag cleared. A null scratch
 * stores the copy's scratch bytes in *scratch_bytes and launches nothing. */
extern "C" int cugeo_geometry_cuda_cpp_wkb_carrier_rows(const uint8_t* payload,const void* offsets,uint32_t offset_width,
    uint64_t rows,uint8_t* row_status,uint64_t* sizes,uint8_t* states,uint8_t* dimensions,uint8_t* families,
    void* stream,uint64_t* launches);
extern "C" int cugeo_geometry_cuda_cpp_wkb_carrier_copy(const uint8_t* payload,const void* offsets,uint32_t offset_width,
    uint64_t rows,const uint64_t* positions,uint8_t* output,void* scratch,uint64_t* scratch_bytes,void* stream,
    uint64_t* launches,uint64_t* primitive_calls);
/* The Arrow LSB-first bitmap (bit offset 0) of the rows that are valid in
 * validity (null: every row) and whose row_status is not a failure selected
 * by admitted, bit (status - CUGEO_GEOMETRY_CUDA_WKB_ROW_FIRST_FAILURE): (rows+31)/32
 * whole 32-bit words, bits past rows zero. */
extern "C" int cugeo_geometry_cuda_cpp_wkb_admitted_validity(const uint8_t* validity,uint64_t validity_bit_offset,
    const uint8_t* row_status,uint64_t rows,uint32_t admitted,uint32_t* words,void* stream,uint64_t* launches);
/* CUB reduction of rows statuses into *out (device). */
extern "C" int cugeo_geometry_cuda_cpp_wkb_failure_scratch(uint64_t rows,uint64_t* bytes,void* stream);
extern "C" int cugeo_geometry_cuda_cpp_wkb_summarize_failures(
    const uint8_t* payload,const void* offsets,uint32_t offset_width,
    const uint8_t* row_status,uint64_t rows,cugeo_geometry_cuda_cpp_wkb_failures* out,
    void* scratch,uint64_t scratch_bytes,void* stream,uint64_t* primitive_calls);

struct cugeo_geometry_cuda_cpp_wkb_view;
// Validated immutable root metadata preserves demanded Collection refusal
// before a streaming consumer reads coordinates. Selection IDs are validated
// source rows; an optional failure packet retains original-source failures.
// non_xy, when supplied, receives whether a demanded non-NULL root is not XY;
// at least one output is required.
extern "C" int cugeo_geometry_cuda_cpp_wkb_operand_admission(cugeo_geometry_cuda_cpp_wkb_view view, const uint64_t *selected,
                                               uint64_t first, uint64_t count, cugeo_geometry_cuda_cpp_wkb_failures *out,
                                               void *stream, uint64_t *launches, uint32_t *non_xy = nullptr);
// Sorted source-row/demand keys for a compact private operand. Keys encode
// source_row*2 + !demanded; all-ones is an absent slot. Equal source rows
// decode only their first slot. Null keys preserve the dense source domain.
struct cugeo_geometry_cuda_cpp_wkb_operand_domain {
    const uint64_t* keys = nullptr;
    uint64_t rows = 0;
    bool source_status = false;
};
extern "C" int cugeo_geometry_cuda_cpp_wkb_operand_failures(
    const uint8_t* payload,const int64_t* offsets,const uint8_t* row_status,
    cugeo_geometry_cuda_cpp_wkb_operand_domain domain,cugeo_geometry_cuda_cpp_wkb_failures* out,
    void* scratch,uint64_t scratch_bytes,void* stream,uint64_t* primitive_calls);
/* Private validated immutable authority only; selected is an optional rows-byte
 * demand mask ready on stream. Undemanded rows read as NULL without parsing.
 * Sparse Point claims determine occupancy before counts. Families 1..6 share
 * the ordinary decoder's count/copy passes; demanded collections retain the
 * GEOMETRY_COLLECTION row status. Coordinates keep nonfinite bits. Region
 * validates closure and accumulates empty parts before sizing; Point needs
 * no counts or exclusive scan. Region writes either counts[rows+1] or total,
 * which aggregates parsed tuples without a row-count array. Initialize
 * metadata.facts and zero empty_parts; total and selected_rows reset here. */
extern "C" int cugeo_geometry_cuda_cpp_wkb_operand_counts(cugeo_geometry_cuda_cpp_wkb_view view,cugeo_geometry_cuda_cpp_wkb_operand_domain domain,
    const uint8_t* selected,
    int32_t srid,uint32_t region,cugeo_geometry_cuda_cpp_wkb_counts* counts,cugeo_geometry_cuda_cpp_wkb_counts* total,
    cugeo_geometry_cuda_cpp_wkb_operand_metadata* metadata,
    uint8_t* row_status,void* stream,uint64_t* launches);
/* Requires the preceding private scan on the same immutable demand/source,
 * and for Region the exclusive scan and a failure-free metadata packet.
 * A Point copy with null row_status, for certified Point records only, runs
 * without the scan. A row decodes only when every present condition holds:
 * its selection byte is set (with a selection), its domain key is the first
 * occurrence of its source row with the undemanded bit clear (with keys),
 * and its stored state is not NULL. Every other row is NULL, including a
 * selected duplicate key and an unselected first occurrence.
 * region comes from the whole handle root-family mask, never this batch.
 * Output extents and endpoint/scratch requirements match decode_regions.
 * Region copies accept original_families[view.rows] and write
 * source_families[domain.keys ? domain.rows : view.rows]; both arrays are
 * present or both absent.
 * NULL, unselected and duplicate output rows receive code zero. */
extern "C" int cugeo_geometry_cuda_cpp_wkb_operand_copy(cugeo_geometry_cuda_cpp_wkb_view view,cugeo_geometry_cuda_cpp_wkb_operand_domain domain,uint32_t region,
    const cugeo_geometry_cuda_cpp_wkb_counts* counts,double* coordinates,uint8_t* states,uint8_t* dimensions,
    uint8_t* families,uint64_t* row_parts,uint64_t* part_rings,uint64_t parts,
    uint64_t* ring_coordinates,uint64_t rings,uint64_t vertices,uint64_t* ring_sources,
    uint8_t* row_status,uint8_t null_family,const uint8_t* original_families,
    uint8_t* source_families,void* stream,uint64_t* launches,const uint8_t* selected=nullptr);
