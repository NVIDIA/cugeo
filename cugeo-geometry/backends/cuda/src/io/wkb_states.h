// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
// Owns: the private WKB state-scan and lossless-validation bridge, column
// view, summary and sparse-claim range lookup (wkb_states.cu).
// Does not own: descriptor validation, scratch layout or failure reporting
// (providers/wkb_states.cpp), or the decoder's passes (wkb_decode.h).
#include "wkb_decode.h"
#include <stdint.h>

/* One structural pass per row over a device WKB/EWKB column of every family,
 * GeometryCollection included, without decoding coordinates. Writes the
 * row's CUGEO_GEOMETRY_CUDA_WKB_ROW_* status (rows entries, required), its CUGEO_GEOMETRY_CUDA_NULL /
 * CUGEO_GEOMETRY_CUDA_EMPTY / CUGEO_GEOMETRY_CUDA_NONEMPTY state (required) and its WKB family (0 for
 * NULL; optional), and reduces the column facts into status (initialized by
 * cugeo_geometry_cuda_cpp_wkb_status_init) over the full warp. row_srid is optional, as in
 * cugeo_geometry_cuda_cpp_wkb_scan_rows; flags and column_srid have its meanings.
 * Failed rows get state CUGEO_GEOMETRY_CUDA_NULL and family 0; the caller reduces the
 * statuses with cugeo_geometry_cuda_cpp_wkb_summarize_failures. With decode_kind nonzero,
 * it additionally enforces that requested kind and validates coordinate
 * finiteness using the decoder's shared walk. */
extern "C" int cugeo_geometry_cuda_cpp_wkb_scan_states(
    const uint8_t* payload,uint64_t payload_bytes,const void* offsets,
    uint32_t offset_width,const uint8_t* validity,uint64_t validity_bit_offset,
    uint64_t rows,int32_t column_srid,uint32_t flags,cugeo_geometry_cuda_cpp_wkb_status* status,
    uint8_t* row_status,uint8_t* row_states,uint8_t* row_families,int32_t* row_srid,
    void* stream,uint64_t* launches,uint32_t decode_kind=0);

enum {
    CUGEO_GEOMETRY_CUDA_CPP_STREAM_EXTRACT_RANGE=64,
    CUGEO_GEOMETRY_CUDA_CPP_STREAM_WKB_INTERNAL=65,
    CUGEO_GEOMETRY_CUDA_CPP_STREAM_WKB_CAPACITY=66,
    CUGEO_GEOMETRY_CUDA_CPP_STREAM_WKB_ROW_BASE=128,
    CUGEO_GEOMETRY_CUDA_CPP_STREAM_WKB_FAMILY_BASE=192
};

// Immutable SDK-owned WKB column. Offsets are zero-anchored Int64 byte offsets.
// Without ends, offsets[i] and offsets[i+1] delimit row i; with ends, rows can
// share records and offsets[i] and ends[i] delimit each occurrence. A complete
// unmapped view's last offset equals payload_bytes; a pending view's
// payload_bytes is the allocation's capacity, and its device payload/claim
// totals give the bytes in use. NULL rows have family 0 and XY; their payload
// is opaque. nan_points lists sorted unique payload-relative Point header
// offsets supplied by the producer for NONEMPTY Points whose XY are both NaN.
// Pending views carry a failure gate. Omitting
// an ambiguous claim is not independently detectable from the encoded bytes.
struct cugeo_geometry_cuda_cpp_wkb_view {
    uint64_t rows=0;
    const int64_t* offsets=nullptr;
    uint64_t offsets_bytes=0;
    const uint8_t* payload=nullptr;
    uint64_t payload_bytes=0;
    const uint8_t* states=nullptr;
    uint64_t states_bytes=0;
    const uint8_t* dimensions=nullptr;
    uint64_t dimensions_bytes=0;
    const uint8_t* families=nullptr;
    uint64_t families_bytes=0;
    const uint64_t* nan_points=nullptr;
    uint64_t nan_points_bytes=0;
    const uint64_t* payload_size=nullptr;
    const uint64_t* nan_points_count=nullptr;
    const uint64_t* failure=nullptr;
    const int64_t* ends=nullptr;
    const int32_t* row_srid=nullptr;
    // A source binding overrides embedded root SRIDs without modifying bytes.
    bool explicit_srid=false;
};

// One row domain for batched operand demand. A null map selects first+i*step;
// step 0 broadcasts. UINT64_MAX map entries are absent operands.
// A computed UINT64_MAX row, including first=UINT64_MAX with count 1, is also absent.
// Both sides' authoritative states and optional radius validity guard demand before
// structural classification. Independent demand retains each present side;
// strict demand requires both. Both maps are validated in either mode.
// Output byte masks have 4-byte padded allocations.
struct cugeo_geometry_cuda_cpp_operand_domain {
    const uint8_t *states;
    uint64_t extent;
    const uint64_t *rows;
    uint64_t first, step;
};
extern "C" int cugeo_geometry_cuda_cpp_wkb_operand_demand(cugeo_geometry_cuda_cpp_operand_domain left, cugeo_geometry_cuda_cpp_operand_domain right,
                                            uint64_t count, bool independent, const uint8_t *valid,
                                            uint8_t *left_mask, uint8_t *right_mask,
                                            uint64_t *left_keys,uint64_t *right_keys,uint64_t base,bool initialize,
                                            unsigned long long *invalid, void *stream, uint64_t *launches);

#ifdef __CUDACC__
#include <cuda/std/algorithm>
__device__ inline uint64_t cugeo_geometry_cuda_cpp_wkb_claim_begin(const cugeo_geometry_cuda_cpp_wkb_view& view,uint64_t offset) {
    if (!view.nan_points_bytes) return 0;
    const auto count=view.nan_points_count ? *view.nan_points_count : view.nan_points_bytes/8;
    return static_cast<uint64_t>(cuda::std::lower_bound(
        view.nan_points,view.nan_points+count,offset)-view.nan_points);
}
#endif

// Leaf parts include EMPTY leaves, never collection containers. Only Polygon
// rings contribute rings. Vertices exclude encoded EMPTY Points and include
// the producer's NONEMPTY NaN Points. Masks union root families/dimensions;
// NULL contributes no family and XY. fields/max_fields count total/max source
// headers, count words and positive coordinate spans; NULL contributes none.
// max_row_bytes is the largest non-NULL record extent. root_facts packs the
// seven root-family bits and the nonempty-collection witness into the existing
// mask reduction; only a successful structural/state validation certifies it.
// No validity assurance
// is established.
struct cugeo_geometry_cuda_cpp_wkb_summary {
    uint64_t parts=0,empty_parts=0,rings=0,vertices=0,payload_bytes=0;
    uint64_t fields=0,max_fields=0,max_row_bytes=0;
    uint32_t root_facts=0,axes_mask=0;
    static constexpr uint32_t nonempty_collection = 128;
    uint32_t families() const { return root_facts & 127u; }
    bool empty_collection_roots() const { return !(root_facts & nonempty_collection); }
    // The dimensions of the rows that are not NULL; axes_mask also counts a
    // NULL row as XY.
    uint32_t present_axes=0;
};
struct cugeo_geometry_cuda_cpp_wkb_validation {
    cugeo_geometry_cuda_cpp_wkb_summary summary;
    uint32_t malformed=0,crs_mismatch=0;
};

// Host spans/ownership are checked before launch. Output is initialized here;
// completion belongs to the caller's stream retirement. Structural errors and
// explicit root SRID mismatches are separate flags. Nested SRID words carry no
// separate effective CRS. Counts are bounded by the Int64 payload extent.
extern "C" int cugeo_geometry_cuda_cpp_wkb_validate(cugeo_geometry_cuda_cpp_wkb_view view,int32_t srid,
    cugeo_geometry_cuda_cpp_wkb_validation* output,void* stream,uint64_t* launches);

// Radix-sort the compact source/demand keys. Null scratch queries bytes only.
extern "C" int cugeo_geometry_cuda_cpp_wkb_operand_sort(const uint64_t* input,uint64_t* output,
    uint64_t count,void* scratch,uint64_t* bytes,void* stream,uint64_t* primitive_calls);

// Stable source-order compaction of a rows-byte mask, with its counted output.
extern "C" int cugeo_geometry_cuda_cpp_wkb_operand_select(cugeo_geometry_cuda_cpp_wkb_view view,const uint8_t* selected,
    uint64_t* keys,uint64_t* count,void* scratch,uint64_t* bytes,void* stream,uint64_t* primitive_calls);

// Counts the nonzero bytes of a rows-byte mask. Null scratch queries bytes only.
extern "C" int cugeo_geometry_cuda_cpp_wkb_operand_selected(const uint8_t* selected,uint64_t rows,uint64_t* count,
    void* scratch,uint64_t* bytes,void* stream,uint64_t* primitive_calls);

// Copies one indirectly addressed metadata value (width 1..32 bytes) into stream scratch.
extern "C" int cugeo_geometry_cuda_cpp_wkb_operand_value(const uint8_t* values,const uint64_t* keys,
    uint64_t count,uint64_t row,uint8_t* output,void* stream,uint64_t* launches,uint32_t width=1);

// Transforms a validated original-row map in place for a physical native consumer.
extern "C" int cugeo_geometry_cuda_cpp_wkb_operand_remap(uint64_t* rows,uint64_t count,const uint64_t* keys,
    uint64_t key_count,void* stream,uint64_t* primitive_calls);

// On an independent SDK-owned copy, update only present root EWKB SRID
// words in their byte order. Other bytes, NULL payloads and nested headers
// are untouched; the validated view is borrowed through stream completion.
extern "C" int cugeo_geometry_cuda_cpp_wkb_relabel_srid(cugeo_geometry_cuda_cpp_wkb_view view,int32_t srid,
    void* stream,uint64_t* launches);

// Load the relabel kernel during context readiness.
extern "C" int cugeo_geometry_cuda_cpp_wkb_relabel_ready();
// Copies the rows+1 input offsets of width bytes to view.offsets and writes
// each row's dimension, recording the first failing row in failure. With no
// row it reads no input offset (Arrow lets a zero-length array omit them) and
// writes a zero terminal offset.
extern "C" int cugeo_geometry_cuda_cpp_wkb_import_facts(cugeo_geometry_cuda_cpp_wkb_view view,const void* offsets,
    uint32_t width,const uint8_t* row_status,uint64_t* failure,void* stream,uint64_t* launches);
