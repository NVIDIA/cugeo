// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "../fragments/prepared_view.h"

#include <cstddef>
#include <cstdint>

struct cugeo_geometry_cuda_cpp_gather_counts;

enum cugeo_geometry_cuda_region_pair_error : uint32_t {
    CUGEO_GEOMETRY_CUDA_REGION_PAIR_OK = 0,
    CUGEO_GEOMETRY_CUDA_REGION_PAIR_UNSUPPORTED_NUMERIC = 1,
    CUGEO_GEOMETRY_CUDA_REGION_PAIR_CANDIDATE_MISMATCH = 2,
    CUGEO_GEOMETRY_CUDA_REGION_PAIR_UNSUPPORTED_FAMILY = 3,
    CUGEO_GEOMETRY_CUDA_REGION_PAIR_CRS_MISMATCH = 4,
};

struct cugeo_geometry_cuda_region_label_control {
    uint32_t present, mixed;
    int32_t left, right;
    uint64_t left_row, right_row;
};
struct cugeo_geometry_cuda_region_pair_work;
inline constexpr int kRegionLabelOverflow = -1;
// Checks the strict ascending key domain before geometric pruning using
// sorted right keys and suffix label bounds. Null scratch queries bytes;
// kRegionLabelOverflow refuses a count/byte bound that cannot be represented.
extern "C" int cugeo_geometry_cuda_cpp_region_pair_label_guard(const cugeo_geometry_cuda_prepared_view* left,
    const cugeo_geometry_cuda_prepared_view* right, uint64_t first, uint64_t count, uint32_t operation,
    cugeo_geometry_cuda_region_label_control*, void* scratch, size_t* scratch_bytes,
    cugeo_geometry_cuda_region_pair_work*, void* stream);

// Device control block of one region-pair cursor. Telemetry fields count the
// work of the batches submitted since the last reset.
struct cugeo_geometry_cuda_region_pair_control {
    uint64_t error_left;
    uint64_t error_right;
    uint64_t tree_node_visits;
    uint64_t bbox_candidates;
    uint64_t null_key_rejections;
    uint64_t key_order_rejections;
    uint64_t skipped_left_rows;
    uint64_t total_candidates;  // whole left domain, set by the count pass
    uint64_t widest_row;        // most candidates of one left row
    uint64_t batch_end;         // domain-relative end of the planned batch
    uint64_t batch_candidates;
    uint64_t matches;           // exact matches of the last refined batch
    uint64_t refined;           // pairs a first-match batch refined
    uint64_t refused;           // first-match left rows with no match and a refused pair
    uint64_t refused_batch;     // refused pairs the last first-match batch wrote out
    uint64_t batch_written[2];  // packed-STR pairs placed before and after a page
    uint32_t error;
    // Nonzero when a planned candidate page disagreed with its plan.
    uint32_t candidate_fault;
};

struct cugeo_geometry_cuda_region_pair_candidate {
    uint64_t left, right;  // index-local rows of the left and the right index
};

// Cursor-lifetime topology derived from the prepared view.
struct cugeo_geometry_cuda_region_pair_topology {
    void* blocks;            // Box per 32-vertex block
    void* superblocks;       // Box per 32 blocks
    void* hyperblocks;       // Box per 32 superblocks
    uint32_t* ring_starts;   // one bit per vertex
    uint8_t* in_band;        // per row: every coordinate is prunable
    // Outward fp32 shell-only boxes; prepared row bounds include every ring.
    void* shells;
    // Per ring: the side of its directed edges the polygon's interior lies
    // on (region_relate_warp RingSide). Derived only when the operation
    // relates by containment or Touches; null otherwise.
    uint8_t* ring_sides;
    // Scratch of ring_sides, with ring_sides: one vertex index per chunk
    // (cugeo_geometry_cuda_cpp_region_pair_chunk_count).
    uint64_t* chunk_lowest;
    // One bit per vertex block lane: segment (v - 1, v) is lone
    // (region_relate_lone.cuh) at bit v - 1. Derived with ring_sides.
    uint32_t* lone_segments;
    // Scratch of that derivation: one byte per row, then one for the index.
    uint8_t* lone_stopped;
};

// The predicate of every pass: `operation` (left op right) and, under
// CUGEO_GEOMETRY_CUDA_DWITHIN, the radius and the SQL argument order.
struct cugeo_geometry_cuda_region_pair_predicate {
    uint32_t operation;
    uint32_t right_first;  // CUGEO_GEOMETRY_CUDA_DWITHIN measures ST_DWithin(right, left)
    double radius;         // CUGEO_GEOMETRY_CUDA_DWITHIN only
};

// Direct work a pass submitted: custom kernel launches and CUB calls (each
// may launch several kernels). Every pass that takes one adds to it what it
// submitted, on failure too; a scratch size query submits nothing and may
// pass null.
struct cugeo_geometry_cuda_region_pair_work {
    uint64_t launches;
    uint64_t primitive_calls;
};

extern "C" int cugeo_geometry_cuda_cpp_region_pair_ready();
extern "C" uint64_t cugeo_geometry_cuda_cpp_region_pair_block_count(const cugeo_geometry_cuda_prepared_view*);
extern "C" uint64_t cugeo_geometry_cuda_cpp_region_pair_superblock_count(const cugeo_geometry_cuda_prepared_view*);
extern "C" uint64_t cugeo_geometry_cuda_cpp_region_pair_hyperblock_count(const cugeo_geometry_cuda_prepared_view*);
extern "C" uint64_t cugeo_geometry_cuda_cpp_region_pair_block_bytes();
extern "C" uint64_t cugeo_geometry_cuda_cpp_region_pair_chunk_count(const cugeo_geometry_cuda_prepared_view*);
// The chunks the topology's long-ring pass reduces: every chunk when the view
// may hold an areal ring of more than 4096 vertices (max_ring_edges), else 0
// and the pass does not run.
extern "C" uint64_t cugeo_geometry_cuda_cpp_region_pair_long_ring_chunks(const cugeo_geometry_cuda_prepared_view*);
extern "C" int cugeo_geometry_cuda_cpp_region_pair_reset(cugeo_geometry_cuda_region_pair_control*, void* stream);
// Derives one side's topology (self inputs share it). Optional device extents
// contain live parts/rings/vertices within host capacities; fault suppresses reads.
extern "C" int cugeo_geometry_cuda_cpp_region_pair_topology(const cugeo_geometry_cuda_prepared_view*,
                                              const cugeo_geometry_cuda_region_pair_topology*,
                                              cugeo_geometry_cuda_region_pair_work*, void* stream,
                                              const cugeo_geometry_cuda_cpp_gather_counts* extents = nullptr,
                                              const uint32_t* fault = nullptr);
// Every pass pairs left rows of `left` (index-local [first, first + count))
// with rows of the complete `right` index, which may be the same view, under
// `predicate` (CUGEO_GEOMETRY_CUDA_INTERSECTS, CUGEO_GEOMETRY_CUDA_CONTAINS, CUGEO_GEOMETRY_CUDA_WITHIN, CUGEO_GEOMETRY_CUDA_COVERS,
// CUGEO_GEOMETRY_CUDA_COVERED_BY, CUGEO_GEOMETRY_CUDA_TOUCHES or CUGEO_GEOMETRY_CUDA_DWITHIN: left op right). A
// containment operation takes only the candidates whose container box holds
// the other row's shell box (its topology's `shells`, derived before the
// pass); ST_DWithin those whose boxes lie within the radius, and reads no
// topology (either topology may be null).
// Counts candidates of left rows [first, first + count) into
// offsets[1..count] as an inclusive prefix and records the total and widest
// row in control. offsets[0] must be zero. A null scratch queries its size.
extern "C" int cugeo_geometry_cuda_cpp_region_pair_count(const cugeo_geometry_cuda_prepared_view* left,
                                           const cugeo_geometry_cuda_region_pair_topology* left_topology,
                                           const cugeo_geometry_cuda_prepared_view* right,
                                           const cugeo_geometry_cuda_region_pair_topology* right_topology,
                                           uint64_t first,
                                           uint64_t count, uint32_t key_relation,
                                           cugeo_geometry_cuda_region_pair_predicate predicate,
                                           uint64_t* offsets, void* scratch,
                                           size_t* scratch_bytes,
                                           cugeo_geometry_cuda_region_pair_control*,
                                           cugeo_geometry_cuda_region_pair_work*, void* stream);
// Turns per-row counts in offsets[1..rows] into their inclusive prefix and
// records the total and widest row in control; scratch has at least the bytes
// cugeo_geometry_cuda_cpp_region_pair_count reports for `rows`.
extern "C" int cugeo_geometry_cuda_cpp_region_pair_total(uint64_t* offsets, uint64_t rows, void* scratch,
                                           size_t scratch_bytes,
                                           cugeo_geometry_cuda_region_pair_control*,
                                           cugeo_geometry_cuda_region_pair_work*, void* stream);
// Plans the batch starting at domain row `begin`: the longest run of rows
// whose candidates fit `budget` (at least one row).
extern "C" int cugeo_geometry_cuda_cpp_region_pair_plan(const uint64_t* offsets, uint64_t count,
                                          uint64_t begin, uint64_t budget,
                                          cugeo_geometry_cuda_region_pair_control*, void* stream);
extern "C" int cugeo_geometry_cuda_cpp_region_pair_fill(const cugeo_geometry_cuda_prepared_view* left,
                                          const cugeo_geometry_cuda_region_pair_topology* left_topology,
                                          const cugeo_geometry_cuda_prepared_view* right,
                                          const cugeo_geometry_cuda_region_pair_topology* right_topology,
                                          uint64_t first,
                                          uint64_t begin, uint64_t end, uint32_t key_relation,
                                          cugeo_geometry_cuda_region_pair_predicate predicate,
                                          const uint64_t* offsets,
                                          cugeo_geometry_cuda_region_pair_candidate* candidates,
                                          cugeo_geometry_cuda_region_pair_control*, void* stream);
// Owned flag extent for counts admitted by refinement (count <= INT64_MAX).
// CCCL byte atomics read/modify/write the containing aligned 32-bit word.
constexpr uint64_t cugeo_geometry_cuda_region_pair_flag_bytes(uint64_t count) {
    return (count + 3) / 4 * 4;
}

// Writes one exact flag per candidate on stream, without compaction. Takes
// capacity count and caller-validated views, predicate, candidates, flags and
// control. Optional active is the device live count <= count (including zero);
// extent pointers have the topology entry's meaning. No inactive candidate is read.
// Device-count/extents mode is for Intersects/Contains; other predicates require
// null optional pointers and retain their host-count views.
// flags is 4-byte aligned and owns at least
// cugeo_geometry_cuda_region_pair_flag_bytes(count) bytes, including padding. Relation
// scratch is 256-byte aligned and has at least
// cugeo_geometry_cuda_cpp_region_pair_relate_bytes(count) bytes; other predicates read no
// scratch. Numeric refusals are reported through control.
extern "C" int cugeo_geometry_cuda_cpp_region_pair_flags(
    const cugeo_geometry_cuda_prepared_view* left, const cugeo_geometry_cuda_region_pair_topology* left_topology,
    const cugeo_geometry_cuda_prepared_view* right, const cugeo_geometry_cuda_region_pair_topology* right_topology,
    cugeo_geometry_cuda_region_pair_predicate predicate, const cugeo_geometry_cuda_region_pair_candidate* candidates,
    uint64_t count, uint8_t* flags, void* scratch, size_t scratch_bytes,
    cugeo_geometry_cuda_region_pair_control*, cugeo_geometry_cuda_region_pair_work*, void* stream,
    const uint64_t* active = nullptr,
    const cugeo_geometry_cuda_cpp_gather_counts* left_extents = nullptr,
    const cugeo_geometry_cuda_cpp_gather_counts* right_extents = nullptr);
// Refines `count` candidates exactly and compacts the matches, in candidate
// order, into `matches`; control->matches receives their count. A pair
// whose shell boxes do not overlap (under containment: the container's does
// not hold the other's) is no match. A null scratch queries its size.
// ST_DWithin reads no topology. flags is 4-byte aligned and owns at least
// cugeo_geometry_cuda_region_pair_flag_bytes(count) bytes, including padding; compaction
// reads only count flags. Intersects initializes the complete owned words.
extern "C" int cugeo_geometry_cuda_cpp_region_pair_refine(const cugeo_geometry_cuda_prepared_view* left,
                                            const cugeo_geometry_cuda_region_pair_topology* left_topology,
                                            const cugeo_geometry_cuda_prepared_view* right,
                                            const cugeo_geometry_cuda_region_pair_topology* right_topology,
                                            cugeo_geometry_cuda_region_pair_predicate predicate,
                                            const cugeo_geometry_cuda_region_pair_candidate* candidates,
                                            uint64_t count, uint8_t* flags,
                                            cugeo_geometry_cuda_region_pair_candidate* matches,
                                            void* scratch, size_t* scratch_bytes,
                                            cugeo_geometry_cuda_region_pair_control*,
                                            cugeo_geometry_cuda_region_pair_work*, void* stream);
// Refinement by relation (region_pair_relate.cu), run by
// cugeo_geometry_cuda_cpp_region_pair_flags for every topology operation but CUGEO_GEOMETRY_CUDA_INTERSECTS:
// writes the match flag of each of `count` candidates under `operation`
// (left op right). Its scratch takes
// cugeo_geometry_cuda_cpp_region_pair_relate_bytes(count) bytes, at most
// kRegionPairRelateBytesPerCandidate per candidate plus a constant.
constexpr uint64_t kRegionPairRelateBytesPerCandidate = 3 * sizeof(uint64_t) + sizeof(uint32_t);
extern "C" int cugeo_geometry_cuda_cpp_region_pair_relate_ready();
extern "C" int cugeo_geometry_cuda_cpp_region_pair_relate_bytes(uint64_t count, size_t* bytes);
extern "C" int cugeo_geometry_cuda_cpp_region_pair_relate(
    const cugeo_geometry_cuda_prepared_view* left, const cugeo_geometry_cuda_region_pair_topology* left_topology,
    const cugeo_geometry_cuda_prepared_view* right, const cugeo_geometry_cuda_region_pair_topology* right_topology,
    uint32_t operation, const cugeo_geometry_cuda_region_pair_candidate* candidates, uint64_t count,
    uint8_t* flags, void* scratch, size_t scratch_bytes, cugeo_geometry_cuda_region_pair_control*,
    cugeo_geometry_cuda_region_pair_work*, void* stream, const uint64_t* active = nullptr,
    const cugeo_geometry_cuda_cpp_gather_counts* left_extents = nullptr,
    const cugeo_geometry_cuda_cpp_gather_counts* right_extents = nullptr);
// First-match Intersects (CUGEO_GEOMETRY_CUDA_REGION_PAIR_FIRST_MATCH) of left rows
// [first + begin, first + end) of `left`: one warp per row walks the right
// BVH and refines each candidate as it is found, in lane order, until the
// row's first exact match. A row with no match and a candidate outside the
// numeric envelope is refused (its first such pair). Compacts each matched
// row's (left, right) pair, in left-row order, into `matches`
// (control->matches their count); control->refused counts the refused rows
// and control->refined the pairs refined. With `refused_left_ids` and
// `refused_right_ids` (both or neither), it also writes each refused row's
// pair as source rows there, in left-row order (control->refused_batch their
// count), staged in `refusals` and `refused_flags`. `rows`, `flags`,
// `refusals` and `refused_flags` hold end - begin entries (flags 4-byte
// aligned, cugeo_geometry_cuda_region_pair_flag_bytes). A null scratch queries its size for
// end - begin rows.
extern "C" int cugeo_geometry_cuda_cpp_region_pair_first_match(
    const cugeo_geometry_cuda_prepared_view* left, const cugeo_geometry_cuda_region_pair_topology* left_topology,
    const cugeo_geometry_cuda_prepared_view* right, const cugeo_geometry_cuda_region_pair_topology* right_topology,
    uint64_t first, uint64_t begin, uint64_t end, cugeo_geometry_cuda_region_pair_candidate* rows,
    uint8_t* flags, cugeo_geometry_cuda_region_pair_candidate* matches, cugeo_geometry_cuda_region_pair_candidate* refusals,
    uint8_t* refused_flags, uint64_t* refused_left_ids, uint64_t* refused_right_ids,
    void* scratch, size_t* scratch_bytes, cugeo_geometry_cuda_region_pair_control*, cugeo_geometry_cuda_region_pair_work*,
    void* stream);
// Writes matches [from, from + count) as source rows at page row `at`.
extern "C" int cugeo_geometry_cuda_cpp_region_pair_emit(const cugeo_geometry_cuda_prepared_view* left,
                                          const cugeo_geometry_cuda_prepared_view* right,
                                          const cugeo_geometry_cuda_region_pair_candidate* matches,
                                          uint64_t from, uint64_t count, uint64_t* left_rows,
                                          uint64_t* right_rows, uint64_t at, void* stream);
// found[0]: the first index-local row of `left` [first, first + count) that
// is not NULL (EMPTY included), found[1]: the first such row of `right`;
// UINT64_MAX where there is none. With null `scratch`, writes the scratch
// bytes to *scratch_bytes and submits nothing; `found` and `work` may then be
// null. Otherwise `scratch` holds *scratch_bytes bytes, and `work` counts the
// CUB calls (at most two) that the runtime accepted.
extern "C" int cugeo_geometry_cuda_cpp_region_pair_first_present(const cugeo_geometry_cuda_prepared_view* left,
                                                   uint64_t first, uint64_t count,
                                                   const cugeo_geometry_cuda_prepared_view* right,
                                                   uint64_t* found, void* scratch,
                                                   size_t* scratch_bytes,
                                                   cugeo_geometry_cuda_region_pair_work* work, void* stream);
