// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "../runtime/runtime.h"

#include "../fragments/point_region_group.h"
#include "../fragments/query.h"
#include "../fragments/prepared_view.h"

#include <cstdint>

// Per-Point prepared Point-to-Region classification. One warp-cooperative
// pass (fragments/point_region_group.cuh) writes, for every Point of the
// domain, its exact TRUE-region count and one TRUE region, and appends every
// further TRUE region as a (Point entry, region) extra. Points with more than
// one match are then compacted (CUB DeviceSelect), their slots sized by a CUB
// scan, and their lists assembled from the entry-sorted extras (CUB radix
// sort) without a second traversal.
struct cugeo_geometry_cuda_point_region_classification_control {
    cugeo_geometry_cuda_query_control traversal;
    uint64_t next;       // group claim counter of the pass
    uint64_t completed;  // Points of the pass that reached terminal
    uint64_t updates;    // published region occurrences
    uint64_t extras;     // appended extras, including dropped overflow
    int32_t fault;       // count or assembly invariant violated
    int32_t reserved;
};

struct cugeo_geometry_cuda_point_region_classification_summary {
    uint64_t multi_points;   // Points with more than one TRUE region
    uint64_t multi_matches;  // TRUE regions of those Points
    uint64_t matches;        // TRUE regions of every Point
    uint64_t overflow;       // a sum above wrapped (never for admitted domains)
};

extern "C" int cugeo_geometry_cuda_cpp_point_region_classification_ready();
// Continuation bytes for `lanes` lanes of warp-cooperative Point groups.
extern "C" uint64_t cugeo_geometry_cuda_cpp_point_region_classification_state_bytes(
    uint64_t lanes);
extern "C" int cugeo_geometry_cuda_cpp_point_region_classification_resident_lanes(
    uint64_t* lanes);
// Zeroes counts and the control block, sets first regions to UINT64_MAX and
// parks every warp.
extern "C" int cugeo_geometry_cuda_cpp_point_region_classification_initialize(
    uint32_t* counts, uint64_t* first_regions, uint64_t points,
    void* states, uint64_t lanes,
    cugeo_geometry_cuda_point_region_classification_control* control, void* stream);
// One bounded launch of every warp over `groups` (null: 32 consecutive
// entries in identity order). Extras beyond `capacity` are counted in
// control->extras but not stored. Stored entries add extra_entry_base to the
// pass-relative Point entry; per-Point output pointers remain pass-relative.
extern "C" int cugeo_geometry_cuda_cpp_point_region_classification_step(
    const cugeo_geometry_cuda_rt_points*, const cugeo_geometry_cuda_prepared_view*, const cugeo_geometry_cuda_query_domain*,
    uint32_t operation, uint64_t lanes, uint64_t work, void* states,
    const cugeo_geometry_cuda::fragments::PointRegionGroups* groups, uint32_t* counts,
    uint64_t* first_regions, uint64_t* extra_entries,
    uint32_t* extra_regions, uint64_t capacity,
    cugeo_geometry_cuda_point_region_classification_control*, void* stream, uint64_t extra_entry_base);
extern "C" int cugeo_geometry_cuda_cpp_point_region_classification_summary_scratch(
    uint64_t points, uint64_t* bytes);
extern "C" int cugeo_geometry_cuda_cpp_point_region_classification_summarize(
    const uint32_t* counts, uint64_t points,
    cugeo_geometry_cuda_point_region_classification_summary* output, void* scratch,
    uint64_t scratch_bytes, void* stream);
extern "C" int cugeo_geometry_cuda_cpp_point_region_classification_compact_scratch(
    uint64_t points, uint64_t multi_points, uint64_t* bytes);
// multi_points receives the ascending offsets of Points with count > 1;
// selected receives their number; multi_offsets (multi+1 entries) the
// exclusive prefix of their counts.
extern "C" int cugeo_geometry_cuda_cpp_point_region_classification_compact(
    const uint32_t* counts, uint64_t points, uint64_t* multi_points,
    uint64_t multi, uint64_t* selected, uint64_t* multi_offsets,
    void* scratch, uint64_t scratch_bytes, void* stream);
// Sorts the first `extras` extras by entry (double buffers of `capacity`
// words each; entry_bits covers every entry) and writes every multi-match
// Point's regions: its first region, then its extras. Raises control->fault
// if an extra does not belong to its slot's Point. A page passes its slices
// of multi_points and multi_offsets, and `entry_base` is the domain entry
// its extras' entries are relative to.
// Extras pages: when the whole domain's extras do not fit, the multi-match
// Points are reclassified in pages whose extras fit `capacity` and each page
// is assembled on its own. `page` receives, for the page starting at multi
// Point `first`: [0] its end (exclusive; `first` when that Point alone needs
// more than `capacity` extras), [1] the first page Point's domain entry,
// [2] that Point's extras, [3] the last page Point's domain entry. A page
// spans fewer than 2^32 domain entries.
extern "C" int cugeo_geometry_cuda_cpp_point_region_classification_page(
    const uint64_t* multi_points, const uint64_t* multi_offsets,
    uint64_t multi, uint64_t first, uint64_t capacity, uint64_t* page,
    void* stream);
// Group layout over multi Points [0, count) of `multi_points` as entries
// relative to domain entry `base` (`capacity` Points per group), and resets
// their counts and first regions for reclassification.
extern "C" int cugeo_geometry_cuda_cpp_point_region_classification_page_layout(
    const uint64_t* multi_points, uint64_t count, uint64_t base,
    uint32_t capacity, uint32_t* counts, uint64_t* first_regions,
    uint32_t* order, uint32_t* starts, uint64_t* groups, void* stream);
extern "C" int cugeo_geometry_cuda_cpp_point_region_classification_assemble_scratch(
    uint64_t capacity, uint64_t* bytes);
extern "C" int cugeo_geometry_cuda_cpp_point_region_classification_assemble(
    const cugeo_geometry_cuda_prepared_view* view, const uint64_t* multi_points,
    const uint64_t* multi_offsets, uint64_t multi,
    const uint64_t* first_regions, uint64_t* extra_entries,
    uint32_t* extra_regions, uint64_t extras, uint64_t capacity,
    uint32_t entry_bits, uint64_t entry_base, void* scratch,
    uint64_t scratch_bytes, uint64_t* multi_regions,
    cugeo_geometry_cuda_point_region_classification_control* control, void* stream);
