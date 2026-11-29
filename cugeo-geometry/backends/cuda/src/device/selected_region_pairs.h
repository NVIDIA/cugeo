// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "region_pair_cursor.h"

// Borrowed views/maps on stream; null scratch queries bounds/select storage.
// Selection initializes output bytes and active flags; its control reports
// family/CRS errors and matches counts active occurrences. Range validation
// precedes this entry. Candidate mapping never receives missing/NULL/EMPTY.
// Point preflight views supply states and row maps with null families;
// refinement gathers those rows into Region layout before reading coordinates.
// Bounds execution requires nonnull work and adds its direct kernel launches,
// including those before a failure; a sizing query leaves work unused.
extern "C" int cugeo_geometry_cuda_cpp_selected_region_bounds(
    const cugeo_geometry_cuda_prepared_view*, void*, void*, size_t*, cugeo_geometry_cuda_region_pair_work*, void*);
extern "C" int cugeo_geometry_cuda_cpp_selected_region_select(
    const cugeo_geometry_cuda_prepared_view*, const cugeo_geometry_cuda_prepared_view*, const uint64_t*, const uint64_t*,
    uint64_t, uint64_t, uint8_t*, uint64_t*, cugeo_geometry_cuda_region_pair_control*,
    void*, size_t*, uint8_t*, uint8_t*, void*);
#include "geometry_gather.h"

// One queued planning/evaluation packet. Maxima are accumulated across windows;
// unique counts and scanned bases describe the current window; gathered sums
// each carrier's vertices over the planning rounds (not UINT32_MAX). Read only
// after checked completion; no ordering among body errors is implied.
struct cugeo_geometry_cuda_selected_region_plan {
    cugeo_geometry_cuda_region_pair_control control;
    cugeo_geometry_cuda_cpp_gather_counts maxima[2][2];
    cugeo_geometry_cuda_cpp_gather_control guards[2];
    uint64_t unique[2];
    uint64_t gathered[2];
};
// Sorts/uniques raw row IDs of the active prefix, then uses the gather owner's
// count/scan. Self inputs combine both maps. NULL-padded tails are initialized.
// Null scratch queries CCCL storage; sources and all buffers remain borrowed
// through completion. Capacity is a launch/allocation bound, never a live count.
// round alternates 0/1 for maxima; UINT32_MAX records only the current window.
extern "C" int cugeo_geometry_cuda_cpp_selected_region_plan(
    const uint64_t* left, const uint64_t* right, const uint64_t* indices,
    uint64_t capacity, bool self, unsigned round, const cugeo_geometry_cuda_cpp_gather_source* sources,
    uint64_t* keys[2], uint64_t* sorted[2], cugeo_geometry_cuda_cpp_gather_counts* bases[2],
    cugeo_geometry_cuda_cpp_gather_control* guards, cugeo_geometry_cuda_selected_region_plan*,
    void* scratch, size_t* bytes, void* stream, uint64_t* launches, uint64_t* primitives);
// Writes the left and right gather sources to out[0..2) on stream, from kernel
// parameters rather than a host copy.
extern "C" int cugeo_geometry_cuda_cpp_selected_region_sources(
    cugeo_geometry_cuda_cpp_gather_source left, cugeo_geometry_cuda_cpp_gather_source right,
    cugeo_geometry_cuda_cpp_gather_source* out, void* stream);
// Maps only the device active prefix: the first *active of the capacity
// positions, or all of them when active is null. A null local map retains raw
// row IDs; otherwise the sorted unique map gives the compact local row. Scatter
// observes the same prefix and does not read a flag after a body failure.
extern "C" int cugeo_geometry_cuda_cpp_selected_region_candidates(
    const uint64_t*, const uint64_t*, const uint64_t*, uint64_t,
    const uint64_t* local_left, const uint64_t* local_right,
    const cugeo_geometry_cuda_selected_region_plan*, const uint64_t* active,
    cugeo_geometry_cuda_region_pair_candidate*, void*);
extern "C" int cugeo_geometry_cuda_cpp_selected_region_scatter(
    const uint64_t*, const uint8_t*, uint64_t, const cugeo_geometry_cuda_region_pair_control*,
    const uint64_t* active, uint8_t*, void*);
