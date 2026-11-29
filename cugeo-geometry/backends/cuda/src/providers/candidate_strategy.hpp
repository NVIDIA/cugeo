// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: the candidate strategies a prepared index serves beside its BVH: the
// inputs and steps their selection (index/selection.h) reads, the test-only
// knobs, the public report of the strategy that ran, and the packed-STR and
// quadtree overlays the index retains.
// Does not own: the choice (index/selection.h), the strategies (index/), or
// the passes that consume them (region_pair_cursor.cpp).

#include "cuda_cpp_internal.hpp"

#include "../index/candidate_index.h"
#include "../index/quadtree.h"
#include "../index/selection.h"

#include <functional>

namespace cugeo_geometry_cuda::cuda_cpp {

// The strategy CUGEO_GEOMETRY_CUDA_TEST_CANDIDATE_EVIDENCE forces, read on each call:
// BinaryBvh for binary_bvh, PackedStr for packed_str, Quadtree for quadtree,
// and Unpruned, which forces nothing, when unset. Throws CUGEO_GEOMETRY_CUDA_UNSUPPORTED for
// any other value.
cugeo_geometry_cuda::index::CandidateIndexKind forced_candidate_strategy();

// The strategy a consumer ran and its decline, in public telemetry values;
// NONE and NONE until a candidate pass runs.
struct CandidateReport {
    cugeo_geometry_cuda_candidate_strategy strategy = CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_NONE;
    cugeo_geometry_cuda_candidate_decline decline = CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_NONE;
};

// The one mapping of index strategies and declines to their public values.
// Throws CUGEO_GEOMETRY_CUDA_DEVICE_ERROR for one without a public value.
CandidateReport candidate_report(cugeo_geometry_cuda::index::CandidateIndexKind kind,
                                 cugeo_geometry_cuda::index::CandidateDeclineReason decline);

// The provider status of a failed candidate-index call: CUGEO_GEOMETRY_CUDA_CAPACITY,
// CUGEO_GEOMETRY_CUDA_CANCELLED, or CUGEO_GEOMETRY_CUDA_DEVICE_ERROR for every other status.
cugeo_geometry_cuda_status candidate_status(cugeo_geometry_cuda::index::CandidateStatus status);

// Adds the work a candidate-index call reports to `stats`.
void add_work(cugeo_geometry_cuda_stats* stats, const cugeo_geometry_cuda::index::CandidateWork& work);

// The left rows of a region-pair cursor that probe the right index: `count`
// rows, under ST_DWithin (`dwithin`) each reaching `radius` around it.
// `batch` gives the bytes of the refinement batch the cursor allocates after
// its count pass when the context's room is `room` and its left rows hold at
// least the batch's share of that room in candidates and no row more
// (prepare_batch, region_pair_cursor.cpp); a failed CUDA size query throws
// CUGEO_GEOMETRY_CUDA_DEVICE_ERROR.
struct CandidateProbe {
    uint64_t count;
    bool dwithin;
    double radius;
    std::function<uint64_t(uint64_t room)> batch;
};

// Packed STR's footprint `measure(room)` gives at the room it is admitted
// against: measured at cap() of `built`, the bytes the build leaves
// committed, and, when that room is below the least room that admits the
// footprint (index::packed_str_admitting_room), measured again at cap() of
// that room, which frees the context's kept blocks to reach it. `measure`
// sets the room it was given.
template <class Measure>
cugeo_geometry_cuda::index::CandidateFootprint admitted_room_footprint(Context* c, uint64_t built,
                                                         Measure&& measure) {
    auto out = measure(c->cap(built));
    const auto admitting = cugeo_geometry_cuda::index::packed_str_admitting_room(out);
    if (out.room >= admitting) return out;
    const auto room = c->cap(admitting);
    return room == out.room ? out : measure(room);
}

// The strategy a region-pair cursor runs, its decline, and the overlay it
// reads (null for the BVH); `built` when this call built that overlay.
struct CandidateChoice {
    cugeo_geometry_cuda::index::CandidateIndexKind kind = cugeo_geometry_cuda::index::CandidateIndexKind::BinaryBvh;
    cugeo_geometry_cuda::index::CandidateDeclineReason decline = cugeo_geometry_cuda::index::CandidateDeclineReason::None;
    const CandidateOverlay* overlay = nullptr;
    bool built = false;
};

// The overlay workspace (region_pair_cursor.cpp, overlay_workspace) of
// `queries` query rows whose planned batch cursor needs `storage_bytes`, at
// `page` pairs per page: a query box per row, the storage, two row arrays and
// a flag per pair, and the page's selection scratch (`scratch_bytes`).
struct WorkspaceLayout {
    Layout layout;
    uint64_t boxes_at = 0, storage_at = 0, queries_at = 0, rows_at = 0, flags_at = 0,
             scratch_at = 0;
    size_t scratch_bytes = 0;
};
WorkspaceLayout workspace_layout(Context* c, uint64_t queries, uint64_t storage_bytes,
                                 uint64_t page);

// The workspace's first page in pairs: an eighth of the part of `room` beside
// the query boxes and storage, as a refinement batch takes (prepare_batch), at
// most output_rows and at least 1. Monotone in `room`.
uint64_t workspace_page(const Context* c, uint64_t room, uint64_t queries,
                        uint64_t storage_bytes);

// The candidate strategy select_candidate_strategy (index/selection.h)
// chooses for `probe` over `right`, with the overlay it reads, built on this
// call when the table builds it. Its steps: the right facts, preparation's
// (right_view.box_facts) read once into right->candidate_facts; packed STR's
// footprint against cap(); and packed_str_overlay or quadtree_overlay, whose
// CUGEO_GEOMETRY_CUDA_CAPACITY is a Capacity build and ConstructionRefused (as
// CUGEO_GEOMETRY_CUDA_TEST_CANDIDATE_BUILD_FAILURE makes it) a ConstructionFailed one.
// Throws CUGEO_GEOMETRY_CUDA_UNSUPPORTED for a malformed CUGEO_GEOMETRY_CUDA_TEST_CANDIDATE_EVIDENCE;
// cancellation, allocator failures and other device errors propagate.
CandidateChoice choose_candidate_strategy(Context* c, Index* right,
                                          const cugeo_geometry_cuda_prepared_view& right_view,
                                          const CandidateProbe& probe, void* cancel,
                                          cugeo_geometry_cuda_stats* stats);

// A CUGEO_GEOMETRY_CUDA_DEVICE_ERROR the overlay build itself detected and refused on a
// context that then synchronized without error: a kernel launch the build
// reports failed, a request, span or context a primitive refuses, a build
// plan it refuses, or an error the build detects (the packed-STR build's
// ConstructionFailed decline, the quadtree's BuildResult::refused and error
// word). The build consumed any launch error it read; no other pending error
// is cleared. Never this: a failed CUDA call of the build or its size query
// (a copy, a memset, a synchronize, a CUB call's status, a query of the
// current device, context, stream or a pointer), a primitive's included;
// allocator failures; stream errors; cancellation. The one failed query a
// build absorbs is its cursor window's (cursor_window_ctas): a recoverable
// failure gives a window of one CTA and the build goes on.
struct ConstructionRefused : Failure {
    explicit ConstructionRefused(const char* message) : Failure(CUGEO_GEOMETRY_CUDA_DEVICE_ERROR, message) {}
};

// The facts preparation reduced over the present rows of `index`
// (device/region_pair_facts.h), read into index->candidate_facts on first
// use: one copy and one synchronization. An index without present rows has
// none.
const cugeo_geometry_cuda_region_pair_box_facts& index_box_facts(Context* c, Index* index,
                                                   const cugeo_geometry_cuda_prepared_view& view,
                                                   cugeo_geometry_cuda_stats* stats);

// The packed-STR overlay of `index` over the row bounds of its prepared
// `view`, built on stream on first use. Throws CUGEO_GEOMETRY_CUDA_CAPACITY when the build
// does not fit (the index keeps no overlay), CUGEO_GEOMETRY_CUDA_CANCELLED,
// ConstructionRefused, or CUGEO_GEOMETRY_CUDA_DEVICE_ERROR. Counts the work it submits in
// `stats`.
const CandidateOverlay& packed_str_overlay(Context* c, Index* index,
                                           const cugeo_geometry_cuda_prepared_view& view, void* cancel,
                                           cugeo_geometry_cuda_stats* stats);

// The quadtree overlay of `index` over the min corners of its prepared
// `view`'s present row boxes: root their bounds, depth 16 and leaf capacity
// 16 unless overlay_testing::set_overlay_config set others before the build.
// extent.side bounds every row box's side. Built on stream on first use;
// throws as packed_str_overlay does.
const CandidateOverlay& quadtree_overlay(Context* c, Index* index,
                                         const cugeo_geometry_cuda_prepared_view& view, void* cancel,
                                         cugeo_geometry_cuda_stats* stats);

namespace overlay_testing {
// TEST-ONLY. Replaces the configuration ({16, 16}) quadtree_overlay builds
// with, for overlays built afterwards; {0, 0} restores it. An overlay keeps
// the configuration it was built with. Also clears built_overlay_config to
// {0, 0}. Set it only while no cursor is created; never call from production
// code.
void set_overlay_config(cugeo_geometry_cuda::index::quadtree::Config config) noexcept;

// TEST-ONLY. The max_depth and leaf_capacity of the payload the latest
// quadtree_overlay build published since set_overlay_config; {0, 0} when
// none did.
cugeo_geometry_cuda::index::quadtree::Config built_overlay_config() noexcept;
}  // namespace overlay_testing

}  // namespace cugeo_geometry_cuda::cuda_cpp
