// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "candidate_strategy.hpp"

#include "fragment_internal.hpp"
#include "primitive_bridge.hpp"

#include "../device/region_pair_candidates.h"
#include "../index/kernel_launch.cuh"
#include "../primitives/call_site.h"

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <utility>

namespace cugeo_geometry_cuda::cuda_cpp {
namespace {

using cugeo_geometry_cuda::index::CandidateStatus;

// Batch cursors live within one provider call, so the index outlives every
// view retention.
bool retain(void*) noexcept { return true; }
void release(void*) noexcept {}

bool owns(void* overlay, const cugeo_geometry_cuda::index::quadtree::Payload* payload,
          uint64_t original_rows, void* stream) noexcept {
    return cugeo_geometry_cuda::index::quadtree::owner_matches(
        static_cast<const CandidateOverlay*>(overlay)->quadtree_owner, payload, original_rows,
        stream);
}

bool cancelled(void* token) noexcept {
    return cugeo_geometry_cuda_cpp_cancel_checkpoint(static_cast<cugeo_geometry_cuda_rt_cancel_token*>(token)) != 0;
}

using cugeo_geometry_cuda::index::CandidateDeclineReason;
using cugeo_geometry_cuda::index::CandidateIndexKind;
namespace qt = cugeo_geometry_cuda::index::quadtree;

constexpr qt::Config kQuadtreeConfig{16, 16};
std::atomic<uint32_t> overlay_depth{0};
std::atomic<uint64_t> overlay_leaf{0};
std::atomic<uint32_t> built_depth{0};
std::atomic<uint64_t> built_leaf{0};

qt::Config quadtree_config() {
    const qt::Config set{overlay_depth.load(std::memory_order_relaxed),
                         overlay_leaf.load(std::memory_order_relaxed)};
    return set.max_depth || set.leaf_capacity ? set : kQuadtreeConfig;
}

// Whether CUGEO_GEOMETRY_CUDA_TEST_CANDIDATE_BUILD_FAILURE is `name`, read on each build:
// packed_str or quadtree refuses that build after its allocations;
// quadtree_launch refuses the quadtree build's first launch through
// launch_kernel.
bool build_fails(const char* name) {
    const char* const knob = std::getenv("CUGEO_GEOMETRY_CUDA_TEST_CANDIDATE_BUILD_FAILURE");
    return knob && !std::strcmp(knob, name);
}

// The staging of a packed-STR build: boxes, extent, then build scratch.
struct StrStaging {
    Layout layout;
    uint64_t boxes_at, extent_at, scratch_at;
};
StrStaging str_staging(uint64_t rows, uint64_t scratch) {
    StrStaging out;
    out.boxes_at = out.layout.slot(mul(rows, sizeof(cugeo_geometry_cuda::index::CandidateBox)));
    out.extent_at = out.layout.slot(sizeof(cugeo_geometry_cuda_region_pair_candidate_extent));
    out.scratch_at = out.layout.slot(scratch);
    return out;
}

// The staging of a quadtree build: boxes, states, extent and the build's words.
struct QuadtreeWords {
    uint64_t active_rows;
    uint32_t error;
};
struct QuadtreeStaging {
    Layout layout;
    uint64_t boxes_at, states_at, extent_at, words_at;
};
QuadtreeStaging quadtree_staging(uint64_t rows) {
    QuadtreeStaging out;
    out.boxes_at = out.layout.slot(mul(rows, sizeof(cugeo_geometry_cuda::index::CandidateBox)));
    out.states_at = out.layout.slot(rows);
    out.extent_at = out.layout.slot(sizeof(cugeo_geometry_cuda_region_pair_candidate_extent));
    out.words_at = out.layout.slot(sizeof(QuadtreeWords));
    return out;
}

// Bytes as the context charges a buffer of them.
uint64_t charged(const Context* c, uint64_t bytes) {
    return c->granularity ? align(bytes, c->granularity) : bytes;
}

// Packed STR's footprint for `probe` against cap(), in owned bytes as the
// context commits them: retained bytes (the overlay's charge, as the index
// counts it), build peak (the most committed at once from the build's first
// allocation through the refinement batch) and cursor bytes (the workspace
// and the batch). Each Buffer the build, workspace and batch allocate is
// placed by a PlacementDryRun of the context, in their order, so slots of
// shared pages cost what they cost. The workspace's page is planned from the
// room less what the build leaves committed, the room overlay_workspace
// measures once the overlay exists, and the batch (probe.batch) from the room
// less what the workspace leaves committed, the room prepare_batch measures,
// unless memory outside the call changes. The room is
// admitted_room_footprint's, which frees kept blocks when the footprint
// needs them. Not buildable when packed STR has
// no planned batch cursor or build plan for these sizes: a size query whose
// sizes overflow or whose count is past a primitive's limits (Capacity). Any
// other failed build or batch size query throws its class (candidate_status):
// CUGEO_GEOMETRY_CUDA_DEVICE_ERROR for a failed CUDA call or query of the current device,
// context or stream, and for a device or context the primitive does not
// accept.
cugeo_geometry_cuda::index::CandidateFootprint packed_str_footprint(Context* c, const Index* right,
                                                      const CandidateProbe& probe) {
    const auto context = primitive_context(c);
    const auto queries = probe.count;
    cugeo_geometry_cuda::index::CandidateCursorRequirements batch{};
    const auto batched = cugeo_geometry_cuda::index::packed_str_batch_requirements(
        context, queries, cugeo_geometry_cuda::index::CandidateBatchPaging::Planned, &batch);
    require(batched == cugeo_geometry_cuda::index::CandidateStatus::Success ||
                batched == cugeo_geometry_cuda::index::CandidateStatus::Capacity,
            candidate_status(batched), "packed STR batch cursor size query failed");
    if (batched != cugeo_geometry_cuda::index::CandidateStatus::Success || !batch.bytes) return {};
    cugeo_geometry_cuda::index::PackedStrBuildRequirements needs{};
    const auto planned = packed_str_build_requirements(context, right->rows, &needs);
    require(planned == cugeo_geometry_cuda::index::CandidateStatus::Success ||
                planned == cugeo_geometry_cuda::index::CandidateStatus::Capacity,
            candidate_status(planned), "packed STR candidate index size query failed");
    if (planned != cugeo_geometry_cuda::index::CandidateStatus::Success) return {};
    PlacementDryRun placement(c);
    const auto staging = placement.place(str_staging(right->rows, needs.scratch_bytes).layout.bytes);
    placement.place(needs.retained_bytes);
    placement.release(staging);
    const auto built = placement.committed();
    return admitted_room_footprint(c, built, [&](uint64_t room) {
        auto cursor = placement;
        cugeo_geometry_cuda::index::CandidateFootprint at;
        at.room = room;
        const auto page = workspace_page(c, room > built ? room - built : 0, queries, batch.bytes);
        cursor.place(workspace_layout(c, queries, batch.bytes, page).layout.bytes);
        const auto workspace = cursor.committed();
        cursor.place(probe.batch(room > workspace ? room - workspace : 0));
        at.buildable = true;
        at.retained_bytes = charged(c, needs.retained_bytes);
        at.build_peak_bytes = cursor.peak();
        at.cursor_bytes = cursor.committed() - built;
        return at;
    });
}

cugeo_geometry_cuda::index::CandidateRightFacts right_facts(Context* c, Index* right,
                                              const cugeo_geometry_cuda_prepared_view& view,
                                              cugeo_geometry_cuda_stats* stats) {
    const auto& r = index_box_facts(c, right, view, stats);
    return {r.rows, r.clamped != 0, r.rows && !(r.xmax > r.xmin && r.ymax > r.ymin)};
}

// The overlay of `kind`, built on first use, or null with *failure Capacity
// when it does not fit, or ConstructionFailed when its build refused
// (ConstructionRefused). Cancellation, allocator failures and other device
// errors propagate.
const CandidateOverlay* overlay_of(Context* c, Index* right, const cugeo_geometry_cuda_prepared_view& view,
                                   CandidateIndexKind kind, void* cancel, cugeo_geometry_cuda_stats* stats,
                                   CandidateDeclineReason* failure) {
    try {
        return kind == CandidateIndexKind::Quadtree
                   ? &quadtree_overlay(c, right, view, cancel, stats)
                   : &packed_str_overlay(c, right, view, cancel, stats);
    } catch (const ConstructionRefused&) {
        *failure = CandidateDeclineReason::ConstructionFailed;
        return nullptr;
    } catch (const Failure& error) {
        if (error.status != CUGEO_GEOMETRY_CUDA_CAPACITY) throw;
        *failure = CandidateDeclineReason::Capacity;
        return nullptr;
    }
}

}  // namespace

const cugeo_geometry_cuda_region_pair_box_facts& index_box_facts(Context* c, Index* index,
                                                   const cugeo_geometry_cuda_prepared_view& view,
                                                   cugeo_geometry_cuda_stats* stats) {
    if (!index->candidate_facts) {
        cugeo_geometry_cuda_region_pair_box_facts facts{};
        if (view.box_facts) {
            download(c, &facts, view.box_facts, sizeof(facts));
            stats->d2h_bytes = add(stats->d2h_bytes, sizeof(facts));
            ++stats->scalar_reads;
            synchronize(c);
        }
        index->candidate_facts = facts;
    }
    return *index->candidate_facts;
}

WorkspaceLayout workspace_layout(Context* c, uint64_t queries, uint64_t storage_bytes,
                                 uint64_t page) {
    WorkspaceLayout out;
    submitted(cugeo_geometry_cuda_cpp_region_pair_candidate_select(nullptr, nullptr, nullptr, page, 0, nullptr,
                                                     0, 0, nullptr, nullptr, &out.scratch_bytes,
                                                     c->stream));
    out.boxes_at = out.layout.slot(mul(queries, sizeof(cugeo_geometry_cuda::index::CandidateBox)));
    out.storage_at = out.layout.slot(storage_bytes);
    out.queries_at = out.layout.slot(mul(page, sizeof(uint64_t)));
    out.rows_at = out.layout.slot(mul(page, sizeof(uint64_t)));
    out.flags_at = out.layout.slot(page);
    out.scratch_at = out.layout.slot(out.scratch_bytes);
    return out;
}

uint64_t workspace_page(const Context* c, uint64_t room, uint64_t queries,
                        uint64_t storage_bytes) {
    Layout fixed;
    fixed.slot(mul(queries, sizeof(cugeo_geometry_cuda::index::CandidateBox)));
    fixed.slot(storage_bytes);
    const uint64_t per_pair = 2 * sizeof(uint64_t) + 1;
    const auto spare = room > fixed.bytes ? room - fixed.bytes : 0;
    return std::max<uint64_t>(1, std::min(c->options.output_rows, spare / 8 / per_pair));
}

cugeo_geometry_cuda::index::CandidateIndexKind forced_candidate_strategy() {
    using cugeo_geometry_cuda::index::CandidateIndexKind;
    const char* const knob = std::getenv("CUGEO_GEOMETRY_CUDA_TEST_CANDIDATE_EVIDENCE");
    if (!knob) return CandidateIndexKind::Unpruned;
    if (!std::strcmp(knob, "binary_bvh")) return CandidateIndexKind::BinaryBvh;
    if (!std::strcmp(knob, "packed_str")) return CandidateIndexKind::PackedStr;
    require(!std::strcmp(knob, "quadtree"), CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
            "CUGEO_GEOMETRY_CUDA_TEST_CANDIDATE_EVIDENCE names no candidate strategy of this build");
    return CandidateIndexKind::Quadtree;
}

CandidateReport candidate_report(cugeo_geometry_cuda::index::CandidateIndexKind kind,
                                 cugeo_geometry_cuda::index::CandidateDeclineReason decline) {
    using cugeo_geometry_cuda::index::CandidateDeclineReason;
    using cugeo_geometry_cuda::index::CandidateIndexKind;
    CandidateReport out;
    switch (kind) {
        case CandidateIndexKind::BinaryBvh:
            out.strategy = CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_BINARY_BVH;
            break;
        case CandidateIndexKind::PackedStr:
            out.strategy = CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_PACKED_STR;
            break;
        case CandidateIndexKind::Quadtree:
            out.strategy = CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_QUADTREE;
            break;
        default:
            throw Failure(CUGEO_GEOMETRY_CUDA_DEVICE_ERROR, "candidate strategy has no public telemetry value");
    }
    switch (decline) {
        case CandidateDeclineReason::None:
            out.decline = CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_NONE;
            break;
        case CandidateDeclineReason::Nonfinite:
            out.decline = CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_NONFINITE;
            break;
        case CandidateDeclineReason::Capacity:
            out.decline = CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_CAPACITY;
            break;
        case CandidateDeclineReason::Empty:
            out.decline = CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_EMPTY;
            break;
        case CandidateDeclineReason::DegenerateExtent:
            out.decline = CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_DEGENERATE_EXTENT;
            break;
        case CandidateDeclineReason::ConstructionFailed:
            out.decline = CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_CONSTRUCTION_FAILED;
            break;
        default:
            throw Failure(CUGEO_GEOMETRY_CUDA_DEVICE_ERROR, "candidate decline has no public telemetry value");
    }
    return out;
}

cugeo_geometry_cuda_status candidate_status(CandidateStatus status) {
    return status == CandidateStatus::Capacity    ? CUGEO_GEOMETRY_CUDA_CAPACITY
           : status == CandidateStatus::Cancelled ? CUGEO_GEOMETRY_CUDA_CANCELLED
                                                  : CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
}

void add_work(cugeo_geometry_cuda_stats* stats, const cugeo_geometry_cuda::index::CandidateWork& work) {
    stats->kernel_launches = add(stats->kernel_launches, work.kernel_launches);
    stats->primitive_calls = add(stats->primitive_calls, work.primitive_calls);
    stats->scalar_reads = add(stats->scalar_reads, work.scalar_reads);
    stats->d2h_bytes = add(stats->d2h_bytes, work.d2h_bytes);
}

const CandidateOverlay& packed_str_overlay(Context* c, Index* index,
                                           const cugeo_geometry_cuda_prepared_view& view, void* cancel,
                                           cugeo_geometry_cuda_stats* stats) {
    if (index->packed_str_overlay) return *index->packed_str_overlay;
    const cugeo_geometry_cuda::primitives::CallSiteScope site(cugeo_geometry_cuda::primitives::CallSite::Overlay);
    const auto context = primitive_context(c);
    const auto rows = index->rows;
    cugeo_geometry_cuda::index::PackedStrBuildRequirements needs{};
    auto status = packed_str_build_requirements(context, rows, &needs);
    require(status != CandidateStatus::Capacity, CUGEO_GEOMETRY_CUDA_CAPACITY,
            "packed STR candidate index does not fit");
    require(status != CandidateStatus::DeviceError, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
            "packed STR candidate index size query failed");
    if (status != CandidateStatus::Success)
        throw ConstructionRefused("packed STR candidate index has no build plan");
    const auto layout = str_staging(rows, needs.scratch_bytes);
    Buffer staging(c, layout.layout.bytes);
    auto overlay = std::make_unique<CandidateOverlay>();
    overlay->retained = std::make_unique<Buffer>(c, needs.retained_bytes);
    if (build_fails("packed_str"))
        throw ConstructionRefused(
            "CUGEO_GEOMETRY_CUDA_TEST_CANDIDATE_BUILD_FAILURE failed the packed STR build");
    auto* boxes = at<cugeo_geometry_cuda::index::CandidateBox>(staging, layout.boxes_at);
    auto* extent = at<cugeo_geometry_cuda_region_pair_candidate_extent>(staging, layout.extent_at);
    checkpoint(cancel);
    submitted(cugeo_geometry_cuda_cpp_region_pair_candidate_bounds(&view, boxes, nullptr, extent, c->stream));
    ++stats->kernel_launches;
    download(c, &overlay->extent, extent, sizeof(*extent));
    stats->d2h_bytes = add(stats->d2h_bytes, sizeof(*extent));
    ++stats->scalar_reads;
    synchronize(c);
    cugeo_geometry_cuda::index::CandidateBuildTelemetry telemetry{};
    status = build_packed_str(
        context, {boxes, nullptr, rows, rows}, {index->identity.hi, index->identity.lo, 0, rows}, 1,
        {retain, release, nullptr}, {overlay->retained->address, needs.retained_bytes},
        {at<uint8_t>(staging, layout.scratch_at), needs.scratch_bytes}, &overlay->storage, &telemetry,
        {cancelled, cancel});
    add_work(stats, telemetry.work);
    if (status != CandidateStatus::Success) {
        // A failed build may leave launches queued that read the staging; a
        // sticky error fails this synchronize and propagates.
        synchronize(c);
        if (telemetry.decline == CandidateDeclineReason::ConstructionFailed)
            throw ConstructionRefused("packed STR candidate index build failed");
        throw Failure(candidate_status(status), "packed STR candidate index build failed");
    }
    overlay->view = overlay->storage.view;
    index->packed_str_overlay = std::move(overlay);
    return *index->packed_str_overlay;
}

const CandidateOverlay& quadtree_overlay(Context* c, Index* index,
                                         const cugeo_geometry_cuda_prepared_view& view, void* cancel,
                                         cugeo_geometry_cuda_stats* stats) {
    if (index->quadtree_overlay) return *index->quadtree_overlay;
    const cugeo_geometry_cuda::primitives::CallSiteScope site(cugeo_geometry_cuda::primitives::CallSite::Overlay);
    const auto rows = index->rows;
    using Words = QuadtreeWords;
    const auto layout = quadtree_staging(rows);
    const auto states_at = layout.states_at, words_at = layout.words_at;
    Buffer staging(c, layout.layout.bytes);
    auto overlay = std::make_unique<CandidateOverlay>();
    auto* boxes = at<cugeo_geometry_cuda::index::CandidateBox>(staging, layout.boxes_at);
    auto* extent = at<cugeo_geometry_cuda_region_pair_candidate_extent>(staging, layout.extent_at);
    checkpoint(cancel);
    submitted(cugeo_geometry_cuda_cpp_region_pair_candidate_bounds(&view, boxes, at<uint8_t>(staging, states_at),
                                                     extent, c->stream));
    ++stats->kernel_launches;
    download(c, &overlay->extent, extent, sizeof(*extent));
    stats->d2h_bytes = add(stats->d2h_bytes, sizeof(*extent));
    ++stats->scalar_reads;
    synchronize(c);
    // A zero greatest-corner key: no row is present, and every row inactive.
    const auto corners = overlay->extent.corners[2] ? corner_bounds(overlay->extent)
                                                    : cugeo_geometry_cuda::index::CandidateBox{};
    const qt::BuildInput input{&boxes->xmin, at<uint8_t>(staging, states_at), rows, 4,
                               {corners.xmin, corners.ymin, corners.xmax, corners.ymax},
                               quadtree_config(), nullptr};
    const auto context = primitive_context(c);
    qt::BuildRequirements needs{};
    // A nonzero status is the sort primitive's failed size query: a CUDA
    // failure, or a request it refuses.
    const int planned = qt::build_requirements(context, input, &needs);
    require(planned != CUGEO_GEOMETRY_CUDA_PRIMITIVE_CUDA, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
            "quadtree candidate index size query failed");
    require(needs.decline != qt::Decline::capacity, CUGEO_GEOMETRY_CUDA_CAPACITY,
            "quadtree candidate index does not fit");
    if (planned || needs.decline != qt::Decline::none || needs.scratch_alignment > 256)
        throw ConstructionRefused("quadtree candidate index has no build plan");
    // The sort leaves the sorted codes and rows in either pair; the overlay
    // retains that one.
    Layout pair;
    const auto codes_at = pair.slot(needs.item_bytes);
    const auto rows_at = pair.slot(needs.item_bytes);
    std::unique_ptr<Buffer> pairs[2] = {std::make_unique<Buffer>(c, pair.bytes),
                                        std::make_unique<Buffer>(c, pair.bytes)};
    Buffer scratch(c, needs.scratch_bytes);
    if (build_fails("quadtree"))
        throw ConstructionRefused("CUGEO_GEOMETRY_CUDA_TEST_CANDIDATE_BUILD_FAILURE failed the quadtree build");
    auto* words = at<Words>(staging, words_at);
    const qt::BuildStorage storage{
        {at<uint64_t>(*pairs[0], codes_at), at<uint64_t>(*pairs[1], codes_at)},
        {at<uint64_t>(*pairs[0], rows_at), at<uint64_t>(*pairs[1], rows_at)},
        needs.item_bytes,
        scratch.address,
        needs.scratch_bytes,
        &words->error,
        &words->active_rows};
    checkpoint(cancel);
    qt::BuildResult built{};
    const bool refuse = build_fails("quadtree_launch");
    if (refuse) cugeo_geometry_cuda::index::kernel_launch_testing::refuse_launch(1);
    const auto status = qt::build_async(context, input, storage, &built);
    if (refuse) cugeo_geometry_cuda::index::kernel_launch_testing::refuse_launch(0);
    if (status) {
        // A sticky error fails this synchronize and propagates.
        synchronize(c);
        require(status != CUGEO_GEOMETRY_CUDA_PRIMITIVE_CAPACITY, CUGEO_GEOMETRY_CUDA_CAPACITY,
                "quadtree candidate index does not fit");
        if (built.refused) throw ConstructionRefused("quadtree candidate index build failed");
        throw Failure(CUGEO_GEOMETRY_CUDA_DEVICE_ERROR, "quadtree candidate index build failed");
    }
    stats->kernel_launches = add(stats->kernel_launches, 3);
    ++stats->primitive_calls;
    // The build writes both words but not the padding after them.
    constexpr auto written = offsetof(Words, error) + sizeof(uint32_t);
    Words host{};
    download(c, &host, words, written);
    stats->d2h_bytes = add(stats->d2h_bytes, written);
    ++stats->scalar_reads;
    synchronize(c);
    if (host.error) throw ConstructionRefused("quadtree candidate index build failed");
    overlay->retained = std::move(pairs[built.selected_buffer]);
    overlay->quadtree = built.payload;
    built_depth.store(built.payload.max_depth, std::memory_order_relaxed);
    built_leaf.store(built.payload.leaf_capacity, std::memory_order_relaxed);
    overlay->quadtree.retained_bytes = overlay->retained->bytes;
    overlay->quadtree.build_peak_bytes =
        add(add(overlay->retained->bytes, pairs[built.selected_buffer ^ 1u]->bytes),
            add(scratch.bytes, staging.bytes));
    overlay->quadtree_owner = {&overlay->quadtree, overlay->retained->address,
                               overlay->retained->bytes, rows, context.context, context.device};
    overlay->quadtree.owner = {overlay.get(), retain, release, owns};
    overlay->view = qt::make_candidate_view(&overlay->quadtree,
                                            {index->identity.hi, index->identity.lo, 0, rows}, 1,
                                            rows, host.active_rows);
    index->quadtree_overlay = std::move(overlay);
    return *index->quadtree_overlay;
}

CandidateChoice choose_candidate_strategy(Context* c, Index* right,
                                          const cugeo_geometry_cuda_prepared_view& right_view,
                                          const CandidateProbe& probe, void* cancel,
                                          cugeo_geometry_cuda_stats* stats) {
    namespace ix = cugeo_geometry_cuda::index;
    const ix::CandidateSelectionInputs inputs{
        forced_candidate_strategy(),
        probe.dwithin ? ix::CandidateOperationShape::ExpandedEnvelope
                      : ix::CandidateOperationShape::EnvelopeOverlap,
        right->family_mask == CUGEO_GEOMETRY_CUDA_FAMILY_POINT ? ix::CandidateFamilyShape::Point
                                                 : ix::CandidateFamilyShape::GeneralBounds,
        probe.count,
        right->rows,
        probe.radius < FLT_MAX,
        bool(right->packed_str_overlay)};
    bool built = false;
    const auto decision = ix::select_candidate_strategy(
        inputs,
        {[&] { return right_facts(c, right, right_view, stats); },
         [&] { return packed_str_footprint(c, right, probe); },
         [&](CandidateIndexKind kind) {
             const bool held = kind == CandidateIndexKind::Quadtree
                                   ? bool(right->quadtree_overlay)
                                   : bool(right->packed_str_overlay);
             auto failure = CandidateDeclineReason::None;
             const auto* overlay = overlay_of(c, right, right_view, kind, cancel, stats, &failure);
             built = overlay && !held;
             return ix::CandidateBuild{failure, overlay && overlay->extent.clamped};
         }});
    switch (decision.selected) {
        case CandidateIndexKind::PackedStr:
            return {decision.selected, decision.decline, right->packed_str_overlay.get(), built};
        case CandidateIndexKind::Quadtree:
            return {decision.selected, decision.decline, right->quadtree_overlay.get(), built};
        default:
            return {CandidateIndexKind::BinaryBvh, decision.decline};
    }
}

namespace overlay_testing {
void set_overlay_config(qt::Config config) noexcept {
    overlay_depth.store(config.max_depth, std::memory_order_relaxed);
    overlay_leaf.store(config.leaf_capacity, std::memory_order_relaxed);
    built_depth.store(0, std::memory_order_relaxed);
    built_leaf.store(0, std::memory_order_relaxed);
}

qt::Config built_overlay_config() noexcept {
    return {built_depth.load(std::memory_order_relaxed), built_leaf.load(std::memory_order_relaxed)};
}
}  // namespace overlay_testing

}  // namespace cugeo_geometry_cuda::cuda_cpp
