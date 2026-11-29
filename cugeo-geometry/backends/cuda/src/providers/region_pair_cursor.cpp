// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "candidate_strategy.hpp"
#include "fragment_internal.hpp"
#include "region_pair_topology.hpp"

#include "../device/region_pair_candidates.h"
#include "../device/region_pair_cursor.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>

namespace cugeo_geometry_cuda::cuda_cpp {
namespace {

using cugeo_geometry_cuda::index::CandidateDeclineReason;
using cugeo_geometry_cuda::index::CandidateIndexKind;
using cugeo_geometry_cuda::index::CandidateStatus;

// Packed-STR or quadtree candidates of the left domain from the right
// index's overlay: a query box per left row, the planned batch cursor over
// them with its storage, and one page of (query, row) pairs with their flags
// and compaction. The first candidate pass creates the batch cursor; it is
// destroyed, which drains `stream`, before the buffer is released.
struct OverlayWorkspace {
    CandidateIndexKind kind = CandidateIndexKind::PackedStr;
    const cugeo_geometry_cuda::index::CandidateIndexView* view = nullptr;
    double magnitude = 0., widen = 0.;
    std::unique_ptr<Buffer> buffer;
    cugeo_geometry_cuda::index::CandidateBox* boxes = nullptr;
    void* storage = nullptr;
    uint64_t storage_bytes = 0;
    uint64_t page = 0;
    uint64_t* queries = nullptr;
    uint64_t* rows = nullptr;
    uint8_t* flags = nullptr;
    void* scratch = nullptr;
    size_t scratch_bytes = 0;
    cugeo_geometry_cuda::index::CandidateBatchCursor batch;
    void* stream = nullptr;
    bool built = false;  // this cursor built the overlay
    ~OverlayWorkspace() { cugeo_geometry_cuda::index::destroy_candidate_batch_cursor(&batch, stream); }
};

// Execution: creation derives the cursor topology of each side (once for a
// self-join, whose two sides are one index) and counts every left row's
// bbox candidates in the right index's BVH, or the packed-STR or quadtree
// overlay candidate selection chooses (key-ordered for STRICT_ASCENDING), once. Each batch
// then takes the longest run of left rows whose candidates fit the batch
// budget, materializes them, refines them and compacts the matches. Pages copy
// matches out; a left row completes when its batch is fully emitted.
// First match counts nothing: each batch is a run of at most `budget` left
// rows, each walked on the BVH until its first match, and the cursor's
// candidate totals count left rows instead.
struct RegionPairCursor {
    static constexpr uint64_t kMirrorBytes = sizeof(cugeo_geometry_cuda_region_pair_control);
    Context* owner;
    Index* left;
    Index* right;
    cugeo_geometry_cuda_region_pair_request request;
    cugeo_geometry_cuda_prepared_view left_view{};
    cugeo_geometry_cuda_prepared_view right_view{};
    void* cancel;
    std::unique_ptr<PinnedMirror> mirror;
    std::unique_ptr<Buffer> storage;
    std::unique_ptr<Buffer> batch;
    cugeo_geometry_cuda_region_pair_control* control = nullptr;
    cugeo_geometry_cuda_region_pair_topology left_topology{};
    cugeo_geometry_cuda_region_pair_topology right_topology{};
    std::unique_ptr<OverlayWorkspace> workspace;  // null when the BVH runs
    CandidateReport candidates_ran;
    uint64_t* offsets = nullptr;
    void* count_scratch = nullptr;
    size_t count_scratch_bytes = 0;
    cugeo_geometry_cuda_region_pair_candidate* candidates = nullptr;
    cugeo_geometry_cuda_region_pair_candidate* matches = nullptr;
    uint8_t* flags = nullptr;
    cugeo_geometry_cuda_region_pair_candidate* refusals = nullptr;  // writes_refusals only
    uint8_t* refused_flags = nullptr;
    uint64_t refused_written = 0;  // entries of the caller's refused id arrays this next
    void* refine_scratch = nullptr;
    size_t refine_scratch_bytes = 0;
    uint64_t budget = 0;
    uint64_t total_candidates = 0;    // whole left domain, from the count pass
    uint64_t batched_candidates = 0;  // of the batches run so far
    uint64_t offset = 0;
    uint64_t batch_end = 0;
    uint64_t batch_matches = 0;
    uint64_t batch_emitted = 0;
    bool batch_ready = false;
    uint64_t host_bytes = 0;
    uint64_t retained_index_bytes = 0;
    uint64_t index_reuse_count = 0;
    uint32_t state = CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE;
    cugeo_geometry_cuda_status status = CUGEO_GEOMETRY_CUDA_SUCCESS;

    RegionPairCursor(Context* c, Index* l, Index* r,
                     const cugeo_geometry_cuda_region_pair_request& q, void* token)
        : owner(c), left(l), right(r), request(q), cancel(token) {
        mirror = std::make_unique<PinnedMirror>(c, kMirrorBytes);
        c->reserve_host(sizeof(RegionPairCursor), "region-pair cursor metadata exceeds host budget");
        host_bytes = sizeof(RegionPairCursor);
    }
    ~RegionPairCursor() { owner->release_host(host_bytes); }
};

// ST_DWithin's observable mixed-SRID prefix is not its SQL name.
const char* operation_name(uint32_t operation) {
    switch (operation) {
        case CUGEO_GEOMETRY_CUDA_CONTAINS: return "ST_Contains";
        case CUGEO_GEOMETRY_CUDA_WITHIN: return "ST_Within";
        case CUGEO_GEOMETRY_CUDA_COVERS: return "ST_Covers";
        case CUGEO_GEOMETRY_CUDA_COVERED_BY: return "ST_CoveredBy";
        case CUGEO_GEOMETRY_CUDA_TOUCHES: return "ST_Touches";
        case CUGEO_GEOMETRY_CUDA_DWITHIN: return "LWGEOM_dwithin";
        default: return "ST_Intersects";
    }
}

// ST_DWithin measures distances and reads no topology.
bool needs_topology(uint32_t operation) { return operation != CUGEO_GEOMETRY_CUDA_DWITHIN; }

// Every topology operation but ST_Intersects reads each areal ring's
// interior side.
bool needs_ring_sides(uint32_t operation) {
    return operation != CUGEO_GEOMETRY_CUDA_INTERSECTS && needs_topology(operation);
}

bool first_match(const RegionPairCursor* cursor) {
    return cursor->request.flags & CUGEO_GEOMETRY_CUDA_REGION_PAIR_FIRST_MATCH;
}

// A first-match cursor that writes refused pairs to the caller's arrays.
bool writes_refusals(const RegionPairCursor* cursor) {
    return cursor->request.refused_left_ids != nullptr;
}

cugeo_geometry_cuda_region_pair_predicate predicate_of(const cugeo_geometry_cuda_region_pair_request& request) {
    const bool dwithin = request.operation == CUGEO_GEOMETRY_CUDA_DWITHIN;
    return {request.operation,
            dwithin && (request.flags & CUGEO_GEOMETRY_CUDA_REGION_PAIR_RIGHT_FIRST) ? 1u : 0u,
            dwithin ? request.radius : 0.};
}



void validate_request(Context* c, RegionPairCursor* cursor) {
    const auto& request = cursor->request;
    auto* left = cursor->left;
    auto* right = cursor->right;
    const bool keyed =
        request.key_relation == CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_STRICT_ASCENDING;
    require(same_identity(request.expected_left_identity, left->identity) &&
                same_identity(request.expected_right_identity, right->identity),
            CUGEO_GEOMETRY_CUDA_STALE_RESOURCE,
            "region-pair prepared identity does not match expected geometry version");
    require(!keyed || (request.expected_key_version_hi == right->key_hi &&
                       request.expected_key_version_lo == right->key_lo),
            CUGEO_GEOMETRY_CUDA_STALE_RESOURCE,
            "region-pair prepared keys do not match expected key version");
    require(request.left_offset <= left->rows &&
                request.left_count <= left->rows - request.left_offset,
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
            "region-pair left domain is outside the prepared index");
    region_pair_view(c, left, &cursor->left_view);
    if (right == left) {
        cursor->right_view = cursor->left_view;
    } else {
        region_pair_view(c, right, &cursor->right_view);
    }
    const auto& view = cursor->right_view;
    require(!right->rows || (view.tree && view.order && view.tree_leaves),
            CUGEO_GEOMETRY_CUDA_DEVICE_ERROR, "prepared region view lacks its tree");
    require(!keyed || !right->rows ||
                (view.regions.ids && view.regions.id_valid),
            CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
            "prepared region view lacks self-join keys");
    // Each ordered row pair can become at most one bbox/key/refinement/match
    // event. Each left row visits at most the complete binary tree once. Prove
    // those cumulative bounds up front so device telemetry cannot wrap.
    (void)mul(request.left_count, right->rows);
    if (right->rows) {
        const auto tree_nodes = add(view.tree_leaves, view.tree_leaves - 1);
        (void)mul(request.left_count, tree_nodes);
    }
}

[[noreturn]] void raise_label_error(Context* c, RegionPairCursor* cursor,
                                     LabelMismatch const& bad, cugeo_geometry_cuda_stats* stats) {
    uint8_t families[2]{};
    download(c, &families[0], cursor->left_view.regions.families + bad.left_row, 1);
    download(c, &families[1], cursor->right_view.regions.families + bad.right_row, 1);
    synchronize(c);
    stats->d2h_bytes = add(stats->d2h_bytes, 2);
    stats->scalar_reads = add(stats->scalar_reads, 2);
    const bool right_first = cursor->request.flags & CUGEO_GEOMETRY_CUDA_REGION_PAIR_RIGHT_FIRST;
    const int order[2]{right_first ? 1 : 0, right_first ? 0 : 1};
    const int32_t srids[2]{bad.left, bad.right};
    char message[256]{};
    std::snprintf(message, sizeof(message),
                  "%s: Operation on mixed SRID geometries (%s, %d) != (%s, %d)",
                  operation_name(cursor->request.operation), region_family_name(families[order[0]]),
                  int(srids[order[0]]), region_family_name(families[order[1]]),
                  int(srids[order[1]]));
    throw Failure(CUGEO_GEOMETRY_CUDA_CRS_MISMATCH, message);
}

// NULL suppresses value errors; Covers also suppresses EMPTY before labels.
void value_errors(Context* c, RegionPairCursor* cursor, cugeo_geometry_cuda_stats* stats) {
    const auto& request = cursor->request;
    auto* left = cursor->left;
    auto* right = cursor->right;
    const bool negative = request.operation == CUGEO_GEOMETRY_CUDA_DWITHIN && request.radius < 0;
    const bool keyed = request.key_relation == CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_STRICT_ASCENDING;
    if (!request.left_count || !right->rows) return;
    if (left->identity.srid_mode==CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE || right->identity.srid_mode==CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE ||
        (request.operation==CUGEO_GEOMETRY_CUDA_COVERS && left->identity.srid!=right->identity.srid)) {
        const auto& l=cursor->left_view.regions;const auto& r=cursor->right_view.regions;
        const auto nonempty=uint32_t(request.operation==CUGEO_GEOMETRY_CUDA_COVERS);
        std::optional<LabelMismatch> bad;
        bool present=false;
        if (keyed) {
            size_t bytes=0;
            const auto queried=cugeo_geometry_cuda_cpp_region_pair_label_guard(&cursor->left_view,&cursor->right_view,
                request.left_offset,request.left_count,request.operation,nullptr,nullptr,&bytes,nullptr,c->stream);
            require(queried!=kRegionLabelOverflow,CUGEO_GEOMETRY_CUDA_CAPACITY,"keyed SRID label domain byte/count overflow");
            launched(queried,"keyed SRID label scratch query failed");
            Layout layout;
            const auto control_at=layout.slot(sizeof(cugeo_geometry_cuda_region_label_control));
            const auto scratch_at=layout.slot(std::max<size_t>(bytes,1));
            Buffer storage(c,layout.bytes);
            Drain drain{c};
            auto* control=at<cugeo_geometry_cuda_region_label_control>(storage,control_at);
            cugeo_geometry_cuda_region_pair_work work{};
            launched(cugeo_geometry_cuda_cpp_region_pair_label_guard(&cursor->left_view,&cursor->right_view,
                request.left_offset,request.left_count,request.operation,control,
                at<uint8_t>(storage,scratch_at),&bytes,&work,c->stream),"keyed SRID label guard failed");
            stats->kernel_launches=add(stats->kernel_launches,work.launches);
            stats->primitive_calls=add(stats->primitive_calls,work.primitive_calls);
            cugeo_geometry_cuda_region_label_control host{};
            download(c,&host,control,sizeof(host));drain.retire();
            stats->d2h_bytes=add(stats->d2h_bytes,sizeof(host));++stats->scalar_reads;
            present=host.present!=0;
            if (host.mixed) bad=LabelMismatch{host.left,host.right,host.left_row,host.right_row};
        } else {
            const auto bounds=label_bounds(c,std::array<cugeo_geometry_cuda_srid_domain,2>{{{l.states,l.row_srid,left->identity.srid,nonempty,request.left_offset,request.left_count},{r.states,r.row_srid,right->identity.srid,nonempty,0,right->rows}}},stats);
            present=bounds[0].min_row!=UINT64_MAX && bounds[1].min_row!=UINT64_MAX;
            bad=label_mismatch(bounds);
        }
        if (present) {
            require(!(request.operation==CUGEO_GEOMETRY_CUDA_DWITHIN && request.radius<0),
                    CUGEO_GEOMETRY_CUDA_NEGATIVE_RADIUS,"Tolerance cannot be less than zero\n");
        }
        if (bad) raise_label_error(c, cursor, *bad, stats);
        return;
    }
    const bool mixed = left->identity.srid != right->identity.srid;
    if (!(negative || mixed) || !request.left_count || !right->rows) return;
    const auto search = [&](uint64_t* found, void* scratch, size_t* bytes,
                            cugeo_geometry_cuda_region_pair_work* work) {
        return cugeo_geometry_cuda_cpp_region_pair_first_present(&cursor->left_view, request.left_offset,
                                                   request.left_count, &cursor->right_view,
                                                   found, scratch, bytes, work, c->stream);
    };
    size_t scratch_bytes = 0;
    submitted(search(nullptr, nullptr, &scratch_bytes, nullptr));
    Layout layout;
    const auto rows_at = layout.slot(2 * sizeof(uint64_t));
    const auto scratch_at = layout.slot(scratch_bytes);
    Buffer storage(c, layout.bytes);
    auto* rows = at<uint64_t>(storage, rows_at);
    cugeo_geometry_cuda_region_pair_work work{};
    const auto status = search(rows, at<uint8_t>(storage, scratch_at), &scratch_bytes, &work);
    add_pass_work(stats, work);
    submitted(status);
    auto* first = cursor->mirror->as<uint64_t>();
    download(c, first, rows, 2 * sizeof(uint64_t));
    stats->d2h_bytes = add(stats->d2h_bytes, 2 * sizeof(uint64_t));
    ++stats->scalar_reads;
    synchronize(c);
    if (first[0] == UINT64_MAX || first[1] == UINT64_MAX) return;
    // ST_DWithin raises a negative radius before the SRID check.
    require(!negative, CUGEO_GEOMETRY_CUDA_NEGATIVE_RADIUS, "Tolerance cannot be less than zero\n");
    raise_label_error(c, cursor,
        LabelMismatch{left->identity.srid, right->identity.srid, first[0], first[1]}, stats);
}

const cugeo_geometry_cuda_region_pair_control& read_control(Context* c,
                                              RegionPairCursor* cursor,
                                              cugeo_geometry_cuda_stats* stats) {
    auto* host = cursor->mirror->as<cugeo_geometry_cuda_region_pair_control>();
    download(c, host, cursor->control, sizeof(*host));
    stats->d2h_bytes = add(stats->d2h_bytes, sizeof(*host));
    ++stats->scalar_reads;
    synchronize(c);
    // Refinement of a faulted page's rows may also leave the numeric envelope.
    require(!host->candidate_fault, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
            "region-pair candidate pages differ from their plan");
    if (host->error == CUGEO_GEOMETRY_CUDA_REGION_PAIR_UNSUPPORTED_NUMERIC) {
        char message[256]{};
        std::snprintf(
            message, sizeof(message),
            "%s source pair (%llu, %llu) exceeds the exact region numeric envelope",
            operation_name(cursor->request.operation),
            static_cast<unsigned long long>(host->error_left),
            static_cast<unsigned long long>(host->error_right));
        throw Failure(CUGEO_GEOMETRY_CUDA_UNSUPPORTED, message);
    }
    require(host->error != CUGEO_GEOMETRY_CUDA_REGION_PAIR_CANDIDATE_MISMATCH, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
            "region-pair candidates differ from their count");
    require(host->error == CUGEO_GEOMETRY_CUDA_REGION_PAIR_OK, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
            "region-pair cursor reported an unknown device error");
    return *host;
}

// Releases the overlay of `kind` when this cursor built it, so the BVH has the
// room it had before the cursor; an overlay built earlier stays with the
// index.
void release_built(RegionPairCursor* cursor, CandidateIndexKind kind, bool built) {
    if (!built) return;
    (kind == CandidateIndexKind::Quadtree ? cursor->right->quadtree_overlay
                                          : cursor->right->packed_str_overlay)
        .reset();
}

// The refinement batch of `budget` candidates (first match: left rows): the
// candidates, their matches, their flags and the refinement's scratch, and
// for a first match that writes refusals their staging and flags.
struct BatchLayout {
    Layout layout;
    uint64_t candidates_at = 0, matches_at = 0, flags_at = 0, scratch_at = 0;
    uint64_t refusals_at = 0, refused_flags_at = 0;
    size_t scratch_bytes = 0;
};
BatchLayout batch_layout(Context* c, const RegionPairCursor* cursor, uint64_t budget) {
    BatchLayout out;
    if (first_match(cursor)) {
        submitted(cugeo_geometry_cuda_cpp_region_pair_first_match(
            &cursor->left_view, &cursor->left_topology, &cursor->right_view,
            &cursor->right_topology, 0, 0, budget, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, &out.scratch_bytes, cursor->control, nullptr, c->stream));
    } else {
        submitted(cugeo_geometry_cuda_cpp_region_pair_refine(
            &cursor->left_view, &cursor->left_topology, &cursor->right_view,
            &cursor->right_topology, predicate_of(cursor->request), nullptr, budget, nullptr,
            nullptr, nullptr, &out.scratch_bytes, cursor->control, nullptr, c->stream));
    }
    out.candidates_at = out.layout.slot(mul(budget, sizeof(cugeo_geometry_cuda_region_pair_candidate)));
    out.matches_at = out.layout.slot(mul(budget, sizeof(cugeo_geometry_cuda_region_pair_candidate)));
    out.flags_at = out.layout.slot(cugeo_geometry_cuda_region_pair_flag_bytes(budget));
    out.scratch_at = out.layout.slot(out.scratch_bytes);
    if (writes_refusals(cursor)) {
        out.refusals_at = out.layout.slot(mul(budget, sizeof(cugeo_geometry_cuda_region_pair_candidate)));
        out.refused_flags_at = out.layout.slot(cugeo_geometry_cuda_region_pair_flag_bytes(budget));
    }
    return out;
}

// A batch's share of `room`: at most output_rows candidates (the row bound
// of every result this context publishes) and an eighth of the room, at
// least one.
uint64_t batch_share(const Context* c, const RegionPairCursor* cursor, uint64_t room) {
    const uint64_t per_candidate =
        2 * sizeof(cugeo_geometry_cuda_region_pair_candidate) + 1 +
        (needs_ring_sides(cursor->request.operation) ? kRegionPairRelateBytesPerCandidate : 0) +
        (writes_refusals(cursor) ? sizeof(cugeo_geometry_cuda_region_pair_candidate) + 1 : 0);
    return std::max<uint64_t>(1, std::min(c->options.output_rows, room / 8 / per_candidate));
}

// The cursor's left domain as selection probes it.
CandidateProbe probe_of(Context* c, const RegionPairCursor* cursor) {
    const auto& request = cursor->request;
    return {request.left_count, request.operation == CUGEO_GEOMETRY_CUDA_DWITHIN, request.radius,
            [c, cursor](uint64_t room) {
                return batch_layout(c, cursor, batch_share(c, cursor, room)).layout.bytes;
            }};
}

// The workspace of the packed STR or quadtree choose_candidate_strategy
// chooses, else null; *decline is the choice's, or Capacity when the
// workspace does not fit or the batch cursor's requirement query returns
// Capacity (its sizes overflow or a count is past a primitive's limits). Any
// other failed requirement query throws its class (candidate_status) and
// keeps a published overlay with the index.
// The first page is workspace_page of the room the context measures, the
// page admission charges. A workspace that does not fit retries at half the
// page, but not below a floor of min(that first page, max(1, the right
// index's rows)): the right row count is the most pairs one query row can
// have, as both overlays hold one entry per right row. The call declines
// with Capacity once a page of the floor does not fit.
// A Capacity decline releases the overlay as release_built does.
std::unique_ptr<OverlayWorkspace> overlay_workspace(Context* c, RegionPairCursor* cursor,
                                                    CandidateDeclineReason* decline,
                                                    cugeo_geometry_cuda_stats* stats) {
    const auto choice = choose_candidate_strategy(c, cursor->right, cursor->right_view,
                                                  probe_of(c, cursor), cursor->cancel, stats);
    *decline = choice.decline;
    if (!choice.overlay) return nullptr;
    const auto kind = choice.kind;
    const bool quadtree = kind == CandidateIndexKind::Quadtree;
    const bool built = choice.built;
    try {
        const auto& overlay = *choice.overlay;
        auto workspace = std::make_unique<OverlayWorkspace>();
        workspace->kind = kind;
        workspace->built = built;
        workspace->view = &overlay.view;
        workspace->magnitude = overlay.extent.magnitude;
        // The quadtree holds each row's min corner, which a query box meets
        // only once its min sides extend by the largest row side.
        workspace->widen = quadtree ? overlay.extent.side : 0.;
        workspace->stream = c->stream;
        const auto rows = cursor->request.left_count;
        cugeo_geometry_cuda::index::CandidateCursorRequirements required{};
        const auto status = cugeo_geometry_cuda::index::candidate_batch_requirements(
            *workspace->view, rows, cugeo_geometry_cuda::index::CandidateBatchPaging::Planned, &required);
        require(status == CandidateStatus::Success, candidate_status(status),
                "candidate index batch cursor size query failed");
        require(required.bytes && required.alignment <= 256, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
                "candidate index has no planned batch cursor");
        auto page = workspace_page(c, c->cap(0), rows, required.bytes);
        const auto floor = std::min(page, std::max<uint64_t>(1, cursor->right->rows));
        WorkspaceLayout layout;
        for (;; page = std::max(floor, page / 2)) {
            layout = workspace_layout(c, rows, required.bytes, page);
            try {
                workspace->buffer = std::make_unique<Buffer>(c, layout.layout.bytes);
                break;
            } catch (const Failure& failure) {
                if (failure.status != CUGEO_GEOMETRY_CUDA_CAPACITY || page == floor) throw;
            }
        }
        workspace->page = page;
        workspace->scratch_bytes = layout.scratch_bytes;
        auto& buffer = *workspace->buffer;
        workspace->boxes = at<cugeo_geometry_cuda::index::CandidateBox>(buffer, layout.boxes_at);
        workspace->storage = at<uint8_t>(buffer, layout.storage_at);
        workspace->storage_bytes = required.bytes;
        workspace->queries = at<uint64_t>(buffer, layout.queries_at);
        workspace->rows = at<uint64_t>(buffer, layout.rows_at);
        workspace->flags = at<uint8_t>(buffer, layout.flags_at);
        workspace->scratch = at<uint8_t>(buffer, layout.scratch_at);
        return workspace;
    } catch (const Failure& failure) {
        if (failure.status != CUGEO_GEOMETRY_CUDA_CAPACITY) throw;
        // build_packed_str and quadtree_overlay drain the stream before they
        // publish an overlay.
        release_built(cursor, kind, built);
        *decline = CandidateDeclineReason::Capacity;
        return nullptr;
    }
}

// The batch cursor's work since `before`.
cugeo_geometry_cuda::index::CandidateWork since(const cugeo_geometry_cuda::index::CandidateWork& now,
                                  const cugeo_geometry_cuda::index::CandidateWork& before) {
    return {now.kernel_launches - before.kernel_launches,
            now.primitive_calls - before.primitive_calls, now.scalar_reads - before.scalar_reads,
            now.d2h_bytes - before.d2h_bytes};
}

// Pages the overlay's candidates of domain rows [begin, end) into the
// workspace page, calling `screen` with each page's pair count, and adds the
// work the batch cursor reports to `stats`. The batch cursor plans the rows
// in consecutive ranges of at most candidate_batch_plan_limit, one device
// read each; its pages read nothing, so a page that disagrees with its plan
// reports through control->candidate_fault. Cancellation is checked before
// each plan and each page.
template <class Screen>
void page_overlay(Context* c, RegionPairCursor* cursor, uint64_t begin, uint64_t end,
                  cugeo_geometry_cuda_stats* stats, Screen&& screen) {
    using cugeo_geometry_cuda::index::CandidateBatchPaging;
    auto& workspace = *cursor->workspace;
    auto& batch = workspace.batch;
    const auto before =
        batch.state == cugeo_geometry_cuda::index::CandidateCursorState::Empty ? cugeo_geometry_cuda::index::CandidateWork{}
                                                                 : batch.work;
    try {
        if (batch.state == cugeo_geometry_cuda::index::CandidateCursorState::Empty) {
            cugeo_geometry_cuda::index::CandidateBatchQueries queries{workspace.boxes,
                                                        cursor->request.left_count};
            queries.paging = CandidateBatchPaging::Planned;
            const auto status = cugeo_geometry_cuda::index::create_candidate_batch_cursor(
                *workspace.view, workspace.view->owner, workspace.view->generation, queries,
                workspace.storage, workspace.storage_bytes, c->stream, &batch);
            require(status == CandidateStatus::Success, candidate_status(status),
                    "region-pair candidate index did not start");
        }
        for (auto first = begin; first < end;) {
            const auto rows = std::min(end - first, cugeo_geometry_cuda::index::candidate_batch_plan_limit);
            checkpoint(cursor->cancel);
            uint64_t pages = 0;
            auto status = cugeo_geometry_cuda::index::candidate_batch_cursor_plan(
                &batch, first, rows, workspace.page, &pages, c->stream);
            require(status == CandidateStatus::Success || status == CandidateStatus::Done,
                    candidate_status(status), "region-pair candidate index failed");
            for (uint64_t page = 0; page < pages; ++page) {
                checkpoint(cursor->cancel);
                uint64_t count = 0;
                status = cugeo_geometry_cuda::index::candidate_batch_cursor_page(
                    &batch, workspace.queries, workspace.rows, &count,
                    &cursor->control->candidate_fault, c->stream);
                require(status == CandidateStatus::Success || status == CandidateStatus::Done,
                        candidate_status(status), "region-pair candidate index failed");
                screen(count);
            }
            first += rows;
        }
    } catch (...) {
        add_work(stats, since(batch.work, before));
        throw;
    }
    add_work(stats, since(batch.work, before));
}

// Creation-time topology and, unless first match, the candidate prefix over
// the left domain, from the strategy overlay_workspace chooses or, without
// `select`, the BVH with Capacity.
void prepare_storage(Context* c, RegionPairCursor* cursor, cugeo_geometry_cuda_stats* stats,
                     bool select = true) {
    const auto rows = cursor->request.left_count;
    const bool self = cursor->left == cursor->right;
    const bool counted = !first_match(cursor);
    const auto predicate = predicate_of(cursor->request);
    if (counted)
        submitted(cugeo_geometry_cuda_cpp_region_pair_count(
            &cursor->left_view, &cursor->left_topology, &cursor->right_view,
            &cursor->right_topology, cursor->request.left_offset, rows,
            cursor->request.key_relation, predicate, nullptr, nullptr,
            &cursor->count_scratch_bytes, nullptr, nullptr, c->stream));
    Layout layout;
    const auto control_at = layout.slot(sizeof(cugeo_geometry_cuda_region_pair_control));
    const bool topology = needs_topology(cursor->request.operation);
    const bool sides = needs_ring_sides(cursor->request.operation);
    const auto left_slots = plan_region_pair_topology(layout, cursor->left_view, topology, sides);
    const auto right_slots =
        self ? left_slots : plan_region_pair_topology(layout, cursor->right_view, topology, sides);
    const auto offsets_at = counted ? layout.slot(mul(add(rows, 1), sizeof(uint64_t))) : 0;
    const auto scratch_at = counted ? layout.slot(cursor->count_scratch_bytes) : 0;
    cursor->storage = std::make_unique<Buffer>(c, layout.bytes);
    auto& storage = *cursor->storage;
    cursor->control = at<cugeo_geometry_cuda_region_pair_control>(storage, control_at);
    cursor->left_topology = bind_region_pair_topology(storage, left_slots, topology, sides);
    cursor->right_topology = bind_region_pair_topology(storage, right_slots, topology, sides);
    if (counted) {
        cursor->offsets = at<uint64_t>(storage, offsets_at);
        cursor->count_scratch = at<uint8_t>(storage, scratch_at);
    }

    submitted(cugeo_geometry_cuda_cpp_region_pair_reset(cursor->control, c->stream));
    checkpoint(cursor->cancel);
    cugeo_geometry_cuda_region_pair_work work{};
    if (topology) {
        const auto status = cugeo_geometry_cuda_cpp_region_pair_topology(
            &cursor->left_view, &cursor->left_topology, &work, c->stream);
        add_pass_work(stats, work);
        submitted(status);
        if (!self) {
            checkpoint(cursor->cancel);
            work = {};
            const auto right = cugeo_geometry_cuda_cpp_region_pair_topology(
                &cursor->right_view, &cursor->right_topology, &work, c->stream);
            add_pass_work(stats, work);
            submitted(right);
        }
    }
    checkpoint(cursor->cancel);
    if (!counted) {
        cursor->candidates_ran = candidate_report(CandidateIndexKind::BinaryBvh,
                                                  CandidateDeclineReason::None);
        return;
    }
    auto decline = CandidateDeclineReason::Capacity;
    if (select) cursor->workspace = overlay_workspace(c, cursor, &decline, stats);
    cursor->candidates_ran = candidate_report(
        cursor->workspace ? cursor->workspace->kind : CandidateIndexKind::BinaryBvh, decline);
    work = {};
    if (!cursor->workspace) {
        const auto status = cugeo_geometry_cuda_cpp_region_pair_count(
            &cursor->left_view, &cursor->left_topology, &cursor->right_view,
            &cursor->right_topology, cursor->request.left_offset, rows,
            cursor->request.key_relation, predicate, cursor->offsets, cursor->count_scratch,
            &cursor->count_scratch_bytes, cursor->control, &work, c->stream);
        add_pass_work(stats, work);
        submitted(status);
        return;
    }
    submitted(cugeo_geometry_cuda_cpp_region_pair_candidate_queries(
        &cursor->left_view, cursor->request.left_offset, rows, cursor->request.key_relation,
        predicate, cursor->workspace->magnitude, cursor->workspace->widen,
        cursor->workspace->boxes, cursor->offsets, c->stream));
    ++stats->kernel_launches;
    page_overlay(c, cursor, 0, rows, stats, [&](uint64_t count) {
        submitted(cugeo_geometry_cuda_cpp_region_pair_candidate_screen(
            &cursor->left_view, &cursor->left_topology, &cursor->right_view,
            &cursor->right_topology, cursor->request.left_offset, 0,
            cursor->request.key_relation, predicate, cursor->workspace->queries,
            cursor->workspace->rows, count, 0, 0, cursor->offsets + 1, nullptr, nullptr,
            c->stream));
        ++stats->kernel_launches;
    });
    const auto status =
        cugeo_geometry_cuda_cpp_region_pair_total(cursor->offsets, rows, cursor->count_scratch,
                                    cursor->count_scratch_bytes, cursor->control, &work, c->stream);
    add_pass_work(stats, work);
    submitted(status);
}

// A batch stages its share of the room left for new allocations, but always
// one complete left row and never more than the candidates counted. Batches
// only bound memory: each one ends on its slowest pair, so fewer batches
// finish sooner.
void prepare_batch(Context* c, RegionPairCursor* cursor,
                   const cugeo_geometry_cuda_region_pair_control& counted) {
    const auto share = batch_share(c, cursor, c->cap(0));
    cursor->total_candidates =
        first_match(cursor) ? cursor->request.left_count : counted.total_candidates;
    cursor->budget = first_match(cursor)
                         ? std::min({cursor->total_candidates, share,
                                     writes_refusals(cursor) ? cursor->request.refused_capacity
                                                             : share})
                         : std::min(counted.total_candidates, std::max(counted.widest_row, share));
    if (!cursor->budget) return;
    const auto budget = cursor->budget;
    const auto layout = batch_layout(c, cursor, budget);
    cursor->refine_scratch_bytes = layout.scratch_bytes;
    cursor->batch = std::make_unique<Buffer>(c, layout.layout.bytes);
    auto& batch = *cursor->batch;
    cursor->candidates = at<cugeo_geometry_cuda_region_pair_candidate>(batch, layout.candidates_at);
    cursor->matches = at<cugeo_geometry_cuda_region_pair_candidate>(batch, layout.matches_at);
    cursor->flags = at<uint8_t>(batch, layout.flags_at);
    cursor->refine_scratch = at<uint8_t>(batch, layout.scratch_at);
    if (writes_refusals(cursor)) {
        cursor->refusals = at<cugeo_geometry_cuda_region_pair_candidate>(batch, layout.refusals_at);
        cursor->refused_flags = at<uint8_t>(batch, layout.refused_flags_at);
    }
    // An overlay's fill that places fewer pairs than its count fails the
    // batch after refinement, which then reads only rows of each index.
    if (cursor->workspace)
        submitted(int(cudaMemsetAsync(cursor->candidates, 0,
                                      budget * sizeof(cugeo_geometry_cuda_region_pair_candidate),
                                      static_cast<cudaStream_t>(c->stream))));
}

// The most pairs the cursor can still emit: the current batch's unemitted
// matches and every candidate no batch has refined yet.
uint64_t emittable(const RegionPairCursor* cursor) {
    const auto pending = cursor->batch_ready
                             ? cursor->batch_matches - cursor->batch_emitted
                             : 0;
    return pending + (cursor->total_candidates - cursor->batched_candidates);
}

// Fills the planned batch's `planned` candidates, domain rows
// [cursor->offset, end), from the overlay, with no read of the device beyond
// the batch cursor's plans, and counts its work in `stats`. Returns its steps
// toward the bound of a next: two per page and one more.
uint64_t fill_overlay(Context* c, RegionPairCursor* cursor, uint64_t end, uint64_t planned,
                      cugeo_geometry_cuda_stats* stats) {
    const auto& request = cursor->request;
    auto& workspace = *cursor->workspace;
    const auto begin = cursor->offset;
    const auto predicate = predicate_of(request);
    submitted(cugeo_geometry_cuda_cpp_region_pair_candidate_screen(
        &cursor->left_view, &cursor->left_topology, &cursor->right_view, &cursor->right_topology,
        request.left_offset, begin, request.key_relation, predicate, nullptr, nullptr, 0, begin,
        end, nullptr, nullptr, cursor->control, c->stream));
    ++stats->kernel_launches;
    uint64_t steps = 0;
    unsigned from = 0;
    page_overlay(c, cursor, begin, end, stats, [&](uint64_t count) {
        submitted(cugeo_geometry_cuda_cpp_region_pair_candidate_screen(
            &cursor->left_view, &cursor->left_topology, &cursor->right_view,
            &cursor->right_topology, request.left_offset, 0, request.key_relation, predicate,
            workspace.queries, workspace.rows, count, 0, 0, nullptr, workspace.flags,
            cursor->control, c->stream));
        ++stats->kernel_launches;
        auto bytes = workspace.scratch_bytes;
        submitted(cugeo_geometry_cuda_cpp_region_pair_candidate_select(
            workspace.queries, workspace.rows, workspace.flags, count, request.left_offset,
            cursor->candidates, planned, from, cursor->control, workspace.scratch, &bytes,
            c->stream));
        ++stats->primitive_calls;
        from ^= 1u;
        steps += 2;
    });
    submitted(cugeo_geometry_cuda_cpp_region_pair_candidate_filled(cursor->control, planned, from, c->stream));
    ++stats->kernel_launches;
    return steps + 1;
}

// Refines the next first-match batch, at most `budget` left rows, as
// run_batch does.
void run_first_match(Context* c, RegionPairCursor* cursor, uint64_t& steps,
                     cugeo_geometry_cuda_stats* stats) {
    const auto& request = cursor->request;
    const auto end =
        cursor->offset + std::min(cursor->budget, request.left_count - cursor->offset);
    checkpoint(cursor->cancel);
    auto scratch_bytes = cursor->refine_scratch_bytes;
    cugeo_geometry_cuda_region_pair_work work{};
    const auto refusals = writes_refusals(cursor);
    const auto status = cugeo_geometry_cuda_cpp_region_pair_first_match(
        &cursor->left_view, &cursor->left_topology, &cursor->right_view,
        &cursor->right_topology, request.left_offset, cursor->offset, end, cursor->candidates,
        cursor->flags, cursor->matches, cursor->refusals, cursor->refused_flags,
        refusals ? request.refused_left_ids + cursor->refused_written : nullptr,
        refusals ? request.refused_right_ids + cursor->refused_written : nullptr,
        cursor->refine_scratch, &scratch_bytes, cursor->control, &work, c->stream);
    add_pass_work(stats, work);
    submitted(status);
    steps += 4;
    const auto refined = read_control(c, cursor, stats);
    require(refined.matches <= end - cursor->offset &&
                refined.refused_batch <= end - cursor->offset,
            CUGEO_GEOMETRY_CUDA_DEVICE_ERROR, "region-pair batch matched more rows than it walked");
    cursor->refused_written += refined.refused_batch;
    cursor->batched_candidates += end - cursor->offset;
    cursor->batch_end = end;
    cursor->batch_matches = refined.matches;
    cursor->batch_emitted = 0;
    cursor->batch_ready = true;
}

// Plans, fills and refines the next batch, counting its work in `stats` and
// its steps toward the bound of a next in `steps`. Returns its candidate
// count; zero for a first-match batch, whose refinements control counts.
uint64_t run_batch(Context* c, RegionPairCursor* cursor, uint64_t& steps,
                   cugeo_geometry_cuda_stats* stats) {
    const auto& request = cursor->request;
    if (first_match(cursor)) {
        run_first_match(c, cursor, steps, stats);
        return 0;
    }
    checkpoint(cursor->cancel);
    submitted(cugeo_geometry_cuda_cpp_region_pair_plan(cursor->offsets, request.left_count,
                                         cursor->offset, cursor->budget,
                                         cursor->control, c->stream));
    ++steps;
    ++stats->kernel_launches;
    const auto planned = read_control(c, cursor, stats);
    const auto end = planned.batch_end;
    const auto candidates = planned.batch_candidates;
    require(end > cursor->offset && end <= request.left_count &&
                candidates <= cursor->budget,
            CUGEO_GEOMETRY_CUDA_DEVICE_ERROR, "region-pair batch plan is malformed");
    checkpoint(cursor->cancel);
    if (cursor->workspace) {
        steps += fill_overlay(c, cursor, end, candidates, stats);
    } else {
        submitted(cugeo_geometry_cuda_cpp_region_pair_fill(
            &cursor->left_view, &cursor->left_topology, &cursor->right_view,
            &cursor->right_topology, request.left_offset, cursor->offset, end,
            request.key_relation, predicate_of(request), cursor->offsets, cursor->candidates,
            cursor->control, c->stream));
        ++stats->kernel_launches;
    }
    ++steps;
    checkpoint(cursor->cancel);
    auto scratch_bytes = cursor->refine_scratch_bytes;
    cugeo_geometry_cuda_region_pair_work work{};
    const auto status = cugeo_geometry_cuda_cpp_region_pair_refine(
        &cursor->left_view, &cursor->left_topology, &cursor->right_view,
        &cursor->right_topology, predicate_of(request), cursor->candidates, candidates,
        cursor->flags, cursor->matches, cursor->refine_scratch, &scratch_bytes,
        cursor->control, &work, c->stream);
    add_pass_work(stats, work);
    submitted(status);
    steps += 2;
    const auto refined = read_control(c, cursor, stats);
    require(refined.matches <= candidates, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
            "region-pair batch matched more pairs than it refined");
    cursor->batched_candidates += candidates;
    cursor->batch_end = end;
    cursor->batch_matches = refined.matches;
    cursor->batch_emitted = 0;
    cursor->batch_ready = true;
    return candidates;
}

}  // namespace

cugeo_geometry_cuda_status region_pair_cursor_create(
    void* context, void* left_resource, void* right_resource,
    const cugeo_geometry_cuda_region_pair_request* request, void* cancel, void** out,
    uint32_t* state, cugeo_geometry_cuda_region_pair_cursor_telemetry* telemetry,
    cugeo_geometry_cuda_stats* stats, cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
    return guarded(diagnostic, [&] {
        auto* c = static_cast<Context*>(context);
        auto* left = static_cast<Index*>(left_resource);
        auto* right = static_cast<Index*>(right_resource);
        Scope scope(c);
        submitted(cugeo_geometry_cuda_cpp_region_pair_ready());
        auto cursor = std::make_unique<RegionPairCursor>(
            c, left, right, *request, cancel);
        stats->runtime_baseline = c->residency();
        AllocationPlan plan(c, stats);
        validate_request(c, cursor.get());
        Drain drain{c};
        if (writes_refusals(cursor.get())) stream_owner(c, request->refused_ids_stream);
        value_errors(c, cursor.get(), stats);
        if (request->left_count && right->rows) {
            prepare_storage(c, cursor.get(), stats);
            auto counted = read_control(c, cursor.get(), stats);
            checkpoint(cancel);
            try {
                prepare_batch(c, cursor.get(), counted);
            } catch (const Failure& failure) {
                // An overlay's workspace and storage hold room the BVH's
                // batch may need; a BVH whose batch does not fit fails.
                if (failure.status != CUGEO_GEOMETRY_CUDA_CAPACITY || !cursor->workspace) throw;
                const auto kind = cursor->workspace->kind;
                const bool built = cursor->workspace->built;
                cursor->workspace.reset();
                cursor->storage.reset();
                cursor->batch.reset();
                release_built(cursor.get(), kind, built);
                prepare_storage(c, cursor.get(), stats, false);
                counted = read_control(c, cursor.get(), stats);
                checkpoint(cancel);
                prepare_batch(c, cursor.get(), counted);
            }
        } else {
            cursor->state = CUGEO_GEOMETRY_CUDA_CURSOR_DONE;
        }
        {
            const cugeo_geometry_cuda::primitives::CallSiteScope site(
                cugeo_geometry_cuda::primitives::CallSite::CreationSynchronize);
            drain.retire();
        }

        telemetry->provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
        telemetry->key_relation = request->key_relation;
        telemetry->left_offset = request->left_offset;
        telemetry->left_count = request->left_count;
        telemetry->index_preparation_count = 1;
        cursor->retained_index_bytes = retained_bytes({left, right});
        telemetry->retained_index_bytes = cursor->retained_index_bytes;
        stats->retained_bytes =
            retained_bytes({left, right},
                           {cursor->storage.get(), cursor->batch.get(),
                            cursor->workspace ? cursor->workspace->buffer.get() : nullptr});
        stats->reused_index = 1;
        stats->context_owned_device_bytes = c->owned;
        stats->observed_peak = c->observed_residency();
        record_index_reuse(right);
        if (left != right) record_index_reuse(left);
        cursor->index_reuse_count = right->reuse_count;
        telemetry->index_reuse_count = cursor->index_reuse_count;
        telemetry->candidate_strategy = cursor->candidates_ran.strategy;
        telemetry->candidate_decline = cursor->candidates_ran.decline;
        *state = cursor->state;
        *out = cursor.release();
    });
}

void region_pair_cursor_destroy(void* context, void* resource) noexcept {
    auto* c = static_cast<Context*>(context);
    CUcontext previous = nullptr;
    cuCtxGetCurrent(&previous);
    cuCtxSetCurrent(c->context);
    int device = 0, independent = 0;
    cugeo_geometry_cuda_cpp_runtime_binding(c->options.device_ordinal, 1, &device,
                              &independent);
    delete static_cast<RegionPairCursor*>(resource);
    cugeo_geometry_cuda_cpp_runtime_binding(device, independent, nullptr, nullptr);
    cuCtxSetCurrent(previous);
}

cugeo_geometry_cuda_status region_pair_cursor_next(
    void* context, void* resource, uint64_t capacity, void** out,
    uint32_t* state, cugeo_geometry_cuda_region_pair_cursor_telemetry* telemetry,
    cugeo_geometry_cuda_stats* stats, cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
    auto* c = static_cast<Context*>(context);
    auto* cursor = static_cast<RegionPairCursor*>(resource);
    bool started = false;
    const auto status = guarded(diagnostic, [&] {
        Scope scope(c);
        require(cursor->state != CUGEO_GEOMETRY_CUDA_CURSOR_CANCELLED &&
                    cursor->state != CUGEO_GEOMETRY_CUDA_CURSOR_FAILED,
                cursor->status,
                "region-pair cursor is terminal; complete pair bag is unavailable");

        stats->runtime_baseline = c->residency();
        AllocationPlan plan(c, stats);
        // A page holds at most what the cursor can still emit, so a request
        // far larger than the work does not allocate for it.
        require(cursor->state == CUGEO_GEOMETRY_CUDA_CURSOR_DONE ||
                    capacity <= c->options.output_rows,
                CUGEO_GEOMETRY_CUDA_CAPACITY, "result capacity exceeds output row budget");
        const auto page_rows = cursor->state == CUGEO_GEOMETRY_CUDA_CURSOR_DONE
                                   ? 0
                                   : std::min(capacity, emittable(cursor));
        auto result = make_result(c, CUGEO_GEOMETRY_CUDA_RESULT_PAIRS, page_rows);
        Drain drain{c};
        checkpoint(cursor->cancel);
        started = true;
        uint64_t steps = 0, refinements = 0, matches = 0, output = 0;
        const auto initial_offset = cursor->offset;
        cugeo_geometry_cuda_region_pair_control host{};
        if (cursor->control && cursor->state == CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE) {
            submitted(cugeo_geometry_cuda_cpp_region_pair_reset(cursor->control, c->stream));
            cursor->refused_written = 0;
            if (writes_refusals(cursor)) {
                // The caller's reads of the last next's refusals precede this
                // next's writes on its stream.
                Event read;
                driver(cuEventRecord(read.value, cursor->request.refused_ids_stream));
                driver(cuStreamWaitEvent(static_cast<CUstream>(c->stream), read.value, 0));
            }
            // A batch counts four steps and an emission one; 64 bound a call.
            while (cursor->state == CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE && output < capacity) {
                if (!cursor->batch_ready) {
                    if (steps + 5 > 64) break;
                    // A next refuses at most refused_capacity rows.
                    if (writes_refusals(cursor) &&
                        cursor->refused_written + cursor->budget >
                            cursor->request.refused_capacity)
                        break;
                    refinements += run_batch(c, cursor, steps, stats);
                    host = *cursor->mirror->as<cugeo_geometry_cuda_region_pair_control>();
                    matches += cursor->batch_matches;
                }
                const auto unemitted =
                    cursor->batch_matches - cursor->batch_emitted;
                const auto n = std::min(page_rows - output, unemitted);
                require(n || !unemitted, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
                        "region-pair matches exceed the counted candidates");
                if (n) {
                    checkpoint(cursor->cancel);
                    submitted(cugeo_geometry_cuda_cpp_region_pair_emit(
                        &cursor->left_view, &cursor->right_view, cursor->matches,
                        cursor->batch_emitted,
                        n, static_cast<uint64_t*>(result->values),
                        reinterpret_cast<uint64_t*>(result->counts), output,
                        c->stream));
                    ++steps;
                    ++stats->kernel_launches;
                    output += n;
                    cursor->batch_emitted += n;
                }
                if (cursor->batch_emitted == cursor->batch_matches) {
                    cursor->batch_ready = false;
                    cursor->offset = cursor->batch_end;
                    if (cursor->offset == cursor->request.left_count)
                        cursor->state = CUGEO_GEOMETRY_CUDA_CURSOR_DONE;
                }
            }
        }
        checkpoint(cursor->cancel);
        upload(c, result->device_count, &output, sizeof(output));
        drain.retire();
        result->length = output;
        stats->candidate_pairs = host.bbox_candidates;
        refinements += host.refined;
        stats->refinement_pairs = refinements;
        stats->matched_pairs = matches;
        stats->output_count = output;
        stats->reused_index = 1;
        stats->retained_bytes = retained_bytes(
            {cursor->left, cursor->right},
            {cursor->storage.get(), cursor->batch.get(),
             cursor->workspace ? cursor->workspace->buffer.get() : nullptr, result->buffer.get()});
        stats->context_owned_device_bytes = c->owned;
        stats->observed_peak = c->observed_residency();

        telemetry->provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
        telemetry->key_relation = cursor->request.key_relation;
        telemetry->left_offset = cursor->request.left_offset;
        telemetry->left_count = cursor->request.left_count;
        telemetry->index_preparation_count = 1;
        telemetry->retained_index_bytes = cursor->retained_index_bytes;
        telemetry->index_reuse_count = cursor->index_reuse_count;
        telemetry->completed_left_rows = cursor->offset - initial_offset;
        telemetry->tree_node_visits = host.tree_node_visits;
        telemetry->bbox_candidate_pairs = host.bbox_candidates;
        telemetry->null_key_rejections = host.null_key_rejections;
        telemetry->key_order_rejections = host.key_order_rejections;
        telemetry->refinement_pairs = refinements;
        telemetry->exact_match_pairs = matches;
        telemetry->emitted_pairs = output;
        telemetry->skipped_inactive_left_rows =
            host.skipped_left_rows;
        telemetry->refused_left_rows = host.refused;
        telemetry->cursor_launches = stats->kernel_launches;
        telemetry->candidate_strategy = cursor->candidates_ran.strategy;
        telemetry->candidate_decline = cursor->candidates_ran.decline;
        *out = result.release();
    });
    if (status && (started || status == CUGEO_GEOMETRY_CUDA_CANCELLED)) {
        cursor->state = status == CUGEO_GEOMETRY_CUDA_CANCELLED
                            ? CUGEO_GEOMETRY_CUDA_CURSOR_CANCELLED
                            : CUGEO_GEOMETRY_CUDA_CURSOR_FAILED;
        cursor->status = status;
    }
    *state = cursor->state;
    return status;
}

}  // namespace cugeo_geometry_cuda::cuda_cpp
