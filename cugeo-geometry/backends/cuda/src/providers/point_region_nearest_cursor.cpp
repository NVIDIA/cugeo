// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "fragment_internal.hpp"

#include "../device/nearest_leaves.h"
#include "../device/nearest_search.h"
#include "../device/point_region_nearest.h"
#include "nearest_leaves.hpp"
#include "point_region_continuation.hpp"

#include <algorithm>
#include <cstddef>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string_view>

// Test-only: defined only by test executables (tests/sdk), so a shipped
// library reads one null symbol address and nothing else.
extern "C" __attribute__((weak, visibility("default"))) uint64_t
cugeo_geometry_cuda_test_nearest_resident_lanes(uint64_t lanes);

namespace cugeo_geometry_cuda::cuda_cpp {
namespace {

constexpr uint64_t kNearestWorkQuantumScale = 8;
constexpr uint64_t kNearestWorkQuantumLimit = 1024;
// Query lanes per general-search launch: enough warps to fill the device,
// few enough that cancellation stays observable between launches.
constexpr uint64_t kSearchLanesPerLaunch = 16384;
// Pool ranges per tile lane for filter-then-refine lanes past their own
// kNearestLeafQueryRanges.
constexpr uint64_t kLeafSpillRanges = 64;

// Whether CUGEO_GEOMETRY_CUDA_TEST_NEAREST_STRATEGY, read at creation (tests and
// measurement only), forces the general search: binary_bvh does; unset and
// morton_leaves leave the rule's choice; any other value is
// CUGEO_GEOMETRY_CUDA_UNSUPPORTED.
bool bvh_forced() {
    const char* value = std::getenv("CUGEO_GEOMETRY_CUDA_TEST_NEAREST_STRATEGY");
    if (!value) return false;
    const std::string_view name{value};
    require(name == "binary_bvh" || name == "morton_leaves", CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
            "CUGEO_GEOMETRY_CUDA_TEST_NEAREST_STRATEGY names no nearest strategy");
    return name == "binary_bvh";
}

// Pool ranges per lane: CUGEO_GEOMETRY_CUDA_TEST_NEAREST_SPILL_RANGES (tests only), else
// kLeafSpillRanges.
uint64_t spill_ranges() {
    const char* value = std::getenv("CUGEO_GEOMETRY_CUDA_TEST_NEAREST_SPILL_RANGES");
    if (!value) return kLeafSpillRanges;
    char* end = nullptr;
    const auto ranges = std::strtoull(value, &end, 10);
    require(*value && !*end && ranges <= kLeafSpillRanges, CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
            "CUGEO_GEOMETRY_CUDA_TEST_NEAREST_SPILL_RANGES is not a count up to the default");
    return ranges;
}

uint64_t nearest_work_quantum(uint64_t work_per_launch) {
    // Nearest is unusually synchronization-sensitive: every step launch is
    // followed by a control read and stream fence. Amortize that private
    // control loop without changing the context-wide quantum used by other
    // operations. The cap keeps cancellation observable between bounded
    // kernels even when a context supplies a very large global quantum.
    if (work_per_launch >=
        kNearestWorkQuantumLimit / kNearestWorkQuantumScale)
        return kNearestWorkQuantumLimit;
    return mul(work_per_launch, kNearestWorkQuantumScale);
}

struct ProducerEvent {
    CUevent value = nullptr;
    ProducerEvent() { driver(cuEventCreate(&value, CU_EVENT_DISABLE_TIMING)); }
    ~ProducerEvent() {
        if (value) cuEventDestroy(value);
    }
};



[[noreturn]] void nearest_crs_error(int32_t query_srid,
                                    int32_t target_srid) {
    char message[256]{};
    std::snprintf(message, sizeof(message),
                  "fixed-k nearest requires matching SRIDs "
                  "(query=%d, target=%d)",
                  query_srid, target_srid);
    throw Failure(CUGEO_GEOMETRY_CUDA_CRS_MISMATCH, message);
}

uint64_t query_extent(const Geometry* g) {
    return g->rows;
}

cugeo_geometry_cuda_rt_identity query_identity(const Geometry *g) {
    return identity(g->identity);
}

struct NearestCursor {
    Context* owner;
    Geometry* points;
    cugeo_geometry_cuda_rt_points point_view{};
    Operands operands;
    Index* index;
    cugeo_geometry_cuda_point_region_nearest_request request;
    cugeo_geometry_cuda_prepared_view view{};
    void* cancel;
    std::unique_ptr<Buffer> query_rows;
    std::unique_ptr<Buffer> storage;
    // One page-locked D2H destination reused by every control read this cursor
    // performs. Declared after query_rows and storage, so it is released, after
    // its stream fence, before they are; ~NearestCursor releases it on the
    // success, failure and cancellation paths alike.
    std::unique_ptr<PinnedMirror> control_mirror;
    cugeo_geometry_cuda_point_region_nearest_control* control = nullptr;
    cugeo_geometry_cuda_point_region_nearest_control* emission_control = nullptr;
    void* lanes = nullptr;
    uint64_t* top_targets = nullptr;
    double* top_distances = nullptr;
    uint64_t* packed_queries = nullptr;
    uint64_t* packed_targets = nullptr;
    double* packed_distances = nullptr;
    // The assemble scan's scratch, sized for a full tile.
    void* scratch = nullptr;
    uint64_t scratch_bytes = 0;
    // Filter-then-refine state: the index's overlay, the tile's lane
    // records and ranges, and the pool ranges per lane.
    const NearestLeavesOverlay* overlay = nullptr;
    cugeo_geometry_cuda_cpp_nearest_leaf_lane* leaf_lanes = nullptr;
    cugeo_geometry_cuda_cpp_nearest_range* ranges = nullptr;
    uint64_t spill = 0;
    cugeo_geometry_cuda_candidate_strategy strategy = CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_NONE;
    cugeo_geometry_cuda_candidate_decline decline = CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_NONE;
    uint64_t tile = 0;
    uint64_t query_offset = 0;
    uint64_t active_rows = 0;
    uint64_t tile_output_count = 0;
    uint64_t tile_emitted = 0;
    uint64_t host_bytes = 0;
    uint64_t retained_index_bytes = 0;
    uint64_t index_reuse_count = 0;
    uint64_t null_queries = 0;
    uint64_t empty_queries = 0;
    uint64_t inactive_targets = 0;
    uint64_t active_targets = 0;
    // Per-query retained slots: a query never retains more than the eligible
    // targets, so k beyond them only inflates the lane workspace.
    uint64_t lane_k = 0;
    uint64_t work_quantum = 0;
    // Fixed-k Point queries against Polygon/MultiPolygon targets take the
    // radius schedule (point_region_nearest.cu). All-minimum and other
    // fixed-k pairings take the general search (nearest_search.cu), or, for
    // Point queries against Point targets with k <= 128, filter-then-refine
    // (nearest_leaves.cu) while `overlay` is set.
    bool search = false;
    bool minimum() const { return request.selection == CUGEO_GEOMETRY_CUDA_NEAREST_ALL_MINIMUM; }
    cugeo_geometry_cuda_cpp_nearest_query query{};
    bool tile_active = false;
    bool tile_ready = false;
    uint32_t state = CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE;
    cugeo_geometry_cuda_status status = CUGEO_GEOMETRY_CUDA_SUCCESS;

    NearestCursor(Context* c, Geometry* p, Index* i,
                  const cugeo_geometry_cuda_point_region_nearest_request& r, void* token)
        : owner(c), points(p), index(i), request(r), cancel(token) {
        control_mirror = std::make_unique<PinnedMirror>(
            c, minimum() ? sizeof(cugeo_geometry_cuda_cpp_nearest_minimum_control)
                         : sizeof(cugeo_geometry_cuda_point_region_nearest_control));
        c->reserve_host(sizeof(NearestCursor), "nearest cursor metadata exceeds host budget");
        host_bytes = sizeof(NearestCursor);
    }
    ~NearestCursor() { owner->release_host(host_bytes); }
    cugeo_geometry_cuda_point_region_nearest_control* mirror() const {
        return control_mirror->as<cugeo_geometry_cuda_point_region_nearest_control>();
    }
};

void validate_request(Context* c, Geometry* points, Index* index,
                      const cugeo_geometry_cuda_point_region_nearest_request& request,
                      cugeo_geometry_cuda_prepared_view* view) {
    const auto rows = query_extent(points);
    require(same_identity(request.expected_query_identity,
                          query_identity(points)),
            CUGEO_GEOMETRY_CUDA_STALE_RESOURCE,
            "nearest query identity does not match immutable query version");
    require(same_identity(request.expected_region_identity, index->identity),
            CUGEO_GEOMETRY_CUDA_STALE_RESOURCE,
            "nearest target identity does not match prepared target version");
    require(request.first_query <= rows &&
                request.query_count <= rows - request.first_query,
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
            "nearest query domain is outside the query source");
    require(request.selection == CUGEO_GEOMETRY_CUDA_NEAREST_ALL_MINIMUM
                ? request.k == 0 : request.k && request.k <= uint64_t(INT32_MAX),
            CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
            "fixed-k nearest requires 1 <= k <= INT32_MAX");
    view->struct_size = sizeof(*view);
    view->abi_version = 1;
    require(!cugeo_geometry_cuda_cpp_get_prepared_view(index->session, view),
            CUGEO_GEOMETRY_CUDA_DEVICE_ERROR, "prepared nearest target view is unavailable");
    require(view->context == c->context, CUGEO_GEOMETRY_CUDA_WRONG_OWNER,
            "prepared nearest target view belongs to another CUDA context");
    require(view->regions.rows == index->rows,
            CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
            "prepared nearest target row count changed");
    require(!index->rows ||
                (view->bounds && view->tree && view->order &&
                 view->tree_leaves),
            CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
            "prepared nearest target view lacks BVH state");

    const bool minimum = request.selection == CUGEO_GEOMETRY_CUDA_NEAREST_ALL_MINIMUM;
    (void)mul(request.query_count, minimum ? index->rows : request.k);
}

// The caller proves `control` belongs to `owner`, which in turn belongs to the
// active provider Context/Scope, so repeatedly querying CUDA for pointer
// attributes would only revalidate state the provider already owns.
// The private cugeo_geometry_cuda_rt_runtime_copy validates caller-supplied device spans.
//
// A failed copy submission may leave the preceding control-producing kernel
// pending. Retire that stream before the pinned destination can unwind, while
// preserving the original copy diagnostic just as stream_check does for the
// private runtime path.
void enqueue_known_device_control_to_host(
    Context* context, const Buffer& owner,
    const cugeo_geometry_cuda_point_region_nearest_control* control,
    cugeo_geometry_cuda_point_region_nearest_control* mirror,
    uint64_t bytes = sizeof(cugeo_geometry_cuda_point_region_nearest_control)) {
    require(owner.owner == context && owner.address && control && mirror,
            CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
            "nearest control transfer lost its owned device buffer");
    const auto allocation = reinterpret_cast<uintptr_t>(owner.address);
    const auto source = reinterpret_cast<uintptr_t>(control);
    require(source >= allocation &&
                source - allocation <= owner.logical_bytes &&
                bytes <= owner.logical_bytes -
                                        (source - allocation),
            CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
            "nearest control transfer is outside its owned device buffer");

    const auto status = cuMemcpyDtoHAsync(
        mirror, reinterpret_cast<CUdeviceptr>(control), bytes,
        static_cast<CUstream>(context->stream));
    if (status != CUDA_SUCCESS) {
        const char* message = nullptr;
        cuGetErrorString(status, &message);
        const Failure original(
            device_status(status),
            message ? message : "nearest control transfer failed");
        (void)cuStreamSynchronize(static_cast<CUstream>(context->stream));
        throw original;
    }
}

cugeo_geometry_cuda_point_region_nearest_control checked_control(
    const cugeo_geometry_cuda_point_region_nearest_control& host, cugeo_geometry_cuda_stats* stats,
    uint64_t bytes = sizeof(cugeo_geometry_cuda_point_region_nearest_control)) {
    stats->d2h_bytes = add(stats->d2h_bytes, bytes);
    ++stats->scalar_reads;
    if (host.error == CUGEO_GEOMETRY_CUDA_POINT_REGION_NEAREST_INVALID_TOPOLOGY) {
        char message[256]{};
        std::snprintf(
            message, sizeof(message),
            "exact nearest distance source pair (%llu, %llu) has invalid prepared topology",
            static_cast<unsigned long long>(host.error_query),
            static_cast<unsigned long long>(host.error_target));
        throw Failure(CUGEO_GEOMETRY_CUDA_DEVICE_ERROR, message);
    }
    if (host.error == CUGEO_GEOMETRY_CUDA_POINT_REGION_NEAREST_INVALID_QUERY_ROW) {
        char message[192]{};
        std::snprintf(message, sizeof(message),
                      "selected nearest query row %llu at position %llu is outside the query source",
                      static_cast<unsigned long long>(host.error_query),
                      static_cast<unsigned long long>(host.error_target));
        throw Failure(CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, message);
    }
    if (host.error == CUGEO_GEOMETRY_CUDA_POINT_REGION_NEAREST_INVALID_QUERY_ORDER) {
        char message[192]{};
        std::snprintf(message, sizeof(message),
                      "selected nearest query rows are not strictly increasing at position %llu (row %llu)",
                      static_cast<unsigned long long>(host.error_target),
                      static_cast<unsigned long long>(host.error_query));
        throw Failure(CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, message);
    }
    require(host.error != CUGEO_GEOMETRY_CUDA_POINT_REGION_NEAREST_UNSUPPORTED_PROFILE,
            CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
            "missing capability: all-minimum nearest requires XY Point or polygonal rows");
    require(host.error != CUGEO_GEOMETRY_CUDA_POINT_REGION_NEAREST_UNRESOLVED,
            CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
            "missing capability: all-minimum nearest depends on an unresolved distance at or above FLT_MAX");
    require(host.error == CUGEO_GEOMETRY_CUDA_POINT_REGION_NEAREST_OK,
            CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
            "nearest cursor reported an unknown device error");
    return host;
}

cugeo_geometry_cuda_point_region_nearest_control read_control(
    Context* c, const Buffer& owner,
    cugeo_geometry_cuda_point_region_nearest_control* control,
    cugeo_geometry_cuda_point_region_nearest_control* mirror, cugeo_geometry_cuda_stats* stats,
    uint64_t bytes = sizeof(cugeo_geometry_cuda_point_region_nearest_control)) {
    enqueue_known_device_control_to_host(c, owner, control, mirror, bytes);
    synchronize(c);
    return checked_control(*mirror, stats, bytes);
}

struct WorkspaceLayout {
    Layout layout;
    uint64_t control = 0;
    uint64_t emission_control = 0;
    uint64_t lanes = 0;
    uint64_t scratch = 0;
    uint64_t scratch_bytes = 0;
    uint64_t top_targets = 0;
    uint64_t top_distances = 0;
    uint64_t packed_queries = 0;
    uint64_t packed_targets = 0;
    uint64_t packed_distances = 0;
    uint64_t leaf_lanes = 0;
    uint64_t ranges = 0;
};

uint64_t lane_bytes(const NearestCursor* cursor) {
    if (cursor->minimum()) return cugeo_geometry_cuda_cpp_nearest_minimum_lane_bytes();
    return cursor->search ? cugeo_geometry_cuda_cpp_nearest_search_lane_bytes()
                          : cugeo_geometry_cuda_cpp_point_region_nearest_state_bytes();
}

uint64_t assemble_scratch(const NearestCursor* cursor, uint64_t rows) {
    uint64_t bytes = 0;
    submitted(cursor->search
                  ? cugeo_geometry_cuda_cpp_nearest_search_assemble_scratch(rows, cursor->minimum(), &bytes)
                  : cugeo_geometry_cuda_cpp_point_region_nearest_assemble_scratch(rows, &bytes));
    return bytes;
}

// The cursor's tile workspace for `rows` lanes, and with `spill` set
// filter-then-refine's beside the general search's: a lane record and
// kNearestLeafQueryRanges + `spill` ranges per lane.
WorkspaceLayout workspace(const NearestCursor* cursor, uint64_t rows,
                          std::optional<uint64_t> spill = std::nullopt) {
    WorkspaceLayout result;
    const bool minimum = cursor->minimum();
    const auto pairs = mul(rows, cursor->lane_k);
    result.control =
        result.layout.slot(minimum ? sizeof(cugeo_geometry_cuda_cpp_nearest_minimum_control)
                                   : sizeof(cugeo_geometry_cuda_point_region_nearest_control));
    result.lanes = result.layout.slot(mul(rows, lane_bytes(cursor)));
    result.scratch_bytes = assemble_scratch(cursor, rows);
    result.scratch = result.layout.slot(result.scratch_bytes);
    if (minimum) {
        result.emission_control = result.layout.slot(sizeof(cugeo_geometry_cuda_point_region_nearest_control));
        return result;
    }
    result.top_targets = result.layout.slot(mul(pairs, 8));
    result.top_distances = result.layout.slot(mul(pairs, 8));
    result.packed_queries = result.layout.slot(mul(pairs, 8));
    result.packed_targets = result.layout.slot(mul(pairs, 8));
    result.packed_distances = result.layout.slot(mul(pairs, 8));
    if (spill) {
        result.leaf_lanes = result.layout.slot(mul(rows, sizeof(cugeo_geometry_cuda_cpp_nearest_leaf_lane)));
        result.ranges = result.layout.slot(
            mul(mul(rows, add(kNearestLeafQueryRanges, *spill)), sizeof(cugeo_geometry_cuda_cpp_nearest_range)));
    }
    return result;
}

// The most lanes, at most `requested`, whose workspace fits `room` bytes
// physically; 0 when not even one lane's does.
uint64_t fitting_rows(Context* c, const NearestCursor* cursor, uint64_t requested, uint64_t room,
                      std::optional<uint64_t> spill) {
    uint64_t low = 1;
    uint64_t high = requested;
    uint64_t chosen = 0;
    while (low <= high) {
        const auto middle = low + (high - low) / 2;
        if (align(workspace(cursor, middle, spill).layout.bytes, c->granularity) <= room) {
            chosen = middle;
            low = middle + 1;
        } else {
            high = middle - 1;
        }
    }
    return chosen;
}

uint64_t choose_tile(Context* c, const NearestCursor* cursor, uint64_t requested,
                     std::optional<uint64_t> spill) {
    if (!requested) return 0;
    const auto cap = c->cap(add(align(workspace(cursor, 1, spill).layout.bytes, c->granularity),
                                c->granularity));
    require(cap >= c->granularity, CUGEO_GEOMETRY_CUDA_CAPACITY,
            "nearest cursor has no device allocation headroom");
    const auto chosen = fitting_rows(c, cursor, requested, cap - c->granularity, spill);
    require(chosen, CUGEO_GEOMETRY_CUDA_CAPACITY,
            "nearest cursor cannot admit one query lane and one output page");
    return chosen;
}

// Query lanes the cursor's strategy's step kernels hold resident on the
// current device, or, in a test executable that defines and exports
// cugeo_geometry_cuda_test_nearest_resident_lanes, what that hook returns for
// them (0 keeps the tile at point_tile).
uint64_t resident_lanes(const NearestCursor* cursor) {
    uint64_t lanes = UINT64_MAX;
    submitted(cursor->overlay  ? cugeo_geometry_cuda_cpp_nearest_leaves_resident_lanes(cursor->lane_k, &lanes)
              : cursor->search ? cugeo_geometry_cuda_cpp_nearest_search_resident_lanes(cursor->minimum(), &lanes)
                               : cugeo_geometry_cuda_cpp_point_region_nearest_resident_lanes(&lanes));
    return cugeo_geometry_cuda_test_nearest_resident_lanes ? cugeo_geometry_cuda_test_nearest_resident_lanes(lanes)
                                                           : lanes;
}

// Sizes and allocates the tile workspace. The tile widens point_tile to the
// resident query lanes within a quarter of the room, as the pair cursors'
// persistent lanes do (point_region_pair_lane_rows), so that one step launch
// fills the device; the widened workspace falls back to point_tile when its
// allocation is refused for capacity. WKB queries keep point_tile, which also
// sizes their normalization windows.
WorkspaceLayout admit_tile(Context* c, NearestCursor* cursor,
                           std::optional<uint64_t> spill = std::nullopt) {
    const auto count = cursor->request.query_count;
    const auto resident = cursor->points->wkb ? 0 : resident_lanes(cursor);
    const auto capacity_rows =
        fitting_rows(c, cursor, std::min(count, resident), c->cap(0) / 4, spill);
    const auto wide = point_region_pair_lane_rows(count, c->options.point_tile, resident, capacity_rows);
    WorkspaceLayout layout;
    admit_pair_lanes<Failure>(wide, std::min(c->options.point_tile, count), CUGEO_GEOMETRY_CUDA_CAPACITY,
                              [&](uint64_t rows) {
                                  cursor->tile = choose_tile(c, cursor, rows, spill);
                                  layout = workspace(cursor, cursor->tile, spill);
                                  cursor->storage = std::make_unique<Buffer>(c, layout.layout.bytes);
                              });
    return layout;
}

// Pairs the rest of the domain can still emit: the carried tile's unread
// output plus at most `lane_k` fixed-k pairs or `active_targets` all-minimum
// pairs per query not yet started.
uint64_t remaining_pairs(const NearestCursor* cursor) {
    if (cursor->state != CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE) return 0;
    const auto carried = cursor->tile_ready
                             ? cursor->tile_output_count - cursor->tile_emitted
                             : 0;
    const auto started = cursor->tile_ready ? cursor->active_rows : 0;
    const auto rows =
        cursor->request.query_count - cursor->query_offset - started;
    return add(carried, mul(rows, cursor->minimum() ? cursor->active_targets : cursor->lane_k));
}

// Runs the next query tile to completion and assembles its packed output;
// returns the tile's control counters.
//
// Cancellation is observed before every launch; progress is read after
// batches that double up to kPointRegionMaxLaunchesPerCheckpoint launches,
// so the idle launches after the last lane finishes never exceed the
// launches that did work. A batch that leaves lanes pending must have
// executed traversal steps, and the radius schedule is bounded (from 0 or at
// least 1 it doubles to FLT_MAX in under 130 rounds, and a jump to the k-th
// distance ends the query next round), so a stalled or cycling tile fails
// instead of looping.
// Marks the assembled tile ready to emit.
void tile_assembled(NearestCursor* cursor,
                    const cugeo_geometry_cuda_point_region_nearest_control& host) {
    require(host.tile_output_count <= mul(cursor->active_rows,
                    cursor->minimum() ? cursor->active_targets : cursor->lane_k),
            CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
            "nearest tile output exceeds its query rows' k slots");
    cursor->tile_output_count = host.tile_output_count;
    cursor->tile_emitted = 0;
    cursor->tile_active = false;
    cursor->tile_ready = true;
}

// Filter-then-refine of the next query tile: the coarse step and the exact
// refine over bounded slices of its lanes (cancellation is observed before
// each), then the general search's assemble. The tile is assembled unless a
// lane's claim exceeded the spill pool (control.spill_ranges past it).
cugeo_geometry_cuda_point_region_nearest_control run_leaves_tile(Context* c, NearestCursor* cursor,
                                                   cugeo_geometry_cuda_stats* stats) {
    submitted(cugeo_geometry_cuda_cpp_point_region_nearest_reset(cursor->control, c->stream));
    cursor->active_rows =
        std::min(cursor->tile, cursor->request.query_count - cursor->query_offset);
    const auto* selected_rows =
        cursor->query_rows
            ? static_cast<const uint64_t*>(cursor->query_rows->address) + cursor->query_offset
            : nullptr;
    const auto first = cursor->request.first_query + cursor->query_offset;
    const auto pool = mul(cursor->tile, cursor->spill);
    cursor->tile_active = true;
    for (uint64_t lane = 0; lane < cursor->active_rows; lane += kSearchLanesPerLaunch) {
        const auto count = std::min(kSearchLanesPerLaunch, cursor->active_rows - lane);
        checkpoint(cursor->cancel);
        submitted(cugeo_geometry_cuda_cpp_nearest_leaves_coarse(
            &cursor->query, &cursor->overlay->view, selected_rows, first, lane, count,
            cursor->tile, pool, cursor->lane_k, cursor->leaf_lanes, cursor->ranges,
            cursor->control, c->stream));
        submitted(cugeo_geometry_cuda_cpp_nearest_leaves_refine(
            &cursor->query, &cursor->overlay->view, lane, count, cursor->lane_k,
            cursor->leaf_lanes, cursor->ranges, cursor->lanes, cursor->top_targets,
            cursor->top_distances, cursor->control, c->stream));
        stats->kernel_launches += 2;
    }
    checkpoint(cursor->cancel);
    submitted(cugeo_geometry_cuda_cpp_nearest_search_assemble(
        cursor->active_rows, cursor->lane_k, cursor->lanes, cursor->top_targets,
        cursor->top_distances, cursor->packed_queries, cursor->packed_targets,
        cursor->packed_distances, cursor->scratch, cursor->scratch_bytes, cursor->control,
        c->stream));
    ++stats->kernel_launches;
    auto host = read_control(c, *cursor->storage, cursor->control, cursor->mirror(), stats);
    host.query_tiles = 1;
    if (host.spill_ranges <= pool) tile_assembled(cursor, host);
    return host;
}

// The general search of the next query tile: bounded launches over slices
// of its lanes (cancellation is observed before each), then one assemble.
// A filter-then-refine cursor runs the tile by that strategy first; when its
// spill pool runs out, the cursor declines to the general search for this
// and every later tile (a resource limit), and the tile's work counters
// include the declined attempt's.
cugeo_geometry_cuda_point_region_nearest_control run_search_tile(Context* c,
                                                   NearestCursor* cursor,
                                                   cugeo_geometry_cuda_stats* stats) {
    if (cursor->overlay) {
        const auto attempt = run_leaves_tile(c, cursor, stats);
        if (cursor->tile_ready) return attempt;
        cursor->overlay = nullptr;
        cursor->strategy = CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_BINARY_BVH;
        cursor->decline = CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_CAPACITY;
        auto host = run_search_tile(c, cursor, stats);
        host.tree_node_visits = add(host.tree_node_visits, attempt.tree_node_visits);
        host.bbox_candidates = add(host.bbox_candidates, attempt.bbox_candidates);
        host.refinements = add(host.refinements, attempt.refinements);
        host.finite_distances = add(host.finite_distances, attempt.finite_distances);
        return host;
    }
    submitted(cugeo_geometry_cuda_cpp_point_region_nearest_reset(cursor->control,
                                                   c->stream));
    cursor->active_rows = std::min(
        cursor->tile, cursor->request.query_count - cursor->query_offset);
    const auto* selected_rows =
        cursor->query_rows
            ? static_cast<const uint64_t*>(cursor->query_rows->address) +
                  cursor->query_offset
            : nullptr;
    const auto first = cursor->request.first_query + cursor->query_offset;
    cursor->tile_active = true;
    for (uint64_t lane = 0; lane < cursor->active_rows;
         lane += kSearchLanesPerLaunch) {
        checkpoint(cursor->cancel);
        if (cursor->minimum()) {
            const auto cutoff = (cursor->request.flags & CUGEO_GEOMETRY_CUDA_NEAREST_HAS_CUTOFF)
                                    ? cursor->request.max_distance : INFINITY;
            submitted(cugeo_geometry_cuda_cpp_nearest_minimum_solve(
                &cursor->query, &cursor->view, selected_rows, first, lane,
                std::min(kSearchLanesPerLaunch, cursor->active_rows - lane), cutoff,
                cursor->lanes, cursor->control, c->stream));
        } else {
            submitted(cugeo_geometry_cuda_cpp_nearest_search_solve(
                &cursor->query, &cursor->view, selected_rows, first, lane,
                std::min(kSearchLanesPerLaunch, cursor->active_rows - lane),
                cursor->lane_k, cursor->lanes, cursor->top_targets,
                cursor->top_distances, cursor->control, c->stream));
        }
        ++stats->kernel_launches;
    }
    checkpoint(cursor->cancel);
    if (cursor->minimum())
        submitted(cugeo_geometry_cuda_cpp_nearest_minimum_assemble(
            cursor->active_rows, cursor->lanes, cursor->scratch, cursor->scratch_bytes,
            cursor->control, c->stream));
    else
        submitted(cugeo_geometry_cuda_cpp_nearest_search_assemble(
            cursor->active_rows, cursor->lane_k, cursor->lanes,
            cursor->top_targets, cursor->top_distances, cursor->packed_queries,
            cursor->packed_targets, cursor->packed_distances, cursor->scratch,
            cursor->scratch_bytes, cursor->control, c->stream));
    ++stats->kernel_launches;
    auto host = read_control(c, *cursor->storage, cursor->control,
                             cursor->mirror(), stats, cursor->minimum()
                                 ? sizeof(cugeo_geometry_cuda_cpp_nearest_minimum_control)
                                 : sizeof(cugeo_geometry_cuda_point_region_nearest_control));
    host.query_tiles = 1;
    tile_assembled(cursor, host);
    return host;
}

cugeo_geometry_cuda_point_region_nearest_control run_tile(Context *c, NearestCursor *cursor, cugeo_geometry_cuda_stats *stats,
                                            bool *started) {
    if (cursor->points->wkb) {
        auto *source = cursor->points;
        Geometry *absent = nullptr;
        const auto *selected =
            cursor->query_rows
                ? static_cast<const uint64_t *>(cursor->query_rows->address) + cursor->query_offset
                : nullptr;
        cursor->operands.stats = stats;
        cursor->operands.window(source, absent,
                                std::min(cursor->tile, cursor->request.query_count - cursor->query_offset),
                                cursor->request.first_query + cursor->query_offset, 0, 0, started,
                                cursor->query.region ? CUGEO_GEOMETRY_CUDA_REGION : CUGEO_GEOMETRY_CUDA_POINT, selected, true);
        cursor->point_view = cursor->operands.points(source);
        cursor->query.points = cursor->point_view;
        cursor->query.zones = cursor->operands.zones(source);
    }
    *started = true;
    if (cursor->search) return run_search_tile(c, cursor, stats);
    constexpr uint64_t kMaxRadiusRoundsPerQuery = 2200;
    const auto* index_flags =
        cursor->index->proximity_flags
            ? static_cast<const uint8_t*>(
                  cursor->index->proximity_flags->address)
            : nullptr;
    submitted(cugeo_geometry_cuda_cpp_point_region_nearest_reset(cursor->control,
                                                   c->stream));
    cursor->active_rows = std::min(
        cursor->tile, cursor->request.query_count - cursor->query_offset);
    checkpoint(cursor->cancel);
    const auto* selected_rows =
        cursor->query_rows
            ? static_cast<const uint64_t*>(cursor->query_rows->address) +
                  cursor->query_offset
            : nullptr;
    submitted(cugeo_geometry_cuda_cpp_point_region_nearest_start(
        &cursor->point_view, &cursor->view, selected_rows,
        cursor->request.first_query + cursor->query_offset,
        cursor->active_rows, cursor->lane_k, cursor->active_targets,
        index_flags, cursor->lanes, cursor->top_targets,
        cursor->top_distances, cursor->control, c->stream));
    ++stats->kernel_launches;
    cursor->tile_active = true;

    cugeo_geometry_cuda_point_region_nearest_control host{};
    uint64_t batch = 1;
    uint64_t steps_seen = 0;
    while (cursor->tile_active) {
        for (uint64_t launch = 0; launch < batch; ++launch) {
            checkpoint(cursor->cancel);
            submitted(cugeo_geometry_cuda_cpp_point_region_nearest_step(
                &cursor->point_view, &cursor->view, cursor->active_rows,
                cursor->lane_k, index_flags, cursor->work_quantum,
                cursor->lanes, cursor->top_targets, cursor->top_distances,
                cursor->control, c->stream));
            ++stats->kernel_launches;
        }
        batch = std::min(kPointRegionMaxLaunchesPerCheckpoint, 2 * batch);
        host = read_control(c, *cursor->storage, cursor->control,
                            cursor->mirror(), stats);
        if (host.pending) {
            require(host.steps > steps_seen, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
                    "nearest step left lanes pending without progress");
            require(host.radius_rounds <=
                        mul(cursor->active_rows, kMaxRadiusRoundsPerQuery),
                    CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
                    "nearest radius schedule exceeded its round bound");
            steps_seen = host.steps;
            continue;
        }
        submitted(cugeo_geometry_cuda_cpp_point_region_nearest_assemble(
            cursor->active_rows, cursor->lane_k, cursor->lanes,
            cursor->top_targets, cursor->top_distances,
            cursor->packed_queries, cursor->packed_targets,
            cursor->packed_distances, cursor->scratch, cursor->scratch_bytes,
            cursor->control, c->stream));
        ++stats->kernel_launches;
        host = read_control(c, *cursor->storage, cursor->control,
                            cursor->mirror(), stats);
        tile_assembled(cursor, host);
    }
    return host;
}

void accumulate(cugeo_geometry_cuda_point_region_nearest_control& total,
                const cugeo_geometry_cuda_point_region_nearest_control& tile) {
    total.completed_queries = add(total.completed_queries,
                                  tile.completed_queries);
    total.query_tiles = add(total.query_tiles, tile.query_tiles);
    total.radius_rounds = add(total.radius_rounds, tile.radius_rounds);
    total.exhaustive_rounds = add(total.exhaustive_rounds,
                                  tile.exhaustive_rounds);
    total.tree_node_visits = add(total.tree_node_visits,
                                 tile.tree_node_visits);
    total.bbox_candidates = add(total.bbox_candidates, tile.bbox_candidates);
    total.refinements = add(total.refinements, tile.refinements);
    total.finite_distances = add(total.finite_distances,
                                 tile.finite_distances);
}

void fill_stable_telemetry(
    const NearestCursor* cursor,
    cugeo_geometry_cuda_point_region_nearest_cursor_telemetry* telemetry) {
    telemetry->provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
    telemetry->distance_mode = cursor->request.distance_mode;
    telemetry->first_query = cursor->request.first_query;
    telemetry->query_count = cursor->request.query_count;
    telemetry->k = cursor->request.k;
    telemetry->index_preparation_count = 1;
    telemetry->retained_index_bytes = cursor->retained_index_bytes;
    telemetry->index_reuse_count = cursor->index_reuse_count;
    telemetry->admitted_query_tile_rows = cursor->tile;
    telemetry->null_query_rows = cursor->null_queries;
    telemetry->empty_query_rows = cursor->empty_queries;
    telemetry->inactive_target_rows = cursor->inactive_targets;
    telemetry->candidate_strategy = cursor->strategy;
    telemetry->candidate_decline = cursor->decline;
}

}  // namespace

cugeo_geometry_cuda_status point_region_nearest_cursor_create_impl(
    void* context, void* point_resource, void* index_resource,
    const cugeo_geometry_cuda_point_region_nearest_request* request,
    const cugeo_geometry_cuda_cuda_row_selection_desc* selection, void* cancel,
    void** out, uint32_t* state,
    cugeo_geometry_cuda_point_region_nearest_cursor_telemetry* telemetry,
    cugeo_geometry_cuda_stats* stats, cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
    return guarded(diagnostic, [&] {
        auto* c = static_cast<Context*>(context);
        auto* points = static_cast<Geometry*>(point_resource);
        auto* index = static_cast<Index*>(index_resource);
        Scope scope(c);
        submitted(cugeo_geometry_cuda_cpp_point_region_nearest_ready());
        submitted(cugeo_geometry_cuda_cpp_nearest_search_ready());
        submitted(cugeo_geometry_cuda_cpp_nearest_leaves_ready());
        auto cursor = std::make_unique<NearestCursor>(
            c, points, index, *request, cancel);
        validate_request(c, points, index, cursor->request, &cursor->view);
        if (cursor->minimum()) submitted(cugeo_geometry_cuda_cpp_nearest_minimum_ready());
        cursor->work_quantum =
            nearest_work_quantum(c->options.work_per_launch);
        if (selection) {
            require(!request->first_query &&
                        selection->count == request->query_count,
                    CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                    "selected nearest row count does not match request");
            require(selection->device_ordinal == c->options.device_ordinal &&
                        selection->cuda_context == c->context,
                    CUGEO_GEOMETRY_CUDA_WRONG_OWNER,
                    "selected nearest rows belong to another CUDA context/device");
            stream_owner(c, selection->producer_stream);
            require(selection->rows_bytes == mul(selection->count, 8),
                    CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                    "selected nearest row-ID span/extent mismatch");
            require(!selection->count || selection->rows,
                    CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                    "missing selected nearest row-ID span");
            require(!selection->rows ||
                        reinterpret_cast<uintptr_t>(selection->rows) % 8 == 0,
                    CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                    "misaligned selected nearest row-ID span");
            device_span(c, selection->rows, selection->rows_bytes);
        }

        cursor->operands.context = c;
        cursor->operands.stats = stats;
        cursor->point_view = cursor->operands.states(points);
        const bool region = cursor->operands.kind(points) != CUGEO_GEOMETRY_CUDA_POINT;
        cursor->search = cursor->minimum() || region || !areal_families(index->family_mask);
        cursor->query = {cursor->point_view, cursor->operands.zone_states(points), region ? 1u : 0u, 0,
                         points->rows};
        stats->runtime_baseline = c->residency();
        AllocationPlan plan(c, stats);

        std::unique_ptr<ProducerEvent> producer_ready;
        Drain create_drain{c};
        if (selection) {
            producer_ready = std::make_unique<ProducerEvent>();
            driver(cuEventRecord(producer_ready->value,
                                 selection->producer_stream));
            driver(cuStreamWaitEvent(static_cast<CUstream>(c->stream),
                                     producer_ready->value, 0));
            if (selection->count) {
                cursor->query_rows =
                    std::make_unique<Buffer>(c, selection->rows_bytes);
                stream_check(c, cugeo_geometry_cuda_rt_runtime_copy(cursor->query_rows->address,
                                                selection->rows,
                                                selection->rows_bytes, 3,
                                                c->stream));
                stats->d2d_bytes = add(stats->d2d_bytes, selection->rows_bytes);
            }
        }

        cugeo_geometry_cuda_point_region_nearest_control preflight{};
        {
            Buffer evidence(c, sizeof(preflight));
            auto* device = static_cast<cugeo_geometry_cuda_point_region_nearest_control*>(
                evidence.address);
            submitted(cugeo_geometry_cuda_cpp_point_region_nearest_reset(
                device, c->stream));
            stats->scratch_bytes = evidence.bytes;
            if (cursor->query_rows) {
                checkpoint(cancel);
                submitted(cugeo_geometry_cuda_cpp_point_region_nearest_validate_selection(
                    static_cast<const uint64_t*>(
                        cursor->query_rows->address),
                    cursor->request.query_count, cursor->query.rows,
                    device, c->stream));
                ++stats->kernel_launches;
                (void)read_control(c, evidence, device, cursor->mirror(),
                                   stats);
                submitted(cugeo_geometry_cuda_cpp_point_region_nearest_reset(
                    device, c->stream));
            }
            checkpoint(cancel);
            const auto* selected =
                cursor->query_rows
                    ? static_cast<const uint64_t*>(
                          cursor->query_rows->address)
                    : nullptr;
            cursor->operands.admit(points, index->rows ? cursor->request.query_count : 0, selected,
                                   cursor->request.first_query);
            submitted(
                cursor->search
                    ? cugeo_geometry_cuda_cpp_nearest_search_preflight(
                          &cursor->query, &cursor->view, selected,
                          cursor->request.first_query,
                          cursor->request.query_count, device, c->stream)
                    : cugeo_geometry_cuda_cpp_point_region_nearest_preflight(
                          &cursor->point_view, &cursor->view, selected,
                          cursor->request.first_query,
                          cursor->request.query_count, 1, device,
                          c->stream));
            ++stats->kernel_launches;
            preflight =
                read_control(c, evidence, device, cursor->mirror(), stats);
        }
        cursor->null_queries = preflight.null_queries;
        cursor->empty_queries = preflight.empty_queries;
        cursor->inactive_targets = preflight.inactive_targets;
        cursor->active_targets = preflight.active_targets;
        if (preflight.active_queries && preflight.active_targets) {
            const auto& query_id=query_identity(points);
            const auto& target=cursor->view.regions;
            if (query_id.srid_mode==CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE || target.identity.srid_mode==CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE) {
                const auto* states=cursor->point_view.states;
                const auto* labels=points->row_labels();
                const auto* selected=cursor->query_rows ? static_cast<const uint64_t*>(cursor->query_rows->address) : nullptr;
                const auto bounds=label_bounds(c,std::array<cugeo_geometry_cuda_srid_domain,2>{{{states,labels,query_id.srid,1,cursor->request.first_query,cursor->request.query_count,selected},{target.states,target.row_srid,target.identity.srid,1,0,target.rows}}},stats);
                if (const auto mismatch=label_mismatch(bounds)) nearest_crs_error(mismatch->left,mismatch->right);
            } else if (query_id.srid!=target.identity.srid) nearest_crs_error(query_id.srid,target.identity.srid);
        }

        const bool execute = request->query_count &&
                             preflight.active_queries &&
                             preflight.active_targets;
        if (execute) {
            if (!cursor->search)
                build_proximity_flags(c, index, cancel, stats, nullptr);
            cursor->lane_k =
                cursor->minimum() ? 1 : std::min(request->k, preflight.active_targets);
            WorkspaceLayout layout;
            // Filter-then-refine: Point queries against Point targets (NULL
            // and EMPTY rows allowed) with k <= 128. Its overlay, workspace
            // or their allocation not fitting declines to the general search.
            if (cursor->search && !cursor->minimum() && !region &&
                index->family_mask == CUGEO_GEOMETRY_CUDA_FAMILY_POINT &&
                request->k <= kNearestLeavesMaximumK && !bvh_forced()) {
                cursor->overlay = nearest_leaves(c, index, cursor->view,
                                                 preflight.active_targets, cancel, stats);
                cursor->spill = spill_ranges();
                try {
                    if (cursor->overlay) layout = admit_tile(c, cursor.get(), cursor->spill);
                } catch (const Failure& failure) {
                    if (failure.status != CUGEO_GEOMETRY_CUDA_CAPACITY) throw;
                    cursor->overlay = nullptr;
                }
                if (!cursor->overlay) cursor->decline = CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_CAPACITY;
            }
            cursor->strategy = cursor->overlay ? CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_MORTON_LEAVES
                                               : CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_BINARY_BVH;
            if (!cursor->overlay) layout = admit_tile(c, cursor.get());
            cursor->control = at<cugeo_geometry_cuda_point_region_nearest_control>(
                *cursor->storage, layout.control);
            cursor->lanes = at<uint8_t>(*cursor->storage, layout.lanes);
            cursor->scratch = at<uint8_t>(*cursor->storage, layout.scratch);
            cursor->scratch_bytes = layout.scratch_bytes;
            if (cursor->minimum())
                cursor->emission_control = at<cugeo_geometry_cuda_point_region_nearest_control>(
                    *cursor->storage, layout.emission_control);
            cursor->top_targets =
                at<uint64_t>(*cursor->storage, layout.top_targets);
            cursor->top_distances =
                at<double>(*cursor->storage, layout.top_distances);
            cursor->packed_queries =
                at<uint64_t>(*cursor->storage, layout.packed_queries);
            cursor->packed_targets =
                at<uint64_t>(*cursor->storage, layout.packed_targets);
            cursor->packed_distances =
                at<double>(*cursor->storage, layout.packed_distances);
            if (cursor->overlay) {
                cursor->leaf_lanes =
                    at<cugeo_geometry_cuda_cpp_nearest_leaf_lane>(*cursor->storage, layout.leaf_lanes);
                cursor->ranges = at<cugeo_geometry_cuda_cpp_nearest_range>(*cursor->storage, layout.ranges);
            }
            submitted(cugeo_geometry_cuda_cpp_point_region_nearest_reset(
                cursor->control, c->stream));
            create_drain.retire();
            checkpoint(cancel);
        } else {
            cursor->state = CUGEO_GEOMETRY_CUDA_CURSOR_DONE;
            cursor->query_offset = request->query_count;
        }

        cursor->retained_index_bytes = index->retained_bytes();
        stats->retained_bytes = retained_bytes(index, {cursor->operands.buffer(0), cursor->operands.buffer(1),
                                                       cursor->query_rows.get(), cursor->storage.get()});
        stats->context_owned_device_bytes = c->owned;
        telemetry->completed_query_rows = execute ? 0 : request->query_count;
        telemetry->logical_workspace_peak_bytes = add(
            cursor->query_rows ? cursor->query_rows->logical_bytes : 0,
            cursor->storage ? cursor->storage->logical_bytes : 0);
        telemetry->physical_workspace_peak_bytes = pin_bytes(
            {cursor->query_rows.get(), cursor->storage.get()});
        stats->observed_peak = c->observed_residency();
        record_index_reuse(index);
        stats->reused_index = 1;
        cursor->index_reuse_count = index->reuse_count;
        fill_stable_telemetry(cursor.get(), telemetry);
        *state = cursor->state;
        *out = cursor.release();
    });
}

cugeo_geometry_cuda_status point_region_nearest_cursor_create(
    void* context, void* point_resource, void* index_resource,
    const cugeo_geometry_cuda_point_region_nearest_request* request, void* cancel,
    void** out, uint32_t* state,
    cugeo_geometry_cuda_point_region_nearest_cursor_telemetry* telemetry,
    cugeo_geometry_cuda_stats* stats, cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
    return point_region_nearest_cursor_create_impl(
        context, point_resource, index_resource, request, nullptr, cancel,
        out, state, telemetry, stats, diagnostic);
}

cugeo_geometry_cuda_status point_region_nearest_cursor_create_selected_device(
    void* context, void* point_resource, void* index_resource,
    const cugeo_geometry_cuda_point_region_nearest_request* request,
    const cugeo_geometry_cuda_cuda_row_selection_desc* selection, void* cancel,
    void** out, uint32_t* state,
    cugeo_geometry_cuda_point_region_nearest_cursor_telemetry* telemetry,
    cugeo_geometry_cuda_stats* stats, cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
    return point_region_nearest_cursor_create_impl(
        context, point_resource, index_resource, request, selection, cancel,
        out, state, telemetry, stats, diagnostic);
}

void point_region_nearest_cursor_destroy(void* context,
                                         void* resource) noexcept {
    auto* c = static_cast<Context*>(context);
    CUcontext previous = nullptr;
    cuCtxGetCurrent(&previous);
    cuCtxSetCurrent(c->context);
    int device = 0, independent = 0;
    cugeo_geometry_cuda_cpp_runtime_binding(c->options.device_ordinal, 1, &device,
                              &independent);
    delete static_cast<NearestCursor*>(resource);
    cugeo_geometry_cuda_cpp_runtime_binding(device, independent, nullptr, nullptr);
    cuCtxSetCurrent(previous);
}

cugeo_geometry_cuda_status point_region_nearest_cursor_next(
    void* context, void* resource, uint64_t capacity, void** out,
    uint32_t* state,
    cugeo_geometry_cuda_point_region_nearest_cursor_telemetry* telemetry,
    cugeo_geometry_cuda_stats* stats, cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
    auto* c = static_cast<Context*>(context);
    auto* cursor = static_cast<NearestCursor*>(resource);
    bool started = false;
    const auto status = guarded(diagnostic, [&] {
        Scope scope(c);
        require(cursor->state != CUGEO_GEOMETRY_CUDA_CURSOR_CANCELLED &&
                    cursor->state != CUGEO_GEOMETRY_CUDA_CURSOR_FAILED,
                cursor->status,
                "nearest cursor is terminal; complete pair bag is unavailable");

        stats->runtime_baseline = c->residency();
        AllocationPlan plan(c, stats);
        // One page carries as many whole or partial tiles as fit, so a
        // sparse domain (most queries NULL or EMPTY, or k above the few
        // eligible targets) still fills the caller's page instead of
        // returning one small tile per call. The page is sized to what the
        // remaining domain can still emit, never more than `capacity`, and
        // is admitted before query work: a capacity failure here leaves the
        // continuation untouched for a smaller retry.
        const auto page = std::min(capacity, remaining_pairs(cursor));
        auto result =
            make_result(c, CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_NEAREST_PAIRS, page);
        Drain drain{c};
        checkpoint(cursor->cancel);

        if (cursor->minimum() && page)
            submitted(cugeo_geometry_cuda_cpp_point_region_nearest_reset(cursor->emission_control, c->stream));
        cugeo_geometry_cuda_point_region_nearest_control total{};
        uint64_t emitted = 0;
        while (cursor->state == CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE && emitted < page) {
            if (!cursor->tile_ready) {
                const auto host = run_tile(c, cursor, stats, &started);
                accumulate(total, host);
            }
            const auto count = std::min(
                page - emitted,
                cursor->tile_output_count - cursor->tile_emitted);
            if (count) {
                checkpoint(cursor->cancel);
                started = true;
                if (cursor->minimum())
                    submitted(cugeo_geometry_cuda_cpp_nearest_minimum_emit(
                        &cursor->query, &cursor->view, cursor->active_rows,
                        cursor->lanes, cursor->tile_emitted, count,
                        cursor->control_mirror->as<const cugeo_geometry_cuda_cpp_nearest_minimum_control>()->uniform_count,
                        static_cast<uint64_t*>(result->values) + emitted,
                        result->right_rows + emitted, result->distance + emitted,
                        cursor->emission_control, c->stream));
                else
                    submitted(cugeo_geometry_cuda_cpp_point_region_nearest_emit(
                        cursor->packed_queries, cursor->packed_targets,
                        cursor->packed_distances, cursor->tile_emitted, count,
                        static_cast<uint64_t*>(result->values) + emitted,
                        result->right_rows + emitted,
                        result->distance + emitted, c->stream));
                ++stats->kernel_launches;
            }
            cursor->tile_emitted += count;
            emitted += count;
            if (cursor->tile_emitted == cursor->tile_output_count) {
                cursor->query_offset += cursor->active_rows;
                cursor->active_rows = 0;
                cursor->tile_output_count = 0;
                cursor->tile_emitted = 0;
                cursor->tile_ready = false;
                if (cursor->query_offset == cursor->request.query_count)
                    cursor->state = CUGEO_GEOMETRY_CUDA_CURSOR_DONE;
            }
        }
        if (cursor->minimum() && page) {
            // The emission copy writes the common prefix and preserves the live tile's uniform count.
            constexpr auto bytes = offsetof(cugeo_geometry_cuda_cpp_nearest_minimum_control, uniform_count);
            static_assert(bytes == sizeof(cugeo_geometry_cuda_point_region_nearest_control));
            enqueue_known_device_control_to_host(c, *cursor->storage, cursor->emission_control,
                                                cursor->mirror(), bytes);
        }
        drain.retire();
        if (cursor->minimum() && page)
            accumulate(total, checked_control(*cursor->mirror(), stats));
        checkpoint(cursor->cancel);

        result->length = emitted;
        stats->candidate_pairs = total.bbox_candidates;
        stats->refinement_pairs = total.refinements;
        stats->matched_pairs = total.finite_distances;
        stats->output_count = emitted;
        stats->reused_index = 1;
        stats->retained_bytes = retained_bytes(
            cursor->index, {cursor->operands.buffer(0), cursor->operands.buffer(1), cursor->query_rows.get(),
                            cursor->storage.get(), result->buffer.get()});
        stats->context_owned_device_bytes = c->owned;
        stats->observed_peak = c->observed_residency();

        fill_stable_telemetry(cursor, telemetry);
        telemetry->completed_query_rows = total.completed_queries;
        telemetry->query_tiles = total.query_tiles;
        telemetry->radius_rounds = total.radius_rounds;
        telemetry->exhaustive_rounds = total.exhaustive_rounds;
        telemetry->tree_node_visits = total.tree_node_visits;
        telemetry->bbox_candidate_pairs = total.bbox_candidates;
        telemetry->refinement_pairs = total.refinements;
        telemetry->finite_distance_pairs = total.finite_distances;
        telemetry->emitted_pairs = emitted;
        telemetry->cursor_launches = stats->kernel_launches;
        telemetry->logical_workspace_peak_bytes = add(
            add(cursor->query_rows
                    ? cursor->query_rows->logical_bytes
                    : 0,
                cursor->storage ? cursor->storage->logical_bytes : 0),
            result->buffer ? result->buffer->logical_bytes : 0);
        telemetry->physical_workspace_peak_bytes = pin_bytes(
            {cursor->query_rows.get(), cursor->storage.get(),
             result->buffer.get()});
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
