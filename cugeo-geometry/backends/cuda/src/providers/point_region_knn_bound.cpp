// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "fragment_internal.hpp"

#include "../device/point_region_knn_bound.h"
#include "../device/point_region_nearest.h"

#include <algorithm>
#include <cstdio>

namespace cugeo_geometry_cuda::cuda_cpp {
namespace {

struct ProducerEvent {
    CUevent value = nullptr;
    ProducerEvent() { driver(cuEventCreate(&value, CU_EVENT_DISABLE_TIMING)); }
    ~ProducerEvent() {
        if (value) cuEventDestroy(value);
    }
};

struct PageLayout {
    Layout layout;
    uint64_t finite_count = 0;
    uint64_t reduction_scratch = 0;
};

PageLayout page_layout(uint64_t rows, uint64_t reduction_scratch_bytes) {
    PageLayout result;
    result.finite_count = result.layout.slot(8);
    result.reduction_scratch =
        result.layout.slot(reduction_scratch_bytes);
    return result;
}

struct UpperCursor {
    Context* owner;
    Geometry* points;
    cugeo_geometry_cuda_rt_points point_view{};
    Operands operands;
    Index* index;
    cugeo_geometry_cuda_point_region_knn_bound_request request;
    cugeo_geometry_cuda_prepared_view view{};
    void* cancel;
    std::unique_ptr<Buffer> seeds;
    std::unique_ptr<Buffer> page_workspace;
    // Selected query rows, or null for the contiguous request domain.
    std::unique_ptr<Buffer> selected_rows;
    // Optional Morton order of a page's queries for the tree walk; without
    // it the walk runs in output order.
    std::unique_ptr<Buffer> order_workspace;
    uint32_t* order_keys = nullptr;
    uint32_t* order_positions = nullptr;
    void* order_scratch = nullptr;
    uint64_t order_scratch_bytes = 0;
    uint64_t* seed_targets = nullptr;
    uint64_t* finite_count = nullptr;
    void* reduction_scratch = nullptr;
    uint64_t reduction_scratch_bytes = 0;
    uint64_t admitted_page_rows = 0;
    // Query rows per tree-walk launch: each query walks the tree once per
    // tile of 32 ranks, so a launch covers at most kWalkLaunchQueryTiles
    // query-tiles and the host observes cancellation between launches.
    uint64_t walk_launch_rows = 0;
    uint64_t eligible_targets = 0;
    uint64_t query_offset = 0;
    uint64_t retained_index_bytes = 0;
    uint64_t index_reuse_count = 0;
    uint64_t host_bytes = 0;
    uint64_t build_logical_peak = 0;
    uint64_t build_physical_peak = 0;
    bool coordinate_compatible = false;
    // UPPER with k <= 32 retains grid-cell seeds. Without TIGHT it folds
    // register-resident witnesses from them; with TIGHT the tree walk starts
    // from them. UPPER without TIGHT for 32 < k <= 4096 retains them too and
    // certifies from them and a subtree near each query. Every other
    // request walks the prepared tree without seeds.
    bool seeds_built = false;
    bool seeded = false;
    bool subtree = false;
    uint32_t walk_tile = 0;
    // The UPPER walk refines loose strip witnesses by polygon vertices.
    bool refine = false;
    // k exceeds the eligible targets, so no query can be proved: pages are
    // written unproved without running either certificate path.
    bool unprovable = false;
    uint32_t state = CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE;
    cugeo_geometry_cuda_status status = CUGEO_GEOMETRY_CUDA_SUCCESS;

    UpperCursor(Context* c, Geometry* p, Index* i,
                const cugeo_geometry_cuda_point_region_knn_bound_request& r,
                void* token)
        : owner(c), points(p), index(i), request(r), cancel(token) {
        const auto metadata = add(sizeof(UpperCursor), sizeof(uint64_t));
        c->reserve_host(metadata, "KNN bound certificate metadata exceeds host budget");
        host_bytes = metadata;
    }
    ~UpperCursor() { owner->release_host(host_bytes); }
};

constexpr uint64_t kWalkLaunchQueryTiles = uint64_t{1} << 20;

uint64_t walk_tiles(uint64_t k) { return (k + 31) / 32; }

struct LaunchEvent {
    CUevent value = nullptr;
    LaunchEvent() { driver(cuEventCreate(&value, CU_EVENT_DISABLE_TIMING)); }
    ~LaunchEvent() {
        if (value) cuEventDestroy(value);
    }
    LaunchEvent(const LaunchEvent&) = delete;
    LaunchEvent& operator=(const LaunchEvent&) = delete;
};

void validate_request(Context* c, Geometry* points, Index* index,
                      const cugeo_geometry_cuda_point_region_knn_bound_request& request,
                      cugeo_geometry_cuda_prepared_view* view) {
    require_areal_families(index->family_mask);
    require(same_identity(request.expected_query_identity, identity(points->identity)), CUGEO_GEOMETRY_CUDA_STALE_RESOURCE,
            "certificate query identity does not match immutable Point version");
    require(same_identity(request.expected_region_identity, index->identity),
            CUGEO_GEOMETRY_CUDA_STALE_RESOURCE,
            "certificate target identity does not match prepared Region version");
    require(request.first_query <= points->rows && request.query_count <= points->rows - request.first_query,
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "certificate query domain is outside the Point source");
    require(request.k && request.k <= uint64_t(INT32_MAX),
            CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
            "KNN bound certificates require 1 <= k <= INT32_MAX");
    require(request.aggregate >= CUGEO_GEOMETRY_CUDA_KNN_BOUND_AVG &&
                request.aggregate <= CUGEO_GEOMETRY_CUDA_KNN_BOUND_MAX &&
                (request.direction == CUGEO_GEOMETRY_CUDA_KNN_BOUND_UPPER ||
                 request.direction == CUGEO_GEOMETRY_CUDA_KNN_BOUND_LOWER),
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
            "unknown KNN bound aggregate or direction");
    view->struct_size = sizeof(*view);
    view->abi_version = 1;
    require(!cugeo_geometry_cuda_cpp_get_prepared_view(index->session, view),
            CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
            "prepared certificate target view is unavailable");
    require(view->context == c->context, CUGEO_GEOMETRY_CUDA_WRONG_OWNER,
            "prepared certificate target view belongs to another CUDA context");
    require(view->regions.rows == index->rows, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
            "prepared certificate target row count changed");
    require(!index->rows ||
                (view->bounds && view->tree && view->order &&
                 view->tree_leaves),
            CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
            "prepared certificate target view lacks BVH state");
}

void fill_stable_telemetry(
    const UpperCursor* cursor,
    cugeo_geometry_cuda_point_region_knn_bound_cursor_telemetry* telemetry) {
    telemetry->provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
    telemetry->distance_mode = cursor->request.distance_mode;
    telemetry->aggregate = cursor->request.aggregate;
    telemetry->direction = cursor->request.direction;
    telemetry->first_query = cursor->request.first_query;
    telemetry->query_count = cursor->request.query_count;
    telemetry->k = cursor->request.k;
    telemetry->index_preparation_count = 1;
    telemetry->retained_index_bytes = cursor->retained_index_bytes;
    telemetry->index_reuse_count = cursor->index_reuse_count;
    const bool seeds = cursor->seeds_built && cursor->request.query_count;
    telemetry->grid_cells =
        seeds ? CUGEO_GEOMETRY_CUDA_POINT_REGION_KNN_BOUND_GRID_CELLS : 0;
    telemetry->retained_seed_rows =
        seeds ? mul(CUGEO_GEOMETRY_CUDA_POINT_REGION_KNN_BOUND_GRID_CELLS,
                    cursor->request.k)
              : 0;
    telemetry->admitted_page_rows = cursor->admitted_page_rows;
}

void require_selection(Context* c,
                       const cugeo_geometry_cuda_point_region_knn_bound_request& request,
                       const cugeo_geometry_cuda_cuda_row_selection_desc& selection) {
    require(!request.first_query && selection.count == request.query_count,
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
            "selected certificate row count does not match request");
    require(selection.device_ordinal == c->options.device_ordinal &&
                selection.cuda_context == c->context,
            CUGEO_GEOMETRY_CUDA_WRONG_OWNER,
            "selected certificate rows belong to another CUDA context/device");
    stream_owner(c, selection.producer_stream);
    require(selection.rows_bytes == mul(selection.count, 8),
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
            "selected certificate row-ID span/extent mismatch");
    require(!selection.count || selection.rows, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
            "missing selected certificate row-ID span");
    require(!selection.rows ||
                reinterpret_cast<uintptr_t>(selection.rows) % 8 == 0,
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
            "misaligned selected certificate row-ID span");
    device_span(c, selection.rows, selection.rows_bytes);
}

// Copies the selected rows into cursor storage behind the producer stream
// and proves them in range and strictly increasing before any Point read.
void copy_selection(Context* c, UpperCursor* cursor,
                    const cugeo_geometry_cuda_cuda_row_selection_desc& selection,
                    cugeo_geometry_cuda_stats* stats) {
    ProducerEvent producer_ready;
    driver(cuEventRecord(producer_ready.value, selection.producer_stream));
    driver(cuStreamWaitEvent(static_cast<CUstream>(c->stream),
                             producer_ready.value, 0));
    if (!selection.count) return;
    cursor->selected_rows = std::make_unique<Buffer>(c, selection.rows_bytes);
    stream_check(c, cugeo_geometry_cuda_rt_runtime_copy(cursor->selected_rows->address,
                                    selection.rows, selection.rows_bytes, 3,
                                    c->stream));
    stats->d2d_bytes = add(stats->d2d_bytes, selection.rows_bytes);
    Buffer evidence(c, sizeof(cugeo_geometry_cuda_point_region_nearest_control));
    auto* control =
        static_cast<cugeo_geometry_cuda_point_region_nearest_control*>(evidence.address);
    submitted(cugeo_geometry_cuda_cpp_point_region_nearest_reset(control, c->stream));
    checkpoint(cursor->cancel);
    submitted(cugeo_geometry_cuda_cpp_point_region_nearest_validate_selection(
        static_cast<const uint64_t*>(cursor->selected_rows->address),
        selection.count, cursor->point_view.rows, control, c->stream));
    stats->kernel_launches = add(stats->kernel_launches, 2);
    cugeo_geometry_cuda_point_region_nearest_control host{};
    download(c, &host, control, sizeof(host));
    synchronize(c);
    stats->d2h_bytes = add(stats->d2h_bytes, sizeof(host));
    stats->scalar_reads = add(stats->scalar_reads, 1);
    if (host.error == CUGEO_GEOMETRY_CUDA_POINT_REGION_NEAREST_OK) return;
    char message[192]{};
    std::snprintf(
        message, sizeof(message),
        host.error == CUGEO_GEOMETRY_CUDA_POINT_REGION_NEAREST_INVALID_QUERY_ROW
            ? "selected certificate query row %llu at position %llu is outside the Point source"
            : "selected certificate query rows are not strictly increasing (row %llu at position %llu)",
        static_cast<unsigned long long>(host.error_query),
        static_cast<unsigned long long>(host.error_target));
    throw Failure(CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, message);
}

uint64_t logical_bytes(const UpperCursor* cursor, const Buffer* page) {
    uint64_t bytes = 0;
    for (const Buffer* buffer : std::initializer_list<const Buffer*>
         {cursor->seeds.get(), cursor->page_workspace.get(),
          cursor->order_workspace.get(), cursor->selected_rows.get(), page})
        if (buffer) bytes = add(bytes, buffer->logical_bytes);
    return bytes;
}

uint64_t physical_bytes(const UpperCursor* cursor, const Buffer* page) {
    return pin_bytes({cursor->seeds.get(), cursor->page_workspace.get(),
                      cursor->order_workspace.get(),
                      cursor->selected_rows.get(), page});
}

CertificatePage certificate_page(const UpperCursor* cursor, uint64_t rows) {
    return CertificatePage{
        cursor->request.first_query + cursor->query_offset, rows,
        cursor->selected_rows
            ? static_cast<const uint64_t*>(cursor->selected_rows->address) +
                  cursor->query_offset
            : nullptr,
        nullptr};
}

}  // namespace

cugeo_geometry_cuda_status point_region_knn_bound_cursor_create(
    void* context, void* point_resource, void* index_resource,
    const cugeo_geometry_cuda_point_region_knn_bound_request* request,
    const cugeo_geometry_cuda_cuda_row_selection_desc* selection, void* cancel,
    void** out, uint32_t* state,
    cugeo_geometry_cuda_point_region_knn_bound_cursor_telemetry* telemetry,
    cugeo_geometry_cuda_stats* stats, cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
    return guarded(diagnostic, [&] {
        auto* c = static_cast<Context*>(context);
        auto* points = static_cast<Geometry*>(point_resource);
        auto* index = static_cast<Index*>(index_resource);
        Scope scope(c);
        auto cursor = std::make_unique<UpperCursor>(
            c, points, index, *request, cancel);
        validate_request(c, points, index, cursor->request, &cursor->view);
        if (selection) require_selection(c, cursor->request, *selection);
        cursor->operands.context = c;
        cursor->operands.stats = stats;
        cursor->point_view = cursor->operands.states(points);
        cursor->coordinate_compatible = points->identity.srid_mode==CUGEO_GEOMETRY_CUDA_SRID_UNIFORM &&
            cursor->view.regions.identity.srid_mode==CUGEO_GEOMETRY_CUDA_SRID_UNIFORM &&
            points->identity.srid == cursor->view.regions.identity.srid;
        const bool upper = request->direction == CUGEO_GEOMETRY_CUDA_KNN_BOUND_UPPER;
        const bool tight =
            (request->flags &
             (CUGEO_GEOMETRY_CUDA_KNN_BOUND_TIGHT | CUGEO_GEOMETRY_CUDA_KNN_BOUND_VERTICES)) != 0;
        const bool register_k =
            request->k <= CUGEO_GEOMETRY_CUDA_POINT_REGION_KNN_BOUND_SEEDED_MAX_K;
        cursor->seeds_built =
            upper &&
            (register_k ||
             (!tight &&
              request->k <= CUGEO_GEOMETRY_CUDA_POINT_REGION_KNN_BOUND_SEED_DIRECTORY_MAX_K));
        cursor->seeded = cursor->seeds_built && !tight && register_k;
        cursor->subtree = cursor->seeds_built && !tight && !register_k;
        cursor->refine =
            upper && (request->flags & CUGEO_GEOMETRY_CUDA_KNN_BOUND_VERTICES) != 0;
        if (cursor->seeds_built)
            submitted(cugeo_geometry_cuda_cpp_point_region_knn_bound_ready(
                request->k, cursor->seeded));
        if (!cursor->seeded)
            submitted(cugeo_geometry_cuda_cpp_point_region_knn_bound_walk_ready(
                request->k, request->direction, cursor->refine,
                cursor->subtree, &cursor->walk_tile));

        stats->runtime_baseline = c->residency();
        AllocationPlan plan(c, stats);
        Drain drain{c};
        if (selection) copy_selection(c, cursor.get(), *selection, stats);

        if (request->query_count) {
            build_proximity_flags(c, index, cancel, stats, nullptr);
            // The finite-count read covers a whole certificate page; WKB
            // normalization retires each bounded query window within it.
            // Page capacity uses the device memory the context can still commit:
            // each admitted row holds a 16-byte row/bound pair in every page,
            // and half the room stays free for the consumer's page work.
            constexpr uint64_t certificate_row_bytes = 16;
            cursor->admitted_page_rows = std::min(
                {request->query_count, c->options.output_rows,
                 c->cap(2 * certificate_row_bytes) / (2 * certificate_row_bytes)});
            require(cursor->admitted_page_rows, CUGEO_GEOMETRY_CUDA_CAPACITY,
                    "certificate cursor cannot admit one query row");

            cursor->walk_launch_rows = std::max<uint64_t>(
                1, kWalkLaunchQueryTiles / walk_tiles(request->k));

            // The same scratch serves the one-time eligible-target count
            // and every page's finite-certificate count.
            uint64_t reduction_scratch_bytes = 0;
            submitted(cugeo_geometry_cuda_cpp_point_region_knn_bound_reduce_temp_bytes(
                cursor->admitted_page_rows, c->stream,
                &reduction_scratch_bytes));
            uint64_t count_scratch_bytes = 0;
            submitted(cugeo_geometry_cuda_cpp_point_region_knn_bound_count_temp_bytes(
                index->rows, c->stream, &count_scratch_bytes));
            reduction_scratch_bytes =
                std::max(reduction_scratch_bytes, count_scratch_bytes);

            const auto pages = page_layout(cursor->admitted_page_rows,
                                           reduction_scratch_bytes);
            cursor->page_workspace =
                std::make_unique<Buffer>(c, pages.layout.bytes);
            cursor->finite_count = at<uint64_t>(
                *cursor->page_workspace, pages.finite_count);
            cursor->reduction_scratch = at<uint8_t>(
                *cursor->page_workspace, pages.reduction_scratch);
            cursor->reduction_scratch_bytes = reduction_scratch_bytes;

            if (!cursor->seeded && cursor->admitted_page_rows > 1 &&
                cursor->admitted_page_rows < UINT32_MAX) {
                uint64_t scratch_bytes = 0;
                submitted(cugeo_geometry_cuda_cpp_point_region_knn_bound_order_scratch(
                    cursor->admitted_page_rows, &scratch_bytes));
                Layout order;
                const auto words =
                    mul(cursor->admitted_page_rows, 2 * sizeof(uint32_t));
                const auto keys = order.slot(words);
                const auto positions = order.slot(words);
                const auto scratch = order.slot(scratch_bytes);
                try {
                    cursor->order_workspace =
                        std::make_unique<Buffer>(c, order.bytes);
                } catch (const Failure& failure) {
                    if (failure.status != CUGEO_GEOMETRY_CUDA_CAPACITY) throw;
                }
                if (cursor->order_workspace) {
                    auto& storage = *cursor->order_workspace;
                    cursor->order_keys = at<uint32_t>(storage, keys);
                    cursor->order_positions =
                        at<uint32_t>(storage, positions);
                    cursor->order_scratch = at<uint8_t>(storage, scratch);
                    cursor->order_scratch_bytes = scratch_bytes;
                }
            }

            submitted(cugeo_geometry_cuda_cpp_point_region_knn_bound_count_eligible(
                cursor->view.regions.states, index->rows,
                cursor->finite_count, cursor->reduction_scratch,
                cursor->reduction_scratch_bytes, c->stream));
            download(c, &cursor->eligible_targets, cursor->finite_count,
                     sizeof(uint64_t));
            synchronize(c);
            stats->kernel_launches = add(stats->kernel_launches, 1);
            require(cursor->eligible_targets <= index->rows,
                    CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
                    "eligible target count exceeds target rows");
            cursor->unprovable = request->k > cursor->eligible_targets;

            const bool seeds_built = cursor->seeds_built;
            if (seeds_built) {
                const auto seed_rows = mul(
                    CUGEO_GEOMETRY_CUDA_POINT_REGION_KNN_BOUND_GRID_CELLS, request->k);
                cursor->seeds =
                    std::make_unique<Buffer>(c, mul(seed_rows, 8));
                cursor->seed_targets =
                    static_cast<uint64_t*>(cursor->seeds->address);
            }

            checkpoint(cancel);
            if (seeds_built) {
                submitted(cugeo_geometry_cuda_cpp_point_region_knn_bound_build(
                    &cursor->view, request->k,
                    index->proximity_flags
                        ? static_cast<const uint8_t*>(
                              index->proximity_flags->address)
                        : nullptr,
                    cursor->seed_targets, c->stream));
                synchronize(c);
                checkpoint(cancel);
            }
            if (seeds_built && index->rows) {
                // One launch scores and selects all grid cells.
                telemetry->seed_score_passes =
                    CUGEO_GEOMETRY_CUDA_POINT_REGION_KNN_BOUND_GRID_CELLS;
                telemetry->topk_selections =
                    CUGEO_GEOMETRY_CUDA_POINT_REGION_KNN_BOUND_GRID_CELLS;
                stats->kernel_launches = add(stats->kernel_launches, 1);
            }
            cursor->build_logical_peak = logical_bytes(cursor.get(), nullptr);
            cursor->build_physical_peak = physical_bytes(cursor.get(), nullptr);
        } else {
            cursor->state = CUGEO_GEOMETRY_CUDA_CURSOR_DONE;
        }

        cursor->retained_index_bytes = index->retained_bytes();
        record_index_reuse(index);
        cursor->index_reuse_count = index->reuse_count;
        stats->reused_index = 1;
        stats->retained_bytes =
            retained_bytes(index, {cursor->operands.buffer(0), cursor->operands.buffer(1),
                                   cursor->seeds.get(), cursor->page_workspace.get(),
                                   cursor->order_workspace.get(), cursor->selected_rows.get()});
        stats->context_owned_device_bytes = c->owned;
        telemetry->logical_workspace_peak_bytes =
            cursor->build_logical_peak;
        telemetry->physical_workspace_peak_bytes =
            cursor->build_physical_peak;
        fill_stable_telemetry(cursor.get(), telemetry);
        stats->observed_peak = std::max<uint64_t>(
            stats->observed_peak, c->observed_residency());
        *state = cursor->state;
        *out = cursor.release();
    });
}

void point_region_knn_bound_cursor_destroy(void* context,
                                                void* resource) noexcept {
    auto* c = static_cast<Context*>(context);
    CUcontext previous = nullptr;
    cuCtxGetCurrent(&previous);
    cuCtxSetCurrent(c->context);
    int device = 0;
    int independent = 0;
    cugeo_geometry_cuda_cpp_runtime_binding(c->options.device_ordinal, 1, &device,
                              &independent);
    delete static_cast<UpperCursor*>(resource);
    cugeo_geometry_cuda_cpp_runtime_binding(device, independent, nullptr, nullptr);
    cuCtxSetCurrent(previous);
}

cugeo_geometry_cuda_status point_region_knn_bound_cursor_next(
    void* context, void* resource, uint64_t capacity, void** out,
    uint32_t* state,
    cugeo_geometry_cuda_point_region_knn_bound_cursor_telemetry* telemetry,
    cugeo_geometry_cuda_stats* stats, cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
    auto* c = static_cast<Context*>(context);
    auto* cursor = static_cast<UpperCursor*>(resource);
    bool started = false;
    const auto status = guarded(diagnostic, [&] {
        Scope scope(c);
        require(cursor->state != CUGEO_GEOMETRY_CUDA_CURSOR_CANCELLED &&
                    cursor->state != CUGEO_GEOMETRY_CUDA_CURSOR_FAILED,
                cursor->status,
                "certificate cursor is terminal; complete output is unavailable");
        if (cursor->state == CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE)
            require(capacity <= cursor->admitted_page_rows, CUGEO_GEOMETRY_CUDA_CAPACITY,
                    "certificate page capacity exceeds admitted workspace");

        stats->runtime_baseline = c->residency();
        AllocationPlan plan(c, stats);
        auto result = make_result(
            c, CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_KNN_BOUND,
            cursor->state == CUGEO_GEOMETRY_CUDA_CURSOR_DONE ? 0 : capacity);
        Drain drain{c};
        checkpoint(cursor->cancel);

        uint64_t rows = 0;
        uint64_t finite = 0;
        if (cursor->state == CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE) {
            rows = std::min(capacity,
                            cursor->request.query_count -
                                cursor->query_offset);
            checkpoint(cursor->cancel);
            const auto* index_flags =
                cursor->index->proximity_flags
                    ? static_cast<const uint8_t*>(
                          cursor->index->proximity_flags->address)
                    : nullptr;
            auto page = certificate_page(cursor, rows);
            auto* query_rows = static_cast<uint64_t*>(result->values);
            uint64_t launches = 0;
            if (cursor->unprovable) {
                started = true;
                submitted(cugeo_geometry_cuda_cpp_point_region_knn_bound_emit_unproved(
                    &page, cursor->request.direction, query_rows,
                    result->distance, c->stream));
                launches = rows ? 1 : 0;
            } else
                for (uint64_t base = 0; base < rows;) {
                    const auto count =
                        cursor->points->wkb ? std::min(c->options.point_tile, rows - base) : rows;
                    auto window = certificate_page(cursor, rows);
                    window.first_query += base;
                    window.rows = count;
                    if (window.selected)
                        window.selected += base;
                    if (cursor->points->wkb) {
                        auto *source = cursor->points;
                        Geometry *absent = nullptr;
                        cursor->operands.stats = stats;
                        cursor->operands.window(source, absent, count, window.first_query, 0, 0, &started,
                                                CUGEO_GEOMETRY_CUDA_POINT, window.selected, true);
                        cursor->point_view = cursor->operands.points(source);
                    }
                    auto page = window;
                    auto *query_rows = static_cast<uint64_t *>(result->values) + base;
                    auto *distances = result->distance + base;
                    started = true;
                    if (cursor->seeded) {
                        submitted(cugeo_geometry_cuda_cpp_point_region_knn_bound_emit(
                            &cursor->point_view, &cursor->view, &page, cursor->request.k,
                            cursor->request.aggregate, cursor->coordinate_compatible ? 1 : 0, index_flags,
                            cursor->seed_targets, query_rows, distances, c->stream));
                        launches += count ? 1 : 0;
                    } else {
                        // At most two launches are in flight: the next one is queued
                        // before the host waits for the one before it, so the device
                        // never idles between launches and cancellation drains at
                        // most two launches of work.
                        if (cursor->order_workspace && count > 1) {
                            submitted(cugeo_geometry_cuda_cpp_point_region_knn_bound_order(
                                &cursor->point_view, &cursor->view, &page, cursor->order_keys,
                                cursor->order_positions, cursor->order_scratch, cursor->order_scratch_bytes,
                                &page.order, c->stream));
                            launches += 2;
                        }
                        LaunchEvent completed[2];
                        uint64_t walk_launches = 0;
                        for (uint64_t done = 0; done < count;) {
                            const auto batch = std::min(cursor->walk_launch_rows, count - done);
                            if (walk_launches >= 2) {
                                driver(cuEventSynchronize(completed[walk_launches % 2].value));
                                checkpoint(cursor->cancel);
                            }
                            if (cursor->subtree) {
                                submitted(cugeo_geometry_cuda_cpp_point_region_knn_bound_subtree(
                                    &cursor->point_view, &cursor->view, &page, done, batch, cursor->request.k,
                                    cursor->request.aggregate, cursor->coordinate_compatible ? 1 : 0,
                                    index_flags, cursor->seed_targets, query_rows, distances,
                                    cursor->walk_tile, c->stream));
                            } else {
                                submitted(cugeo_geometry_cuda_cpp_point_region_knn_bound_walk(
                                    &cursor->point_view, &cursor->view, &page, done, batch, cursor->request.k,
                                    cursor->request.aggregate, cursor->request.direction,
                                    cursor->request.lower_range, cursor->refine ? 1 : 0,
                                    cursor->coordinate_compatible ? 1 : 0, index_flags, cursor->seed_targets,
                                    query_rows, distances, cursor->walk_tile, c->stream));
                            }
                            driver(cuEventRecord(completed[walk_launches % 2].value,
                                                 static_cast<CUstream>(c->stream)));
                            ++launches;
                            ++walk_launches;
                            done += batch;
                        }
                    }
                    base += count;
                }
            if (!cursor->unprovable) {
                submitted(cugeo_geometry_cuda_cpp_point_region_knn_bound_reduce_finite(
                    result->distance, rows, cursor->finite_count,
                    cursor->reduction_scratch,
                    cursor->reduction_scratch_bytes, c->stream));
                // One scalar per page: a pageable copy completes by the
                // synchronization anyway, so no pinned mirror is allocated.
                download(c, &finite, cursor->finite_count, sizeof(uint64_t));
            }
            drain.retire();
            checkpoint(cursor->cancel);
            require(finite <= rows, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
                    "certificate finite-count reduction exceeded page rows");
            cursor->query_offset = add(cursor->query_offset, rows);
            if (cursor->query_offset == cursor->request.query_count)
                cursor->state = CUGEO_GEOMETRY_CUDA_CURSOR_DONE;
            const bool reduced = rows && !cursor->unprovable;
            stats->kernel_launches = add(stats->kernel_launches, launches);
            stats->primitive_calls = add(stats->primitive_calls, reduced ? 1 : 0);
            stats->primitive_scratch_bytes =
                reduced ? cursor->reduction_scratch_bytes : 0;
            stats->scratch_bytes =
                rows ? cursor->page_workspace->bytes : 0;
            stats->d2h_bytes = add(stats->d2h_bytes, reduced ? sizeof(uint64_t) : 0);
            stats->scalar_reads = add(stats->scalar_reads, reduced ? 1 : 0);
        }

        result->length = rows;
        stats->output_count = rows;
        stats->reused_index = 1;
        stats->retained_bytes = retained_bytes(
            cursor->index, {cursor->operands.buffer(0), cursor->operands.buffer(1), cursor->seeds.get(),
                            cursor->page_workspace.get(), cursor->order_workspace.get(),
                            cursor->selected_rows.get(), result->buffer.get()});
        stats->context_owned_device_bytes = c->owned;

        fill_stable_telemetry(cursor, telemetry);
        telemetry->completed_query_rows = rows;
        telemetry->finite_certificates = finite;
        telemetry->fallback_certificates = rows - finite;
        telemetry->certificate_pages = rows ? 1 : 0;
        telemetry->reduction_passes = rows && !cursor->unprovable ? 1 : 0;
        telemetry->logical_workspace_peak_bytes =
            std::max(cursor->build_logical_peak,
                     logical_bytes(cursor, result->buffer.get()));
        telemetry->physical_workspace_peak_bytes =
            std::max(cursor->build_physical_peak,
                     physical_bytes(cursor, result->buffer.get()));
        stats->observed_peak = c->observed_residency();
        *state = cursor->state;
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
