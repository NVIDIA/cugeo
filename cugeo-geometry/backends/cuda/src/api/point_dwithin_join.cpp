// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the public envelope of the keyless Point x Point ST_DWithin join
// (api.h, contracts/point-dwithin-join.md): descriptor validation, the
// point grid and join cursor handles (references, serialization,
// cancellation, committed progress) and provider result checks.
// Does not own: grid construction or paging (providers/point_dwithin_join.cpp).
#include "request_metadata.hpp"

struct cugeo_geometry_cuda_point_grid {
    std::atomic<uint64_t> refs{1};
    cugeo_geometry_cuda_context* owner;
    const cugeo_geometry_cuda_provider_table* provider;
    void* state = nullptr;
    cugeo_geometry_cuda_point_grid_info info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_point_grid_info);
    explicit cugeo_geometry_cuda_point_grid(cugeo_geometry_cuda_context* c) : owner(c), provider(c->provider) {
        cugeo_geometry_cuda_context_retain(c);
    }
    ~cugeo_geometry_cuda_point_grid() {
        {
            std::lock_guard<std::mutex> lock(owner->mutex);
            if (state) provider->point_grid_destroy(owner->state, state);
        }
        cugeo_geometry_cuda_context_release(owner);
    }
};

struct cugeo_geometry_cuda_point_dwithin_join_cursor {
    std::atomic<uint64_t> refs{1};
    cugeo_geometry_cuda_context* owner;
    cugeo_geometry_cuda_point_grid* grid;
    cugeo_geometry_cuda_geometry* probe;
    const cugeo_geometry_cuda_provider_table* provider;
    void* state = nullptr;
    void* cancel = nullptr;
    bool requested = false;
    std::mutex next_mutex, completion_mutex;
    uint32_t phase = CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE;
    cugeo_geometry_cuda_status terminal_status = CUGEO_GEOMETRY_CUDA_SUCCESS;
    uint64_t row_count = 0;
    cugeo_geometry_cuda_point_dwithin_join_cursor_info progress =
        CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_point_dwithin_join_cursor_info);

    cugeo_geometry_cuda_point_dwithin_join_cursor(cugeo_geometry_cuda_context* c, cugeo_geometry_cuda_point_grid* g, cugeo_geometry_cuda_geometry* p)
        : owner(c), grid(g), probe(p), provider(c->provider) {
        cugeo_geometry_cuda_context_retain(c);
        cugeo_geometry_cuda_point_grid_retain(g);
        cugeo_geometry_cuda_geometry_retain(p);
    }
    ~cugeo_geometry_cuda_point_dwithin_join_cursor() {
        {
            std::lock_guard<std::mutex> lock(owner->mutex);
            if (state) provider->point_dwithin_join_cursor_destroy(owner->state, state);
            if (cancel) provider->cancel_destroy(cancel);
        }
        cugeo_geometry_cuda_geometry_release(probe);
        cugeo_geometry_cuda_point_grid_release(grid);
        cugeo_geometry_cuda_context_release(owner);
    }
};

namespace {

void require_provider(cugeo_geometry_cuda_context* c) {
    require(c->provider->point_grid_prepare && c->provider->point_grid_destroy &&
                c->provider->point_dwithin_join_cursor_create &&
                c->provider->point_dwithin_join_cursor_destroy &&
                c->provider->point_dwithin_join_cursor_next,
            CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION,
            "provider does not implement the Point x Point DWithin join");
}

void window(cugeo_geometry_cuda_geometry* points, uint64_t first, uint64_t count) {
    require(operation_kind(points) == CUGEO_GEOMETRY_CUDA_POINT, CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
            "Point x Point DWithin join requires Point geometry inputs");
    require(first <= points->rows && count <= points->rows - first, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
            "Point x Point DWithin join row window outside geometry extent");
}

cugeo_geometry_cuda_status cursor_failure(cugeo_geometry_cuda_point_dwithin_join_cursor* cursor, cugeo_geometry_cuda_diagnostic* d,
                            cugeo_geometry_cuda_status status, const char* message) {
    cursor->phase = CUGEO_GEOMETRY_CUDA_CURSOR_FAILED;
    cursor->terminal_status = status;
    diagnostic(d, status, message);
    return status;
}

}  // namespace

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_point_grid_prepare(cugeo_geometry_cuda_context* c, cugeo_geometry_cuda_geometry* points,
                                                 const cugeo_geometry_cuda_point_grid_request* request,
                                                 cugeo_geometry_cuda_point_grid** out, cugeo_geometry_cuda_stats* stats,
                                                 cugeo_geometry_cuda_diagnostic* d) {
    if (out) *out = nullptr;
    return boundary(d, [&]() -> cugeo_geometry_cuda_status {
        owner(c, points);
        descriptor(request);
        require(!request->flags && !request->reserved0, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "unknown point grid flags or reserved field");
        window(points, request->first_row, request->row_count);
        scalar_radius_metadata(request->radius);
        require(out, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "missing point grid output");
        stats_init(stats);
        require_provider(c);
        auto grid = std::make_unique<cugeo_geometry_cuda_point_grid>(c);
        cugeo_geometry_cuda_stats local = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
        cugeo_geometry_cuda_point_grid_info info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_point_grid_info);
        cugeo_geometry_cuda_status status;
        {
            std::lock_guard<std::mutex> lock(c->mutex);
            status = c->provider->point_grid_prepare(c->state, points->state, request,
                                                     &grid->state, &info, &local, d);
        }
        stats_copy(stats, local);
        if (status) return status;
        require(info.first_row == request->first_row && info.row_count == request->row_count &&
                    info.nonnull_rows <= info.row_count && info.active_rows <= info.nonnull_rows &&
                    info.mode <= 2 && (info.mode != 0 || info.active_rows == 0),
                CUGEO_GEOMETRY_CUDA_DEVICE_ERROR, "provider returned invalid point grid metadata");
        info.struct_size = sizeof(info);

        grid->info = info;
        *out = grid.release();
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}

extern "C" void cugeo_geometry_cuda_point_grid_retain(cugeo_geometry_cuda_point_grid* grid) { retain(grid); }
extern "C" void cugeo_geometry_cuda_point_grid_release(cugeo_geometry_cuda_point_grid* grid) { release(grid); }

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_point_grid_get_info(cugeo_geometry_cuda_point_grid* grid,
                                                  cugeo_geometry_cuda_point_grid_info* out,
                                                  cugeo_geometry_cuda_diagnostic* d) {
    return boundary(d, [&]() -> cugeo_geometry_cuda_status {
        require(grid, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "missing point grid");
        output_descriptor(out);
        const auto size = out->struct_size;
        *out = grid->info;
        out->struct_size = size;
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}

extern "C" void cugeo_geometry_cuda_point_dwithin_join_cursor_retain(cugeo_geometry_cuda_point_dwithin_join_cursor* cursor) {
    retain(cursor);
}
extern "C" void cugeo_geometry_cuda_point_dwithin_join_cursor_release(cugeo_geometry_cuda_point_dwithin_join_cursor* cursor) {
    release(cursor);
}

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_point_dwithin_join_cursor_create(
    cugeo_geometry_cuda_context* c, cugeo_geometry_cuda_point_grid* grid, cugeo_geometry_cuda_geometry* probe,
    const cugeo_geometry_cuda_point_dwithin_join_request* request, cugeo_geometry_cuda_point_dwithin_join_cursor** out,
    cugeo_geometry_cuda_stats* stats, cugeo_geometry_cuda_diagnostic* d) {
    if (out) *out = nullptr;
    return boundary(d, [&]() -> cugeo_geometry_cuda_status {
        owner(c, probe);
        require(grid, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "missing point grid");
        require(grid->owner == c && grid->provider == c->provider, CUGEO_GEOMETRY_CUDA_WRONG_OWNER,
                "point grid belongs to another context/provider");
        descriptor(request);
        require(!request->flags && request->grid_side <= CUGEO_GEOMETRY_CUDA_POINT_GRID_RIGHT,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "unknown point DWithin join flags or grid side");
        window(probe, request->first_row, request->row_count);
        require(out, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "missing point DWithin join cursor output");
        stats_init(stats);
        require_provider(c);
        auto cursor = std::make_unique<cugeo_geometry_cuda_point_dwithin_join_cursor>(c, grid, probe);
        cursor->row_count = request->row_count;
        cugeo_geometry_cuda_stats local = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
        cugeo_geometry_cuda_status status;
        {
            std::lock_guard<std::mutex> lock(c->mutex);
            cursor->cancel = c->provider->cancel_create();
            if (!cursor->cancel) {
                diagnostic(d, CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED,
                           "point DWithin join cancellation allocation failed");
                status = CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED;
            } else {
                status = c->provider->point_dwithin_join_cursor_create(
                    c->state, grid->state, probe->state, request, cursor->cancel,
                    &cursor->state, &cursor->phase, &local, d);
            }
        }
        stats_copy(stats, local);
        if (status) return status;
        require(cursor->phase == CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE || cursor->phase == CUGEO_GEOMETRY_CUDA_CURSOR_DONE,
                CUGEO_GEOMETRY_CUDA_DEVICE_ERROR, "provider returned invalid point DWithin join cursor state");
        // A cursor done at creation (no probe can match) completed every probe.
        if (cursor->phase == CUGEO_GEOMETRY_CUDA_CURSOR_DONE)
            cursor->progress.completed_probe_rows = request->row_count;
        *out = cursor.release();
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_point_dwithin_join_cursor_next(
    cugeo_geometry_cuda_point_dwithin_join_cursor* cursor, uint64_t capacity, cugeo_geometry_cuda_result** out,
    cugeo_geometry_cuda_stats* stats, cugeo_geometry_cuda_diagnostic* d) {
    if (out) *out = nullptr;
    return boundary(d, [&]() -> cugeo_geometry_cuda_status {
        require(cursor && out, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "missing point DWithin join cursor or page output");
        stats_init(stats);
        require(capacity, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "point DWithin join page capacity must be positive");
        std::lock_guard<std::mutex> serial(cursor->next_mutex);
        {
            std::lock_guard<std::mutex> finish(cursor->completion_mutex);
            require(cursor->phase != CUGEO_GEOMETRY_CUDA_CURSOR_FAILED && cursor->phase != CUGEO_GEOMETRY_CUDA_CURSOR_CANCELLED,
                    cursor->terminal_status,
                    "point DWithin join cursor is terminal; complete output is unavailable");
            if (cursor->requested) {
                cursor->phase = CUGEO_GEOMETRY_CUDA_CURSOR_CANCELLED;
                cursor->terminal_status = CUGEO_GEOMETRY_CUDA_CANCELLED;
                diagnostic(d, CUGEO_GEOMETRY_CUDA_CANCELLED, "point DWithin join cursor cancelled");
                return CUGEO_GEOMETRY_CUDA_CANCELLED;
            }
        }
        auto result = std::make_unique<cugeo_geometry_cuda_result>(cursor->owner);
        cugeo_geometry_cuda_stats local = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
        cugeo_geometry_cuda_point_dwithin_join_cursor_info delta =
            CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_point_dwithin_join_cursor_info);
        cugeo_geometry_cuda_result_info info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_result_info);
        uint32_t phase = CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE;
        cugeo_geometry_cuda_status status;
        bool provider_succeeded = false;
        {
            std::lock_guard<std::mutex> lock(cursor->owner->mutex);
            status = cursor->provider->point_dwithin_join_cursor_next(
                cursor->owner->state, cursor->state, capacity, &result->state, &phase, &delta,
                &local, d);
            provider_succeeded = !status;
            if (provider_succeeded)
                status = cursor->provider->result_info(cursor->owner->state, result->state,
                                                       &info, d);
        }
        stats_copy(stats, local);
        std::lock_guard<std::mutex> finish(cursor->completion_mutex);
        if (cursor->requested) {
            cursor->phase = CUGEO_GEOMETRY_CUDA_CURSOR_CANCELLED;
            cursor->terminal_status = CUGEO_GEOMETRY_CUDA_CANCELLED;
            diagnostic(d, CUGEO_GEOMETRY_CUDA_CANCELLED,
                       "point DWithin join cursor cancelled; submitted work drained");
            return CUGEO_GEOMETRY_CUDA_CANCELLED;
        }
        cursor->phase = phase;
        if (status && provider_succeeded) cursor->phase = CUGEO_GEOMETRY_CUDA_CURSOR_FAILED;
        if (cursor->phase == CUGEO_GEOMETRY_CUDA_CURSOR_CANCELLED || cursor->phase == CUGEO_GEOMETRY_CUDA_CURSOR_FAILED)
            cursor->terminal_status = status;
        if (status) return status;
        if (phase != CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE && phase != CUGEO_GEOMETRY_CUDA_CURSOR_DONE)
            return cursor_failure(cursor, d, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
                                  "provider returned invalid point DWithin join cursor state");
        auto& total = cursor->progress;
        if (info.kind != CUGEO_GEOMETRY_CUDA_RESULT_PAIRS || info.capacity > capacity ||
            info.length > info.capacity || info.length != delta.emitted_rows ||
            delta.completed_probe_rows > cursor->row_count - total.completed_probe_rows ||
            (phase == CUGEO_GEOMETRY_CUDA_CURSOR_DONE) !=
                (total.completed_probe_rows + delta.completed_probe_rows == cursor->row_count))
            return cursor_failure(cursor, d, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
                                  "provider point DWithin join page metadata mismatch");
        total.batches += 1;
        total.completed_probe_rows += delta.completed_probe_rows;
        total.emitted_rows += delta.emitted_rows;
        total.candidate_pairs += delta.candidate_pairs;
        *out = result.release();
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_point_dwithin_join_cursor_cancel(
    cugeo_geometry_cuda_point_dwithin_join_cursor* cursor, cugeo_geometry_cuda_diagnostic* d) {
    return boundary(d, [&]() -> cugeo_geometry_cuda_status {
        require(cursor, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "missing point DWithin join cursor");
        std::lock_guard<std::mutex> finish(cursor->completion_mutex);
        if (cursor->phase == CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE) {
            cursor->requested = true;
            cursor->provider->cancel_request(cursor->cancel);
        }
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_point_dwithin_join_cursor_get_info(
    cugeo_geometry_cuda_point_dwithin_join_cursor* cursor, cugeo_geometry_cuda_point_dwithin_join_cursor_info* out,
    cugeo_geometry_cuda_diagnostic* d) {
    return boundary(d, [&]() -> cugeo_geometry_cuda_status {
        require(cursor, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "missing point DWithin join cursor");
        output_descriptor(out);
        std::lock_guard<std::mutex> finish(cursor->completion_mutex);
        const auto size = out->struct_size;
        *out = cursor->progress;
        out->struct_size = size;
        out->state = cursor->phase;
        out->terminal_status = cursor->terminal_status;
        out->submitted_launches = cursor->provider->cancel_progress(cursor->cancel);
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}
