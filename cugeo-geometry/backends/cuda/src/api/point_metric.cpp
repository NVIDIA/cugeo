// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "request_metadata.hpp"

#include <algorithm>

struct cugeo_geometry_cuda_point_metric_cursor {
    std::atomic<uint64_t> refs{1};
    cugeo_geometry_cuda_context* owner;
    cugeo_geometry_cuda_geometry* points;
    cugeo_geometry_cuda_geometry* literal;
    const cugeo_geometry_cuda_provider_table* provider;
    void* state = nullptr;
    void* cancel = nullptr;
    bool reserved = false;
    bool requested = false;
    std::mutex next_mutex, completion_mutex;
    uint32_t phase = CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE;
    cugeo_geometry_cuda_status terminal_status = CUGEO_GEOMETRY_CUDA_SUCCESS;
    uint64_t batches = 0, scanned = 0, emitted = 0;
    cugeo_geometry_cuda_point_metric_cursor_telemetry telemetry =
        CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_point_metric_cursor_telemetry);

    cugeo_geometry_cuda_point_metric_cursor(cugeo_geometry_cuda_context* c, cugeo_geometry_cuda_geometry* p,
                              cugeo_geometry_cuda_geometry* q)
        : owner(c), points(p), literal(q), provider(c->provider) {
        cugeo_geometry_cuda_context_retain(c);
        cugeo_geometry_cuda_geometry_retain(p);
        cugeo_geometry_cuda_geometry_retain(q);
    }
    ~cugeo_geometry_cuda_point_metric_cursor() {
        {
            std::lock_guard<std::mutex> lock(owner->mutex);
            if (state) provider->point_metric_cursor_destroy(owner->state, state);
            if (cancel) provider->cancel_destroy(cancel);
            if (reserved) provider->host_release(owner->state, sizeof(*this));
        }
        cugeo_geometry_cuda_geometry_release(literal);
        cugeo_geometry_cuda_geometry_release(points);
        cugeo_geometry_cuda_context_release(owner);
    }
};

namespace {

bool add_checked(uint64_t& value, uint64_t increment) {
    if (increment > UINT64_MAX - value) return false;
    value += increment;
    return true;
}

void point_metric_descriptor(
    cugeo_geometry_cuda_context* c, cugeo_geometry_cuda_geometry* points, cugeo_geometry_cuda_geometry* literal,
    const cugeo_geometry_cuda_point_metric_filter_request* request) {
    owner(c, points);
    owner(c, literal);
    descriptor(request);
    require(!(request->flags & ~uint32_t(CUGEO_GEOMETRY_CUDA_POINT_METRIC_UNBOUNDED)) &&
                !request->reserved0,
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
            "unknown point metric flags or reserved field");
    require(!(request->flags & CUGEO_GEOMETRY_CUDA_POINT_METRIC_UNBOUNDED) ||
                request->radius == 0.0,
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
            "unbounded point metric requires a zero radius");
    require(operation_kind(points) == CUGEO_GEOMETRY_CUDA_POINT && operation_kind(literal) == CUGEO_GEOMETRY_CUDA_POINT,
            CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "point metric filter requires Point geometry inputs");
    require(request->literal_row < literal->rows, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
            "point metric literal row outside geometry extent");
    require(request->first_row <= points->rows &&
                request->row_count <= points->rows - request->first_row,
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
            "point metric row window outside geometry extent");
    require(c->provider->point_metric_cursor_create &&
                c->provider->point_metric_cursor_destroy &&
                c->provider->point_metric_cursor_next,
            CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION,
            "provider does not implement fused point metrics");
}

}  // namespace

extern "C" void cugeo_geometry_cuda_point_metric_cursor_retain(
    cugeo_geometry_cuda_point_metric_cursor* cursor) {
    retain(cursor);
}

extern "C" void cugeo_geometry_cuda_point_metric_cursor_release(
    cugeo_geometry_cuda_point_metric_cursor* cursor) {
    release(cursor);
}

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_point_metric_cursor_create(
    cugeo_geometry_cuda_context* c, cugeo_geometry_cuda_geometry* points, cugeo_geometry_cuda_geometry* literal,
    const cugeo_geometry_cuda_point_metric_filter_request* request,
    cugeo_geometry_cuda_point_metric_cursor** out, cugeo_geometry_cuda_stats* stats,
    cugeo_geometry_cuda_diagnostic* d) {
    if (out) *out = nullptr;
    return boundary(d, [&]() -> cugeo_geometry_cuda_status {
        point_metric_descriptor(c, points, literal, request);
        stats_init(stats);
        require(out, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "missing point metric cursor output");
        auto cursor = std::make_unique<cugeo_geometry_cuda_point_metric_cursor>(
            c, points, literal);
        cugeo_geometry_cuda_stats local_stats = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
        cugeo_geometry_cuda_point_metric_cursor_telemetry local_telemetry =
            CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_point_metric_cursor_telemetry);
        cugeo_geometry_cuda_status status;
        {
            std::lock_guard<std::mutex> lock(c->mutex);
            status = c->provider->host_reserve(c->state, sizeof(*cursor), d);
            if (!status) {
                cursor->reserved = true;
                cursor->cancel = c->provider->cancel_create();
                if (!cursor->cancel) {
                    diagnostic(d, CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED,
                               "point metric cursor cancellation allocation failed");
                    status = CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED;
                } else {
                    status = c->provider->point_metric_cursor_create(
                        c->state, points->state, literal->state, request,
                        cursor->cancel, &cursor->state, &cursor->phase,
                        &local_telemetry, &local_stats, d);
                }
            }
        }
        stats_copy(stats, local_stats);
        if (status) return status;
        cursor->telemetry = local_telemetry;
        cursor->telemetry.kernel_launches = local_stats.kernel_launches;
        *out = cursor.release();
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_point_metric_cursor_next(
    cugeo_geometry_cuda_point_metric_cursor* cursor, uint64_t capacity, cugeo_geometry_cuda_result** out,
    cugeo_geometry_cuda_stats* stats, cugeo_geometry_cuda_diagnostic* d) {
    if (out) *out = nullptr;
    return boundary(d, [&]() -> cugeo_geometry_cuda_status {
        require(cursor && out, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "missing point metric cursor or page output");
        stats_init(stats);
        require(capacity, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "point metric page capacity must be positive");
        std::lock_guard<std::mutex> serial(cursor->next_mutex);
        {
            std::lock_guard<std::mutex> finish(cursor->completion_mutex);
            require(cursor->phase != CUGEO_GEOMETRY_CUDA_CURSOR_FAILED &&
                        cursor->phase != CUGEO_GEOMETRY_CUDA_CURSOR_CANCELLED,
                    cursor->terminal_status,
                    "point metric cursor is terminal; complete output is unavailable");
            if (cursor->requested) {
                cursor->phase = CUGEO_GEOMETRY_CUDA_CURSOR_CANCELLED;
                cursor->terminal_status = CUGEO_GEOMETRY_CUDA_CANCELLED;
                diagnostic(d, CUGEO_GEOMETRY_CUDA_CANCELLED,
                           "point metric cursor cancelled");
                return CUGEO_GEOMETRY_CUDA_CANCELLED;
            }
        }

        auto result = std::make_unique<cugeo_geometry_cuda_result>(cursor->owner);
        cugeo_geometry_cuda_stats local_stats = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
        cugeo_geometry_cuda_point_metric_cursor_telemetry delta =
            CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_point_metric_cursor_telemetry);
        cugeo_geometry_cuda_result_info result_info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_result_info);
        uint32_t phase = CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE;
        cugeo_geometry_cuda_status status;
        {
            std::lock_guard<std::mutex> lock(cursor->owner->mutex);
            status = cursor->provider->point_metric_cursor_next(
                cursor->owner->state, cursor->state, capacity, &result->state,
                &phase, &delta, &local_stats, d);
            if (!status)
                status = cursor->provider->result_info(
                    cursor->owner->state, result->state, &result_info,
                    d);
        }
        stats_copy(stats, local_stats);
        {
            std::lock_guard<std::mutex> finish(cursor->completion_mutex);
            if (cursor->requested) {
                cursor->phase = CUGEO_GEOMETRY_CUDA_CURSOR_CANCELLED;
                cursor->terminal_status = CUGEO_GEOMETRY_CUDA_CANCELLED;
                diagnostic(d, CUGEO_GEOMETRY_CUDA_CANCELLED,
                           "point metric cursor cancelled; submitted work drained");
                return CUGEO_GEOMETRY_CUDA_CANCELLED;
            }
            cursor->phase = phase;
            if (phase == CUGEO_GEOMETRY_CUDA_CURSOR_CANCELLED || phase == CUGEO_GEOMETRY_CUDA_CURSOR_FAILED)
                cursor->terminal_status = status;
            if (status) return status;
            require(result_info.kind == CUGEO_GEOMETRY_CUDA_RESULT_POINT_METRICS,
                    CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
                    "provider returned wrong point metric result kind");
            require(result_info.capacity <= capacity,
                    CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
                    "provider point metric page exceeds requested capacity");
            if (!add_checked(cursor->batches, 1) ||
                !add_checked(cursor->scanned, delta.scanned_rows) ||
                !add_checked(cursor->emitted, delta.emitted_rows)) {
                cursor->phase = CUGEO_GEOMETRY_CUDA_CURSOR_FAILED;
                cursor->terminal_status = CUGEO_GEOMETRY_CUDA_CAPACITY;
                diagnostic(d, CUGEO_GEOMETRY_CUDA_CAPACITY,
                           "cumulative point metric cursor progress overflow");
                return CUGEO_GEOMETRY_CUDA_CAPACITY;
            }
            auto& total = cursor->telemetry;
            const bool telemetry_ok =
                add_checked(total.scanned_rows, delta.scanned_rows) &&
                add_checked(total.null_rows, delta.null_rows) &&
                add_checked(total.empty_rows, delta.empty_rows) &&
                add_checked(total.evaluated_rows, delta.evaluated_rows) &&
                add_checked(total.sentinel_rows, delta.sentinel_rows) &&
                add_checked(total.matched_rows, delta.matched_rows) &&
                add_checked(total.emitted_rows, delta.emitted_rows) &&
                add_checked(total.kernel_launches, delta.kernel_launches);
            if (!telemetry_ok) {
                cursor->phase = CUGEO_GEOMETRY_CUDA_CURSOR_FAILED;
                cursor->terminal_status = CUGEO_GEOMETRY_CUDA_CAPACITY;
                diagnostic(d, CUGEO_GEOMETRY_CUDA_CAPACITY,
                           "cumulative point metric telemetry overflow");
                return CUGEO_GEOMETRY_CUDA_CAPACITY;
            }
            if (result_info.capacity) {
                total.requested_page_capacity =
                    std::max(total.requested_page_capacity, capacity);
                total.effective_page_capacity =
                    std::max(total.effective_page_capacity,
                             result_info.capacity);
            }
            total.maximum_emitted_page_rows =
                std::max(total.maximum_emitted_page_rows,
                         result_info.length);
            *out = result.release();
            return CUGEO_GEOMETRY_CUDA_SUCCESS;
        }
    });
}

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_point_metric_cursor_cancel(
    cugeo_geometry_cuda_point_metric_cursor* cursor, cugeo_geometry_cuda_diagnostic* d) {
    return boundary(d, [&]() -> cugeo_geometry_cuda_status {
        require(cursor, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "missing point metric cursor");
        std::lock_guard<std::mutex> finish(cursor->completion_mutex);
        if (cursor->phase == CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE) {
            cursor->requested = true;
            cursor->provider->cancel_request(cursor->cancel);
        }
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_point_metric_cursor_get_info(
    cugeo_geometry_cuda_point_metric_cursor* cursor, cugeo_geometry_cuda_point_metric_cursor_info* out,
    cugeo_geometry_cuda_diagnostic* d) {
    return boundary(d, [&]() -> cugeo_geometry_cuda_status {
        require(cursor, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "missing point metric cursor");
        descriptor(out);
        std::lock_guard<std::mutex> finish(cursor->completion_mutex);
        out->state = cursor->phase;
        out->terminal_status = cursor->terminal_status;
        out->batches = cursor->batches;
        out->scanned_rows = cursor->scanned;
        out->emitted_rows = cursor->emitted;
        out->submitted_launches =
            cursor->provider->cancel_progress(cursor->cancel);
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_point_metric_cursor_get_telemetry(
    cugeo_geometry_cuda_point_metric_cursor* cursor,
    cugeo_geometry_cuda_point_metric_cursor_telemetry* out,
    cugeo_geometry_cuda_diagnostic* d) {
    return boundary(d, [&]() -> cugeo_geometry_cuda_status {
        require(cursor, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "missing point metric cursor");
        descriptor(out);
        std::lock_guard<std::mutex> finish(cursor->completion_mutex);
        const auto size = out->struct_size;
        *out = cursor->telemetry;
        out->struct_size = size;
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}
