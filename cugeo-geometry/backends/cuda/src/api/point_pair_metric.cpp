// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "request_metadata.hpp"

#include <algorithm>

struct cugeo_geometry_cuda_point_pair_metric_cursor {
    std::atomic<uint64_t> refs{1};
    cugeo_geometry_cuda_context* owner;
    cugeo_geometry_cuda_geometry* left;
    cugeo_geometry_cuda_geometry* right;
    const cugeo_geometry_cuda_provider_table* provider;
    void* state = nullptr;
    void* cancel = nullptr;
    bool reserved = false;
    bool requested = false;
    std::mutex next_mutex, completion_mutex;
    uint32_t phase = CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE;
    cugeo_geometry_cuda_status terminal_status = CUGEO_GEOMETRY_CUDA_SUCCESS;
    uint64_t batches = 0, scanned = 0, emitted = 0;
    cugeo_geometry_cuda_point_pair_metric_cursor_telemetry telemetry =
        CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_point_pair_metric_cursor_telemetry);

    cugeo_geometry_cuda_point_pair_metric_cursor(cugeo_geometry_cuda_context* c, cugeo_geometry_cuda_geometry* l,
                                   cugeo_geometry_cuda_geometry* r)
        : owner(c), left(l), right(r), provider(c->provider) {
        cugeo_geometry_cuda_context_retain(c);
        cugeo_geometry_cuda_geometry_retain(l);
        cugeo_geometry_cuda_geometry_retain(r);
    }
    ~cugeo_geometry_cuda_point_pair_metric_cursor() {
        {
            std::lock_guard<std::mutex> lock(owner->mutex);
            if (state)
                provider->point_pair_metric_cursor_destroy(owner->state,
                                                           state);
            if (cancel) provider->cancel_destroy(cancel);
            if (reserved) provider->host_release(owner->state, sizeof(*this));
        }
        cugeo_geometry_cuda_geometry_release(right);
        cugeo_geometry_cuda_geometry_release(left);
        cugeo_geometry_cuda_context_release(owner);
    }
};

namespace {

bool point_pair_add_checked(uint64_t& value, uint64_t increment) {
    if (increment > UINT64_MAX - value) return false;
    value += increment;
    return true;
}

cugeo_geometry_cuda_status point_pair_terminal_failure(cugeo_geometry_cuda_point_pair_metric_cursor* cursor,
                                         cugeo_geometry_cuda_diagnostic* diagnostic_out,
                                         cugeo_geometry_cuda_status status,
                                         const char* message) {
    cursor->phase = CUGEO_GEOMETRY_CUDA_CURSOR_FAILED;
    cursor->terminal_status = status;
    diagnostic(diagnostic_out, status, message);
    return status;
}

void point_pair_metric_descriptor(
    cugeo_geometry_cuda_context* c, cugeo_geometry_cuda_geometry* left, cugeo_geometry_cuda_geometry* right,
    const cugeo_geometry_cuda_point_pair_metric_request* request) {
    owner(c, left);
    owner(c, right);
    descriptor(request);
    constexpr uint32_t metrics = CUGEO_GEOMETRY_CUDA_POINT_PAIR_METRIC_DISTANCE | CUGEO_GEOMETRY_CUDA_POINT_PAIR_METRIC_SPHERE;
    const auto flags = request->flags;
    require(!(flags & ~(metrics | CUGEO_GEOMETRY_CUDA_POINT_PAIR_METRIC_GEOGRAPHY)) && (flags & metrics) != metrics &&
                (!(flags & CUGEO_GEOMETRY_CUDA_POINT_PAIR_METRIC_GEOGRAPHY) || (flags & CUGEO_GEOMETRY_CUDA_POINT_PAIR_METRIC_SPHERE)) &&
                !request->reserved0,
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
            "unknown or conflicting point-pair metric flags or reserved field");
    require(operation_kind(left) == CUGEO_GEOMETRY_CUDA_POINT && operation_kind(right) == CUGEO_GEOMETRY_CUDA_POINT, CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
            "point-pair metric requires two Point geometry inputs");
    require(left->rows == right->rows, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
            "point-pair metric requires identical row domains");
    require(request->first_row <= left->rows &&
                request->row_count <= left->rows - request->first_row,
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
            "point-pair metric row window outside geometry extent");
    require(c->provider->point_pair_metric_cursor_create &&
                c->provider->point_pair_metric_cursor_destroy &&
                c->provider->point_pair_metric_cursor_next,
            CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION,
            "provider does not implement aligned point-pair metrics");
}

}  // namespace

extern "C" void cugeo_geometry_cuda_point_pair_metric_cursor_retain(
    cugeo_geometry_cuda_point_pair_metric_cursor* cursor) {
    retain(cursor);
}

extern "C" void cugeo_geometry_cuda_point_pair_metric_cursor_release(
    cugeo_geometry_cuda_point_pair_metric_cursor* cursor) {
    release(cursor);
}

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_point_pair_metric_cursor_create(
    cugeo_geometry_cuda_context* c, cugeo_geometry_cuda_geometry* left, cugeo_geometry_cuda_geometry* right,
    const cugeo_geometry_cuda_point_pair_metric_request* request,
    cugeo_geometry_cuda_point_pair_metric_cursor** out, cugeo_geometry_cuda_stats* stats,
    cugeo_geometry_cuda_diagnostic* d) {
    if (out) *out = nullptr;
    return boundary(d, [&]() -> cugeo_geometry_cuda_status {
        point_pair_metric_descriptor(c, left, right, request);
        stats_init(stats);
        require(out, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "missing point-pair metric cursor output");
        auto cursor = std::make_unique<cugeo_geometry_cuda_point_pair_metric_cursor>(
            c, left, right);
        cugeo_geometry_cuda_stats local_stats = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
        cugeo_geometry_cuda_point_pair_metric_cursor_telemetry local_telemetry =
            CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_point_pair_metric_cursor_telemetry);
        cugeo_geometry_cuda_status status;
        {
            std::lock_guard<std::mutex> lock(c->mutex);
            status = c->provider->host_reserve(c->state, sizeof(*cursor), d);
            if (!status) {
                cursor->reserved = true;
                cursor->cancel = c->provider->cancel_create();
                if (!cursor->cancel) {
                    diagnostic(
                        d, CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED,
                        "point-pair metric cancellation allocation failed");
                    status = CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED;
                } else {
                    status = c->provider->point_pair_metric_cursor_create(
                        c->state, left->state, right->state, request,
                        cursor->cancel, &cursor->state, &cursor->phase,
                        &local_telemetry, &local_stats, d);
                }
            }
        }
        stats_copy(stats, local_stats);
        if (status) return status;
        const uint32_t expected_phase = request->row_count
                                            ? CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE
                                            : CUGEO_GEOMETRY_CUDA_CURSOR_DONE;
        if (cursor->phase != expected_phase ||
            local_telemetry.provider != cursor->provider->provider ||
            local_telemetry.first_row != request->first_row ||
            local_telemetry.row_count != request->row_count ||
            local_telemetry.requested_page_capacity ||
            local_telemetry.effective_page_capacity ||
            local_telemetry.maximum_emitted_page_rows ||
            local_telemetry.scanned_rows || local_telemetry.null_rows ||
            local_telemetry.empty_rows || local_telemetry.evaluated_rows ||
            local_telemetry.valid_rows || local_telemetry.invalid_rows ||
            local_telemetry.emitted_rows ||
            local_telemetry.kernel_launches) {
            diagnostic(d, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
                       "provider returned invalid point-pair metric cursor metadata");
            return CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
        }
        cursor->telemetry = local_telemetry;
        cursor->telemetry.kernel_launches = local_stats.kernel_launches;
        *out = cursor.release();
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_point_pair_metric_cursor_next(
    cugeo_geometry_cuda_point_pair_metric_cursor* cursor, uint64_t capacity,
    cugeo_geometry_cuda_result** out, cugeo_geometry_cuda_stats* stats, cugeo_geometry_cuda_diagnostic* d) {
    if (out) *out = nullptr;
    return boundary(d, [&]() -> cugeo_geometry_cuda_status {
        require(cursor && out, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "missing point-pair metric cursor or page output");
        stats_init(stats);
        require(capacity, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "point-pair metric page capacity must be positive");
        std::lock_guard<std::mutex> serial(cursor->next_mutex);
        {
            std::lock_guard<std::mutex> finish(cursor->completion_mutex);
            require(cursor->phase != CUGEO_GEOMETRY_CUDA_CURSOR_FAILED &&
                        cursor->phase != CUGEO_GEOMETRY_CUDA_CURSOR_CANCELLED,
                    cursor->terminal_status,
                    "point-pair metric cursor is terminal; complete output is unavailable");
            if (cursor->requested) {
                cursor->phase = CUGEO_GEOMETRY_CUDA_CURSOR_CANCELLED;
                cursor->terminal_status = CUGEO_GEOMETRY_CUDA_CANCELLED;
                diagnostic(d, CUGEO_GEOMETRY_CUDA_CANCELLED,
                           "point-pair metric cursor cancelled");
                return CUGEO_GEOMETRY_CUDA_CANCELLED;
            }
        }

        auto result = std::make_unique<cugeo_geometry_cuda_result>(cursor->owner);
        cugeo_geometry_cuda_stats local_stats = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
        cugeo_geometry_cuda_point_pair_metric_cursor_telemetry delta =
            CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_point_pair_metric_cursor_telemetry);
        cugeo_geometry_cuda_result_info result_info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_result_info);
        uint32_t phase = CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE;
        cugeo_geometry_cuda_status status;
        bool provider_succeeded = false;
        {
            std::lock_guard<std::mutex> lock(cursor->owner->mutex);
            status = cursor->provider->point_pair_metric_cursor_next(
                cursor->owner->state, cursor->state, capacity, &result->state,
                &phase, &delta, &local_stats, d);
            provider_succeeded = !status;
            if (provider_succeeded)
                status = cursor->provider->result_info(
                    cursor->owner->state, result->state, &result_info, d);
        }
        stats_copy(stats, local_stats);
        {
            std::lock_guard<std::mutex> finish(cursor->completion_mutex);
            if (cursor->requested) {
                cursor->phase = CUGEO_GEOMETRY_CUDA_CURSOR_CANCELLED;
                cursor->terminal_status = CUGEO_GEOMETRY_CUDA_CANCELLED;
                diagnostic(
                    d, CUGEO_GEOMETRY_CUDA_CANCELLED,
                    "point-pair metric cursor cancelled; submitted work drained");
                return CUGEO_GEOMETRY_CUDA_CANCELLED;
            }
            cursor->phase = phase;
            if (status && provider_succeeded) cursor->phase = CUGEO_GEOMETRY_CUDA_CURSOR_FAILED;
            if (cursor->phase == CUGEO_GEOMETRY_CUDA_CURSOR_CANCELLED ||
                cursor->phase == CUGEO_GEOMETRY_CUDA_CURSOR_FAILED)
                cursor->terminal_status = status;
            if (status) return status;
            if (phase != CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE && phase != CUGEO_GEOMETRY_CUDA_CURSOR_DONE)
                return point_pair_terminal_failure(
                    cursor, d, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
                    "provider returned invalid point-pair metric cursor state");
            if (result_info.kind != CUGEO_GEOMETRY_CUDA_RESULT_POINT_PAIR_METRICS)
                return point_pair_terminal_failure(
                    cursor, d, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
                    "provider returned wrong point-pair metric result kind");
            if (result_info.capacity > capacity)
                return point_pair_terminal_failure(
                    cursor, d, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
                    "provider point-pair metric page exceeds requested capacity");
            if (result_info.provider != cursor->telemetry.provider ||
                result_info.length > result_info.capacity ||
                result_info.length != delta.emitted_rows ||
                delta.emitted_rows != delta.scanned_rows ||
                delta.null_rows > delta.scanned_rows ||
                delta.empty_rows > delta.scanned_rows - delta.null_rows ||
                delta.evaluated_rows != delta.scanned_rows - delta.null_rows -
                                            delta.empty_rows ||
                delta.valid_rows != delta.scanned_rows - delta.null_rows ||
                delta.invalid_rows != delta.null_rows ||
                delta.kernel_launches != local_stats.kernel_launches)
                return point_pair_terminal_failure(
                    cursor, d, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
                    "provider point-pair metric page telemetry mismatch");
            if (delta.provider != cursor->telemetry.provider ||
                delta.first_row != cursor->telemetry.first_row ||
                delta.row_count != cursor->telemetry.row_count)
                return point_pair_terminal_failure(
                    cursor, d, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
                    "provider point-pair metric cursor identity changed");

            auto batches = cursor->batches;
            auto scanned = cursor->scanned;
            auto emitted = cursor->emitted;
            auto total = cursor->telemetry;
            if (scanned > total.row_count ||
                delta.scanned_rows > total.row_count - scanned)
                return point_pair_terminal_failure(
                    cursor, d, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
                    "provider point-pair metric continuation exceeded its row window");
            if (!point_pair_add_checked(batches, 1) ||
                !point_pair_add_checked(scanned, delta.scanned_rows) ||
                !point_pair_add_checked(emitted, delta.emitted_rows))
                return point_pair_terminal_failure(
                    cursor, d, CUGEO_GEOMETRY_CUDA_CAPACITY,
                    "cumulative point-pair metric cursor progress overflow");
            const bool telemetry_ok =
                point_pair_add_checked(total.scanned_rows,
                                       delta.scanned_rows) &&
                point_pair_add_checked(total.null_rows, delta.null_rows) &&
                point_pair_add_checked(total.empty_rows, delta.empty_rows) &&
                point_pair_add_checked(total.evaluated_rows,
                                       delta.evaluated_rows) &&
                point_pair_add_checked(total.valid_rows, delta.valid_rows) &&
                point_pair_add_checked(total.invalid_rows,
                                       delta.invalid_rows) &&
                point_pair_add_checked(total.emitted_rows,
                                       delta.emitted_rows) &&
                point_pair_add_checked(total.kernel_launches,
                                       delta.kernel_launches);
            if (!telemetry_ok)
                return point_pair_terminal_failure(
                    cursor, d, CUGEO_GEOMETRY_CUDA_CAPACITY,
                    "cumulative point-pair metric telemetry overflow");
            const uint32_t expected_phase = scanned == total.row_count
                                                ? CUGEO_GEOMETRY_CUDA_CURSOR_DONE
                                                : CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE;
            if (phase != expected_phase)
                return point_pair_terminal_failure(
                    cursor, d, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
                    "provider point-pair metric continuation state mismatch");
            if (result_info.capacity) {
                total.requested_page_capacity =
                    std::max(total.requested_page_capacity, capacity);
                total.effective_page_capacity = std::max(
                    total.effective_page_capacity, result_info.capacity);
            }
            total.maximum_emitted_page_rows =
                std::max(total.maximum_emitted_page_rows,
                         result_info.length);
            cursor->batches = batches;
            cursor->scanned = scanned;
            cursor->emitted = emitted;
            cursor->telemetry = total;
            *out = result.release();
            return CUGEO_GEOMETRY_CUDA_SUCCESS;
        }
    });
}

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_point_pair_metric_cursor_cancel(
    cugeo_geometry_cuda_point_pair_metric_cursor* cursor, cugeo_geometry_cuda_diagnostic* d) {
    return boundary(d, [&]() -> cugeo_geometry_cuda_status {
        require(cursor, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "missing point-pair metric cursor");
        std::lock_guard<std::mutex> finish(cursor->completion_mutex);
        if (cursor->phase == CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE) {
            cursor->requested = true;
            cursor->provider->cancel_request(cursor->cancel);
        }
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_point_pair_metric_cursor_get_info(
    cugeo_geometry_cuda_point_pair_metric_cursor* cursor,
    cugeo_geometry_cuda_point_pair_metric_cursor_info* out, cugeo_geometry_cuda_diagnostic* d) {
    return boundary(d, [&]() -> cugeo_geometry_cuda_status {
        require(cursor, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "missing point-pair metric cursor");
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

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_point_pair_metric_cursor_get_telemetry(
    cugeo_geometry_cuda_point_pair_metric_cursor* cursor,
    cugeo_geometry_cuda_point_pair_metric_cursor_telemetry* out,
    cugeo_geometry_cuda_diagnostic* d) {
    return boundary(d, [&]() -> cugeo_geometry_cuda_status {
        require(cursor, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "missing point-pair metric cursor");
        descriptor(out);
        std::lock_guard<std::mutex> finish(cursor->completion_mutex);
        const auto size = out->struct_size;
        *out = cursor->telemetry;
        out->struct_size = size;
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}
