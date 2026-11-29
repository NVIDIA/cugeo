// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "api_internal.hpp"

#include <algorithm>

struct cugeo_geometry_cuda_point_region_knn_bound_cursor {
    std::atomic<uint64_t> refs{1};
    cugeo_geometry_cuda_context* owner;
    cugeo_geometry_cuda_geometry* points;
    cugeo_geometry_cuda_index* index;
    const cugeo_geometry_cuda_provider_table* provider;
    void* state = nullptr;
    void* cancel = nullptr;
    bool reserved = false;
    bool requested = false;
    std::mutex next_mutex, completion_mutex;
    uint32_t phase = CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE;
    cugeo_geometry_cuda_status terminal_status = CUGEO_GEOMETRY_CUDA_SUCCESS;
    uint64_t batches = 0, completed = 0, emitted = 0;
    cugeo_geometry_cuda_point_region_knn_bound_cursor_telemetry telemetry =
        CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_point_region_knn_bound_cursor_telemetry);

    cugeo_geometry_cuda_point_region_knn_bound_cursor(cugeo_geometry_cuda_context* context,
                                             cugeo_geometry_cuda_geometry* query_points,
                                             cugeo_geometry_cuda_index* target_index)
        : owner(context), points(query_points), index(target_index),
          provider(context->provider) {
        cugeo_geometry_cuda_context_retain(context);
        cugeo_geometry_cuda_geometry_retain(query_points);
        cugeo_geometry_cuda_index_retain(target_index);
    }
    ~cugeo_geometry_cuda_point_region_knn_bound_cursor() {
        {
            std::lock_guard<std::mutex> lock(owner->mutex);
            if (state)
                provider->point_region_knn_bound_cursor_destroy(
                    owner->state, state);
            if (cancel) provider->cancel_destroy(cancel);
            if (reserved)
                provider->host_release(owner->state, sizeof(*this));
        }
        cugeo_geometry_cuda_index_release(index);
        cugeo_geometry_cuda_geometry_release(points);
        cugeo_geometry_cuda_context_release(owner);
    }
};

namespace {

constexpr uint64_t kSeededMaximumK = 32;
constexpr uint64_t kSeedDirectoryMaximumK = 4096;

// Mirrors the provider: which requests retain grid-cell seeds.
bool seeded(const cugeo_geometry_cuda_point_region_knn_bound_request& request) {
    const bool tight = (request.flags & (CUGEO_GEOMETRY_CUDA_KNN_BOUND_TIGHT |
                                         CUGEO_GEOMETRY_CUDA_KNN_BOUND_VERTICES)) != 0;
    return request.direction == CUGEO_GEOMETRY_CUDA_KNN_BOUND_UPPER &&
           (request.k <= kSeededMaximumK ||
            (!tight && request.k <= kSeedDirectoryMaximumK));
}

bool add_checked(uint64_t& value, uint64_t increment) {
    if (increment > UINT64_MAX - value) return false;
    value += increment;
    return true;
}

cugeo_geometry_cuda_status terminal_failure(
    cugeo_geometry_cuda_point_region_knn_bound_cursor* cursor,
    cugeo_geometry_cuda_diagnostic* diagnostic_out, cugeo_geometry_cuda_status status,
    const char* message) {
    cursor->phase = CUGEO_GEOMETRY_CUDA_CURSOR_FAILED;
    cursor->terminal_status = status;
    diagnostic(diagnostic_out, status, message);
    return status;
}

void validate_request(
    cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* points, cugeo_geometry_cuda_index* index,
    const cugeo_geometry_cuda_point_region_knn_bound_request* request) {
    owner(context, points);
    owner(context, index);
    descriptor(request);
    require(!(request->flags & ~uint32_t(CUGEO_GEOMETRY_CUDA_KNN_BOUND_TIGHT |
                                         CUGEO_GEOMETRY_CUDA_KNN_BOUND_VERTICES)),
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "unknown KNN bound certificate flags");
    require(request->aggregate >= CUGEO_GEOMETRY_CUDA_KNN_BOUND_AVG &&
                request->aggregate <= CUGEO_GEOMETRY_CUDA_KNN_BOUND_MAX,
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "unknown KNN bound aggregate");
    require(request->direction == CUGEO_GEOMETRY_CUDA_KNN_BOUND_UPPER ||
                request->direction == CUGEO_GEOMETRY_CUDA_KNN_BOUND_LOWER,
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "unknown KNN bound direction");
    require(request->lower_range >= 0.0 &&
                (request->direction == CUGEO_GEOMETRY_CUDA_KNN_BOUND_LOWER ||
                 request->lower_range == 0.0),
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
            "KNN bound lower range is negative, NaN or set for UPPER");
    require(request->distance_mode == CUGEO_GEOMETRY_CUDA_KNN_PLANAR,
            CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
            "KNN bound certificates support planar distance only");
    require(operation_kind(points) == CUGEO_GEOMETRY_CUDA_POINT, CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
            "KNN bound certificates require Point queries");
    require(request->first_query <= points->rows &&
                request->query_count <=
                    points->rows - request->first_query,
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
            "KNN bound certificate query range is outside the Point source");
    require(request->k && request->k <= uint64_t(INT32_MAX),
            CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
            "KNN bound certificates require 1 <= k <= INT32_MAX");
    require(context->provider->point_region_knn_bound_cursor_create &&
                context->provider->point_region_knn_bound_cursor_destroy &&
                context->provider->point_region_knn_bound_cursor_next,
            CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION,
            "provider does not implement KNN bound certificates");
}

bool stable(
    const cugeo_geometry_cuda_point_region_knn_bound_cursor_telemetry& left,
    const cugeo_geometry_cuda_point_region_knn_bound_cursor_telemetry& right) {
    return left.provider == right.provider &&
           left.distance_mode == right.distance_mode &&
           left.aggregate == right.aggregate &&
           left.direction == right.direction &&
           left.first_query == right.first_query &&
           left.query_count == right.query_count && left.k == right.k &&
           left.index_preparation_count == right.index_preparation_count &&
           left.retained_index_bytes == right.retained_index_bytes &&
           left.index_reuse_count == right.index_reuse_count &&
           left.grid_cells == right.grid_cells &&
           left.retained_seed_rows == right.retained_seed_rows &&
           left.admitted_page_rows == right.admitted_page_rows;
}

}  // namespace

extern "C" void cugeo_geometry_cuda_point_region_knn_bound_cursor_retain(
    cugeo_geometry_cuda_point_region_knn_bound_cursor* cursor) {
    retain(cursor);
}

extern "C" void cugeo_geometry_cuda_point_region_knn_bound_cursor_release(
    cugeo_geometry_cuda_point_region_knn_bound_cursor* cursor) {
    release(cursor);
}

namespace {

void validate_selection(const cugeo_geometry_cuda_point_region_knn_bound_request* request,
                        const cugeo_geometry_cuda_cuda_row_selection_desc* selection) {
    descriptor(selection);
    require(!selection->flags && !selection->reserved0 &&
                !selection->reserved1,
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
            "unknown selected KNN bound flags or reserved field");
    require(!request->first_query &&
                selection->count == request->query_count,
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
            "selected KNN bound rows require first_query=0 and matching query_count");
    require(selection->count <= UINT64_MAX / sizeof(uint64_t) &&
                selection->rows_bytes == selection->count * sizeof(uint64_t),
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
            "selected KNN bound row-ID span/extent mismatch");
    require(!selection->count || selection->rows, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
            "missing selected KNN bound row-ID span");
}

cugeo_geometry_cuda_status create_cursor(
    cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* points, cugeo_geometry_cuda_index* index,
    const cugeo_geometry_cuda_point_region_knn_bound_request* request,
    const cugeo_geometry_cuda_cuda_row_selection_desc* selection,
    cugeo_geometry_cuda_point_region_knn_bound_cursor** out, cugeo_geometry_cuda_stats* stats,
    cugeo_geometry_cuda_diagnostic* diagnostic_out) {
    if (out) *out = nullptr;
    return boundary(diagnostic_out, [&]() -> cugeo_geometry_cuda_status {
        validate_request(context, points, index, request);
        if (selection) validate_selection(request, selection);
        stats_init(stats);
        require(out, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "missing KNN bound certificate cursor output");
        auto cursor =
            std::make_unique<cugeo_geometry_cuda_point_region_knn_bound_cursor>(
                context, points, index);
        cugeo_geometry_cuda_stats local_stats = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
        cugeo_geometry_cuda_point_region_knn_bound_cursor_telemetry initial =
            CUGEO_GEOMETRY_CUDA_STRUCT_INIT(
                cugeo_geometry_cuda_point_region_knn_bound_cursor_telemetry);
        cugeo_geometry_cuda_status status;
        {
            std::lock_guard<std::mutex> lock(context->mutex);
            status = context->provider->host_reserve(
                context->state, sizeof(*cursor), diagnostic_out);
            if (!status) {
                cursor->reserved = true;
                cursor->cancel = context->provider->cancel_create();
                if (!cursor->cancel) {
                    diagnostic(diagnostic_out,
                               CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED,
                               "KNN bound certificate cancellation allocation failed");
                    status = CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED;
                } else {
                    status = context->provider
                                 ->point_region_knn_bound_cursor_create(
                                     context->state, points->state,
                                     index->state, request, selection,
                                     cursor->cancel,
                                     &cursor->state, &cursor->phase,
                                     &initial, &local_stats,
                                     diagnostic_out);
                }
            }
        }
        stats_copy(stats, local_stats);
        if (status) return status;
        const bool valid_phase =
            (request->query_count &&
             cursor->phase == CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE) ||
            (!request->query_count && cursor->phase == CUGEO_GEOMETRY_CUDA_CURSOR_DONE);
        if (!valid_phase ||
            initial.provider != cursor->provider->provider ||
            initial.distance_mode != request->distance_mode ||
            initial.aggregate != request->aggregate ||
            initial.direction != request->direction ||
            initial.first_query != request->first_query ||
            initial.query_count != request->query_count ||
            initial.k != request->k ||
            initial.index_preparation_count != 1 ||
            !initial.index_reuse_count ||
            initial.completed_query_rows ||
            initial.finite_certificates ||
            initial.fallback_certificates ||
            initial.requested_page_capacity ||
            initial.effective_page_capacity ||
            initial.maximum_emitted_page_rows ||
            initial.certificate_pages || initial.reduction_passes ||
            initial.grid_cells !=
                (request->query_count && seeded(*request) ? 256u : 0u) ||
            initial.retained_seed_rows !=
                initial.grid_cells * request->k ||
            initial.admitted_page_rows > request->query_count ||
            (request->query_count && !initial.admitted_page_rows) ||
            initial.seed_score_passes != initial.topk_selections ||
            (initial.seed_score_passes &&
             initial.seed_score_passes != initial.grid_cells) ||
            local_stats.output_count || !local_stats.reused_index ||
            (initial.seed_score_passes && !local_stats.kernel_launches)) {
            diagnostic(diagnostic_out, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
                       "provider returned invalid KNN bound certificate metadata");
            return CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
        }
        cursor->telemetry = initial;
        *out = cursor.release();
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}

}  // namespace

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_point_region_knn_bound_cursor_create(
    cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* points, cugeo_geometry_cuda_index* index,
    const cugeo_geometry_cuda_point_region_knn_bound_request* request,
    cugeo_geometry_cuda_point_region_knn_bound_cursor** out, cugeo_geometry_cuda_stats* stats,
    cugeo_geometry_cuda_diagnostic* diagnostic_out) {
    return create_cursor(context, points, index, request, nullptr, out, stats,
                         diagnostic_out);
}

extern "C" cugeo_geometry_cuda_status
cugeo_geometry_cuda_point_region_knn_bound_cursor_create_selected_device(
    cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* points, cugeo_geometry_cuda_index* index,
    const cugeo_geometry_cuda_point_region_knn_bound_request* request,
    const cugeo_geometry_cuda_cuda_row_selection_desc* selection,
    cugeo_geometry_cuda_point_region_knn_bound_cursor** out, cugeo_geometry_cuda_stats* stats,
    cugeo_geometry_cuda_diagnostic* diagnostic_out) {
    if (out) *out = nullptr;
    if (!selection) {
        diagnostic(diagnostic_out, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                   "missing selected KNN bound row descriptor");
        return CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;
    }
    return create_cursor(context, points, index, request, selection, out,
                         stats, diagnostic_out);
}

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_point_region_knn_bound_cursor_next(
    cugeo_geometry_cuda_point_region_knn_bound_cursor* cursor, uint64_t capacity,
    cugeo_geometry_cuda_result** out, cugeo_geometry_cuda_stats* stats,
    cugeo_geometry_cuda_diagnostic* diagnostic_out) {
    if (out) *out = nullptr;
    return boundary(diagnostic_out, [&]() -> cugeo_geometry_cuda_status {
        require(cursor && out, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "missing KNN bound certificate cursor or page output");
        stats_init(stats);
        require(capacity, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "KNN bound certificate page capacity must be positive");
        std::lock_guard<std::mutex> serial(cursor->next_mutex);
        {
            std::lock_guard<std::mutex> finish(cursor->completion_mutex);
            require(cursor->phase != CUGEO_GEOMETRY_CUDA_CURSOR_FAILED &&
                        cursor->phase != CUGEO_GEOMETRY_CUDA_CURSOR_CANCELLED,
                    cursor->terminal_status,
                    "KNN bound certificate cursor is terminal");
            if (cursor->requested) {
                cursor->phase = CUGEO_GEOMETRY_CUDA_CURSOR_CANCELLED;
                cursor->terminal_status = CUGEO_GEOMETRY_CUDA_CANCELLED;
                diagnostic(diagnostic_out, CUGEO_GEOMETRY_CUDA_CANCELLED,
                           "KNN bound certificate cursor cancelled");
                return CUGEO_GEOMETRY_CUDA_CANCELLED;
            }
        }

        auto result = std::make_unique<cugeo_geometry_cuda_result>(cursor->owner);
        cugeo_geometry_cuda_stats local_stats = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
        cugeo_geometry_cuda_point_region_knn_bound_cursor_telemetry delta =
            CUGEO_GEOMETRY_CUDA_STRUCT_INIT(
                cugeo_geometry_cuda_point_region_knn_bound_cursor_telemetry);
        cugeo_geometry_cuda_result_info info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_result_info);
        uint32_t phase = CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE;
        cugeo_geometry_cuda_status status;
        bool provider_succeeded = false;
        {
            std::lock_guard<std::mutex> lock(cursor->owner->mutex);
            status = cursor->provider
                         ->point_region_knn_bound_cursor_next(
                             cursor->owner->state, cursor->state, capacity,
                             &result->state, &phase, &delta, &local_stats,
                             diagnostic_out);
            provider_succeeded = !status;
            if (provider_succeeded)
                status = cursor->provider->result_info(
                    cursor->owner->state, result->state, &info,
                    diagnostic_out);
        }
        stats_copy(stats, local_stats);
        std::lock_guard<std::mutex> finish(cursor->completion_mutex);
        if (cursor->requested) {
            cursor->phase = CUGEO_GEOMETRY_CUDA_CURSOR_CANCELLED;
            cursor->terminal_status = CUGEO_GEOMETRY_CUDA_CANCELLED;
            diagnostic(diagnostic_out, CUGEO_GEOMETRY_CUDA_CANCELLED,
                       "KNN bound certificate cursor cancelled; submitted work drained");
            return CUGEO_GEOMETRY_CUDA_CANCELLED;
        }
        if (status) {
            if (status == CUGEO_GEOMETRY_CUDA_CAPACITY &&
                phase == CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE && !provider_succeeded)
                return status;
            cursor->phase = CUGEO_GEOMETRY_CUDA_CURSOR_FAILED;
            cursor->terminal_status = status;
            return status;
        }
        if ((phase != CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE && phase != CUGEO_GEOMETRY_CUDA_CURSOR_DONE) ||
            info.kind != CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_KNN_BOUND ||
            info.capacity > capacity || info.length > info.capacity ||
            info.length != delta.completed_query_rows ||
            info.length != delta.finite_certificates +
                               delta.fallback_certificates ||
            local_stats.output_count != info.length ||
            // A tree-walk page may split into several launches.
            (delta.certificate_pages
                 ? local_stats.kernel_launches < delta.certificate_pages
                 : local_stats.kernel_launches != 0) ||
            // Window normalization also contributes primitive calls.
            (delta.certificate_pages
                 ? local_stats.primitive_calls < delta.reduction_passes
                 : local_stats.primitive_calls != 0) ||
            (delta.reduction_passes &&
             (!local_stats.primitive_scratch_bytes ||
              local_stats.scratch_bytes <
                  local_stats.primitive_scratch_bytes)) ||
            !stable(delta, cursor->telemetry) ||
            delta.requested_page_capacity ||
            delta.effective_page_capacity ||
            delta.maximum_emitted_page_rows || delta.seed_score_passes ||
            delta.topk_selections)
            return terminal_failure(
                cursor, diagnostic_out, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
                "provider KNN bound certificate page metadata mismatch");
        if (cursor->completed > cursor->telemetry.query_count ||
            info.length >
                cursor->telemetry.query_count - cursor->completed)
            return terminal_failure(
                cursor, diagnostic_out, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
                "KNN bound certificate cursor exceeded its query domain");

        auto batches = cursor->batches;
        auto completed = cursor->completed;
        auto emitted = cursor->emitted;
        auto total = cursor->telemetry;
        const bool accumulated =
            add_checked(batches, 1) &&
            add_checked(completed, info.length) &&
            add_checked(emitted, info.length) &&
            add_checked(total.completed_query_rows,
                        delta.completed_query_rows) &&
            add_checked(total.finite_certificates,
                        delta.finite_certificates) &&
            add_checked(total.fallback_certificates,
                        delta.fallback_certificates) &&
            add_checked(total.certificate_pages,
                        delta.certificate_pages) &&
            add_checked(total.reduction_passes,
                        delta.reduction_passes);
        if (!accumulated)
            return terminal_failure(
                cursor, diagnostic_out, CUGEO_GEOMETRY_CUDA_CAPACITY,
                "cumulative KNN bound certificate progress overflow");
        if (info.capacity) {
            total.requested_page_capacity = std::max(
                total.requested_page_capacity, capacity);
            total.effective_page_capacity = std::max(
                total.effective_page_capacity, info.capacity);
        }
        total.maximum_emitted_page_rows = std::max(
            total.maximum_emitted_page_rows, info.length);
        total.logical_workspace_peak_bytes = std::max(
            total.logical_workspace_peak_bytes,
            delta.logical_workspace_peak_bytes);
        total.physical_workspace_peak_bytes = std::max(
            total.physical_workspace_peak_bytes,
            delta.physical_workspace_peak_bytes);
        if (phase == CUGEO_GEOMETRY_CUDA_CURSOR_DONE &&
            completed != total.query_count)
            return terminal_failure(
                cursor, diagnostic_out, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
                "provider completed KNN bound certificate cursor early");
        cursor->phase = phase;
        cursor->batches = batches;
        cursor->completed = completed;
        cursor->emitted = emitted;
        cursor->telemetry = total;
        *out = result.release();
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_point_region_knn_bound_cursor_cancel(
    cugeo_geometry_cuda_point_region_knn_bound_cursor* cursor,
    cugeo_geometry_cuda_diagnostic* diagnostic_out) {
    return boundary(diagnostic_out, [&]() -> cugeo_geometry_cuda_status {
        require(cursor, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "missing KNN bound certificate cursor");
        std::lock_guard<std::mutex> finish(cursor->completion_mutex);
        if (cursor->phase == CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE) {
            cursor->requested = true;
            cursor->provider->cancel_request(cursor->cancel);
        }
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_point_region_knn_bound_cursor_get_info(
    cugeo_geometry_cuda_point_region_knn_bound_cursor* cursor,
    cugeo_geometry_cuda_point_region_knn_bound_cursor_info* out,
    cugeo_geometry_cuda_diagnostic* diagnostic_out) {
    return boundary(diagnostic_out, [&]() -> cugeo_geometry_cuda_status {
        require(cursor, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "missing KNN bound certificate cursor");
        descriptor(out);
        std::lock_guard<std::mutex> finish(cursor->completion_mutex);
        out->state = cursor->phase;
        out->terminal_status = cursor->terminal_status;
        out->batches = cursor->batches;
        out->completed_query_rows = cursor->completed;
        out->emitted_rows = cursor->emitted;
        out->submitted_launches =
            cursor->provider->cancel_progress(cursor->cancel);
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}

extern "C" cugeo_geometry_cuda_status
cugeo_geometry_cuda_point_region_knn_bound_cursor_get_telemetry(
    cugeo_geometry_cuda_point_region_knn_bound_cursor* cursor,
    cugeo_geometry_cuda_point_region_knn_bound_cursor_telemetry* out,
    cugeo_geometry_cuda_diagnostic* diagnostic_out) {
    return boundary(diagnostic_out, [&]() -> cugeo_geometry_cuda_status {
        require(cursor, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "missing KNN bound certificate cursor");
        descriptor(out);
        std::lock_guard<std::mutex> finish(cursor->completion_mutex);
        const auto size = out->struct_size;
        *out = cursor->telemetry;
        out->struct_size = size;
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}

extern "C" cugeo_geometry_cuda_status
cugeo_geometry_cuda_result_copy_point_region_knn_bound_host(
    cugeo_geometry_cuda_result* result, uint64_t* query_rows, double* bounds,
    uint64_t capacity, cugeo_geometry_cuda_diagnostic* diagnostic_out) {
    return boundary(diagnostic_out, [&]() -> cugeo_geometry_cuda_status {
        require(result, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "missing result");
        require(result->provider->result_copy_point_region_knn_bound,
                CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION,
                "provider does not implement KNN bound certificate host export");
        std::lock_guard<std::mutex> lock(result->owner->mutex);
        return result->provider->result_copy_point_region_knn_bound(
            result->owner->state, result->state, query_rows, bounds,
            capacity, diagnostic_out);
    });
}

extern "C" cugeo_geometry_cuda_status
cugeo_geometry_cuda_result_borrow_point_region_knn_bound_device(
    cugeo_geometry_cuda_result* result, CUstream consumer,
    cugeo_geometry_cuda_cuda_point_region_knn_bound_result_view* view,
    cugeo_geometry_cuda_device_lease** out, cugeo_geometry_cuda_diagnostic* diagnostic_out) {
    if (out) *out = nullptr;
    return boundary(diagnostic_out, [&]() -> cugeo_geometry_cuda_status {
        require(result && out, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "missing result or lease output");
        descriptor(view);
        require(!view->reserved0, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "nonzero reserved field");
        require(result->provider->result_borrow_point_region_knn_bound,
                CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION,
                "provider does not implement KNN bound certificate device export");
        auto lease = std::make_unique<cugeo_geometry_cuda_device_lease>(result);
        cugeo_geometry_cuda_cuda_point_region_knn_bound_result_view internal =
            CUGEO_GEOMETRY_CUDA_STRUCT_INIT(
                cugeo_geometry_cuda_cuda_point_region_knn_bound_result_view);
        cugeo_geometry_cuda_status status;
        {
            std::lock_guard<std::mutex> lock(result->owner->mutex);
            cugeo_geometry_cuda_result_info info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_result_info);
            status = result->provider->result_info(
                result->owner->state, result->state, &info,
                diagnostic_out);
            if (!status) {
                require(info.kind ==
                            CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_KNN_BOUND,
                        CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
                        "result does not contain KNN bound certificates");
                status = lease->borrow([&](void** private_lease) {
                    return result->provider
                        ->result_borrow_point_region_knn_bound(
                            result->owner->state, result->state, consumer,
                            &internal, private_lease, diagnostic_out);
                });
            }
            if (!status) {
                void* expected_context = nullptr;
                int32_t expected_device = -1;
                status = result->provider->context_identity(
                    result->owner->state, &expected_context,
                    &expected_device, diagnostic_out);
                bool reserved = !internal.reserved0;
                for (auto word : internal.reserved) reserved &= !word;
                const bool valid =
                    !status && internal.struct_size == sizeof(internal) &&
                    internal.kind ==
                        CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_KNN_BOUND &&
                    internal.provider == result->provider->provider &&
                    internal.length <= internal.capacity &&
                    internal.cuda_context == expected_context &&
                    internal.device_ordinal == expected_device &&
                    (!internal.length ||
                     (internal.query_rows && internal.bounds)) &&
                    reserved;
                if (!valid) {
                    lease->retire_unpublished();
                    require(false, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
                            "provider KNN bound certificate result-view ABI");
                }
            }
        }
        if (status) return status;
        const auto size = view->struct_size;
        *view = internal;
        view->struct_size = size;
        *out = lease.release();
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}
