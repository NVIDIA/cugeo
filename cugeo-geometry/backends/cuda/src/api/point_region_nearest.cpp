// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "api_internal.hpp"

#include <algorithm>
#include <cmath>

struct cugeo_geometry_cuda_point_region_nearest_cursor {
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
    uint64_t batches = 0;
    uint64_t completed = 0;
    uint64_t emitted = 0;
    uint64_t pair_limit = 0;
    cugeo_geometry_cuda_point_region_nearest_cursor_telemetry telemetry =
        CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_point_region_nearest_cursor_telemetry);

    cugeo_geometry_cuda_point_region_nearest_cursor(cugeo_geometry_cuda_context* c, cugeo_geometry_cuda_geometry* p,
                                      cugeo_geometry_cuda_index* i)
        : owner(c), points(p), index(i), provider(c->provider) {
        cugeo_geometry_cuda_context_retain(c);
        cugeo_geometry_cuda_geometry_retain(p);
        cugeo_geometry_cuda_index_retain(i);
    }
    ~cugeo_geometry_cuda_point_region_nearest_cursor() {
        {
            std::lock_guard<std::mutex> lock(owner->mutex);
            if (state)
                provider->point_region_nearest_cursor_destroy(owner->state,
                                                              state);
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

bool add_checked(uint64_t& value, uint64_t increment) {
    if (increment > UINT64_MAX - value) return false;
    value += increment;
    return true;
}

cugeo_geometry_cuda_status terminal_failure(cugeo_geometry_cuda_point_region_nearest_cursor* cursor,
                              cugeo_geometry_cuda_diagnostic* diagnostic_out,
                              cugeo_geometry_cuda_status status, const char* message) {
    cursor->phase = CUGEO_GEOMETRY_CUDA_CURSOR_FAILED;
    cursor->terminal_status = status;
    diagnostic(diagnostic_out, status, message);
    return status;
}

void validate_request(cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* points,
                      cugeo_geometry_cuda_index* index,
                      const cugeo_geometry_cuda_point_region_nearest_request* request) {
    // Queries of every family: MultiPoint and MultiLineString rows have the
    // region layout and take the general search, whose metric measures every
    // family. The index admits its own families when it is prepared.
    owner(context, static_cast<Resource*>(points));
    owner(context, index);
    descriptor(request);
    require(request->selection <= CUGEO_GEOMETRY_CUDA_NEAREST_ALL_MINIMUM,
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "unknown nearest selection");
    const bool minimum = request->selection == CUGEO_GEOMETRY_CUDA_NEAREST_ALL_MINIMUM;
    require(!(request->flags & ~uint32_t(CUGEO_GEOMETRY_CUDA_NEAREST_HAS_CUTOFF)) &&
                (minimum || !request->flags), CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
            "unknown nearest cursor flags");
    require((request->flags & CUGEO_GEOMETRY_CUDA_NEAREST_HAS_CUTOFF)
                ? std::isfinite(request->max_distance) && request->max_distance >= 0
                : request->max_distance == 0,
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "invalid nearest cutoff");
    require(request->distance_mode == CUGEO_GEOMETRY_CUDA_KNN_PLANAR,
            CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
            "fixed-k nearest currently supports planar distance only; spheroid=true is unsupported");
    require(request->first_query <= points->rows &&
                request->query_count <=
                    points->rows - request->first_query,
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
            "nearest query range is outside the query source");
    require(minimum ? request->k == 0
                    : request->k && request->k <= uint64_t(INT32_MAX),
            CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
            "fixed-k nearest requires 1 <= k <= INT32_MAX");
    require(context->provider->point_region_nearest_cursor_destroy &&
                context->provider->point_region_nearest_cursor_next,
            CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION,
            "provider does not implement fixed-k Point-to-Region nearest");
}

bool initial_progress_valid(
    const cugeo_geometry_cuda_point_region_nearest_cursor_telemetry& value,
    uint32_t phase) {
    if (value.requested_pair_capacity || value.effective_pair_capacity ||
        value.maximum_emitted_page_rows || value.query_tiles ||
        value.radius_rounds || value.exhaustive_rounds ||
        value.tree_node_visits || value.bbox_candidate_pairs ||
        value.refinement_pairs || value.finite_distance_pairs ||
        value.emitted_pairs || value.cursor_launches)
        return false;
    if (phase == CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE)
        return value.completed_query_rows == 0;
    return phase == CUGEO_GEOMETRY_CUDA_CURSOR_DONE &&
           value.completed_query_rows == value.query_count;
}

bool stable(const cugeo_geometry_cuda_point_region_nearest_cursor_telemetry& left,
            const cugeo_geometry_cuda_point_region_nearest_cursor_telemetry& right) {
    return left.provider == right.provider &&
           left.distance_mode == right.distance_mode &&
           left.first_query == right.first_query &&
           left.query_count == right.query_count && left.k == right.k &&
           left.index_preparation_count == right.index_preparation_count &&
           left.retained_index_bytes == right.retained_index_bytes &&
           left.index_reuse_count == right.index_reuse_count &&
           left.admitted_query_tile_rows == right.admitted_query_tile_rows &&
           left.null_query_rows == right.null_query_rows &&
           left.empty_query_rows == right.empty_query_rows &&
           left.inactive_target_rows == right.inactive_target_rows;
}

cugeo_geometry_cuda_status create_cursor(
    cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* points, cugeo_geometry_cuda_index* index,
    const cugeo_geometry_cuda_point_region_nearest_request* request,
    const cugeo_geometry_cuda_cuda_row_selection_desc* selection,
    bool selected_entry,
    cugeo_geometry_cuda_point_region_nearest_cursor** out, cugeo_geometry_cuda_stats* stats,
    cugeo_geometry_cuda_diagnostic* diagnostic_out) {
    if (out) *out = nullptr;
    return boundary(diagnostic_out, [&]() -> cugeo_geometry_cuda_status {
        validate_request(context, points, index, request);
        uint64_t per_query = request->k;
        if (request->selection == CUGEO_GEOMETRY_CUDA_NEAREST_ALL_MINIMUM) {
            cugeo_geometry_cuda_index_info info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_index_info);
            const auto status = cugeo_geometry_cuda_index_get_info(index, &info, diagnostic_out);
            if (status) return status;
            per_query = info.rows;
        }
        require(!per_query || request->query_count <= UINT64_MAX / per_query,
                CUGEO_GEOMETRY_CUDA_CAPACITY, "nearest output domain overflows");
        if (selected_entry) {
            descriptor(selection);
            require(!selection->flags && !selection->reserved0 &&
                        !selection->reserved1,
                    CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                    "unknown selected-nearest flags or reserved field");
            require(!request->first_query &&
                        selection->count == request->query_count,
                    CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                    "selected nearest rows require first_query=0 and matching query_count");
            require(selection->count <= UINT64_MAX / sizeof(uint64_t) &&
                        selection->rows_bytes ==
                            selection->count * sizeof(uint64_t),
                    CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                    "selected nearest row-ID span/extent mismatch");
            require(!selection->count || selection->rows,
                    CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                    "missing selected nearest row-ID span");
            require(context->provider
                        ->point_region_nearest_cursor_create_selected_device,
                    CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION,
                    "provider does not implement selected fixed-k Point-to-Region nearest");
        } else {
            require(context->provider->point_region_nearest_cursor_create,
                    CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION,
                    "provider does not implement fixed-k Point-to-Region nearest");
        }
        stats_init(stats);
        require(out, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "missing nearest cursor output");
        auto cursor = std::make_unique<cugeo_geometry_cuda_point_region_nearest_cursor>(
            context, points, index);
        cursor->pair_limit = request->query_count * per_query;
        cugeo_geometry_cuda_stats local_stats = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
        cugeo_geometry_cuda_point_region_nearest_cursor_telemetry initial =
            CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_point_region_nearest_cursor_telemetry);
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
                               "nearest cancellation allocation failed");
                    status = CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED;
                } else if (selected_entry) {
                    status = context->provider
                                 ->point_region_nearest_cursor_create_selected_device(
                                     context->state, points->state,
                                     index->state, request, selection,
                                     cursor->cancel, &cursor->state,
                                     &cursor->phase, &initial, &local_stats,
                                     diagnostic_out);
                } else {
                    status = context->provider
                                 ->point_region_nearest_cursor_create(
                                     context->state, points->state,
                                     index->state, request, cursor->cancel,
                                     &cursor->state, &cursor->phase, &initial,
                                     &local_stats, diagnostic_out);
                }
            }
        }
        stats_copy(stats, local_stats);
        if (status) return status;
        if ((cursor->phase != CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE &&
             cursor->phase != CUGEO_GEOMETRY_CUDA_CURSOR_DONE) ||
            initial.provider != cursor->provider->provider ||
            initial.distance_mode != request->distance_mode ||
            initial.first_query != request->first_query ||
            initial.query_count != request->query_count ||
            initial.k != request->k ||
            initial.index_preparation_count != 1 ||
            !initial.index_reuse_count ||
            initial.null_query_rows + initial.empty_query_rows >
                request->query_count ||
            !initial_progress_valid(initial, cursor->phase)) {
            diagnostic(diagnostic_out, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
                       "provider returned invalid nearest cursor metadata");
            return CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
        }
        cursor->completed = initial.completed_query_rows;
        cursor->telemetry = initial;
        *out = cursor.release();
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}

}  // namespace

extern "C" void cugeo_geometry_cuda_point_region_nearest_cursor_retain(
    cugeo_geometry_cuda_point_region_nearest_cursor* cursor) {
    retain(cursor);
}

extern "C" void cugeo_geometry_cuda_point_region_nearest_cursor_release(
    cugeo_geometry_cuda_point_region_nearest_cursor* cursor) {
    release(cursor);
}

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_point_region_nearest_cursor_create(
    cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* points, cugeo_geometry_cuda_index* index,
    const cugeo_geometry_cuda_point_region_nearest_request* request,
    cugeo_geometry_cuda_point_region_nearest_cursor** out, cugeo_geometry_cuda_stats* stats,
    cugeo_geometry_cuda_diagnostic* diagnostic_out) {
    return create_cursor(context, points, index, request, nullptr, false, out,
                         stats, diagnostic_out);
}

extern "C" cugeo_geometry_cuda_status
cugeo_geometry_cuda_point_region_nearest_cursor_create_selected_device(
    cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* points, cugeo_geometry_cuda_index* index,
    const cugeo_geometry_cuda_point_region_nearest_request* request,
    const cugeo_geometry_cuda_cuda_row_selection_desc* selection,
    cugeo_geometry_cuda_point_region_nearest_cursor** out, cugeo_geometry_cuda_stats* stats,
    cugeo_geometry_cuda_diagnostic* diagnostic_out) {
    return create_cursor(context, points, index, request, selection, true, out,
                         stats, diagnostic_out);
}

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_point_region_nearest_cursor_next(
    cugeo_geometry_cuda_point_region_nearest_cursor* cursor, uint64_t capacity,
    cugeo_geometry_cuda_result** out, cugeo_geometry_cuda_stats* stats,
    cugeo_geometry_cuda_diagnostic* diagnostic_out) {
    if (out) *out = nullptr;
    return boundary(diagnostic_out, [&]() -> cugeo_geometry_cuda_status {
        require(cursor && out, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "missing nearest cursor or page output");
        stats_init(stats);
        require(capacity, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "nearest page capacity must be positive");
        std::lock_guard<std::mutex> serial(cursor->next_mutex);
        {
            std::lock_guard<std::mutex> finish(cursor->completion_mutex);
            require(cursor->phase != CUGEO_GEOMETRY_CUDA_CURSOR_FAILED &&
                        cursor->phase != CUGEO_GEOMETRY_CUDA_CURSOR_CANCELLED,
                    cursor->terminal_status,
                    "nearest cursor is terminal; complete pair bag is unavailable");
            if (cursor->requested) {
                cursor->phase = CUGEO_GEOMETRY_CUDA_CURSOR_CANCELLED;
                cursor->terminal_status = CUGEO_GEOMETRY_CUDA_CANCELLED;
                diagnostic(diagnostic_out, CUGEO_GEOMETRY_CUDA_CANCELLED,
                           "nearest cursor cancelled");
                return CUGEO_GEOMETRY_CUDA_CANCELLED;
            }
        }

        auto result = std::make_unique<cugeo_geometry_cuda_result>(cursor->owner);
        cugeo_geometry_cuda_stats local_stats = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
        cugeo_geometry_cuda_point_region_nearest_cursor_telemetry delta =
            CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_point_region_nearest_cursor_telemetry);
        cugeo_geometry_cuda_result_info result_info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_result_info);
        uint32_t phase = CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE;
        cugeo_geometry_cuda_status status;
        bool provider_succeeded = false;
        {
            std::lock_guard<std::mutex> lock(cursor->owner->mutex);
            status = cursor->provider->point_region_nearest_cursor_next(
                cursor->owner->state, cursor->state, capacity,
                &result->state, &phase, &delta, &local_stats,
                diagnostic_out);
            provider_succeeded = !status;
            if (provider_succeeded)
                status = cursor->provider->result_info(
                    cursor->owner->state, result->state, &result_info,
                    diagnostic_out);
        }
        stats_copy(stats, local_stats);
        {
            std::lock_guard<std::mutex> finish(cursor->completion_mutex);
            if (cursor->requested) {
                cursor->phase = CUGEO_GEOMETRY_CUDA_CURSOR_CANCELLED;
                cursor->terminal_status = CUGEO_GEOMETRY_CUDA_CANCELLED;
                diagnostic(diagnostic_out, CUGEO_GEOMETRY_CUDA_CANCELLED,
                           "nearest cursor cancelled; submitted work drained");
                return CUGEO_GEOMETRY_CUDA_CANCELLED;
            }
            cursor->phase = phase;
            if (status && provider_succeeded)
                cursor->phase = CUGEO_GEOMETRY_CUDA_CURSOR_FAILED;
            if (cursor->phase == CUGEO_GEOMETRY_CUDA_CURSOR_CANCELLED ||
                cursor->phase == CUGEO_GEOMETRY_CUDA_CURSOR_FAILED)
                cursor->terminal_status = status;
            if (status) return status;
            if (phase != CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE && phase != CUGEO_GEOMETRY_CUDA_CURSOR_DONE)
                return terminal_failure(
                    cursor, diagnostic_out, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
                    "provider returned invalid nearest cursor state");
            if (result_info.kind !=
                    CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_NEAREST_PAIRS ||
                result_info.capacity > capacity ||
                result_info.length > result_info.capacity ||
                result_info.length != delta.emitted_pairs ||
                local_stats.candidate_pairs !=
                    delta.bbox_candidate_pairs ||
                local_stats.refinement_pairs != delta.refinement_pairs ||
                local_stats.matched_pairs != delta.finite_distance_pairs ||
                local_stats.output_count != delta.emitted_pairs ||
                local_stats.kernel_launches != delta.cursor_launches)
                return terminal_failure(
                    cursor, diagnostic_out, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
                    "provider nearest page/result telemetry mismatch");
            if (!stable(delta, cursor->telemetry) ||
                delta.requested_pair_capacity ||
                delta.effective_pair_capacity ||
                delta.maximum_emitted_page_rows)
                return terminal_failure(
                    cursor, diagnostic_out, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
                    "provider nearest cursor identity changed");

            auto batches = cursor->batches;
            auto completed = cursor->completed;
            auto emitted = cursor->emitted;
            auto total = cursor->telemetry;
            if (completed > total.query_count ||
                delta.completed_query_rows >
                    total.query_count - completed ||
                emitted > cursor->pair_limit ||
                delta.emitted_pairs >
                    cursor->pair_limit - emitted)
                return terminal_failure(
                    cursor, diagnostic_out, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
                    "provider nearest continuation exceeded its declared domain");
            if (!add_checked(batches, 1) ||
                !add_checked(completed, delta.completed_query_rows) ||
                !add_checked(emitted, delta.emitted_pairs))
                return terminal_failure(
                    cursor, diagnostic_out, CUGEO_GEOMETRY_CUDA_CAPACITY,
                    "cumulative nearest cursor progress overflow");
            bool telemetry_ok =
                add_checked(total.completed_query_rows,
                            delta.completed_query_rows) &&
                add_checked(total.query_tiles, delta.query_tiles) &&
                add_checked(total.radius_rounds, delta.radius_rounds) &&
                add_checked(total.exhaustive_rounds,
                            delta.exhaustive_rounds) &&
                add_checked(total.tree_node_visits,
                            delta.tree_node_visits) &&
                add_checked(total.bbox_candidate_pairs,
                            delta.bbox_candidate_pairs) &&
                add_checked(total.refinement_pairs,
                            delta.refinement_pairs) &&
                add_checked(total.finite_distance_pairs,
                            delta.finite_distance_pairs) &&
                add_checked(total.emitted_pairs, delta.emitted_pairs) &&
                add_checked(total.cursor_launches,
                            delta.cursor_launches);
            if (!telemetry_ok)
                return terminal_failure(
                    cursor, diagnostic_out, CUGEO_GEOMETRY_CUDA_CAPACITY,
                    "cumulative nearest cursor telemetry overflow");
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
                    "provider completed nearest cursor before every query row");
            if (result_info.capacity) {
                total.requested_pair_capacity = std::max(
                    total.requested_pair_capacity, capacity);
                total.effective_pair_capacity = std::max(
                    total.effective_pair_capacity, result_info.capacity);
            }
            total.maximum_emitted_page_rows = std::max(
                total.maximum_emitted_page_rows, result_info.length);
            total.candidate_strategy = delta.candidate_strategy;
            total.candidate_decline = delta.candidate_decline;
            cursor->batches = batches;
            cursor->completed = completed;
            cursor->emitted = emitted;
            cursor->telemetry = total;
            *out = result.release();
            return CUGEO_GEOMETRY_CUDA_SUCCESS;
        }
    });
}

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_point_region_nearest_cursor_cancel(
    cugeo_geometry_cuda_point_region_nearest_cursor* cursor,
    cugeo_geometry_cuda_diagnostic* diagnostic_out) {
    return boundary(diagnostic_out, [&]() -> cugeo_geometry_cuda_status {
        require(cursor, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "missing nearest cursor");
        std::lock_guard<std::mutex> finish(cursor->completion_mutex);
        if (cursor->phase == CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE) {
            cursor->requested = true;
            cursor->provider->cancel_request(cursor->cancel);
        }
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_point_region_nearest_cursor_get_info(
    cugeo_geometry_cuda_point_region_nearest_cursor* cursor,
    cugeo_geometry_cuda_point_region_nearest_cursor_info* out,
    cugeo_geometry_cuda_diagnostic* diagnostic_out) {
    return boundary(diagnostic_out, [&]() -> cugeo_geometry_cuda_status {
        require(cursor, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "missing nearest cursor");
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

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_point_region_nearest_cursor_get_telemetry(
    cugeo_geometry_cuda_point_region_nearest_cursor* cursor,
    cugeo_geometry_cuda_point_region_nearest_cursor_telemetry* out,
    cugeo_geometry_cuda_diagnostic* diagnostic_out) {
    return boundary(diagnostic_out, [&]() -> cugeo_geometry_cuda_status {
        require(cursor, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "missing nearest cursor");
        descriptor(out);
        std::lock_guard<std::mutex> finish(cursor->completion_mutex);
        const auto size = out->struct_size;
        *out = cursor->telemetry;
        out->struct_size = size;
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}

extern "C" cugeo_geometry_cuda_status
cugeo_geometry_cuda_result_copy_point_region_nearest_pairs_host(
    cugeo_geometry_cuda_result* result, uint64_t* query_rows, uint64_t* target_rows,
    double* distances, uint64_t capacity,
    cugeo_geometry_cuda_diagnostic* diagnostic_out) {
    return boundary(diagnostic_out, [&]() -> cugeo_geometry_cuda_status {
        require(result, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "missing result");
        require(result->provider->result_copy_point_region_nearest_pairs,
                CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION,
                "provider does not implement nearest-pair host export");
        std::lock_guard<std::mutex> lock(result->owner->mutex);
        return result->provider->result_copy_point_region_nearest_pairs(
            result->owner->state, result->state, query_rows, target_rows,
            distances, capacity, diagnostic_out);
    });
}

extern "C" cugeo_geometry_cuda_status
cugeo_geometry_cuda_result_borrow_point_region_nearest_pairs_device(
    cugeo_geometry_cuda_result* result, CUstream consumer,
    cugeo_geometry_cuda_cuda_point_region_nearest_result_view* view,
    cugeo_geometry_cuda_device_lease** out, cugeo_geometry_cuda_diagnostic* diagnostic_out) {
    if (out) *out = nullptr;
    return boundary(diagnostic_out, [&]() -> cugeo_geometry_cuda_status {
        require(result && out, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "missing result or lease output");
        descriptor(view);
        require(!view->reserved0, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "nonzero reserved field");
        require(result->provider
                    ->result_borrow_point_region_nearest_pairs,
                CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION,
                "provider does not implement nearest-pair device export");
        auto lease = std::make_unique<cugeo_geometry_cuda_device_lease>(result);
        cugeo_geometry_cuda_cuda_point_region_nearest_result_view internal =
            CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_point_region_nearest_result_view);
        cugeo_geometry_cuda_status status;
        {
            std::lock_guard<std::mutex> lock(result->owner->mutex);
            cugeo_geometry_cuda_result_info info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_result_info);
            status = result->provider->result_info(
                result->owner->state, result->state, &info,
                diagnostic_out);
            if (!status) {
                require(info.kind ==
                            CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_NEAREST_PAIRS,
                        CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
                        "result does not contain nearest pairs");
                status = lease->borrow([&](void** private_lease) {
                    return result->provider
                        ->result_borrow_point_region_nearest_pairs(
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
                const bool valid =
                    !status && internal.struct_size == sizeof(internal) &&
                    internal.kind ==
                        CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_NEAREST_PAIRS &&
                    internal.provider == result->provider->provider &&
                    internal.length <= internal.capacity &&
                    internal.cuda_context == expected_context &&
                    internal.device_ordinal == expected_device &&
                    !internal.reserved0;
                const bool pointers =
                    !internal.length ||
                    (internal.query_rows && internal.target_rows &&
                     internal.distances);
                bool reserved = true;
                for (auto word : internal.reserved) reserved &= !word;
                if (!valid || !pointers || !reserved) {
                    lease->retire_unpublished();
                    require(false, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
                            "provider nearest result-view ABI");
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
