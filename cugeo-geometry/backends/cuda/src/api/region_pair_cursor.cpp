// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "api_internal.hpp"

#include <algorithm>
#include <cstring>

struct cugeo_geometry_cuda_region_pair_cursor {
    std::atomic<uint64_t> refs{1};
    cugeo_geometry_cuda_context* owner;
    cugeo_geometry_cuda_index* left;
    cugeo_geometry_cuda_index* right;
    const cugeo_geometry_cuda_provider_table* provider;
    void* state = nullptr;
    void* cancel = nullptr;
    bool reserved = false;
    bool requested = false;
    // A nonempty left domain over a right index with rows; without it the
    // cursor is created DONE and evaluates no pair.
    bool has_work = false;
    std::mutex next_mutex, completion_mutex;
    uint32_t phase = CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE;
    cugeo_geometry_cuda_status terminal_status = CUGEO_GEOMETRY_CUDA_SUCCESS;
    uint64_t batches = 0;
    uint64_t completed = 0;
    uint64_t emitted = 0;
    cugeo_geometry_cuda_region_pair_cursor_telemetry telemetry =
        CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_region_pair_cursor_telemetry);

    cugeo_geometry_cuda_region_pair_cursor(cugeo_geometry_cuda_context* c, cugeo_geometry_cuda_index* l, cugeo_geometry_cuda_index* r)
        : owner(c), left(l), right(r), provider(c->provider) {
        cugeo_geometry_cuda_context_retain(c);
        cugeo_geometry_cuda_index_retain(l);
        cugeo_geometry_cuda_index_retain(r);
    }
    ~cugeo_geometry_cuda_region_pair_cursor() {
        {
            std::lock_guard<std::mutex> lock(owner->mutex);
            if (state)
                provider->region_pair_cursor_destroy(owner->state, state);
            if (cancel) provider->cancel_destroy(cancel);
            if (reserved)
                provider->host_release(owner->state, sizeof(*this));
        }
        cugeo_geometry_cuda_index_release(right);
        cugeo_geometry_cuda_index_release(left);
        cugeo_geometry_cuda_context_release(owner);
    }
};

namespace {

bool add_checked(uint64_t& value, uint64_t increment) {
    if (increment > UINT64_MAX - value) return false;
    value += increment;
    return true;
}

cugeo_geometry_cuda_status terminal_failure(cugeo_geometry_cuda_region_pair_cursor* cursor,
                              cugeo_geometry_cuda_diagnostic* diagnostic_out,
                              cugeo_geometry_cuda_status status, const char* message) {
    cursor->phase = CUGEO_GEOMETRY_CUDA_CURSOR_FAILED;
    cursor->terminal_status = status;
    diagnostic(diagnostic_out, status, message);
    return status;
}

void validate_descriptor(cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_index* left,
                         cugeo_geometry_cuda_index* right,
                         const cugeo_geometry_cuda_region_pair_request* request) {
    owner(context, left);
    owner(context, right);
    descriptor(request);
    const bool dwithin = request->operation == CUGEO_GEOMETRY_CUDA_DWITHIN;
    require((request->flags & ~uint32_t(CUGEO_GEOMETRY_CUDA_REGION_PAIR_FIRST_MATCH |
                                        (dwithin ? CUGEO_GEOMETRY_CUDA_REGION_PAIR_RIGHT_FIRST : 0))) == 0 &&
                !request->reserved0,
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "unknown region-pair flags or reserved field");
    require(!request->refused_left_ids == !request->refused_right_ids &&
                !request->refused_left_ids == !request->refused_ids_stream &&
                !request->refused_left_ids == !request->refused_capacity &&
                (!request->refused_left_ids || (request->flags & CUGEO_GEOMETRY_CUDA_REGION_PAIR_FIRST_MATCH)),
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
            "refused region-pair ids are two arrays of a first-match cursor");
    uint64_t radius_bits = 0;
    std::memcpy(&radius_bits, &request->radius, sizeof(radius_bits));
    require(dwithin || radius_bits == 0, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
            "a region-pair radius belongs to ST_DWithin only");
    require(request->operation == CUGEO_GEOMETRY_CUDA_INTERSECTS || request->operation == CUGEO_GEOMETRY_CUDA_CONTAINS ||
                request->operation == CUGEO_GEOMETRY_CUDA_WITHIN || request->operation == CUGEO_GEOMETRY_CUDA_COVERS ||
                request->operation == CUGEO_GEOMETRY_CUDA_COVERED_BY || request->operation == CUGEO_GEOMETRY_CUDA_TOUCHES ||
                dwithin,
            CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
            "region-pair cursor operation must be ST_Intersects, ST_Contains, ST_Within, "
            "ST_Covers, ST_CoveredBy, ST_Touches or ST_DWithin");
    require(request->key_relation == CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_STRICT_ASCENDING ||
                request->key_relation == CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_NONE,
            CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
            "region-pair cursor key relation must be STRICT_ASCENDING or NONE");
    require(!(request->flags & CUGEO_GEOMETRY_CUDA_REGION_PAIR_FIRST_MATCH) ||
                (request->operation == CUGEO_GEOMETRY_CUDA_INTERSECTS &&
                 request->key_relation == CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_NONE),
            CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
            "a first-match region-pair cursor takes ST_Intersects without keys only");
    require(request->key_relation != CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_STRICT_ASCENDING ||
                left == right,
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
            "a strict ascending key relation pairs one index with itself");
    require(request->key_relation != CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_NONE ||
                (!request->expected_key_version_hi &&
                 !request->expected_key_version_lo),
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
            "a region-pair request without keys must not name a key version");
    require(context->provider->region_pair_cursor_create &&
                context->provider->region_pair_cursor_destroy &&
                context->provider->region_pair_cursor_next && context->provider->index_info,
            CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION,
            "provider does not implement prepared Region self-pairs");
}

bool known_decline(cugeo_geometry_cuda_candidate_decline decline) {
    switch (decline) {
        case CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_NONE:
        case CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_NONFINITE:
        case CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_CAPACITY:
        case CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_EMPTY:
        case CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_DEGENERATE_EXTENT:
        case CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_CONSTRUCTION_FAILED:
            return true;
    }
    return false;
}

bool zero_progress(const cugeo_geometry_cuda_region_pair_cursor_telemetry& telemetry) {
    return !telemetry.requested_pair_capacity &&
           !telemetry.effective_pair_capacity &&
           !telemetry.maximum_emitted_page_rows &&
           !telemetry.completed_left_rows && !telemetry.tree_node_visits &&
           !telemetry.bbox_candidate_pairs &&
           !telemetry.null_key_rejections &&
           !telemetry.key_order_rejections && !telemetry.refinement_pairs &&
           !telemetry.exact_match_pairs && !telemetry.emitted_pairs &&
           !telemetry.skipped_inactive_left_rows && !telemetry.refused_left_rows &&
           !telemetry.cursor_launches;
}

}  // namespace

extern "C" void cugeo_geometry_cuda_region_pair_cursor_retain(
    cugeo_geometry_cuda_region_pair_cursor* cursor) {
    retain(cursor);
}

extern "C" void cugeo_geometry_cuda_region_pair_cursor_release(
    cugeo_geometry_cuda_region_pair_cursor* cursor) {
    release(cursor);
}

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_region_pair_cursor_create(
    cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_index* left, cugeo_geometry_cuda_index* right,
    const cugeo_geometry_cuda_region_pair_request* request,
    cugeo_geometry_cuda_region_pair_cursor** out, cugeo_geometry_cuda_stats* stats,
    cugeo_geometry_cuda_diagnostic* diagnostic_out) {
    if (out) *out = nullptr;
    return boundary(diagnostic_out, [&]() -> cugeo_geometry_cuda_status {
        validate_descriptor(context, left, right, request);
        stats_init(stats);
        require(out, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "missing region-pair cursor output");
        auto cursor =
            std::make_unique<cugeo_geometry_cuda_region_pair_cursor>(context, left, right);
        cugeo_geometry_cuda_stats local_stats = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
        cugeo_geometry_cuda_region_pair_cursor_telemetry initial =
            CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_region_pair_cursor_telemetry);
        cugeo_geometry_cuda_status status;
        {
            std::lock_guard<std::mutex> lock(context->mutex);
            status = context->provider->host_reserve(
                context->state, sizeof(*cursor), diagnostic_out);
            if (!status) {
                cursor->reserved = true;
                cursor->cancel = context->provider->cancel_create();
                if (!cursor->cancel) {
                    diagnostic(
                        diagnostic_out, CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED,
                        "region-pair cancellation allocation failed");
                    status = CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED;
                } else {
                    status = context->provider->region_pair_cursor_create(
                        context->state, left->state, right->state, request,
                        cursor->cancel, &cursor->state, &cursor->phase,
                        &initial, &local_stats, diagnostic_out);
                }
            }
        }
        stats_copy(stats, local_stats);
        if (status) return status;
        cugeo_geometry_cuda_index_info right_info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_index_info);
        {
            std::lock_guard<std::mutex> lock(context->mutex);
            status = context->provider->index_info(context->state, right->state,
                                                   &right_info, diagnostic_out);
        }
        if (status) return status;
        cursor->has_work = request->left_count && right_info.rows;
        const auto expected_phase =
            cursor->has_work ? CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE : CUGEO_GEOMETRY_CUDA_CURSOR_DONE;
        if (cursor->phase != expected_phase ||
            initial.candidate_strategy > CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_QUADTREE ||
            !known_decline(initial.candidate_decline) ||
            (initial.candidate_strategy != CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_NONE) != cursor->has_work ||
            (initial.candidate_strategy != CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_BINARY_BVH &&
             initial.candidate_decline != CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_NONE) ||
            initial.provider != cursor->provider->provider ||
            initial.key_relation != request->key_relation ||
            initial.left_offset != request->left_offset ||
            initial.left_count != request->left_count ||
            initial.index_preparation_count != 1 ||
            !initial.index_reuse_count || !zero_progress(initial)) {
            diagnostic(
                diagnostic_out, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
                "provider returned invalid region-pair cursor metadata");
            return CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
        }
        cursor->telemetry = initial;
        *out = cursor.release();
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_region_pair_cursor_next(
    cugeo_geometry_cuda_region_pair_cursor* cursor, uint64_t capacity,
    cugeo_geometry_cuda_result** out, cugeo_geometry_cuda_stats* stats,
    cugeo_geometry_cuda_diagnostic* diagnostic_out) {
    if (out) *out = nullptr;
    return boundary(diagnostic_out, [&]() -> cugeo_geometry_cuda_status {
        require(cursor && out, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "missing region-pair cursor or page output");
        stats_init(stats);
        require(capacity, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "region-pair page capacity must be positive");
        std::lock_guard<std::mutex> serial(cursor->next_mutex);
        {
            std::lock_guard<std::mutex> finish(cursor->completion_mutex);
            require(cursor->phase != CUGEO_GEOMETRY_CUDA_CURSOR_FAILED &&
                        cursor->phase != CUGEO_GEOMETRY_CUDA_CURSOR_CANCELLED,
                    cursor->terminal_status,
                    "region-pair cursor is terminal; complete pair bag is unavailable");
            if (cursor->requested) {
                cursor->phase = CUGEO_GEOMETRY_CUDA_CURSOR_CANCELLED;
                cursor->terminal_status = CUGEO_GEOMETRY_CUDA_CANCELLED;
                diagnostic(diagnostic_out, CUGEO_GEOMETRY_CUDA_CANCELLED,
                           "region-pair cursor cancelled");
                return CUGEO_GEOMETRY_CUDA_CANCELLED;
            }
        }

        auto result = std::make_unique<cugeo_geometry_cuda_result>(cursor->owner);
        cugeo_geometry_cuda_stats local_stats = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
        cugeo_geometry_cuda_region_pair_cursor_telemetry delta =
            CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_region_pair_cursor_telemetry);
        cugeo_geometry_cuda_result_info result_info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_result_info);
        uint32_t phase = CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE;
        cugeo_geometry_cuda_status status;
        bool provider_succeeded = false;
        {
            std::lock_guard<std::mutex> lock(cursor->owner->mutex);
            status = cursor->provider->region_pair_cursor_next(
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
                diagnostic(
                    diagnostic_out, CUGEO_GEOMETRY_CUDA_CANCELLED,
                    "region-pair cursor cancelled; submitted work drained");
                return CUGEO_GEOMETRY_CUDA_CANCELLED;
            }
            cursor->phase = phase;
            if (status && provider_succeeded)
                cursor->phase = CUGEO_GEOMETRY_CUDA_CURSOR_FAILED;
            if (cursor->phase == CUGEO_GEOMETRY_CUDA_CURSOR_CANCELLED ||
                cursor->phase == CUGEO_GEOMETRY_CUDA_CURSOR_FAILED)
                cursor->terminal_status = status;
            if (status) return status;
            if (phase != CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE &&
                phase != CUGEO_GEOMETRY_CUDA_CURSOR_DONE)
                return terminal_failure(
                    cursor, diagnostic_out, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
                    "provider returned invalid region-pair cursor state");
            if (result_info.kind != CUGEO_GEOMETRY_CUDA_RESULT_PAIRS ||
                result_info.capacity > capacity ||
                result_info.length > result_info.capacity ||
                result_info.length != delta.emitted_pairs ||
                local_stats.candidate_pairs !=
                    delta.bbox_candidate_pairs ||
                local_stats.refinement_pairs != delta.refinement_pairs ||
                local_stats.matched_pairs != delta.exact_match_pairs ||
                local_stats.output_count != delta.emitted_pairs ||
                local_stats.kernel_launches != delta.cursor_launches)
                return terminal_failure(
                    cursor, diagnostic_out, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
                    "provider region-pair page/result telemetry mismatch");
            if (delta.provider != cursor->telemetry.provider ||
                delta.key_relation != cursor->telemetry.key_relation ||
                delta.left_offset != cursor->telemetry.left_offset ||
                delta.left_count != cursor->telemetry.left_count ||
                delta.index_preparation_count !=
                    cursor->telemetry.index_preparation_count ||
                delta.retained_index_bytes !=
                    cursor->telemetry.retained_index_bytes ||
                delta.index_reuse_count !=
                    cursor->telemetry.index_reuse_count ||
                delta.candidate_strategy !=
                    cursor->telemetry.candidate_strategy ||
                delta.candidate_decline !=
                    cursor->telemetry.candidate_decline ||
                delta.requested_pair_capacity ||
                delta.effective_pair_capacity ||
                delta.maximum_emitted_page_rows)
                return terminal_failure(
                    cursor, diagnostic_out, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
                    "provider region-pair cursor identity changed");

            auto batches = cursor->batches;
            auto completed = cursor->completed;
            auto emitted = cursor->emitted;
            auto total = cursor->telemetry;
            if (completed > total.left_count ||
                delta.completed_left_rows > total.left_count - completed)
                return terminal_failure(
                    cursor, diagnostic_out, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
                    "provider region-pair continuation exceeded its left domain");
            if (!add_checked(batches, 1) ||
                !add_checked(completed, delta.completed_left_rows) ||
                !add_checked(emitted, delta.emitted_pairs))
                return terminal_failure(
                    cursor, diagnostic_out, CUGEO_GEOMETRY_CUDA_CAPACITY,
                    "cumulative region-pair cursor progress overflow");
            bool telemetry_ok =
                add_checked(total.completed_left_rows,
                            delta.completed_left_rows) &&
                add_checked(total.tree_node_visits,
                            delta.tree_node_visits) &&
                add_checked(total.bbox_candidate_pairs,
                            delta.bbox_candidate_pairs) &&
                add_checked(total.null_key_rejections,
                            delta.null_key_rejections) &&
                add_checked(total.key_order_rejections,
                            delta.key_order_rejections) &&
                add_checked(total.refinement_pairs,
                            delta.refinement_pairs) &&
                add_checked(total.exact_match_pairs,
                            delta.exact_match_pairs) &&
                add_checked(total.emitted_pairs, delta.emitted_pairs) &&
                add_checked(total.skipped_inactive_left_rows,
                            delta.skipped_inactive_left_rows) &&
                add_checked(total.refused_left_rows, delta.refused_left_rows) &&
                add_checked(total.cursor_launches,
                            delta.cursor_launches);
            if (!telemetry_ok)
                return terminal_failure(
                    cursor, diagnostic_out, CUGEO_GEOMETRY_CUDA_CAPACITY,
                    "cumulative region-pair cursor telemetry overflow");
            const auto expected_phase =
                !cursor->has_work || completed == total.left_count
                    ? CUGEO_GEOMETRY_CUDA_CURSOR_DONE
                    : CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE;
            if (phase != expected_phase ||
                (phase == CUGEO_GEOMETRY_CUDA_CURSOR_DONE &&
                 total.exact_match_pairs != total.emitted_pairs))
                return terminal_failure(
                    cursor, diagnostic_out, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
                    "provider region-pair continuation state mismatch");
            if (result_info.capacity) {
                total.requested_pair_capacity = std::max(
                    total.requested_pair_capacity, capacity);
                total.effective_pair_capacity = std::max(
                    total.effective_pair_capacity, result_info.capacity);
            }
            total.maximum_emitted_page_rows = std::max(
                total.maximum_emitted_page_rows, result_info.length);
            cursor->batches = batches;
            cursor->completed = completed;
            cursor->emitted = emitted;
            cursor->telemetry = total;
            *out = result.release();
            return CUGEO_GEOMETRY_CUDA_SUCCESS;
        }
    });
}

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_region_pair_cursor_cancel(
    cugeo_geometry_cuda_region_pair_cursor* cursor, cugeo_geometry_cuda_diagnostic* diagnostic_out) {
    return boundary(diagnostic_out, [&]() -> cugeo_geometry_cuda_status {
        require(cursor, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "missing region-pair cursor");
        std::lock_guard<std::mutex> finish(cursor->completion_mutex);
        if (cursor->phase == CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE) {
            cursor->requested = true;
            cursor->provider->cancel_request(cursor->cancel);
        }
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_region_pair_cursor_get_info(
    cugeo_geometry_cuda_region_pair_cursor* cursor, cugeo_geometry_cuda_region_pair_cursor_info* out,
    cugeo_geometry_cuda_diagnostic* diagnostic_out) {
    return boundary(diagnostic_out, [&]() -> cugeo_geometry_cuda_status {
        require(cursor, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "missing region-pair cursor");
        descriptor(out);
        std::lock_guard<std::mutex> finish(cursor->completion_mutex);
        out->state = cursor->phase;
        out->terminal_status = cursor->terminal_status;
        out->batches = cursor->batches;
        out->completed_left_rows = cursor->completed;
        out->emitted_rows = cursor->emitted;
        out->submitted_launches =
            cursor->provider->cancel_progress(cursor->cancel);
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_region_pair_cursor_get_telemetry(
    cugeo_geometry_cuda_region_pair_cursor* cursor,
    cugeo_geometry_cuda_region_pair_cursor_telemetry* out,
    cugeo_geometry_cuda_diagnostic* diagnostic_out) {
    return boundary(diagnostic_out, [&]() -> cugeo_geometry_cuda_status {
        require(cursor, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "missing region-pair cursor");
        descriptor(out);
        std::lock_guard<std::mutex> finish(cursor->completion_mutex);
        const auto size = out->struct_size;
        *out = cursor->telemetry;
        out->struct_size = size;
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}
