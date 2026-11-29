// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "fragment_internal.hpp"

#include "../device/point_pair_metric.h"

#include <algorithm>
#include <cstdio>

namespace cugeo_geometry_cuda::cuda_cpp {
namespace {

struct PointPairMetricCursor {
    Context* owner;
    Geometry* left;
    cugeo_geometry_cuda_rt_points left_view{};
    Geometry* right;
    cugeo_geometry_cuda_rt_points right_view{};
    Operands operands;
    cugeo_geometry_cuda_point_pair_metric_request request;
    void* cancel;
    std::unique_ptr<Buffer> control_buffer;
    cugeo_geometry_cuda_point_pair_metric_control* control = nullptr;
    uint64_t offset = 0;
    uint64_t host_bytes = 0;
    uint32_t state = CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE;
    cugeo_geometry_cuda_status status = CUGEO_GEOMETRY_CUDA_SUCCESS;

    PointPairMetricCursor(Context* c, Geometry* l, Geometry* r,
                          const cugeo_geometry_cuda_point_pair_metric_request& q,
                          void* token)
        : owner(c), left(l), right(r), request(q), cancel(token) {
        c->reserve_host(sizeof(PointPairMetricCursor),
                        "point-pair metric cursor metadata exceeds host budget");
        host_bytes = sizeof(PointPairMetricCursor);
    }
    ~PointPairMetricCursor() { owner->release_host(host_bytes); }
};

void metric_crs_error(int32_t left, int32_t right) {
    char message[256]{};
    std::snprintf(
        message, sizeof(message),
        "ST_Distance: Operation on mixed SRID geometries (Point, %d) != (Point, %d)",
        left, right);
    throw Failure(CUGEO_GEOMETRY_CUDA_CRS_MISMATCH, message);
}

void geography_srid_refusal(int32_t left, int32_t right) {
    char message[256]{};
    std::snprintf(message, sizeof(message),
                  "the geography cast needs SRID 4326 or 0; a row holds (Point, %d) and (Point, %d)",
                  left, right);
    throw Failure(CUGEO_GEOMETRY_CUDA_UNSUPPORTED, message);
}

}  // namespace

cugeo_geometry_cuda_status point_pair_metric_cursor_create(
    void* context, void* left_resource, void* right_resource,
    const cugeo_geometry_cuda_point_pair_metric_request* request, void* cancel, void** out,
    uint32_t* state, cugeo_geometry_cuda_point_pair_metric_cursor_telemetry* telemetry,
    cugeo_geometry_cuda_stats* stats, cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
    return guarded(diagnostic, [&] {
        auto* c = static_cast<Context*>(context);
        auto* left = static_cast<Geometry*>(left_resource);
        auto* right = static_cast<Geometry*>(right_resource);
        Scope scope(c);
        stats->runtime_baseline = c->residency();
        AllocationPlan plan(c, stats);
        Operands operands(c, stats);
        submitted(cugeo_geometry_cuda_cpp_point_pair_metric_ready());
        auto cursor = std::make_unique<PointPairMetricCursor>(
            c, left, right, *request, cancel);
        cursor->operands = std::move(operands);
        cursor->left_view=cursor->operands.states(left);
        cursor->right_view=cursor->operands.states(right);
        cursor->control_buffer =
            std::make_unique<Buffer>(c, sizeof(cugeo_geometry_cuda_point_pair_metric_control));
        cursor->control = static_cast<cugeo_geometry_cuda_point_pair_metric_control*>(
            cursor->control_buffer->address);
        Drain drain{c};


        cugeo_geometry_cuda_point_pair_metric_preflight facts{};
        facts.first_rejected=UINT64_MAX;
        if (request->row_count) {
            submitted(cugeo_geometry_cuda_cpp_point_pair_metric_preflight(
                &cursor->left_view, &cursor->right_view, request->first_row,
                request->row_count, request->flags,
                reinterpret_cast<cugeo_geometry_cuda_point_pair_metric_preflight*>(cursor->control), c->stream));
            ++stats->kernel_launches;
            download(c, &facts, cursor->control, sizeof(facts));
        }
        drain.retire();
        stats->d2h_bytes = add(stats->d2h_bytes,request->row_count ? sizeof(facts) : 0);
        stats->scalar_reads = add(stats->scalar_reads,request->row_count ? 1 : 0);
        checkpoint(cancel);

        if (facts.first_rejected!=UINT64_MAX) {
            const auto l=observed_label(c,left->row_labels(),left->identity.srid,facts.first_rejected,stats);
            const auto r=observed_label(c,right->row_labels(),right->identity.srid,facts.first_rejected,stats);
            if (request->flags & CUGEO_GEOMETRY_CUDA_POINT_PAIR_METRIC_GEOGRAPHY) geography_srid_refusal(l,r);
            metric_crs_error(l,r);
        }
        if (!request->row_count) cursor->state = CUGEO_GEOMETRY_CUDA_CURSOR_DONE;

        telemetry->provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
        telemetry->first_row = request->first_row;
        telemetry->row_count = request->row_count;
        stats->scratch_bytes = cursor->control_buffer->bytes;
        stats->retained_bytes =
            pin_bytes({cursor->operands.buffer(0), cursor->operands.buffer(1), cursor->control_buffer.get()});
        stats->context_owned_device_bytes = c->owned;
        stats->observed_peak = c->observed_residency();
        *state = cursor->state;
        *out = cursor.release();
    });
}

void point_pair_metric_cursor_destroy(void* context, void* resource) noexcept {
    auto* c = static_cast<Context*>(context);
    CUcontext previous = nullptr;
    cuCtxGetCurrent(&previous);
    cuCtxSetCurrent(c->context);
    int device = 0, independent = 0;
    cugeo_geometry_cuda_cpp_runtime_binding(c->options.device_ordinal, 1, &device,
                              &independent);
    delete static_cast<PointPairMetricCursor*>(resource);
    cugeo_geometry_cuda_cpp_runtime_binding(device, independent, nullptr, nullptr);
    cuCtxSetCurrent(previous);
}

cugeo_geometry_cuda_status point_pair_metric_cursor_next(
    void* context, void* resource, uint64_t capacity, void** out,
    uint32_t* state, cugeo_geometry_cuda_point_pair_metric_cursor_telemetry* telemetry,
    cugeo_geometry_cuda_stats* stats, cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
    auto* c = static_cast<Context*>(context);
    auto* cursor = static_cast<PointPairMetricCursor*>(resource);
    bool started = false;
    const auto result_status = guarded(diagnostic, [&] {
        Scope scope(c);
        require(cursor->state != CUGEO_GEOMETRY_CUDA_CURSOR_CANCELLED &&
                    cursor->state != CUGEO_GEOMETRY_CUDA_CURSOR_FAILED,
                cursor->status,
                "point-pair metric cursor is terminal; complete output is unavailable");
        const auto remaining = cursor->request.row_count - cursor->offset;
        const auto scanned = cursor->state == CUGEO_GEOMETRY_CUDA_CURSOR_DONE
                                 ? uint64_t{0}
                                 : std::min(capacity, remaining);
        stats->runtime_baseline = c->residency();
        AllocationPlan plan(c, stats);
        auto result =
            make_result(c, CUGEO_GEOMETRY_CUDA_RESULT_POINT_PAIR_METRICS, scanned);
        Drain drain{c};
        checkpoint(cursor->cancel);
        cugeo_geometry_cuda_point_pair_metric_control host{};
        const bool windowed = cursor->left->wkb || cursor->right->wkb;
        for (uint64_t base = 0; base < scanned;) {
            checkpoint(cursor->cancel);
            auto rows = scanned - base;
            const auto first = cursor->request.first_row + cursor->offset + base;
            if (windowed) {
                auto* left = cursor->left;
                auto* right = cursor->right;
                cursor->operands.stats = stats;
                rows = cursor->operands.window(left, right, rows, first, first, 1, &started, CUGEO_GEOMETRY_CUDA_POINT,
                                               nullptr, base != 0);
                cursor->left_view = cursor->operands.points(left);
                cursor->right_view = cursor->operands.points(right);
            }
            checkpoint(cursor->cancel);
            started = true;
            submitted(cugeo_geometry_cuda_cpp_point_pair_metric_evaluate(
                &cursor->left_view, &cursor->right_view, first, rows,
                static_cast<uint64_t *>(result->values) + base,
                reinterpret_cast<double *>(result->counts) + base, result->validity + base, cursor->control,
                cursor->request.flags, base == 0, c->stream));
            ++stats->kernel_launches;
            base += rows;
        }
        if (scanned) {
            download(c, &host, cursor->control, sizeof(host));
            stats->d2h_bytes = add(stats->d2h_bytes, sizeof(host));
            ++stats->scalar_reads;
        }
        drain.retire();
        checkpoint(cursor->cancel);
        require(host.scanned_rows == scanned && host.null_rows <= scanned &&
                    host.empty_rows <= scanned - host.null_rows &&
                    host.evaluated_rows == scanned - host.null_rows - host.empty_rows &&
                    host.valid_rows == scanned - host.null_rows && host.invalid_rows == host.null_rows,
                CUGEO_GEOMETRY_CUDA_DEVICE_ERROR, "point-pair metric row telemetry invariant failed");
        cursor->offset += scanned;
        if (cursor->offset == cursor->request.row_count)
            cursor->state = CUGEO_GEOMETRY_CUDA_CURSOR_DONE;

        result->length = scanned;
        stats->candidate_pairs = scanned;
        stats->refinement_pairs = host.evaluated_rows;
        stats->matched_pairs = host.valid_rows;
        stats->output_count = scanned;
        stats->retained_bytes = pin_bytes({cursor->operands.buffer(0), cursor->operands.buffer(1),
                                           cursor->control_buffer.get(), result->buffer.get()});
        stats->scratch_bytes = cursor->control_buffer->bytes;
        stats->context_owned_device_bytes = c->owned;
        stats->observed_peak = c->observed_residency();

        telemetry->provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
        telemetry->first_row = cursor->request.first_row;
        telemetry->row_count = cursor->request.row_count;
        telemetry->scanned_rows = host.scanned_rows;
        telemetry->null_rows = host.null_rows;
        telemetry->empty_rows = host.empty_rows;
        telemetry->evaluated_rows = host.evaluated_rows;
        telemetry->valid_rows = host.valid_rows;
        telemetry->invalid_rows = host.invalid_rows;
        telemetry->emitted_rows = scanned;
        telemetry->kernel_launches = stats->kernel_launches;
        *out = result.release();
    });
    if (result_status && (started || result_status == CUGEO_GEOMETRY_CUDA_CANCELLED)) {
        cursor->state = result_status == CUGEO_GEOMETRY_CUDA_CANCELLED
                            ? CUGEO_GEOMETRY_CUDA_CURSOR_CANCELLED
                            : CUGEO_GEOMETRY_CUDA_CURSOR_FAILED;
        cursor->status = result_status;
    }
    *state = cursor->state;
    return result_status;
}

}  // namespace cugeo_geometry_cuda::cuda_cpp
