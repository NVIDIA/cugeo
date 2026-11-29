// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "fragment_internal.hpp"

#include "../device/point_metric_filter.h"

#include <cfloat>
#include <cmath>
#include <cstdio>

namespace cugeo_geometry_cuda::cuda_cpp {
namespace {

struct PointMetricCursor {
    Context* owner;
    Geometry* points;
    cugeo_geometry_cuda_rt_points points_view{};
    Geometry* literal;
    cugeo_geometry_cuda_rt_points literal_view{};
    Operands operands;
    cugeo_geometry_cuda_point_metric_filter_request request;
    void* cancel;
    std::unique_ptr<Buffer> control_buffer;
    cugeo_geometry_cuda_point_metric_control* control = nullptr;
    // The radius the filter kernel applies. An unbounded request uses +inf,
    // so every distance below the FLT_MAX sentinel qualifies.
    double radius = 0;
    uint64_t offset = 0;
    uint64_t host_bytes = 0;
    uint32_t state = CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE;
    cugeo_geometry_cuda_status status = CUGEO_GEOMETRY_CUDA_SUCCESS;

    PointMetricCursor(Context* c, Geometry* p, Geometry* q,
                      const cugeo_geometry_cuda_point_metric_filter_request& r, void* token)
        : owner(c), points(p), literal(q), request(r), cancel(token) {
        c->reserve_host(sizeof(PointMetricCursor),
                        "point metric cursor metadata exceeds host budget");
        host_bytes = sizeof(PointMetricCursor);
    }
    ~PointMetricCursor() { owner->release_host(host_bytes); }
};

void metric_crs_error(int32_t points, int32_t literal,
                      bool unbounded) {
    char message[256]{};
    std::snprintf(message, sizeof(message),
                  "%s: Operation on mixed SRID geometries (Point, %d) != (Point, %d)",
                  unbounded ? "LWGEOM_mindistance2d" : "LWGEOM_dwithin",
                  points, literal);
    throw Failure(CUGEO_GEOMETRY_CUDA_CRS_MISMATCH, message);
}

}  // namespace

cugeo_geometry_cuda_status point_metric_cursor_create(
    void* context, void* point_resource, void* literal_resource,
    const cugeo_geometry_cuda_point_metric_filter_request* request, void* cancel, void** out,
    uint32_t* state, cugeo_geometry_cuda_point_metric_cursor_telemetry* telemetry,
    cugeo_geometry_cuda_stats* stats, cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
    return guarded(diagnostic, [&] {
        auto* c = static_cast<Context*>(context);
        auto* points = static_cast<Geometry*>(point_resource);
        auto* literal = static_cast<Geometry*>(literal_resource);
        Scope scope(c);
        stats->runtime_baseline = c->residency();
        AllocationPlan plan(c, stats);
        Operands operands(c, stats);
        submitted(cugeo_geometry_cuda_cpp_point_metric_filter_ready());
        auto cursor = std::make_unique<PointMetricCursor>(
            c, points, literal, *request, cancel);
        cursor->operands = std::move(operands);
        cursor->points_view=cursor->operands.states(points);
        cursor->literal_view=cursor->operands.states(literal);
        cursor->control_buffer =
            std::make_unique<Buffer>(c, sizeof(cugeo_geometry_cuda_point_metric_control));
        cursor->control = static_cast<cugeo_geometry_cuda_point_metric_control*>(
            cursor->control_buffer->address);
        Drain drain{c};


        cugeo_geometry_cuda_point_metric_preflight host{};
        host.first_mixed=UINT64_MAX;
        uint8_t literal_state = CUGEO_GEOMETRY_CUDA_NULL;
        if (request->row_count) {
            submitted(cugeo_geometry_cuda_cpp_point_metric_preflight(
                &cursor->points_view, &cursor->literal_view, request->literal_row, request->first_row, request->row_count,
                reinterpret_cast<cugeo_geometry_cuda_point_metric_preflight*>(cursor->control),
                c->stream));
            ++stats->kernel_launches;
            download(c, &host, cursor->control, sizeof(host));
        }
        download(c, &literal_state,
                 operand_byte(c,cursor->literal_view.states,cursor->literal_view.operand_rows,request->literal_row,
                    reinterpret_cast<uint8_t*>(cursor->control),stats),1);
        drain.retire();
        stats->d2h_bytes = add(stats->d2h_bytes, (request->row_count ? sizeof(host) : 0) + 1);
        stats->scalar_reads = add(stats->scalar_reads, (request->row_count ? 2 : 0) + 1);
        checkpoint(cancel);

        const bool any_present = request->row_count &&
                                 literal_state != CUGEO_GEOMETRY_CUDA_NULL &&
                                 host.present_rows != 0;
        const bool unbounded =
            (request->flags & CUGEO_GEOMETRY_CUDA_POINT_METRIC_UNBOUNDED) != 0;
        cursor->radius = unbounded ? HUGE_VAL : request->radius;
        if (any_present) {
            if (!unbounded) {
                require(!(request->radius < 0), CUGEO_GEOMETRY_CUDA_NEGATIVE_RADIUS,
                        "Tolerance cannot be less than zero\n");
                require(std::isfinite(request->radius) &&
                            request->radius < double(FLT_MAX),
                        CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
                        "fused point metric radius must be finite and below FLT_MAX");
            }
            if (host.first_mixed!=UINT64_MAX)
                metric_crs_error(observed_label(c,points->row_labels(),points->identity.srid,host.first_mixed,stats),
                                 observed_label(c,literal->row_labels(),literal->identity.srid,request->literal_row,stats),unbounded);
        }
        if (!any_present || literal_state == CUGEO_GEOMETRY_CUDA_EMPTY ||
            host.nonempty_rows == 0)
            cursor->state = CUGEO_GEOMETRY_CUDA_CURSOR_DONE;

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

void point_metric_cursor_destroy(void* context, void* resource) noexcept {
    auto* c = static_cast<Context*>(context);
    CUcontext previous = nullptr;
    cuCtxGetCurrent(&previous);
    cuCtxSetCurrent(c->context);
    int device = 0, independent = 0;
    cugeo_geometry_cuda_cpp_runtime_binding(c->options.device_ordinal, 1, &device, &independent);
    delete static_cast<PointMetricCursor*>(resource);
    cugeo_geometry_cuda_cpp_runtime_binding(device, independent, nullptr, nullptr);
    cuCtxSetCurrent(previous);
}

cugeo_geometry_cuda_status point_metric_cursor_next(
    void* context, void* resource, uint64_t capacity, void** out,
    uint32_t* state, cugeo_geometry_cuda_point_metric_cursor_telemetry* telemetry,
    cugeo_geometry_cuda_stats* stats, cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
    auto* c = static_cast<Context*>(context);
    auto* cursor = static_cast<PointMetricCursor*>(resource);
    bool started = false;
    const auto status = guarded(diagnostic, [&] {
        Scope scope(c);
        require(cursor->state != CUGEO_GEOMETRY_CUDA_CURSOR_CANCELLED &&
                    cursor->state != CUGEO_GEOMETRY_CUDA_CURSOR_FAILED,
                cursor->status,
                "point metric cursor is terminal; complete output is unavailable");
        const auto remaining =
            cursor->request.row_count - cursor->offset;
        const auto scanned = cursor->state == CUGEO_GEOMETRY_CUDA_CURSOR_DONE
                                 ? uint64_t{0}
                                 : std::min(capacity, remaining);
        stats->runtime_baseline = c->residency();
        AllocationPlan plan(c, stats);
        auto result = make_result(c, CUGEO_GEOMETRY_CUDA_RESULT_POINT_METRICS, scanned);
        Drain drain{c};
        checkpoint(cursor->cancel);
        cugeo_geometry_cuda_point_metric_control host{};
        const bool windowed = cursor->points->wkb || cursor->literal->wkb;
        for (uint64_t base = 0; base < scanned;) {
            checkpoint(cursor->cancel);
            auto rows = scanned - base;
            const auto first = cursor->request.first_row + cursor->offset + base;
            if (windowed) {
                auto* points = cursor->points;
                auto* literal = cursor->literal;
                cursor->operands.stats = stats;
                rows = cursor->operands.window(points, literal, rows, first, cursor->request.literal_row, 0,
                                               &started, CUGEO_GEOMETRY_CUDA_POINT, nullptr, base != 0);
                cursor->points_view = cursor->operands.points(points);
                cursor->literal_view = cursor->operands.points(literal);
            }
            checkpoint(cursor->cancel);
            started = true;
            submitted(cugeo_geometry_cuda_cpp_point_metric_filter(
                &cursor->points_view, &cursor->literal_view, cursor->request.literal_row, first, rows,
                cursor->radius, static_cast<uint64_t *>(result->values),
                reinterpret_cast<double *>(result->counts), cursor->control, base == 0, c->stream));
            ++stats->kernel_launches;
            base += rows;
        }
        if (scanned) {
            check(
                cugeo_geometry_cuda_rt_runtime_copy(result->device_count, &cursor->control->output_count, 8, 3, c->stream));
            stats->d2d_bytes = add(stats->d2d_bytes, 8);
            download(c, &host, cursor->control, sizeof(host));
            stats->d2h_bytes = add(stats->d2h_bytes, sizeof(host));
            ++stats->scalar_reads;
        }
        drain.retire();
        checkpoint(cursor->cancel);
        require(host.output_count <= scanned, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
                "point metric output exceeds admitted page capacity");
        cursor->offset += scanned;
        if (cursor->offset == cursor->request.row_count)
            cursor->state = CUGEO_GEOMETRY_CUDA_CURSOR_DONE;

        result->length = host.output_count;
        stats->candidate_pairs = host.scanned_rows;
        stats->refinement_pairs = host.evaluated_rows;
        stats->matched_pairs = host.output_count;
        stats->output_count = host.output_count;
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
        telemetry->sentinel_rows = host.sentinel_rows;
        telemetry->matched_rows = host.output_count;
        telemetry->emitted_rows = host.output_count;
        telemetry->kernel_launches = stats->kernel_launches;
        *out = result.release();
    });
    if (status && (started || status == CUGEO_GEOMETRY_CUDA_CANCELLED)) {
        cursor->state = status == CUGEO_GEOMETRY_CUDA_CANCELLED ? CUGEO_GEOMETRY_CUDA_CURSOR_CANCELLED
                                                  : CUGEO_GEOMETRY_CUDA_CURSOR_FAILED;
        cursor->status = status;
    }
    *state = cursor->state;
    return status;
}

}  // namespace cugeo_geometry_cuda::cuda_cpp
