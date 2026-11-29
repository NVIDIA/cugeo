// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cuda_cpp_internal.hpp"

#include "../device/point_gather.h"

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

[[noreturn]] void invalid_row(uint64_t position, uint64_t row) {
    char message[192]{};
    std::snprintf(message, sizeof(message),
                  "selected Point row %llu at position %llu is outside the geometry extent",
                  static_cast<unsigned long long>(row),
                  static_cast<unsigned long long>(position));
    throw Failure(CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, message);
}

}  // namespace

cugeo_geometry_cuda_status gather_point_coordinates_device(
    void* context, void* geometry_resource,
    const cugeo_geometry_cuda_cuda_row_selection_desc* selection, void** out,
    cugeo_geometry_cuda_stats* stats, cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
    return guarded(diagnostic, [&] {
        auto* c = static_cast<Context*>(context);
        auto* geometry = static_cast<Geometry*>(geometry_resource);
        Scope scope(c);
        launched(cugeo_geometry_cuda_cpp_point_gather_ready(), "point gather readiness/local-memory check failed");
        require(selection->device_ordinal == c->options.device_ordinal &&
                    selection->cuda_context == c->context,
                CUGEO_GEOMETRY_CUDA_WRONG_OWNER,
                "point gather selection context/device mismatch");
        stream_owner(c, selection->producer_stream);
        require(selection->rows_bytes == mul(selection->count, 8),
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "point gather row-ID span/extent mismatch");
        require(!selection->count || selection->rows,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "missing point gather row-ID span");
        require(!selection->rows ||
                    reinterpret_cast<uintptr_t>(selection->rows) % 8 == 0,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "misaligned point gather row-ID span");
        device_span(c, selection->rows, selection->rows_bytes);

        ProducerEvent ready;
        driver(cuEventRecord(ready.value, selection->producer_stream));
        driver(cuStreamWaitEvent(static_cast<CUstream>(c->stream),
                                 ready.value, 0));

        stats->runtime_baseline = c->residency();
        AllocationPlan plan(c, stats);
        Operands operands(c, stats);
        operands.rows(geometry, selection->count, selection->rows, 0, 1, selection->producer_stream);
        const auto point_view=operands.points(geometry);
        auto result = make_result(c, CUGEO_GEOMETRY_CUDA_RESULT_POINT_COORDINATES,
                                  selection->count);
        Buffer control_buffer(c, sizeof(cugeo_geometry_cuda_point_gather_control));
        Drain drain{c};
        auto* control = static_cast<cugeo_geometry_cuda_point_gather_control*>(
            control_buffer.address);
        launched(cugeo_geometry_cuda_cpp_point_gather(
                     &point_view, selection->rows, selection->count,
                     static_cast<double*>(result->values),
                     reinterpret_cast<double*>(result->counts),
                     result->validity, control, c->stream),
                 "point coordinate gather launch failed");
        stats->kernel_launches = add(stats->kernel_launches, selection->count ? 1 : 0);

        cugeo_geometry_cuda_point_gather_control host{};
        download(c, &host, control, sizeof(host));
        drain.retire();
        stats->d2h_bytes = add(stats->d2h_bytes, sizeof(host));
        stats->scalar_reads = add(stats->scalar_reads, 1);
        if (host.invalid_selection_position != UINT64_MAX) {
            uint64_t row = UINT64_MAX;
            download(c, &row,
                     selection->rows + host.invalid_selection_position,
                     sizeof(row));
            synchronize(c);
            stats->d2h_bytes = add(stats->d2h_bytes, sizeof(row));
            ++stats->scalar_reads;
            invalid_row(host.invalid_selection_position, row);
        }

        result->length = selection->count;
        stats->output_count = selection->count;
        stats->retained_bytes = result->buffer->bytes;
        stats->scratch_bytes = control_buffer.bytes;
        stats->context_owned_device_bytes =
            c->owned - reclaimable_bytes({&control_buffer});
        stats->observed_peak = c->observed_residency();
        *out = result.release();
    });
}

}  // namespace cugeo_geometry_cuda::cuda_cpp
