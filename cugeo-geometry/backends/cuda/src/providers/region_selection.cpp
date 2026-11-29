// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cuda_cpp_internal.hpp"

#include "../device/region_selection.h"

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

[[noreturn]] void invalid_row(uint64_t position, uint64_t row,
                              uint64_t extent) {
    char message[224]{};
    std::snprintf(message, sizeof(message),
                  "selected region row %llu at position %llu is outside the "
                  "geometry extent %llu",
                  static_cast<unsigned long long>(row),
                  static_cast<unsigned long long>(position),
                  static_cast<unsigned long long>(extent));
    throw Failure(CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, message);
}

}  // namespace

cugeo_geometry_cuda_status region_selection_create_device(
    void* context, void* geometry_resource,
    const cugeo_geometry_cuda_cuda_row_selection_desc* selection, void** out,
    cugeo_geometry_cuda_stats* stats, cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
    return guarded(diagnostic, [&] {
        auto* c = static_cast<Context*>(context);
        auto* geometry = static_cast<Geometry*>(geometry_resource);
        Scope scope(c);
        require(selection->device_ordinal == c->options.device_ordinal &&
                    selection->cuda_context == c->context,
                CUGEO_GEOMETRY_CUDA_WRONG_OWNER,
                "region selection context/device mismatch");
        stream_owner(c, selection->producer_stream);
        require(selection->rows_bytes == mul(selection->count, 8),
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "region selection row-ID span/extent mismatch");
        require(!selection->count || selection->rows, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "missing region selection row-ID span");
        require(!selection->rows ||
                    reinterpret_cast<uintptr_t>(selection->rows) % 8 == 0,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "misaligned region selection row-ID span");
        device_span(c, selection->rows, selection->rows_bytes);

        ProducerEvent ready;
        driver(cuEventRecord(ready.value, selection->producer_stream));
        driver(cuStreamWaitEvent(static_cast<CUstream>(c->stream),
                                 ready.value, 0));

        const uint64_t extent = geometry->rows;
        stats->runtime_baseline = c->residency();
        AllocationPlan plan(c, stats);
        auto result = make_result(c, CUGEO_GEOMETRY_CUDA_RESULT_BOOLEANS, extent);
        Buffer control_buffer(c, sizeof(cugeo_geometry_cuda_region_selection_control));
        Drain drain{c};
        auto* control = static_cast<cugeo_geometry_cuda_region_selection_control*>(
            control_buffer.address);
        launched(cugeo_geometry_cuda_cpp_region_selection(
                     selection->rows, selection->count, extent,
                     static_cast<uint8_t*>(result->values), result->validity,
                     control, c->stream),
                 "region selection scatter launch failed");
        stats->primitive_calls = selection->count ? 1 : 0;

        cugeo_geometry_cuda_region_selection_control host{};
        download(c, &host, control, sizeof(host));
        drain.retire();
        stats->d2h_bytes = sizeof(host);
        stats->scalar_reads = 1;
        if (host.invalid_selection_position != UINT64_MAX) {
            uint64_t row = UINT64_MAX;
            download(c, &row,
                     selection->rows + host.invalid_selection_position,
                     sizeof(row));
            synchronize(c);
            stats->d2h_bytes = add(stats->d2h_bytes, sizeof(row));
            ++stats->scalar_reads;
            invalid_row(host.invalid_selection_position, row, extent);
        }

        result->length = extent;
        result->all_valid = true;
        stats->output_count = extent;
        stats->retained_bytes = result->buffer->bytes;
        stats->scratch_bytes = control_buffer.bytes;
        stats->context_owned_device_bytes =
            c->owned - reclaimable_bytes({&control_buffer});
        stats->observed_peak = c->observed_residency();
        *out = result.release();
    });
}

}  // namespace cugeo_geometry_cuda::cuda_cpp
