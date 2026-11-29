// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cuda_cpp_internal.hpp"

#include "../io/decimal_column.h"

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

const char* row_reason(unsigned status) {
    switch (status) {
    case CUGEO_GEOMETRY_CUDA_DECIMAL_ROW_INVALID_NUMBER: return "not a decimal number";
    case CUGEO_GEOMETRY_CUDA_DECIMAL_ROW_NONFINITE: return "value overflows binary64";
    case CUGEO_GEOMETRY_CUDA_DECIMAL_ROW_BAD_OFFSETS: return "row offsets outside the character buffer";
    default: return "rejected row";
    }
}
[[noreturn]] void reject(uint64_t packed_complement, uint64_t rejected_rows) {
    const uint64_t packed = ~packed_complement;
    char message[160];
    std::snprintf(message, sizeof(message), "invalid decimal row %llu: %s (%llu rejected rows)",
                  static_cast<unsigned long long>(packed >> 8), row_reason(unsigned(packed & 0xff)),
                  static_cast<unsigned long long>(rejected_rows));
    throw Failure(CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, message);
}

}  // namespace

cugeo_geometry_cuda_status decimal_parse_binary64(void* context, const cugeo_geometry_cuda_cuda_decimal_column_desc* input, cugeo_geometry_cuda_stats* stats,
                                    cugeo_geometry_cuda_diagnostic* d) noexcept {
    return guarded(d, [&] {
        auto* c = static_cast<Context*>(context);
        Scope scope(c);
        launched(cugeo_geometry_cuda_cpp_decimal_ready(), "decimal parser readiness/local-memory check failed");
        require(input->device_ordinal == c->options.device_ordinal && input->cuda_context == c->context,
                CUGEO_GEOMETRY_CUDA_WRONG_OWNER, "decimal column context/device mismatch");
        stream_owner(c, input->producer_stream);
        const uint32_t offset_width = (input->flags & CUGEO_GEOMETRY_CUDA_DECIMAL_OFFSETS_INT64) ? 8 : 4;
        const uint64_t rows = input->rows;
        // Packed failure slots hold row << 8.
        require(rows < (uint64_t(1) << 56), CUGEO_GEOMETRY_CUDA_CAPACITY, "decimal row count exceeds the parser's 2^56-row domain");
        require(input->offsets_bytes == mul(add(rows, 1), offset_width), CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "decimal offsets span/extent mismatch");
        require(input->offsets && reinterpret_cast<uintptr_t>(input->offsets) % offset_width == 0,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "missing or misaligned decimal offsets");
        require(!input->chars_bytes || input->chars, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "missing decimal character buffer");
        device_span(c, input->offsets, input->offsets_bytes);
        if (input->chars_bytes) device_span(c, input->chars, input->chars_bytes);
        if (input->validity_encoding == CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ALL_VALID) {
            require(!input->validity && !input->validity_bytes && !input->validity_bit_offset, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                    "all-valid decimal column has bitmap state");
        } else {
            require(input->validity_encoding == CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ARROW_BITMAP, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                    "unsupported decimal validity encoding");
            const auto needed = rows ? add(add(input->validity_bit_offset, rows), 7) / 8 : 0;
            require((!needed || input->validity) && input->validity_bytes >= needed &&
                        (!input->validity_bytes || input->validity),
                    CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "decimal validity bitmap span/extent mismatch");
            if (input->validity_bytes) device_span(c, input->validity, input->validity_bytes);
        }
        if (input->values) {
            require(input->values_bytes == mul(rows, 8) && reinterpret_cast<uintptr_t>(input->values) % 8 == 0,
                    CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "decimal values span/extent mismatch or misaligned");
            if (rows) device_span(c, input->values, input->values_bytes);
        } else {
            require(!input->values_bytes, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "decimal values extent without a span");
        }
        if (input->row_status) {
            require(input->row_status_bytes == rows, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "decimal row-status span/extent mismatch");
            if (rows) device_span(c, input->row_status, rows);
        } else {
            require(!input->row_status_bytes, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "decimal row-status extent without a span");
        }
        const std::initializer_list<DeviceRange> inputs{{input->chars, input->chars_bytes},
                                                        {input->offsets, input->offsets_bytes},
                                                        {input->validity, input->validity_bytes}};
        disjoint_output({input->values, input->values_bytes}, inputs, "decimal values overlap an input span");
        disjoint_output({input->row_status, input->row_status_bytes}, inputs,
                        "decimal row status overlaps an input span");

        ProducerEvent ready;
        driver(cuEventRecord(ready.value, input->producer_stream));
        driver(cuStreamWaitEvent(static_cast<CUstream>(c->stream), ready.value, 0));
        stats->runtime_baseline = driver_memory().residency();
        AllocationPlan allocation(c, stats);

        // One scratch allocation: [status | row status (when the caller has
        // none) | exact-pass compaction].
        uint64_t exact_bytes = 0;
        launched(cugeo_geometry_cuda_cpp_decimal_scratch(rows, &exact_bytes, c->stream), "decimal parse scratch query failed");
        Layout layout;
        const auto status_offset = layout.slot(sizeof(cugeo_geometry_cuda_cpp_decimal_status));
        const auto row_status_offset = input->row_status ? 0 : layout.slot(rows);
        const auto exact_offset = layout.slot(exact_bytes);
        Buffer scratch(c, layout.bytes);
        auto* status = at<cugeo_geometry_cuda_cpp_decimal_status>(scratch, status_offset);
        auto* row_status = input->row_status ? input->row_status : at<uint8_t>(scratch, row_status_offset);
        cugeo_geometry_cuda_cpp_decimal_status packet{};
        {
            // Every asynchronous operation references scratch and the
            // caller's outputs: retire the stream before unwinding.
            Drain drain{c};
            driver(cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(status), 0, sizeof(*status),
                                   static_cast<CUstream>(c->stream)));
            launched(cugeo_geometry_cuda_cpp_decimal_parse(input->chars, input->chars_bytes, input->offsets, offset_width,
                                             input->validity, input->validity_bit_offset, rows, input->values,
                                             row_status, status, at<uint8_t>(scratch, exact_offset), exact_bytes,
                                             c->stream, &stats->kernel_launches, &stats->primitive_calls),
                     "decimal parse launch failed");
            download(c, &packet, status, sizeof(packet));
            synchronize(c);
        }
        stats->d2h_bytes = sizeof(packet);
        stats->scalar_reads = 1;
        if (auto* report = input->report) {
            report->row_statuses_final = 1;
            report->failed_rows = packet.rejected_rows;
            const uint64_t first = packet.offset_error && packet.row_error
                                       ? (~packet.offset_error >> 8 <= ~packet.row_error >> 8 ? packet.offset_error
                                                                                              : packet.row_error)
                                   : packet.offset_error ? packet.offset_error
                                                         : packet.row_error;
            if (first) {
                report->first_failure_row = ~first >> 8;
                report->first_failure_status = uint32_t(~first & 0xff);
            }
        }
        if (packet.offset_error) reject(packet.offset_error, packet.rejected_rows);
        if (packet.row_error && !(input->flags & CUGEO_GEOMETRY_CUDA_DECIMAL_ADMIT_REJECTED))
            reject(packet.row_error, packet.rejected_rows);
        stats->scratch_bytes = pin_bytes({&scratch});
        stats->context_owned_device_bytes = c->owned - reclaimable_bytes({&scratch});
        stats->observed_peak = driver_memory().residency();
    });
}

}  // namespace cugeo_geometry_cuda::cuda_cpp
