// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cuda_cpp_internal.hpp"

#include "../io/csv_structure.h"

namespace cugeo_geometry_cuda::cuda_cpp {
namespace {

struct ProducerEvent {
    CUevent value = nullptr;
    ProducerEvent() { driver(cuEventCreate(&value, CU_EVENT_DISABLE_TIMING)); }
    ~ProducerEvent() {
        if (value) cuEventDestroy(value);
    }
};

}  // namespace

cugeo_geometry_cuda_status csv_structure(void* context, const cugeo_geometry_cuda_cuda_csv_structure_desc* input, cugeo_geometry_cuda_stats* stats,
                           cugeo_geometry_cuda_diagnostic* d) noexcept {
    return guarded(d, [&] {
        auto* c = static_cast<Context*>(context);
        Scope scope(c);
        launched(cugeo_geometry_cuda_cpp_csv_structure_ready(), "CSV structure readiness/local-memory check failed");
        require(input->device_ordinal == c->options.device_ordinal && input->cuda_context == c->context,
                CUGEO_GEOMETRY_CUDA_WRONG_OWNER, "CSV structure context/device mismatch");
        stream_owner(c, input->producer_stream);
        const uint64_t bytes = input->chars_bytes;
        require(bytes < (uint64_t(1) << 56), CUGEO_GEOMETRY_CUDA_CAPACITY, "CSV input exceeds the scanner's 2^56-byte domain");
        auto* report = input->report;
        if (!bytes) return;
        require(input->chars, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "missing CSV bytes");
        device_span(c, input->chars, bytes);

        ProducerEvent ready;
        driver(cuEventRecord(ready.value, input->producer_stream));
        driver(cuStreamWaitEvent(static_cast<CUstream>(c->stream), ready.value, 0));
        stats->runtime_baseline = driver_memory().residency();
        AllocationPlan allocation(c, stats);

        // Phase 1: [status | state and scan scratch]; one status read gives
        // the record count that sizes phase 2.
        uint64_t scan_bytes = 0;
        launched(cugeo_geometry_cuda_cpp_csv_scan_scratch(bytes, &scan_bytes, c->stream),
                 "CSV structure scan scratch query failed");
        Layout layout;
        const auto status_offset = layout.slot(sizeof(cugeo_geometry_cuda_cpp_csv_structure_status));
        const auto location_offset = layout.slot(sizeof(cugeo_geometry_cuda_cpp_csv_location));
        const auto scan_offset = layout.slot(scan_bytes);
        Buffer scan(c, layout.bytes);
        auto* status = at<cugeo_geometry_cuda_cpp_csv_structure_status>(scan, status_offset);
        auto* location = at<cugeo_geometry_cuda_cpp_csv_location>(scan, location_offset);
        cugeo_geometry_cuda_cpp_csv_structure_status packet{};
        {
            Drain drain{c};
            driver(cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(status), 0, sizeof(*status),
                                   static_cast<CUstream>(c->stream)));
            launched(cugeo_geometry_cuda_cpp_csv_scan(input->chars, bytes, input->delimiter, input->quote, status,
                                        at<uint8_t>(scan, scan_offset), scan_bytes, c->stream,
                                        &stats->kernel_launches, &stats->primitive_calls),
                     "CSV structure scan failed");
            download(c, &packet, status, sizeof(packet));
            synchronize(c);
        }
        const uint64_t records = packet.record_count;
        require(records >= 1 && records <= bytes + 1, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR, "CSV structure record count");

        // Phase 2: record ends, field counts, the header comparison.
        uint64_t record_bytes = 0;
        launched(cugeo_geometry_cuda_cpp_csv_records_scratch(bytes, records, &record_bytes, c->stream),
                 "CSV structure record scratch query failed");
        Buffer record_scratch(c, record_bytes);
        {
            Drain drain{c};
            launched(cugeo_geometry_cuda_cpp_csv_records(input->chars, bytes, input->delimiter, at<uint8_t>(scan, scan_offset), records,
                                           status, at<uint8_t>(record_scratch, 0), record_bytes, c->stream,
                                           &stats->kernel_launches, &stats->primitive_calls),
                     "CSV structure record pass failed");
            download(c, &packet, status, sizeof(packet));
            synchronize(c);
        }
        uint64_t reads = 2;

        // The failure at the lowest byte offset.
        uint32_t verdict = CUGEO_GEOMETRY_CUDA_CSV_STRUCTURE_OK;
        uint64_t byte = UINT64_MAX;
        const auto consider = [&](uint64_t complement, uint32_t kind) {
            if (complement && ~complement < byte) {
                byte = ~complement;
                verdict = kind;
            }
        };
        consider(packet.field_count, CUGEO_GEOMETRY_CUDA_CSV_STRUCTURE_FIELD_COUNT);
        consider(packet.malformed_quote, CUGEO_GEOMETRY_CUDA_CSV_STRUCTURE_MALFORMED_QUOTE);
        consider(packet.carriage_record, CUGEO_GEOMETRY_CUDA_CSV_STRUCTURE_CARRIAGE_RETURN);
        if (packet.final_state == 2 /* CSV_QUOTED */ && packet.opening_quote)
            consider(~(packet.opening_quote - 1), CUGEO_GEOMETRY_CUDA_CSV_STRUCTURE_UNTERMINATED_QUOTE);
        report->records = packet.records;
        report->fields = packet.header_record ? packet.header_fields : 0;
        report->bad_records = packet.bad_records;
        report->status = verdict;
        if (verdict != CUGEO_GEOMETRY_CUDA_CSV_STRUCTURE_OK) {
            cugeo_geometry_cuda_cpp_csv_location where{};
            {
                Drain drain{c};
                launched(cugeo_geometry_cuda_cpp_csv_locate(input->chars, bytes, records, byte, status, location,
                                              at<uint8_t>(record_scratch, 0), record_bytes, c->stream,
                                              &stats->kernel_launches),
                         "CSV structure locate failed");
                download(c, &where, location, sizeof(where));
                synchronize(c);
            }
            ++reads;
            report->first_bad_byte = byte;
            report->first_bad_record = where.nonblank_before;
            report->first_bad_fields = verdict == CUGEO_GEOMETRY_CUDA_CSV_STRUCTURE_FIELD_COUNT ? where.fields : 0;
        }
        stats->d2h_bytes = 2 * sizeof(packet) + (reads > 2 ? sizeof(cugeo_geometry_cuda_cpp_csv_location) : 0);
        stats->scalar_reads = reads;
        stats->scratch_bytes = pin_bytes({&scan, &record_scratch});
        stats->context_owned_device_bytes = c->owned - reclaimable_bytes({&scan, &record_scratch});
        stats->observed_peak = driver_memory().residency();
    });
}

}  // namespace cugeo_geometry_cuda::cuda_cpp
