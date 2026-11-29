// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Provider orchestration of the GeoJSON document framer: descriptor checks,
// one scratch allocation, the framing passes (io/geojson_frame.cu) and one
// host read of the frame state.
#include "cuda_cpp_internal.hpp"

#include "../io/geojson_frame.h"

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

const char* document_reason(unsigned status) {
    switch (status) {
    case CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_MALFORMED: return "malformed JSON or separator";
    case CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_NESTING: return "JSON nesting deeper than 128 levels";
    case CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_NOT_FEATURE_COLLECTION: return "root is not a FeatureCollection object";
    case CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_FEATURES: return "\"features\" missing or not an array";
    case CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_NOT_FEATURE: return "element is not a Feature object";
    case CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_FEATURE_MEMBER:
        return "Feature geometry missing or not an object/null, properties not an object/null, or id not a "
               "string/number";
    case CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_DUPLICATE_MEMBER: return "duplicate member";
    case CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_CRS: return "legacy crs member other than OGC CRS84";
    default: return "defect";
    }
}

}  // namespace

cugeo_geometry_cuda_status geojson_frame(void* context, const cugeo_geometry_cuda_cuda_geojson_frame_desc* input,
                           cugeo_geometry_cuda_geojson_frame_report* report, cugeo_geometry_cuda_stats* stats, cugeo_geometry_cuda_diagnostic* d) noexcept {
    return guarded(d, [&] {
        auto* c = static_cast<Context*>(context);
        Scope scope(c);
        launched(cugeo_geometry_cuda_cpp_geojson_frame_ready(), "GeoJSON framer readiness/local-memory check failed");
        require(input->device_ordinal == c->options.device_ordinal && input->cuda_context == c->context,
                CUGEO_GEOMETRY_CUDA_WRONG_OWNER, "GeoJSON document context/device mismatch");
        stream_owner(c, input->producer_stream);
        const uint64_t bytes = input->chars_bytes, capacity = input->capacity;
        require(bytes < (uint64_t(1) << 56), CUGEO_GEOMETRY_CUDA_CAPACITY, "GeoJSON document exceeds the framer's offset domain");
        require(capacity <= UINT64_MAX / 32, CUGEO_GEOMETRY_CUDA_CAPACITY, "GeoJSON frame capacity overflows");
        require(!bytes || input->chars, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "missing GeoJSON character buffer");
        if (bytes) device_span(c, input->chars, bytes);
        uint64_t* arrays[] = {input->feature_spans, input->geometry_spans, input->properties_spans, input->id_spans};
        for (uint64_t* spans : arrays) {
            if (!spans) continue;
            require(capacity && reinterpret_cast<uintptr_t>(spans) % 8 == 0, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                    "GeoJSON span array without capacity, or misaligned");
            device_span(c, spans, mul(capacity, 16));
        }

        ProducerEvent ready;
        driver(cuEventRecord(ready.value, input->producer_stream));
        driver(cuStreamWaitEvent(static_cast<CUstream>(c->stream), ready.value, 0));
        stats->runtime_baseline = driver_memory().residency();
        AllocationPlan allocation(c, stats);

        uint64_t frame_bytes = 0;
        launched(cugeo_geometry_cuda_cpp_geojson_frame_scratch(bytes, capacity, &frame_bytes, c->stream),
                 "GeoJSON framing scratch query failed");
        Layout layout;
        const auto state_offset = layout.slot(sizeof(cugeo_geometry_cuda_cpp_geojson_frame_state));
        const auto frame_offset = layout.slot(frame_bytes);
        Buffer scratch(c, layout.bytes);
        auto* state = at<cugeo_geometry_cuda_cpp_geojson_frame_state>(scratch, state_offset);
        cugeo_geometry_cuda_cpp_geojson_frame_state packet{};
        {
            Drain drain{c};
            launched(cugeo_geometry_cuda_cpp_geojson_frame(input->chars, bytes, input->mode, capacity, input->feature_spans,
                                             input->geometry_spans, input->properties_spans, input->id_spans, state,
                                             at<uint8_t>(scratch, frame_offset), frame_bytes, c->stream,
                                             &stats->kernel_launches),
                     "GeoJSON framing launch failed");
            download(c, &packet, state, sizeof(packet));
            synchronize(c);
        }
        stats->d2h_bytes = sizeof(packet);
        stats->scalar_reads = 1;
        uint64_t duplicate_scratch_bytes = 0;
        if (capacity && packet.features <= capacity && packet.members > 1) {
            // Property names, in parallel (a second host read).
            require(packet.members <= UINT32_MAX, CUGEO_GEOMETRY_CUDA_CAPACITY,
                    "GeoJSON properties have 2^32 or more members in total");
            launched(cugeo_geometry_cuda_cpp_geojson_duplicates_scratch(packet.members, capacity, &duplicate_scratch_bytes,
                                                          c->stream),
                     "GeoJSON duplicate-name scratch query failed");
            Buffer duplicates(c, duplicate_scratch_bytes);
            Drain drain{c};
            launched(cugeo_geometry_cuda_cpp_geojson_duplicates(input->chars, bytes, capacity, at<uint8_t>(scratch, frame_offset),
                                                  frame_bytes, state, packet.members, duplicates.address,
                                                  duplicate_scratch_bytes, c->stream, &stats->kernel_launches),
                     "GeoJSON duplicate-name launch failed");
            download(c, &packet, state, sizeof(packet));
            synchronize(c);
            stats->d2h_bytes += sizeof(packet);
            stats->scalar_reads = 2;
            stats->scratch_bytes = pin_bytes({&scratch, &duplicates});
        }
        if (!duplicate_scratch_bytes) stats->scratch_bytes = pin_bytes({&scratch});
        stats->context_owned_device_bytes = c->owned - reclaimable_bytes({&scratch});
        stats->observed_peak = driver_memory().residency();

        report->features = packet.features;
        report->flags = packet.flags;
        char message[256];
        if (capacity && packet.features > capacity) {
            std::snprintf(message, sizeof(message), "GeoJSON document has %llu Features; capacity is %llu",
                          static_cast<unsigned long long>(packet.features),
                          static_cast<unsigned long long>(capacity));
            throw Failure(CUGEO_GEOMETRY_CUDA_CAPACITY, message);
        }
        const bool feature_first = packet.feature_error < packet.root_error;
        const uint64_t packed = feature_first ? packet.feature_error : packet.root_error;
        if (packed != UINT64_MAX) {
            const unsigned code = unsigned(packed & 0xff);
            report->status = code;
            report->error_offset = packed >> 8;
            report->error_feature = feature_first ? packet.feature_index : UINT64_MAX;
            if (feature_first)
                std::snprintf(message, sizeof(message), "invalid GeoJSON document at byte %llu (Feature %llu): %s",
                              static_cast<unsigned long long>(report->error_offset),
                              static_cast<unsigned long long>(report->error_feature), document_reason(code));
            else
                std::snprintf(message, sizeof(message), "invalid GeoJSON document at byte %llu: %s",
                              static_cast<unsigned long long>(report->error_offset), document_reason(code));
            throw Failure(code == CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_CRS ? CUGEO_GEOMETRY_CUDA_CRS_MISMATCH : CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, message);
        }
    });
}

}  // namespace cugeo_geometry_cuda::cuda_cpp
