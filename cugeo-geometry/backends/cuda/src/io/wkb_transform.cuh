// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "wkb_vertex.cuh"
#include "geometry_export.h"

namespace cugeo_geometry_cuda::wkb {
struct MutableRow {
    uint8_t* payload=nullptr;
    uint64_t bytes=0;
};

namespace {
// Transforms XY of one demanded original row into an independently owned
// byte-for-byte copy of its record. transform(double&,double&) owns coordinate
// meaning; Z/M, headers, counts, empty payloads and claims stay untouched.
// Source may have shared/overlapping row spans. Destination rows must be
// disjoint, ordered on the calling stream and live through the last write.
// Returns LeafCursor's checked status, WKB_CAPACITY for short output, or
// WKB_INTERNAL for missing or payload-aliased output. Undemanded, missing and NULL rows
// read no record/output. A failed row can have a written prefix; its owner
// must not publish it. Every demanded leaf is drained before success.
template<class Transform>
__device__ uint32_t transform_xy(cugeo_geometry_cuda_cpp_wkb_view input,uint64_t row,bool demanded,
                                 MutableRow output,Transform transform) {
    LeafCursor leaves;leaves.begin(input,row,demanded);
    if (leaves.status()) return leaves.status();
    if (!demanded || row==UINT64_MAX || input.states[row]==CUGEO_GEOMETRY_CUDA_NULL) return 0;
    const auto first=uint64_t(input.offsets[row]);
    const auto last=uint64_t(input.ends ? input.ends[row] : input.offsets[row+1]);
    const auto bytes=last-first;
    if (output.bytes<bytes) return CUGEO_GEOMETRY_CUDA_CPP_STREAM_WKB_CAPACITY;
    if (bytes && !output.payload) return CUGEO_GEOMETRY_CUDA_CPP_STREAM_WKB_INTERNAL;
    const auto destination=reinterpret_cast<uintptr_t>(output.payload),source=reinterpret_cast<uintptr_t>(input.payload);
    if (bytes && (destination>=source ? destination-source<input.payload_bytes : source-destination<bytes))
        return CUGEO_GEOMETRY_CUDA_CPP_STREAM_WKB_INTERNAL;
    Leaf leaf{};LeafStep step;
    while ((step=leaves.next(leaf))==LeafStep::Leaf) {
        if (!leaf.occupied) continue;
        SequenceCursor sequences;sequences.begin(input,leaf);
        VertexSpan span{};SequenceStep sequence;
        while ((sequence=sequences.next(span))==SequenceStep::Sequence) {
            for (uint64_t i=0;i<span.count;++i) {
                double x=0,y=0;
                if (!span.xy(i,x,y)) return CUGEO_GEOMETRY_CUDA_CPP_STREAM_WKB_INTERNAL;
                transform(x,y);
                uint64_t at=span.first-first+i*span.stride();
                cugeo_geometry_cuda_export_wkb::put_f64(output.payload,at,x,!span.order);
                cugeo_geometry_cuda_export_wkb::put_f64(output.payload,at,y,!span.order);
            }
        }
        if (sequence==SequenceStep::Error) return sequences.status();
    }
    return step==LeafStep::Error ? leaves.status() : 0;
}
}
}
