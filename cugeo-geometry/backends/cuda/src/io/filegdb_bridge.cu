// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "filegdb_bridge.h"
#include "../device/segments/primitives.cuh"
#include <cub/device/device_reduce.cuh>

namespace cugeo_geometry_cuda::filegdb {
namespace {
__global__ void prepare_kernel(cugeo_geometry_cuda_cuda_filegdb_desc in, Span* spans) {
    for (uint64_t row = segments::thread_index(); row < in.rows; row += segments::thread_count()) {
        const auto bit = in.validity_bit_offset + row;
        const bool present = !in.validity || (in.validity[bit / 8] & (1u << (bit % 8)));
        spans[row] = present ? Span{in.offsets[row],in.lengths[row],1,0} : Span{0,0,0,0};
    }
}
struct ReadEvidence {
    const RowStatus* status;
    Output out;
    uint64_t rows;
    bool admit_rejected;
    __device__ Evidence operator()(uint64_t i) const {
        Evidence e;
        if (i < rows) {
            if (status && status[i] != RowStatus::ok) {
                const auto code = status[i];
                const bool recoverable = code >= RowStatus::truncated && code <= RowStatus::closure;
                if (!admit_rejected || !recoverable) e.failure = (i << 8) | uint32_t(code);
            }
            if (out.states) {
                if (out.states[i] != CUGEO_GEOMETRY_CUDA_NULL) e.families = 1u << (out.families[i] - 1);
                e.axes = 1u << out.dimensions[i];
            }
        }
        return e;
    }
};
struct MergeEvidence {
    __host__ __device__ Evidence operator()(const Evidence& a, const Evidence& b) const {
        return {a.failure < b.failure ? a.failure : b.failure,
                a.families | b.families, a.axes | b.axes};
    }
};

__global__ void publish_kernel(Output in, cugeo_geometry_cuda_geometry_desc out, uint8_t null_family) {
    for (uint64_t i = segments::thread_index(); i < out.rows; i += segments::thread_count()) {
        const_cast<cugeo_geometry_cuda_row_state*>(out.states)[i] = in.states[i];
        const_cast<cugeo_geometry_cuda_dimension*>(out.dimensions)[i] = in.dimensions[i];
        if (out.kind == CUGEO_GEOMETRY_CUDA_REGION)
            const_cast<uint8_t*>(out.families)[i] = in.states[i] == CUGEO_GEOMETRY_CUDA_NULL ? null_family : in.families[i];
    }
    for (uint64_t v = segments::thread_index(); v < out.vertices; v += segments::thread_count()) {
        uint64_t source = v;
        const bool point = out.kind == CUGEO_GEOMETRY_CUDA_POINT;
        const bool nonempty = !point || in.states[v] == CUGEO_GEOMETRY_CUDA_NONEMPTY;
        if (point) source = in.row_parts[v];
        for (unsigned axis = 0; axis < 4; ++axis)
            const_cast<double*>(out.coordinates)[4*v+axis] = nonempty ? in.coordinates[4*source+axis] : 0;
    }
    if (out.kind == CUGEO_GEOMETRY_CUDA_REGION) {
        for (uint64_t i = segments::thread_index(); i <= out.rows; i += segments::thread_count())
            const_cast<uint64_t*>(out.row_parts)[i] = in.row_parts[i];
        for (uint64_t i = segments::thread_index(); i <= out.parts; i += segments::thread_count())
            const_cast<uint64_t*>(out.part_rings)[i] = in.part_rings[i];
        for (uint64_t i = segments::thread_index(); i <= out.rings; i += segments::thread_count())
            const_cast<uint64_t*>(out.ring_coordinates)[i] = in.ring_coordinates[i];
    }
}
}
int prepare(const cugeo_geometry_cuda_cuda_filegdb_desc& in, Span* spans, void* stream) {
    prepare_kernel<<<segments::grid(in.rows),segments::kThreads,0,static_cast<cudaStream_t>(stream)>>>(in,spans);
    return cudaGetLastError();
}
int summarize(const RowStatus* status, Output out, uint64_t rows,
              Evidence* result, segments::Workspace& ws, bool admit_rejected) {
    const auto count = rows;
    auto values = cuda::make_transform_iterator(cuda::counting_iterator<uint64_t>{0},ReadEvidence{status,out,rows,admit_rejected});
    return segments::cub_call(ws,[&](void* temp,size_t& bytes) {
        return cub::DeviceReduce::Reduce(temp,bytes,values,result,int64_t(count),MergeEvidence{},Evidence{},ws.stream);
    });
}
int publish(Output in, const cugeo_geometry_cuda_geometry_desc& out, uint8_t null_family, void* stream) {
    uint64_t n = out.rows > out.vertices ? out.rows : out.vertices;
    n = n > out.parts ? n : out.parts; n = n > out.rings ? n : out.rings;
    publish_kernel<<<segments::grid(n + 1),segments::kThreads,0,static_cast<cudaStream_t>(stream)>>>(in,out,null_family);
    return cudaGetLastError();
}
}
