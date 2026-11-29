// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "geometry_collect_groups.h"
#include "segments/primitives.cuh"
#include "../io/geometry_wkb_row.cuh"
#include "../io/wkb_walk.cuh"

#include <cub/device/device_segmented_reduce.cuh>
#include <cuda/iterator>
#include <climits>
#include <algorithm>

namespace cugeo_geometry_cuda::collect_groups {
namespace {
template<class Kernel, class... Args>
int launch(Kernel kernel, uint64_t items, unsigned threads_per_item,
           segments::Workspace& ws, Args... args) {
    int device=0, sms=0, minimum=0, threads=0, per_sm=0;
    auto status=cudaGetDevice(&device);
    if (status==cudaSuccess) status=cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,device);
    if (status==cudaSuccess) status=cudaOccupancyMaxPotentialBlockSize(&minimum,&threads,kernel,0,0);
    threads=std::max(32,threads/32*32);
    if (status==cudaSuccess) status=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm,kernel,threads,0);
    if (status!=cudaSuccess) return int(status);
    const auto width=uint64_t(threads)/threads_per_item;
    const auto needed=std::max<uint64_t>(1,items/width+(items%width!=0));
    const auto resident=std::max<uint64_t>(1,uint64_t(sms)*uint64_t(per_sm));
    kernel<<<unsigned(std::min(needed,resident)),unsigned(threads),0,ws.stream>>>(args...);
    ++ws.launches;
    return int(cudaGetLastError());
}

__device__ uint8_t family(cugeo_geometry_cuda_cpp_export_geometry source, uint64_t row) {
    return source.kind == CUGEO_GEOMETRY_CUDA_POINT ? 1 : source.families[row];
}

__global__ void check_offsets(uint64_t rows, const uint64_t* offsets, uint64_t groups,
                              uint64_t* control) {
    for (auto i = segments::thread_index(); i <= groups; i += segments::thread_count()) {
        if (segments::BadGroupOffset{offsets, groups, rows}(i) != UINT64_MAX)
            atomicMin(reinterpret_cast<unsigned long long*>(control), i);
    }
}

__global__ void check_members(cugeo_geometry_cuda_cpp_export_geometry source, uint64_t* control,
                              cugeo_geometry_cuda_cpp_wkb_summary* summary) {
    cugeo_geometry_cuda_cpp_wkb_summary local{};
    for (auto i = segments::thread_index(); i < source.rows; i += segments::thread_count()) {
        if (source.states[i] == CUGEO_GEOMETRY_CUDA_NULL) continue;
        const auto f = family(source, i);
        if (source.dimensions[i] != CUGEO_GEOMETRY_CUDA_XY || f < 1 || f > 6) {
            atomicMin(reinterpret_cast<unsigned long long*>(control + 1), i);
            continue;
        }
        add_wkb_summary(local,cugeo_geometry_cuda_export_wkb::lossless_summary(source,i));
    }
    local.fields=local.max_fields=local.max_row_bytes=0;
    local.root_facts=local.axes_mask=local.present_axes=0;
    publish_wkb_summary(local,summary);
}

struct FactsAt {
    cugeo_geometry_cuda_cpp_export_geometry source;
    const uint64_t* sizes;
    __device__ Facts operator()(uint64_t row) const {
        if (source.states[row] == CUGEO_GEOMETRY_CUDA_NULL) return {};
        const auto f=family(source,row);
        if (source.dimensions[row]!=CUGEO_GEOMETRY_CUDA_XY || f<1 || f>6) return {};
        const auto summary=cugeo_geometry_cuda_export_wkb::lossless_summary(source,row);
        return {1, summary.fields, sizes[row+1]-sizes[row],
                uint32_t{1} << (f - 1), uint32_t(source.states[row] == CUGEO_GEOMETRY_CUDA_NONEMPTY)};
    }
};
struct Sum {
    __host__ __device__ Facts operator()(Facts a, Facts b) const {
        return {a.present+b.present, a.fields+b.fields, a.bytes+b.bytes,
                a.families|b.families, a.nonempty|b.nonempty};
    }
};

struct CheckedOffset {
    const uint64_t* offsets;
    const uint64_t* control;
    __device__ uint64_t operator()(uint64_t i) const { return control[0]==UINT64_MAX ? offsets[i] : 0; }
};

__device__ uint8_t collected_family(Facts f) {
    return f.families==1 ? 4 : f.families==2 ? 5 : f.families==4 ? 6 : 7;
}

__global__ void check_groups(const Facts* facts,uint64_t groups,uint64_t* control,
                             cugeo_geometry_cuda_cpp_wkb_summary* summary) {
    cugeo_geometry_cuda_cpp_wkb_summary local{};
    for (auto g=segments::thread_index();g<groups;g+=segments::thread_count()) {
        const auto f=facts[g];
        local.axes_mask=CUGEO_GEOMETRY_CUDA_AXES_MASK_XY;
        if (f.present>UINT32_MAX) atomicMin(reinterpret_cast<unsigned long long*>(control+2),g);
        if (!f.present) continue;
        cugeo_geometry_cuda_cpp_wkb_summary row{};
        row.fields=row.max_fields=2+f.fields;
        row.max_row_bytes=9+f.bytes;
        const auto kind=collected_family(f);
        row.root_facts=(1u<<(kind-1)) | (kind==7 && f.nonempty ? cugeo_geometry_cuda_cpp_wkb_summary::nonempty_collection : 0);
        row.present_axes=CUGEO_GEOMETRY_CUDA_AXES_MASK_XY;
        add_wkb_summary(local,row);
    }
    publish_wkb_summary(local,summary);
}

__device__ void word(uint8_t* out, uint32_t value) {
    for (unsigned i = 0; i < 4; ++i) out[i] = uint8_t(value >> (8 * i));
}

__global__ void headers(cugeo_geometry_cuda_cpp_wkb_view input, const uint64_t* offsets, uint64_t groups,
                        const Facts* facts, cugeo_geometry_cuda_cpp_wkb_view output) {
    for (auto g = segments::thread_index(); g <= groups; g += segments::thread_count()) {
        const auto start = uint64_t(input.offsets[offsets[g]]) + 9 * g;
        const_cast<int64_t*>(output.offsets)[g] = int64_t(start);
        if (g == groups) continue;
        const auto f = facts[g];
        const uint8_t kind = collected_family(f);
        const_cast<uint8_t*>(output.states)[g] =
            !f.present ? CUGEO_GEOMETRY_CUDA_NULL : f.nonempty ? CUGEO_GEOMETRY_CUDA_NONEMPTY : CUGEO_GEOMETRY_CUDA_EMPTY;
        const_cast<uint8_t*>(output.families)[g] = f.present ? kind : 0;
        const_cast<uint8_t*>(output.dimensions)[g] = CUGEO_GEOMETRY_CUDA_XY;
        auto* p = const_cast<uint8_t*>(output.payload) + start;
        p[0] = 1;
        word(p + 1, kind);
        word(p + 5, uint32_t(f.present));
    }
}

__global__ void members(cugeo_geometry_cuda_cpp_wkb_view input, const uint64_t* offsets, uint64_t groups,
                        uint8_t* output) {
    // A warp copies one variable-size geometry record, including EMPTY parts.
    const auto lane = threadIdx.x % 32;
    for (auto row = segments::thread_index() / 32; row < input.rows;
         row += segments::thread_count() / 32) {
        if (input.states[row] == CUGEO_GEOMETRY_CUDA_NULL) continue;
        const auto group = segments::last_at_most(offsets, groups + 1, row);
        const auto first = uint64_t(input.offsets[row]);
        const auto bytes = uint64_t(input.offsets[row + 1]) - first;
        for (uint64_t j = lane; j < bytes; j += 32)
            output[first + 9 * (group + 1) + j] = input.payload[first + j];
    }
}

__global__ void claims(cugeo_geometry_cuda_cpp_wkb_view input, const uint64_t* offsets, uint64_t groups,
                       uint64_t* output) {
    for (auto i = segments::thread_index(); i < input.nan_points_bytes / 8;
         i += segments::thread_count()) {
        const auto at = input.nan_points[i];
        const auto row = segments::last_at_most(
            reinterpret_cast<const uint64_t*>(input.offsets), input.rows + 1, at);
        const auto group = segments::last_at_most(offsets, groups + 1, row);
        output[i] = at + 9 * (group + 1);
    }
}
}

int check(cugeo_geometry_cuda_cpp_export_geometry source, const uint64_t* offsets, uint64_t groups,
          uint64_t* control, cugeo_geometry_cuda_cpp_wkb_summary* summary, segments::Workspace& ws) {
    auto status = cudaMemsetAsync(control, 255, 24, ws.stream);
    if (status != cudaSuccess) return int(status);
    if (const auto error=launch(check_offsets,groups+1,1,ws,source.rows,offsets,groups,control)) return error;
    return launch(check_members,source.rows,1,ws,source,control,summary);
}

int reduce(cugeo_geometry_cuda_cpp_export_geometry source, const uint64_t* sizes, const uint64_t* offsets, uint64_t groups,
           Facts* facts, uint64_t* control, cugeo_geometry_cuda_cpp_wkb_summary* summary, segments::Workspace& ws) {
    auto input = cuda::make_transform_iterator(cuda::counting_iterator<uint64_t>{0}, FactsAt{source,sizes});
    auto checked = cuda::make_transform_iterator(cuda::counting_iterator<uint64_t>{0},CheckedOffset{offsets,control});
    for (uint64_t first = 0; first < groups;) {
        const auto count = int(groups - first > INT_MAX ? INT_MAX : groups - first);
        const auto status = segments::cub_call(ws, [&](void* temp, size_t& bytes) {
            return cub::DeviceSegmentedReduce::Reduce(temp, bytes, input, facts + first, count,
                checked + first, checked + first + 1, Sum{}, Facts{}, ws.stream);
        });
        if (status) return status;
        first += uint64_t(count);
    }
    return launch(check_groups,groups,1,ws,facts,groups,control,summary);
}

int write(cugeo_geometry_cuda_cpp_wkb_view input, const uint64_t* offsets, uint64_t groups,
          const Facts* facts, cugeo_geometry_cuda_cpp_wkb_view output, segments::Workspace& ws) {
    if (const auto status=launch(headers,groups+1,1,ws,input,offsets,groups,facts,output)) return status;
    if (const auto status=launch(members,input.rows,32,ws,input,offsets,groups,
                                 const_cast<uint8_t*>(output.payload))) return status;
    return launch(claims,input.nan_points_bytes/8,1,ws,input,offsets,groups,
                  const_cast<uint64_t*>(output.nan_points));
}
}
