// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "wkb_geography.h"
#include "wkb_transform.cuh"
#include "../geometry/geography_normalize.cuh"
#include <cub/device/device_for.cuh>

namespace {
struct Normalize {
    __device__ void operator()(double& x,double& y) const { cugeo_geometry_cuda::geography::normalize_xy(x,y); }
};
struct Row {
    cugeo_geometry_cuda_cpp_wkb_view input,output;
    __device__ void operator()(uint64_t row) const {
        if (input.states[row]==CUGEO_GEOMETRY_CUDA_NULL) return;
        const auto first=uint64_t(input.offsets[row]);
        auto* destination=first<=output.payload_bytes && output.payload
            ? const_cast<uint8_t*>(output.payload)+first : nullptr;
        const auto capacity=first<=output.payload_bytes ? output.payload_bytes-first : 0;
        const auto status=cugeo_geometry_cuda::wkb::transform_xy(input,row,true,
            cugeo_geometry_cuda::wkb::MutableRow{destination,capacity},Normalize{});
        if (status) const_cast<uint8_t*>(output.states)[row]=CUGEO_GEOMETRY_CUDA_NONEMPTY+1;
    }
};
}

int cugeo_geometry_cuda_cpp_wkb_geography_transform(const cugeo_geometry_cuda_cpp_wkb_view& input,
    const cugeo_geometry_cuda_cpp_wkb_view& output,void* stream,uint64_t* launches) noexcept {
    if (!input.rows) return cudaSuccess;
    ++*launches;
    return cub::DeviceFor::Bulk(input.rows,Row{input,output},static_cast<cudaStream_t>(stream));
}
