// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once


#include <cub/device/device_scan.cuh>
#include <cuda/iterator>
#include <cuda_runtime.h>

#include <cstdint>

namespace cugeo_geometry_cuda::nearest {

// cub::DeviceScan keeps its tile count in int at the CCCL floor; a uint64
// scan has at least 32 items per tile.
constexpr uint64_t kLaneScanCountLimit = uint64_t(INT32_MAX) * 32;

template <class Lane, uint64_t Lane::*Count>
struct LaneCount {
    const Lane* lanes;
    uint64_t count;
    __host__ __device__ uint64_t operator()(uint64_t i) const {
        return i < count ? lanes[i].*Count : 0;
    }
};

template <class Lane, uint64_t Lane::*Offset>
struct LaneOffset {
    Lane* lanes;
    uint64_t count;
    uint64_t* total;
    template <class Index>
    __host__ __device__ void operator()(Index i, uint64_t offset) const {
        if (uint64_t(i) < count)
            lanes[i].*Offset = offset;
        else
            *total = offset;
    }
};

// Scans lanes[0, count): lanes[i].*Offset becomes the sum of lanes[j].*Count
// for j < i, and *total the sum over all lanes. With scratch null, stores the
// scratch bytes the scan needs in *scratch_bytes and submits nothing. Returns
// cudaErrorInvalidValue for count >= kLaneScanCountLimit or too little scratch.
template <class Lane, uint64_t Lane::*Count, uint64_t Lane::*Offset>
cudaError_t lane_offsets(void* scratch, size_t& scratch_bytes, uint64_t count, Lane* lanes,
                         uint64_t* total, cudaStream_t stream) {
    if (count >= kLaneScanCountLimit) return cudaErrorInvalidValue;
    const auto counts = cuda::make_transform_iterator(cuda::counting_iterator<uint64_t>{0},
                                                      LaneCount<Lane, Count>{lanes, count});
    const auto offsets =
        cuda::make_tabulate_output_iterator(LaneOffset<Lane, Offset>{lanes, count, total});
    return cub::DeviceScan::ExclusiveSum(scratch, scratch_bytes, counts, offsets,
                                         int64_t(count + 1), stream);
}

}  // namespace cugeo_geometry_cuda::nearest
