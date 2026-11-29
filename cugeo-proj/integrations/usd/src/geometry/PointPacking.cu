// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "geometry/PointPacking.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <limits>

namespace cugeo_proj_usd::detail
{
namespace
{

constexpr unsigned int kThreads = 256;
constexpr std::size_t kScanElementsPerBlock = kThreads * 2;

__device__ double loadDouble(const cugeo_proj_buffer& descriptor, std::size_t index)
{
    const auto* bytes = static_cast<const char*>(descriptor.data);
    return *reinterpret_cast<const double*>(
        bytes + descriptor.offset_bytes + index * descriptor.stride_bytes
    );
}

__device__ std::int64_t loadInt64(const cugeo_proj_buffer& descriptor, std::size_t index)
{
    const auto* bytes = static_cast<const char*>(descriptor.data);
    return *reinterpret_cast<const std::int64_t*>(
        bytes + descriptor.offset_bytes + index * descriptor.stride_bytes
    );
}

__device__ void atomicMinDouble(double* address, double value)
{
    auto* integerAddress = reinterpret_cast<unsigned long long*>(address);
    unsigned long long old = *integerAddress;
    while (value < __longlong_as_double(old))
    {
        const unsigned long long assumed = old;
        old = atomicCAS(integerAddress, assumed, __double_as_longlong(value));
        if (old == assumed)
        {
            break;
        }
    }
}

__device__ void atomicMaxDouble(double* address, double value)
{
    auto* integerAddress = reinterpret_cast<unsigned long long*>(address);
    unsigned long long old = *integerAddress;
    while (value > __longlong_as_double(old))
    {
        const unsigned long long assumed = old;
        old = atomicCAS(integerAddress, assumed, __double_as_longlong(value));
        if (old == assumed)
        {
            break;
        }
    }
}

__global__ void boundsKernel(
    const double* projectedX,
    const double* projectedY,
    const std::uint8_t* statuses,
    cugeo_proj_buffer z,
    bool useZ,
    double xUnitToMetre,
    double yUnitToMetre,
    std::uint32_t* validFlags,
    PackSummary* summary,
    std::size_t count
)
{
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count)
    {
        return;
    }
    if (statuses[index] != CUGEO_PROJ_ROW_OK)
    {
        validFlags[index] = 0;
        atomicAdd(&summary->failedRows, 1ULL);
        return;
    }

    const double worldX = projectedX[index] * xUnitToMetre;
    const double worldY = projectedY[index] * yUnitToMetre;
    const double worldZ = useZ ? loadDouble(z, index) : 0.0;
    if (!isfinite(worldX) || !isfinite(worldY) || !isfinite(worldZ))
    {
        validFlags[index] = 0;
        atomicAdd(&summary->failedRows, 1ULL);
        return;
    }

    validFlags[index] = 1;
    atomicAdd(&summary->successfulRows, 1ULL);
    atomicMinDouble(&summary->worldMin[0], worldX);
    atomicMinDouble(&summary->worldMin[1], worldY);
    atomicMinDouble(&summary->worldMin[2], worldZ);
    atomicMaxDouble(&summary->worldMax[0], worldX);
    atomicMaxDouble(&summary->worldMax[1], worldY);
    atomicMaxDouble(&summary->worldMax[2], worldZ);
}

__global__ void scanBlockKernel(
    const std::uint32_t* input,
    std::uint32_t* output,
    std::uint32_t* blockSums,
    std::size_t count
)
{
    __shared__ std::uint32_t values[kScanElementsPerBlock];
    const unsigned int lane = threadIdx.x;
    const std::size_t base = static_cast<std::size_t>(blockIdx.x) * kScanElementsPerBlock;
    const std::size_t first = base + lane;
    const std::size_t second = first + kThreads;
    values[lane] = first < count ? input[first] : 0;
    values[lane + kThreads] = second < count ? input[second] : 0;

    for (unsigned int offset = 1; offset < kScanElementsPerBlock; offset <<= 1)
    {
        __syncthreads();
        const unsigned int index = (lane + 1) * offset * 2 - 1;
        if (index < kScanElementsPerBlock)
        {
            values[index] += values[index - offset];
        }
    }

    __syncthreads();
    if (lane == 0)
    {
        if (blockSums != nullptr)
        {
            blockSums[blockIdx.x] = values[kScanElementsPerBlock - 1];
        }
        values[kScanElementsPerBlock - 1] = 0;
    }

    for (unsigned int offset = kScanElementsPerBlock >> 1; offset != 0; offset >>= 1)
    {
        __syncthreads();
        const unsigned int index = (lane + 1) * offset * 2 - 1;
        if (index < kScanElementsPerBlock)
        {
            const std::uint32_t left = values[index - offset];
            values[index - offset] = values[index];
            values[index] += left;
        }
    }
    __syncthreads();

    if (first < count)
    {
        output[first] = values[lane];
    }
    if (second < count)
    {
        output[second] = values[lane + kThreads];
    }
}

__global__ void addBlockOffsetsKernel(
    std::uint32_t* values,
    const std::uint32_t* blockOffsets,
    std::size_t count
)
{
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count)
    {
        values[index] += blockOffsets[index / kScanElementsPerBlock];
    }
}

cudaError_t exclusiveScanRecursive(
    const std::uint32_t* input,
    std::uint32_t* output,
    std::size_t count,
    std::uint32_t*& scratch,
    std::size_t& scratchElements,
    cudaStream_t stream
)
{
    const std::size_t blockCount = (count - 1) / kScanElementsPerBlock + 1;
    if (blockCount > static_cast<std::size_t>(std::numeric_limits<unsigned int>::max()))
    {
        return cudaErrorInvalidConfiguration;
    }
    if (blockCount == 1)
    {
        scanBlockKernel<<<1, kThreads, 0, stream>>>(input, output, nullptr, count);
        return cudaGetLastError();
    }
    if (scratchElements < blockCount * 2)
    {
        return cudaErrorInvalidValue;
    }
    std::uint32_t* blockSums = scratch;
    std::uint32_t* blockOffsets = scratch + blockCount;
    scratch += blockCount * 2;
    scratchElements -= blockCount * 2;

    scanBlockKernel<<<static_cast<unsigned int>(blockCount), kThreads, 0, stream>>>(
        input, output, blockSums, count
    );
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess)
    {
        return error;
    }
    error = exclusiveScanRecursive(
        blockSums, blockOffsets, blockCount, scratch, scratchElements, stream
    );
    if (error != cudaSuccess)
    {
        return error;
    }
    const std::size_t addBlocks = (count - 1) / kThreads + 1;
    addBlockOffsetsKernel<<<static_cast<unsigned int>(addBlocks), kThreads, 0, stream>>>(
        output, blockOffsets, count
    );
    return cudaGetLastError();
}

__global__ void boundsCentreOriginKernel(const PackSummary* summary, double* originMetres)
{
    const unsigned int axis = threadIdx.x;
    if (axis < 3)
    {
        const double minimum = summary->worldMin[axis];
        const double maximum = summary->worldMax[axis];
        originMetres[axis] = minimum + (maximum - minimum) * 0.5;
    }
}

__global__ void packKernel(
    const double* projectedX,
    const double* projectedY,
    cugeo_proj_buffer z,
    bool useZ,
    double xUnitToMetre,
    double yUnitToMetre,
    const double* originMetres,
    PackLocalFrame localFrame,
    const std::uint32_t* validFlags,
    const std::uint32_t* offsets,
    bool compact,
    cugeo_proj_buffer inputIds,
    bool useInputIds,
    float* packedPoints,
    std::int64_t* packedIds,
    PackSummary* summary,
    std::size_t count
)
{
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count || validFlags[index] == 0)
    {
        return;
    }

    const double worldX = projectedX[index] * xUnitToMetre;
    const double worldY = projectedY[index] * yUnitToMetre;
    const double worldZ = useZ ? loadDouble(z, index) : 0.0;
    if (!isfinite(worldX) || !isfinite(worldY) || !isfinite(worldZ))
    {
        return;
    }

    const double originX = originMetres[0];
    const double originY = originMetres[1];
    const double originZ = originMetres[2];
    const double deltaX = worldX - originX;
    const double deltaY = worldY - originY;
    const double deltaZ = worldZ - originZ;
    double exactLocalX = deltaX;
    double exactLocalY = deltaY;
    double exactLocalZ = deltaZ;
    if (localFrame.rotateFromWorld != 0)
    {
        exactLocalX = localFrame.localAxisWorldRows[0] * deltaX +
            localFrame.localAxisWorldRows[1] * deltaY +
            localFrame.localAxisWorldRows[2] * deltaZ;
        exactLocalY = localFrame.localAxisWorldRows[3] * deltaX +
            localFrame.localAxisWorldRows[4] * deltaY +
            localFrame.localAxisWorldRows[5] * deltaZ;
        exactLocalZ = localFrame.localAxisWorldRows[6] * deltaX +
            localFrame.localAxisWorldRows[7] * deltaY +
            localFrame.localAxisWorldRows[8] * deltaZ;
    }
    const float localX = static_cast<float>(exactLocalX);
    const float localY = static_cast<float>(exactLocalY);
    const float localZ = static_cast<float>(exactLocalZ);
    if (!isfinite(localX) || !isfinite(localY) || !isfinite(localZ))
    {
        atomicAdd(&summary->representationFailures, 1ULL);
        return;
    }

    const std::size_t outputIndex = compact ? offsets[index] : index;
    packedPoints[outputIndex * 3] = localX;
    packedPoints[outputIndex * 3 + 1] = localY;
    packedPoints[outputIndex * 3 + 2] = localZ;
    if (packedIds != nullptr)
    {
        packedIds[outputIndex] = useInputIds
            ? loadInt64(inputIds, index)
            : static_cast<std::int64_t>(index);
    }

    const double errorX = static_cast<double>(localX) - exactLocalX;
    const double errorY = static_cast<double>(localY) - exactLocalY;
    const double errorZ = static_cast<double>(localZ) - exactLocalZ;
    const double horizontalError = hypot(errorX, errorY);
    const double verticalError = fabs(errorZ);

    atomicMaxDouble(&summary->maximumHorizontalError, horizontalError);
    atomicMaxDouble(&summary->maximumVerticalError, verticalError);
}

} // namespace

cudaError_t launchBounds(
    const double* projectedX,
    const double* projectedY,
    const std::uint8_t* statuses,
    const cugeo_proj_buffer* z,
    bool useZ,
    double xUnitToMetre,
    double yUnitToMetre,
    std::uint32_t* validFlags,
    PackSummary* summary,
    std::size_t count,
    cudaStream_t stream
)
{
    if (count == 0)
    {
        return cudaSuccess;
    }
    constexpr unsigned int threads = 256;
    const std::size_t blockCount = (count - 1) / threads + 1;
    if (blockCount > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    {
        return cudaErrorInvalidConfiguration;
    }
    const cugeo_proj_buffer zValue = z == nullptr ? cugeo_proj_buffer{} : *z;
    boundsKernel<<<static_cast<unsigned int>(blockCount), threads, 0, stream>>>(
        projectedX,
        projectedY,
        statuses,
        zValue,
        useZ,
        xUnitToMetre,
        yUnitToMetre,
        validFlags,
        summary,
        count
    );
    return cudaGetLastError();
}

std::size_t compactionScratchBytes(std::size_t maximumRows) noexcept
{
    if (maximumRows == 0 || maximumRows > std::numeric_limits<std::uint32_t>::max())
    {
        return 0;
    }
    std::size_t elements = 0;
    std::size_t count = maximumRows;
    while (count > kScanElementsPerBlock)
    {
        const std::size_t blocks = (count - 1) / kScanElementsPerBlock + 1;
        if (blocks > (std::numeric_limits<std::size_t>::max() - elements) / 2)
        {
            return 0;
        }
        elements += blocks * 2;
        count = blocks;
    }
    return elements * sizeof(std::uint32_t);
}

cudaError_t launchExclusiveOffsets(
    const std::uint32_t* validFlags,
    std::uint32_t* offsets,
    std::size_t count,
    void* scratch,
    std::size_t scratchBytes,
    cudaStream_t stream
)
{
    if (count == 0)
    {
        return cudaSuccess;
    }
    if (count > std::numeric_limits<std::uint32_t>::max() ||
        (compactionScratchBytes(count) != 0 && scratch == nullptr))
    {
        return cudaErrorInvalidValue;
    }
    auto* scratchValues = static_cast<std::uint32_t*>(scratch);
    std::size_t scratchElements = scratchBytes / sizeof(std::uint32_t);
    return exclusiveScanRecursive(
        validFlags, offsets, count, scratchValues, scratchElements, stream
    );
}

cudaError_t launchBoundsCentreOrigin(
    const PackSummary* summary,
    double* originMetres,
    cudaStream_t stream
)
{
    boundsCentreOriginKernel<<<1, 3, 0, stream>>>(summary, originMetres);
    return cudaGetLastError();
}

cudaError_t launchPack(
    const double* projectedX,
    const double* projectedY,
    const cugeo_proj_buffer* z,
    bool useZ,
    double xUnitToMetre,
    double yUnitToMetre,
    const double* originMetres,
    PackLocalFrame localFrame,
    const std::uint32_t* validFlags,
    const std::uint32_t* offsets,
    bool compact,
    const cugeo_proj_buffer* inputIds,
    float* packedPoints,
    std::int64_t* packedIds,
    PackSummary* summary,
    std::size_t count,
    cudaStream_t stream
)
{
    if (count == 0)
    {
        return cudaSuccess;
    }
    constexpr unsigned int threads = 256;
    const std::size_t blockCount = (count - 1) / threads + 1;
    if (blockCount > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    {
        return cudaErrorInvalidConfiguration;
    }
    const cugeo_proj_buffer zValue = z == nullptr ? cugeo_proj_buffer{} : *z;
    const cugeo_proj_buffer idValue = inputIds == nullptr ? cugeo_proj_buffer{} : *inputIds;
    packKernel<<<static_cast<unsigned int>(blockCount), threads, 0, stream>>>(
        projectedX,
        projectedY,
        zValue,
        useZ,
        xUnitToMetre,
        yUnitToMetre,
        originMetres,
        localFrame,
        validFlags,
        offsets,
        compact,
        idValue,
        inputIds != nullptr,
        packedPoints,
        packedIds,
        summary,
        count
    );
    return cudaGetLastError();
}

} // namespace cugeo_proj_usd::detail
