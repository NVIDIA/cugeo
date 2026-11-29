// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cugeo/proj/proj.h>

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace cugeo_proj_usd::detail
{

struct PackSummary
{
    unsigned long long failedRows;
    unsigned long long successfulRows;
    unsigned long long representationFailures;
    double worldMin[3];
    double worldMax[3];
    double maximumHorizontalError;
    double maximumVerticalError;
};

// Passed to the pack kernel by value. The rows map a world-space delta into
// the local output frame. Keeping this in launch parameters preserves the
// adapter's allocation-free, copy-free enqueue path.
struct PackLocalFrame
{
    std::uint32_t rotateFromWorld;
    std::uint32_t reserved;
    double localAxisWorldRows[9];
};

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
);

std::size_t compactionScratchBytes(std::size_t maximumRows) noexcept;

cudaError_t launchExclusiveOffsets(
    const std::uint32_t* validFlags,
    std::uint32_t* offsets,
    std::size_t count,
    void* scratch,
    std::size_t scratchBytes,
    cudaStream_t stream
);

cudaError_t launchBoundsCentreOrigin(
    const PackSummary* summary,
    double* originMetres,
    cudaStream_t stream
);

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
);

} // namespace cugeo_proj_usd::detail
