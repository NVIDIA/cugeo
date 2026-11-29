// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <cstdint>

namespace cugeo_geometry_cuda::index {

enum class CudaIdentity { matches, differs, failed };

// Whether the calling thread's current device and CUDA context are
// `expected_device` and `expected_context` and, for a non-null
// `stream_value`, the stream belongs to that context: matches, differs, or
// failed when a query of them (cudaGetDevice, cuCtxGetCurrent,
// cuStreamGetCtx) fails. A null context or a negative device differs.
inline CudaIdentity current_cuda_identity(void* expected_context, std::int32_t expected_device,
                                          void* stream_value) {
    if (!expected_context || expected_device < 0) return CudaIdentity::differs;
    int device = -1;
    CUcontext current = nullptr;
    if (cudaGetDevice(&device) != cudaSuccess || cuCtxGetCurrent(&current) != CUDA_SUCCESS)
        return CudaIdentity::failed;
    if (device != expected_device || current != expected_context) return CudaIdentity::differs;
    if (stream_value) {
        CUcontext stream_context = nullptr;
        if (cuStreamGetCtx(static_cast<CUstream>(stream_value), &stream_context) !=
            CUDA_SUCCESS)
            return CudaIdentity::failed;
        if (stream_context != current) return CudaIdentity::differs;
    }
    return CudaIdentity::matches;
}

}  // namespace cugeo_geometry_cuda::index
