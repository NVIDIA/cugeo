// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: the probe that tells a recoverable CUDA error from a sticky one
// after the calling thread's last error was consumed. The primitive bridge
// and the index cursor grid call it.

#include <cuda_runtime.h>

namespace cugeo_geometry_cuda::primitives {

// The current context's sticky error, or cudaSuccess when the context still
// accepts work. Call it after consuming the thread's last error. A sticky
// error is returned and left pending as the thread's last error, so the
// caller's caller still sees it; otherwise nothing is left pending. The
// context keeps a sticky error until it is destroyed: later calls that
// reach the driver fail with it, though one that does no CUDA work cannot.
// cudaFree(nullptr) does no device work and does not depend on a stream's
// progress, yet returns a sticky error.
inline cudaError_t sticky_error() noexcept {
    const auto probed = cudaFree(nullptr);
    if (probed != cudaSuccess) return probed;
    return cudaGetLastError();
}

}  // namespace cugeo_geometry_cuda::primitives
