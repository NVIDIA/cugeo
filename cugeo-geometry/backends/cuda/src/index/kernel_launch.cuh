// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: every direct kernel launch in src/index/, which goes through
// launch_kernel, and its error rule; the test-only launch refusal.
// Does not own: CCCL device algorithms, which src/index/ runs only through
// the primitive bridge (src/primitives/bridge.h); the bridge owns their
// error rule. A direct launch can leave an earlier pending error untouched,
// so launch_kernel never clears one; a CCCL call cannot, so the bridge
// consumes it before CCCL runs. tools/fail_open.py fails on a direct launch
// or a CCCL device algorithm spelled in src/index/ outside these owners. Nor
// grid sizing (cursor_grid.cuh, candidate_batch.cuh, the builds) or the
// kernels.

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>

namespace cugeo_geometry_cuda::index {

namespace kernel_launch_testing {
// Ordinal of the refused launch among later launches through launch_kernel
// (1: the next one); 0 refuses none.
inline std::atomic<std::uint32_t> refused_launch{0};

// TEST-ONLY. The `ordinal`-th later launch through launch_kernel (1: the
// next one), counted across host threads, runs on zero CTAs, which the
// driver refuses as an invalid configuration (recoverable, not sticky); 0
// cancels a pending refusal. Production code calls it only behind a
// documented CUGEO_GEOMETRY_CUDA_TEST_* knob.
inline void refuse_launch(std::uint32_t ordinal) noexcept {
    refused_launch.store(ordinal, std::memory_order_relaxed);
}
}  // namespace kernel_launch_testing

namespace kernel_launch_detail {
inline bool take_refusal() noexcept {
    auto& pending = kernel_launch_testing::refused_launch;
    auto ordinal = pending.load(std::memory_order_relaxed);
    while (ordinal &&
           !pending.compare_exchange_weak(ordinal, ordinal - 1,
                                          std::memory_order_relaxed))
        ;
    return ordinal == 1;
}
}  // namespace kernel_launch_detail

// Launches `kernel` with `config` (grid, block, dynamic shared memory,
// stream and launch attributes). Returns the launch's own status. The
// runtime's last error is consumed only when the launch itself failed, so
// an earlier unrelated error is neither blamed on this launch nor cleared;
// a sticky error stays in the context, which fails every later call.
template <class... Params, class... Args>
cudaError_t launch_kernel(cudaLaunchConfig_t config,
                          void (*kernel)(Params...), Args... args) noexcept {
    if (kernel_launch_detail::take_refusal()) config.gridDim = dim3(0);
    const auto launched = cudaLaunchKernelEx(&config, kernel, args...);
    if (launched != cudaSuccess) cudaGetLastError();
    return launched;
}

// launch_kernel for an ordinary launch: `ctas` CTAs of `threads` threads on
// `stream`, no dynamic shared memory or attributes.
template <class... Params, class... Args>
cudaError_t launch_kernel(void (*kernel)(Params...), unsigned ctas,
                          unsigned threads, cudaStream_t stream,
                          Args... args) noexcept {
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(ctas);
    config.blockDim = dim3(threads);
    config.stream = stream;
    return launch_kernel(config, kernel, args...);
}

}  // namespace cugeo_geometry_cuda::index
