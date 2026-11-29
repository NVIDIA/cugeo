// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: the cooperative grid of the single-query cursors' launches: the
// test-only grid override, the device's cursor window, the grid width of a
// page, and the cooperative launch with its one-CTA retry.
// Does not own: the cursors' kernels, storage layouts or stack bounds
// (packed_str_cursor.cu, quadtree_cursor.cu).

#include "kernel_launch.cuh"
#include "../primitives/call_site.h"
#include "../primitives/context_probe.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>

namespace cugeo_geometry_cuda::index {

// Threads of one cursor CTA and the widest grid a cursor launches.
inline constexpr unsigned cursor_threads = 256;
inline constexpr unsigned cursor_max_ctas = 16;

namespace cursor_grid_testing {
// Grid of the single-query cursors' launches. Default: as sized for the
// view and device. OneCta: one CTA per page, the path of a device without
// cooperative launch; a packed STR or quadtree build under OneCta records
// that device's one-CTA window. Oversized: one CTA more than the device's
// co-resident limit, which the driver refuses as too large, so the one-CTA
// retry runs (one CTA directly on a device without cooperative launch).
// Unlaunchable: zero CTAs for every launch, initialization included, so the
// launch fails and the call returns DeviceError.
enum class CursorGrid : std::uint32_t {
    Default,
    OneCta,
    Oversized,
    Unlaunchable
};

inline std::atomic<CursorGrid> cursor_grid_override{CursorGrid::Default};

// TEST-ONLY. Sets the grid of every later launch of both single-query
// cursors and the window of every later packed STR and quadtree build; read
// at each launch, so a test may change it between pages of one cursor.
// Every setting but Unlaunchable publishes the same sequence. The setting is
// an atomic. Never call from production code.
inline void set_cursor_grid(CursorGrid grid) noexcept {
    cursor_grid_override.store(grid, std::memory_order_relaxed);
}
}  // namespace cursor_grid_testing

namespace cursor_grid_detail {

inline cursor_grid_testing::CursorGrid forced_grid() noexcept {
    return cursor_grid_testing::cursor_grid_override.load(
        std::memory_order_relaxed);
}

// CTAs of `kernel` (cursor_threads per CTA, no dynamic shared memory)
// co-resident on `device`, in `resident`: 0 without cooperative launch. A
// failed query is returned with `resident` 0 and its error consumed: a
// recoverable error leaves the calling thread's last error clear, a sticky
// one stays in the context.
template <class Kernel>
cudaError_t cooperative_resident_ctas(Kernel kernel, int device,
                                      std::uint64_t* resident) noexcept {
    *resident = 0;
    int cooperative = 0;
    int processors = 0;
    int per_processor = 0;
    auto status = cudaDeviceGetAttribute(
        &cooperative, cudaDevAttrCooperativeLaunch, device);
    if (status == cudaSuccess && cooperative)
        status = cudaDeviceGetAttribute(
            &processors, cudaDevAttrMultiProcessorCount, device);
    if (status == cudaSuccess && cooperative)
        status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &per_processor, kernel, cursor_threads, 0);
    if (status != cudaSuccess) {
        cudaGetLastError();
        return status;
    }
    if (cooperative)
        *resident = static_cast<std::uint64_t>(processors) *
                    std::max(per_processor, 0);
    return cudaSuccess;
}

// CTAs of the widest page of `kernel` that `device` can launch, in `ctas`:
// at most cursor_max_ctas and the device's co-resident limit, 1 without
// cooperative launch or under the OneCta override. A failed device query
// that leaves the context usable is consumed and gives 1 and true; a sticky
// error gives false and stays pending, as CUDA keeps a sticky error until
// the context is destroyed.
template <class Kernel>
bool cursor_window_ctas(Kernel kernel, int device,
                        std::uint32_t* ctas) noexcept {
    const cugeo_geometry_cuda::primitives::CallSiteScope site(cugeo_geometry_cuda::primitives::CallSite::CursorWindow);
    *ctas = 1;
    if (forced_grid() == cursor_grid_testing::CursorGrid::OneCta) return true;
    std::uint64_t resident = 0;
    if (cooperative_resident_ctas(kernel, device, &resident) != cudaSuccess)
        return primitives::sticky_error() == cudaSuccess;
    *ctas = static_cast<std::uint32_t>(std::max<std::uint64_t>(
        1, std::min<std::uint64_t>(resident, cursor_max_ctas)));
    return true;
}

// CTAs of one page's grid: enough lanes for the deepest stack the cursor
// storage admits (`slots`), at most `window_ctas`, or the override's grid.
template <class Kernel>
unsigned page_grid_ctas(Kernel kernel, int device, std::uint64_t slots,
                        std::uint64_t window_ctas) noexcept {
    using cursor_grid_testing::CursorGrid;
    const auto forced = forced_grid();
    if (forced == CursorGrid::OneCta) return 1;
    if (forced == CursorGrid::Unlaunchable) return 0;
    if (forced == CursorGrid::Oversized) {
        std::uint64_t resident = 0;
        cooperative_resident_ctas(kernel, device, &resident);
        return static_cast<unsigned>(resident ? resident + 1 : 1);
    }
    const auto wanted = slots / cursor_threads + (slots % cursor_threads != 0);
    return static_cast<unsigned>(std::max<std::uint64_t>(
        1, std::min<std::uint64_t>(wanted, window_ctas)));
}

// CTAs of a cursor's one-CTA initialization launch: zero under the
// Unlaunchable override.
inline unsigned initialization_ctas() noexcept {
    return forced_grid() == cursor_grid_testing::CursorGrid::Unlaunchable
               ? 0
               : 1;
}

// Launches `kernel` on `ctas` CTAs of `threads` threads on `stream`, as a
// cooperative grid when `ctas` > 1. A grid the driver refuses as too large
// (a partitioned device can refuse a grid the occupancy query admits) runs
// on one CTA instead; the cursors publish the same sequence on any width.
// Returns the launch's own status, with launch_kernel's error rule.
template <class... Params, class... Args>
cudaError_t launch_cursor_kernel(void (*kernel)(Params...), unsigned ctas,
                                 unsigned threads, cudaStream_t stream,
                                 Args... args) noexcept {
    cudaLaunchAttribute cooperative{};
    cooperative.id = cudaLaunchAttributeCooperative;
    cooperative.val.cooperative = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(ctas);
    config.blockDim = dim3(threads);
    config.stream = stream;
    config.attrs = &cooperative;
    config.numAttrs = ctas > 1 ? 1 : 0;
    auto launched = launch_kernel(config, kernel, args...);
    if (launched == cudaErrorCooperativeLaunchTooLarge) {
        config.gridDim = dim3(1);
        config.numAttrs = 0;
        launched = launch_kernel(config, kernel, args...);
    }
    return launched;
}

}  // namespace cursor_grid_detail
}  // namespace cugeo_geometry_cuda::index
