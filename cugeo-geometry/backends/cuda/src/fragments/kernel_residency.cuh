// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cuda_runtime_api.h>

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace cugeo_geometry_cuda::fragments {

// What a device's code image reports for one residency variant of a kernel:
// local memory per thread (ABI call frames and register spills together,
// cudaFuncAttributes::localSizeBytes) and resident blocks per SM at the
// launch's block size (cudaOccupancyMaxActiveBlocksPerMultiprocessor).
struct ResidencyMeasure {
    size_t local_bytes;
    int blocks_per_multiprocessor;
};

// Index of the variant to launch among `count` (at least one) variants of
// one kernel body at one block size, which differ only in their
// __launch_bounds__ minimum blocks per SM: the least local memory, then the
// most resident blocks (at one block size, the most warps), then the variant
// listed first. Local memory stands in for spills, which no attribute
// reports apart from call frames; for run_items and reduce_proximity_groups
// on sm_89, sm_90, sm_100, sm_103, sm_120 and sm_121, a variant with more
// local memory than another also spills more, its callees included.
inline unsigned prefer_residency(const ResidencyMeasure* variants, unsigned count) {
    size_t least = variants[0].local_bytes;
    for (unsigned i = 1; i < count; ++i)
        if (variants[i].local_bytes < least) least = variants[i].local_bytes;
    unsigned best = count;
    for (unsigned i = 0; i < count; ++i) {
        if (variants[i].local_bytes != least) continue;
        if (best == count ||
            variants[i].blocks_per_multiprocessor > variants[best].blocks_per_multiprocessor)
            best = i;
    }
    return best;
}

// A kernel compiled at `Count` residency variants (`Kernel` is their common
// function pointer type), of which each device launches the one
// prefer_residency picks from that device's code image. The choice and its
// blocks per SM are measured once per device ordinal below 128 and cached,
// safely across host threads; a higher ordinal measures them on every call.
template <class Kernel, unsigned Count>
class KernelResidency {
public:
    // The variant to launch on the current device and its resident blocks
    // on the whole device (SMs x resident blocks per SM, at least one).
    // Grids and persistent lanes are sized from `resident_blocks` of the
    // Launch whose `kernel` they launch.
    struct Launch {
        Kernel kernel;
        uint64_t resident_blocks;
    };

    constexpr KernelResidency(const Kernel (&variants)[Count], unsigned threads)
        : variants_(), threads_(threads) {
        for (unsigned i = 0; i < Count; ++i) variants_[i] = variants[i];
    }

    unsigned threads() const { return threads_; }

    // Blocks for `items` at this owner's nonzero thread count, clipped to
    // the selected kernel's resident capacity; zero items still launch one.
    unsigned grid(const Launch& launch, uint64_t items) const {
        const auto needed = items / threads_ + (items % threads_ != 0);
        const auto blocks = needed ? needed : 1;
        return static_cast<unsigned>(blocks < launch.resident_blocks ? blocks : launch.resident_blocks);
    }

    // Zero, or the CUDA error of a failed device, attribute or occupancy query.
    int launch(Launch& out) {
        int device = 0, multiprocessors = 0;
        if (const auto status = cudaGetDevice(&device)) return status;
        if (const auto status = cudaDeviceGetAttribute(
                &multiprocessors, cudaDevAttrMultiProcessorCount, device))
            return status;
        const bool cacheable = device >= 0 && device < 128;
        // (blocks per SM << 8 | variant index + 1); zero: not yet measured.
        int chosen = cacheable ? chosen_[device].load(std::memory_order_acquire) : 0;
        if (!chosen) {
            ResidencyMeasure measures[Count];
            for (unsigned i = 0; i < Count; ++i)
                if (const auto status = measure(variants_[i], measures[i])) return status;
            const auto index = prefer_residency(measures, Count);
            chosen = measures[index].blocks_per_multiprocessor << 8 | int(index + 1);
            if (cacheable) chosen_[device].store(chosen, std::memory_order_release);
        }
        out.kernel = variants_[(chosen & 0xff) - 1];
        const auto blocks = uint64_t(multiprocessors) * uint64_t(chosen >> 8);
        out.resident_blocks = blocks ? blocks : 1;
        return 0;
    }

private:
    int measure(Kernel kernel, ResidencyMeasure& out) const {
        cudaFuncAttributes attributes{};
        if (const auto status = cudaFuncGetAttributes(&attributes, kernel)) return status;
        int blocks = 0;
        if (const auto status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &blocks, kernel, int(threads_), 0))
            return status;
        out = {attributes.localSizeBytes, blocks};
        return 0;
    }

    static_assert(Count >= 1 && Count < 255, "variant index packs into 8 bits");
    Kernel variants_[Count];
    unsigned threads_;
    std::atomic<int> chosen_[128]{};
};

}  // namespace cugeo_geometry_cuda::fragments
