// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
// The work the calling thread submits while a LaunchTally lives, as the
// preparation faults interposer (LD_PRELOAD libcugeo_geometry_cuda_preparation_faults)
// sees it at the CUDA runtime: kernel launches by the mangled name
// cudaFuncGetName gives (a CCCL kernel is one in namespace cub or thrust; the
// XY projection kernel apart; launches the runtime did not name), successful
// device-to-host copies, with their bytes, cudaStreamSynchronize calls
// (syncs), host waits on an event, cuEventSynchronize and
// cudaEventSynchronize calls (waits), and cuMemHostGetDevicePointer calls
// (mappings). A cudaMemcpyDefault copy is classified by its pointers'
// attributes.
#include "cugeo_geometry_cuda_test_support/interposer.hpp"
#include <cstdint>
#include <stdexcept>

struct LaunchCounts {
    std::uint64_t custom, projections, cccl, unnamed, reads, read_bytes, syncs, waits, mappings;
};

namespace preparation_test {
class LaunchTally {
    using Begin = int (*)();
    using End = void (*)(LaunchCounts*);
    End end_;
public:
    LaunchTally() : end_(cugeo::geometry::cuda::test_support::seam_symbol<End>(
        "preparation_launch_tally_end", "preload cugeo_geometry_cuda_preparation_faults")) {
        const auto begin = cugeo::geometry::cuda::test_support::seam_symbol<Begin>(
            "preparation_launch_tally_begin", "preload cugeo_geometry_cuda_preparation_faults");
        if (begin()) throw std::runtime_error("nested launch tally");
    }
    LaunchCounts finish() {
        LaunchCounts counts{};
        end_(&counts);
        end_ = nullptr;
        return counts;
    }
    ~LaunchTally() { if (end_) { LaunchCounts ignored{}; end_(&ignored); } }
    LaunchTally(const LaunchTally&) = delete;
    LaunchTally& operator=(const LaunchTally&) = delete;
};

// While a LaunchFailure lives, the next launch on the calling thread whose
// mangled kernel name contains `kernel` is not submitted: the launch returns
// `status`, which cudaPeekAtLastError then reports and cudaGetLastError
// reports and clears, as for a launch the runtime rejects. The tally does
// not count it. fired() says whether a launch was rejected and disarms.
class LaunchFailure {
    using Disarm = int (*)();
    Disarm disarm_;
public:
    LaunchFailure(const char* kernel, int status)
        : disarm_(cugeo::geometry::cuda::test_support::seam_symbol<Disarm>(
              "preparation_launch_fail_disarm", "preload cugeo_geometry_cuda_preparation_faults")) {
        cugeo::geometry::cuda::test_support::seam_symbol<void (*)(const char*, int)>(
            "preparation_launch_fail_arm", "preload cugeo_geometry_cuda_preparation_faults")(kernel, status);
    }
    bool fired() {
        const bool out = disarm_() != 0;
        disarm_ = nullptr;
        return out;
    }
    ~LaunchFailure() { if (disarm_) disarm_(); }
    LaunchFailure(const LaunchFailure&) = delete;
    LaunchFailure& operator=(const LaunchFailure&) = delete;
};
}
