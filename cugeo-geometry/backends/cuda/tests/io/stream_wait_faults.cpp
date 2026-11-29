// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Test-only LD_PRELOAD seam: drops the SDK's stream waits on one event.
//
// cuStreamWaitEvent called from code in libcugeo_geometry_cuda on the event armed by
// stream_wait_fault_arm returns CUDA_SUCCESS without enqueuing the wait, so
// the SDK's stream runs ahead of the work that event follows. Every other
// call, and every call the test makes itself, is forwarded unchanged.
// stream_wait_fault_dropped counts the waits dropped since the last arm; a
// test asserts it is nonzero, so a seam that intercepted nothing fails
// instead of passing. State is process-wide and unsynchronized with the
// caller's threads: a test arms before the SDK calls it means to break.
#include "cugeo_geometry_cuda_test_support/interposer.hpp"

#include <cuda.h>

#include <atomic>
#include <cstdint>

namespace {
std::atomic<CUevent> armed{nullptr};
std::atomic<uint64_t> dropped{0};
}  // namespace

extern "C" {

void stream_wait_fault_arm(CUevent event) {
    dropped = 0;
    armed = event;
}
void stream_wait_fault_disarm() { armed = nullptr; }
uint64_t stream_wait_fault_dropped() { return dropped.load(); }

CUresult cuStreamWaitEvent(CUstream stream, CUevent event, unsigned int flags) {
    using F = CUresult (*)(CUstream, CUevent, unsigned int);
    static const F real = cugeo::geometry::cuda::test_support::driver_symbol<F>("cuStreamWaitEvent");
    if (event && event == armed.load() && cugeo::geometry::cuda::test_support::called_from_sdk(__builtin_return_address(0))) {
        dropped.fetch_add(1);
        return CUDA_SUCCESS;
    }
    return real(stream, event, flags);
}

}  // extern "C"
