// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: Workspace, the device memory and host reads that the geometry
// engine's passes (segment primitives, the region union engine and the
// operations on it) take from their caller, and the host-callable in-place
// exclusive sum of offsets over it (primitives.cu).
// Does not own: an implementation (providers supply one), allocation
// policy, or the device-side primitives (primitives.cuh).

#include <cuda_runtime.h>
#include <stdint.h>

#include <new>
#include <stdexcept>

namespace cugeo_geometry_cuda::segments {

// allocate() returns memory valid until release() or the end of the
// caller's call; release() is stream ordered (work queued before it may
// still read the memory, so a workspace whose release is immediate defers
// it to the next download); download() is synchronous with the stream.
// drain() frees the memory of every released allocation once the work
// queued before its release has finished, as a download does, so that a
// caller can retry a refused request without the refused attempt's memory;
// the default does nothing (for a workspace whose release frees at once).
// fail() reports a CUDA call a helper made on the workspace's behalf that
// returned `status` and throws: an implementation throws its own failure
// type, classifying the status (device memory exhaustion is a capacity
// failure), so that its callers see a helper's failure as they see its own
// allocation's. The default throws std::runtime_error. exhausted() says
// whether a failure thrown by allocate() or fail() refused device memory
// for lack of capacity, so that a smaller request may succeed; the default
// recognizes std::bad_alloc.
class Workspace {
  public:
    virtual ~Workspace() = default;
    virtual void* allocate(uint64_t bytes) = 0;
    virtual void release(void* pointer) = 0;
    virtual void download(void* host, const void* device, uint64_t bytes) = 0;
    [[noreturn]] virtual void fail(cudaError_t status, const char* message) {
        (void)status;
        throw std::runtime_error(message);
    }
    virtual void drain() {}
    virtual bool exhausted(const std::exception& failure) const {
        return dynamic_cast<const std::bad_alloc*>(&failure) != nullptr;
    }
    cudaStream_t stream = nullptr;
    uint64_t launches = 0;
    uint64_t primitive_calls = 0;
};

// Exclusive sum (CUB) of `items` offsets in place (returns a cudaError_t);
// the second form also downloads the last scanned value (the total when the
// last input was zero).
int exclusive_sum(uint64_t* values, uint64_t items, Workspace& workspace);
int exclusive_sum(uint64_t* values, uint64_t items, Workspace& workspace, uint64_t& last);

}  // namespace cugeo_geometry_cuda::segments
