// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: Readback, a block of device words that a sequence of passes writes
// (counts, scan totals, failure words, flag masks) and the host reads
// together in one download, so a stage that needs several of them pays one
// host round trip instead of one each.
// Does not own: what a word means (its caller names the slots), device
// memory policy (a Workspace) or the passes that write the words.

#include "workspace.h"

#include <cuda_runtime.h>
#include <stdint.h>

#include <cassert>

namespace cugeo_geometry_cuda::segments {

// Every fetch() reads all words, so a value written before a fetch is the
// host's after it whoever fetched; a word's host value is stale until the
// next fetch after its pass is queued. Every word starts at zero (stream
// ordered), so a word no pass has written reads as zero. Word indexes are
// checked against kWords by assert (debug builds only); callers that name
// their slots static_assert the last one below kWords. Construction fails
// through Workspace::fail when the zeroing cannot be queued.
class Readback {
  public:
    static constexpr int kWords = 18;

    explicit Readback(Workspace& ws)
        : ws_(ws), device_(static_cast<uint64_t*>(ws.allocate(kWords * sizeof(uint64_t)))) {
        if (const auto status = static_cast<cudaError_t>(fill(0, kWords, 0))) {
            ws_.release(device_);
            ws_.fail(status, "readback word block initialization failed");
        }
    }
    ~Readback() { ws_.release(device_); }
    Readback(const Readback&) = delete;
    Readback& operator=(const Readback&) = delete;

    uint64_t* word(int i) const {
        assert(in_range(i, 1));
        return device_ + i;
    }
    // Words [first, first + count) set to `byte` in every byte (stream
    // ordered). Returns a cudaError_t.
    int fill(int first, int count, int byte) {
        assert(in_range(first, count));
        return int(cudaMemsetAsync(device_ + first, byte, uint64_t(count) * sizeof(uint64_t),
                                   ws_.stream));
    }
    // Word i = the device word at `source` (stream ordered), for a total
    // that lies in a pass's own array. Returns a cudaError_t.
    int copy(int i, const uint64_t* source) {
        assert(in_range(i, 1));
        return int(cudaMemcpyAsync(device_ + i, source, sizeof(uint64_t),
                                   cudaMemcpyDeviceToDevice, ws_.stream));
    }
    // One download of every word (synchronous with the stream).
    void fetch() { ws_.download(host_, device_, sizeof(host_)); }
    uint64_t operator[](int i) const {
        assert(in_range(i, 1));
        return host_[i];
    }

  private:
    static constexpr bool in_range(int first, int count) {
        return first >= 0 && count >= 0 && count <= kWords - first;
    }

    Workspace& ws_;
    uint64_t* device_;
    uint64_t host_[kWords] = {};
};

}  // namespace cugeo_geometry_cuda::segments
