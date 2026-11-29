// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: segments::Readback's word block (src/device/segments/readback.h):
// a fetch returns zero for every word no pass wrote, whatever the bytes its
// allocation held, alongside the words a copy, a fill and a kernel wrote;
// and, run under compute-sanitizer initcheck (readback_words_initcheck), a
// fetch of a block that passes wrote only partly reads no uninitialized
// device memory.
// Does not own: what any caller's words mean (region_union.cu,
// region_union_noder.cu, region_overlay_*.cu).

#include "src/device/segments/readback.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {

void checked(cudaError_t status, const char* operation) {
    if (status == cudaSuccess) return;
    std::fprintf(stderr, "FAIL %s: %s\n", operation, cudaGetErrorString(status));
    std::exit(1);
}

// Stream-ordered allocations; `poison` sets every allocated byte to 0xa5
// first, as a recycled pool block would hold stale bytes.
class TestWorkspace final : public cugeo_geometry_cuda::segments::Workspace {
  public:
    explicit TestWorkspace(bool poison) : poison_(poison) {
        checked(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    }
    ~TestWorkspace() override { cudaStreamDestroy(stream); }
    void* allocate(uint64_t bytes) override {
        void* p = nullptr;
        checked(cudaMallocAsync(&p, bytes, stream), "allocate");
        if (poison_) checked(cudaMemsetAsync(p, 0xa5, bytes, stream), "poison");
        return p;
    }
    void release(void* p) override { checked(cudaFreeAsync(p, stream), "release"); }
    void download(void* host, const void* device, uint64_t bytes) override {
        checked(cudaMemcpyAsync(host, device, bytes, cudaMemcpyDeviceToHost, stream), "download");
        checked(cudaStreamSynchronize(stream), "download");
    }

  private:
    bool poison_;
};

__global__ void write_word(uint64_t* word, uint64_t value) { *word = value; }

void partly_written(bool poison) {
    TestWorkspace ws(poison);
    uint64_t* source = nullptr;
    checked(cudaMallocAsync(reinterpret_cast<void**>(&source), sizeof(uint64_t), ws.stream),
            "source");
    const uint64_t copied = 0x0123456789abcdefull;
    checked(cudaMemcpyAsync(source, &copied, sizeof(copied), cudaMemcpyHostToDevice, ws.stream),
            "source upload");
    {
        cugeo_geometry_cuda::segments::Readback read(ws);
        write_word<<<1, 1, 0, ws.stream>>>(read.word(1), 7);
        checked(cudaGetLastError(), "write word");
        checked(cudaError_t(read.fill(4, 2, 0xff)), "fill");
        checked(cudaError_t(read.copy(9, source)), "copy");
        read.fetch();
        for (int i = 0; i < cugeo_geometry_cuda::segments::Readback::kWords; ++i) {
            const uint64_t want = i == 1                ? 7
                                  : i == 4 || i == 5 ? ~uint64_t{0}
                                  : i == 9           ? copied
                                                     : 0;
            if (read[i] != want) {
                std::fprintf(stderr, "FAIL word %d of a %s block: %llx, want %llx\n", i,
                             poison ? "poisoned" : "fresh",
                             static_cast<unsigned long long>(read[i]),
                             static_cast<unsigned long long>(want));
                std::exit(1);
            }
        }
    }
    checked(cudaFreeAsync(source, ws.stream), "source release");
    checked(cudaStreamSynchronize(ws.stream), "drain");
}

}  // namespace

int main() {
    partly_written(false);
    partly_written(true);
    std::printf("readback words: ok\n");
    return 0;
}
