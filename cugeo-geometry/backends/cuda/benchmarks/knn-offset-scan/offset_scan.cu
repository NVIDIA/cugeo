// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Times a copy of the nearest assemble passes' one-block cub::BlockScan
// (assemble_offsets in src/device/nearest_search.cu and
// point_region_nearest.cu), which walks the lanes in tiles, against the
// device-wide scan of lane_offsets.cuh beside it, on both lane layouts the
// assemble passes scan: the 24-byte general-search lane and the 136-byte
// point-region lane state. Each repetition runs the two scans back to back on
// the same lanes; every result is compared with a host exclusive sum, offsets
// and total, and any mismatch fails the run.
//
// Usage: cugeo_geometry_cuda_knn_offset_scan [--smoke] [--repetitions N] [--queries N]...
// Default queries 128, 1000, 3000 and 4096 (cugeo-geometry-cudf caps a nearest tile
// at 4096 lanes, cugeo-geometry-velox's pointTile defaults to 128 and the nearest tests
// reach 3000), then 10^5, 10^6 and 10^7 for SDK callers with wider tiles,
// each with 9 timed repetitions after 2 warm-ups; --smoke runs 1000 and 4099
// queries, 3 repetitions. Prints one line per layout and size: the median
// [minimum, maximum] CUDA-event time of each scan in microseconds, short
// enough that ctest keeps a whole default run in a passed test's output.
// Exit 0 on success, 1 on a wrong scan or a CUDA error, 2 on bad arguments.

#include "lane_offsets.cuh"

#include <cub/block/block_scan.cuh>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

// The general-search lane (src/device/nearest_search.cu).
struct SearchLane {
    uint64_t query;
    uint64_t count;
    uint64_t offset;
};
static_assert(sizeof(SearchLane) == 24);

// The point-region lane state's size and count / offset positions
// (src/device/point_region_nearest.cu, State).
struct RegionLane {
    uint64_t before[10];
    uint64_t count;
    uint64_t between[5];
    uint64_t offset;
};
static_assert(sizeof(RegionLane) == 136);

constexpr int kBlockThreads = 256;
constexpr int kBlockItems = 4;

// The kernels name the lane's count and offset members instead of taking them
// as pointer-to-member template arguments: nvcc 13.2's generated host stub
// writes such an argument as the member's byte offset and fails to compile
// (nvcc 13.4 writes it correctly). Kernels may take them as template arguments
// again once the toolkit floor is past 13.2.
template <class Lane>
__global__ __launch_bounds__(kBlockThreads) void block_scan(uint64_t count, Lane* lanes,
                                                            uint64_t* total) {
    using Scan = cub::BlockScan<uint64_t, kBlockThreads>;
    __shared__ typename Scan::TempStorage storage;
    uint64_t running = 0;
    for (uint64_t base = 0; base < count; base += kBlockThreads * kBlockItems) {
        const auto first = base + uint64_t(threadIdx.x) * kBlockItems;
        uint64_t counts[kBlockItems];
        uint64_t offsets[kBlockItems];
#pragma unroll
        for (int i = 0; i < kBlockItems; ++i)
            counts[i] = first + i < count ? lanes[first + i].count : 0;
        uint64_t aggregate = 0;
        Scan(storage).ExclusiveSum(counts, offsets, aggregate);
#pragma unroll
        for (int i = 0; i < kBlockItems; ++i)
            if (first + i < count) lanes[first + i].offset = running + offsets[i];
        running += aggregate;
        __syncthreads();
    }
    if (!threadIdx.x) *total = running;
}

// Retained counts 0..5 (k = 5, as SpatialBench Q12), offsets poisoned.
template <class Lane>
__global__ void fill(uint64_t count, Lane* lanes) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        lanes[i].count = ((i * 2654435761u) >> 7) % 6;
        lanes[i].offset = UINT64_MAX;
    }
}

template <class Lane>
__global__ void gather_offsets(uint64_t count, const Lane* lanes, uint64_t* offsets) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x)
        offsets[i] = lanes[i].offset;
}

bool check(cudaError_t status, const char* what) {
    if (status == cudaSuccess) return true;
    std::fprintf(stderr, "FAIL %s: %s\n", what, cudaGetErrorString(status));
    return false;
}

// Host oracle: the expected exclusive sum of the counts the fill kernel writes.
std::vector<uint64_t> expected_offsets(uint64_t count, uint64_t* total) {
    std::vector<uint64_t> offsets(count);
    uint64_t running = 0;
    for (uint64_t i = 0; i < count; ++i) {
        offsets[i] = running;
        running += ((i * 2654435761u) >> 7) % 6;
    }
    *total = running;
    return offsets;
}

// The first position where `actual` differs from the oracle, `count` for the
// total, or UINT64_MAX when both agree everywhere.
uint64_t first_mismatch(const std::vector<uint64_t>& expected, uint64_t expected_total,
                        const std::vector<uint64_t>& actual, uint64_t actual_total) {
    if (actual.size() != expected.size()) return 0;
    for (uint64_t i = 0; i < expected.size(); ++i)
        if (actual[i] != expected[i]) return i;
    return actual_total == expected_total ? UINT64_MAX : expected.size();
}

unsigned grid(uint64_t count) {
    return unsigned(std::max<uint64_t>(1, std::min<uint64_t>(65535, (count + 255) / 256)));
}

struct Times {
    std::vector<float> block, device;
};

void summarize(const char* name, std::vector<float> times) {
    std::sort(times.begin(), times.end());
    std::printf(" %s=%.1f[%.1f,%.1f]", name, times[times.size() / 2], times.front(),
                times.back());
}

template <class Lane>
bool run(const char* layout, uint64_t count, int repetitions) {
    Lane* lanes = nullptr;
    uint64_t* total = nullptr;
    uint64_t* offsets = nullptr;
    void* scratch = nullptr;
    size_t scratch_bytes = 0;
    bool ok =
        check(cudaMalloc(&lanes, count * sizeof(Lane)), "lane allocation") &&
        check(cudaMalloc(&total, sizeof(uint64_t)), "total allocation") &&
        check(cudaMalloc(&offsets, count * sizeof(uint64_t)), "offset allocation") &&
        check(cugeo_geometry_cuda::nearest::lane_offsets<Lane, &Lane::count, &Lane::offset>(
                  nullptr, scratch_bytes, count, nullptr, nullptr, nullptr),
              "scratch query") &&
        check(cudaMalloc(&scratch, std::max<size_t>(scratch_bytes, 1)), "scratch allocation");
    cudaEvent_t start{}, stop{};
    ok = ok && check(cudaEventCreate(&start), "event") && check(cudaEventCreate(&stop), "event");

    uint64_t expected_total = 0;
    const auto expected = expected_offsets(count, &expected_total);
    std::vector<uint64_t> actual(count);
    Times times;
    constexpr int kWarmups = 2;

    // Runs one scan into fresh lanes, timed by events, and compares it with
    // the oracle.
    auto measure = [&](bool device, std::vector<float>& into, bool keep) {
        if (!ok) return;
        fill<Lane><<<grid(count), 256>>>(count, lanes);
        ok = check(cudaMemset(total, 0xff, sizeof(uint64_t)), "total poison") &&
             check(cudaEventRecord(start), "event record");
        if (!ok) return;
        if (device) {
            size_t bytes = scratch_bytes;
            ok = check(cugeo_geometry_cuda::nearest::lane_offsets<Lane, &Lane::count, &Lane::offset>(
                           scratch, bytes, count, lanes, total, nullptr),
                       "device scan");
        } else {
            block_scan<Lane><<<1, kBlockThreads>>>(count, lanes, total);
            ok = check(cudaGetLastError(), "block scan");
        }
        float elapsed = 0;
        ok = ok && check(cudaEventRecord(stop), "event record") &&
             check(cudaEventSynchronize(stop), "scan") &&
             check(cudaEventElapsedTime(&elapsed, start, stop), "event time");
        if (!ok) return;
        if (keep) into.push_back(elapsed * 1000.f);
        gather_offsets<Lane><<<grid(count), 256>>>(count, lanes, offsets);
        uint64_t actual_total = 0;
        ok = check(cudaMemcpy(actual.data(), offsets, count * sizeof(uint64_t),
                              cudaMemcpyDeviceToHost),
                   "offset copy") &&
             check(cudaMemcpy(&actual_total, total, sizeof(uint64_t), cudaMemcpyDeviceToHost),
                   "total copy");
        if (!ok) return;
        const auto at = first_mismatch(expected, expected_total, actual, actual_total);
        if (at != UINT64_MAX) {
            std::fprintf(stderr, "FAIL %s scan, %s lanes, %llu queries: wrong %s at %llu\n",
                         device ? "device" : "block", layout,
                         static_cast<unsigned long long>(count), at == count ? "total" : "offset",
                         static_cast<unsigned long long>(at));
            ok = false;
        }
    };
    for (int r = 0; r < kWarmups + repetitions && ok; ++r) {
        measure(false, times.block, r >= kWarmups);
        measure(true, times.device, r >= kWarmups);
    }
    if (ok) {
        std::printf("%s n=%llu", layout, static_cast<unsigned long long>(count));
        summarize("block", times.block);
        summarize("device", times.device);
        std::printf("\n");
    }
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(lanes);
    cudaFree(total);
    cudaFree(offsets);
    cudaFree(scratch);
    return ok;
}

// The oracle comparison must reject a wrong offset and a wrong total.
bool oracle_rejects() {
    uint64_t total = 0;
    const auto expected = expected_offsets(64, &total);
    auto offset = expected;
    offset[37] += 1;
    return first_mismatch(expected, total, offset, total) == 37 &&
           first_mismatch(expected, total, expected, total + 1) == expected.size() &&
           first_mismatch(expected, total, expected, total) == UINT64_MAX;
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<uint64_t> queries;
    int repetitions = 9;
    bool smoke = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--smoke") {
            smoke = true;
        } else if (arg == "--repetitions" && i + 1 < argc) {
            repetitions = std::atoi(argv[++i]);
        } else if (arg == "--queries" && i + 1 < argc) {
            queries.push_back(std::strtoull(argv[++i], nullptr, 10));
        } else {
            std::fprintf(stderr, "unknown argument %s\n", arg.c_str());
            return 2;
        }
    }
    if (smoke) {
        if (queries.empty()) queries = {1000, 4099};
        repetitions = std::min(repetitions, 3);
    }
    if (queries.empty()) queries = {128, 1000, 3000, 4096, 100000, 1000000, 10000000};
    if (repetitions < 1 || std::count(queries.begin(), queries.end(), 0)) {
        std::fprintf(stderr, "repetitions and query counts must be positive\n");
        return 2;
    }
    if (!oracle_rejects()) {
        std::fprintf(stderr, "FAIL the oracle comparison accepts a wrong scan\n");
        return 1;
    }
    cudaDeviceProp properties{};
    int device = 0;
    if (!check(cudaGetDevice(&device), "device") ||
        !check(cudaGetDeviceProperties(&properties, device), "device properties"))
        return 1;
    std::printf("knn_offset_scan device=\"%s\" sm_%d%d sms=%d repetitions=%d unit=us\n",
                properties.name, properties.major, properties.minor,
                properties.multiProcessorCount, repetitions);
    for (const auto count : queries) {
        if (!run<SearchLane>("search24", count, repetitions) ||
            !run<RegionLane>("region136", count, repetitions))
            return 1;
    }
    return 0;
}
