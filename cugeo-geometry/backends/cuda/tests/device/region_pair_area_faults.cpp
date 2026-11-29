// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the device-level contracts of the region-pair scan
// (src/device/region_pair_area.cu): the lowest fault key is the fault a
// serial scan in position order meets first (an invalid left row before an
// invalid right row before an SRID mismatch at one position, an earlier
// position before any of them), an SRID mismatch needs both rows present
// and an overlap, the published validities and source areas, and the cache
// layout's overflow refusal.
// Does not own: the overlap areas or the public boundary
// (tests/sdk/region_pair_area.cpp).

#include "cugeo/geometry/cuda/api.h"
#include "src/device/region_pair_area.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace pa = cugeo_geometry_cuda::pair_area;

void expect(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

void checked(cudaError_t status, const char* what) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(what) + ": " +
                                                        cudaGetErrorString(status));
}

template <class T>
T* upload(const std::vector<T>& host) {
    T* device = nullptr;
    checked(cudaMalloc(&device, host.empty() ? 1 : host.size() * sizeof(T)), "allocate");
    if (!host.empty())
        checked(cudaMemcpy(device, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice),
                "upload");
    return device;
}

template <class T>
std::vector<T> download(const T* device, size_t count) {
    std::vector<T> host(count);
    checked(cudaMemcpy(host.data(), device, count * sizeof(T), cudaMemcpyDeviceToHost),
            "download");
    return host;
}

// Rows: a 2x2 square, NULL, EMPTY, a 1x3 rectangle.
struct Column {
    std::vector<void*> owned;
    pa::GeometryColumn view{};
    Column() {
        const std::vector<double> square{0, 0, 0, 0, 2, 0, 0, 0, 2, 2, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0};
        std::vector<double> xy = square;
        const std::vector<double> rect{0, 0, 0, 0, 1, 0, 0, 0, 1, 3, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0};
        xy.insert(xy.end(), rect.begin(), rect.end());
        auto* coordinates = upload(xy);
        auto* row_parts = upload(std::vector<uint64_t>{0, 1, 1, 1, 2});
        auto* part_rings = upload(std::vector<uint64_t>{0, 1, 2});
        auto* ring_coordinates = upload(std::vector<uint64_t>{0, 5, 10});
        auto* states = upload(std::vector<uint8_t>{CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NULL, CUGEO_GEOMETRY_CUDA_EMPTY,
                                                   CUGEO_GEOMETRY_CUDA_NONEMPTY});
        auto* families = upload(std::vector<uint8_t>{3, 3, 3, 3});
        auto* dimensions = upload(std::vector<uint8_t>{CUGEO_GEOMETRY_CUDA_XY, CUGEO_GEOMETRY_CUDA_XY, CUGEO_GEOMETRY_CUDA_XY, CUGEO_GEOMETRY_CUDA_XY});
        owned = {coordinates, row_parts, part_rings, ring_coordinates, states, families,
                 dimensions};
        view = {coordinates, row_parts, part_rings, ring_coordinates, states, families,
                dimensions,  4,         2,          2,                10};
    }
    ~Column() {
        for (void* p : owned) cudaFree(p);
    }
};

struct Scan {
    uint64_t fault = pa::kNoFault;
    std::vector<double> area1, area2;
    std::vector<uint8_t> valid1, valid2, valid_overlap;
};

Scan scan(const Column& left, const Column& right, const std::vector<uint64_t>& a,
          const std::vector<uint64_t>& b, bool same_srid, bool areas_only) {
    const uint64_t n = a.size();
    auto* left_rows = upload(a);
    auto* right_rows = upload(b);
    const pa::Pairs pairs{left.view, right.view, left_rows, right_rows, n, &left == &right,
                          4326, same_srid ? 4326 : 3857};
    uint64_t bytes = 0;
    expect(pa::cache_bytes(pairs, &bytes) == 0, "cache bytes");
    void* cache = nullptr;
    checked(cudaMalloc(&cache, bytes ? bytes : 1), "allocate cache");
    std::vector<void*> columns;
    auto make = [&](size_t size) {
        void* p = nullptr;
        checked(cudaMalloc(&p, n * size), "allocate column");
        columns.push_back(p);
        return p;
    };
    const pa::Columns out{static_cast<uint64_t*>(make(8)), static_cast<uint64_t*>(make(8)),
                          static_cast<double*>(make(8)),   static_cast<double*>(make(8)),
                          static_cast<double*>(make(8)),   static_cast<uint8_t*>(make(1)),
                          static_cast<uint8_t*>(make(1)),  static_cast<uint8_t*>(make(1))};
    auto* fault = upload(std::vector<uint64_t>{pa::kNoFault});
    uint64_t launches = 0;
    expect(pa::scan(pairs, cache, bytes, out, fault, areas_only, nullptr, &launches) == 0,
           "scan launch");
    Scan s;
    s.fault = download(fault, 1)[0];
    s.area1 = download(out.area1, n);
    s.area2 = download(out.area2, n);
    s.valid1 = download(out.area1_validity, n);
    s.valid2 = download(out.area2_validity, n);
    s.valid_overlap = download(out.overlap_validity, n);
    for (void* p : columns) cudaFree(p);
    for (void* p : {(void*)left_rows, (void*)right_rows, cache, (void*)fault}) cudaFree(p);
    return s;
}

uint64_t key(uint64_t position, pa::FaultKind kind) { return (position << 2) | kind; }

void faults_follow_a_serial_scan() {
    Column left, right;
    // Clean: validities and areas, self and distinct sides.
    for (const bool self : {false, true}) {
        const auto s = scan(left, self ? left : right, {0, 1, 2, 3, 0}, {3, 0, 3, 1, 0}, true,
                            false);
        expect(s.fault == pa::kNoFault, "clean pairs");
        expect(s.area1 == std::vector<double>({4, 0, 0, 3, 4}) &&
                   s.area2 == std::vector<double>({3, 4, 3, 0, 4}),
               "source areas");
        expect(s.valid1 == std::vector<uint8_t>({1, 0, 1, 1, 1}) &&
                   s.valid2 == std::vector<uint8_t>({1, 1, 1, 0, 1}) &&
                   s.valid_overlap == std::vector<uint8_t>({1, 0, 1, 0, 1}),
               "validities");
    }
    // The lowest position wins; at one position left before right before SRID.
    expect(scan(left, right, {0, 0, 9, 0}, {0, 9, 0, 0}, true, false).fault ==
               key(1, pa::kInvalidRight),
           "an earlier invalid right row");
    expect(scan(left, right, {0, 9}, {0, 9}, true, false).fault == key(1, pa::kInvalidLeft),
           "left before right at one position");
    expect(scan(left, right, {1, 2, 9}, {0, 0, 0}, false, false).fault ==
               key(1, pa::kCrsMismatch),
           "an SRID mismatch needs both rows present (EMPTY counts)");
    expect(scan(left, right, {1, 0, 0}, {0, 0, 9}, false, false).fault ==
               key(1, pa::kCrsMismatch),
           "an SRID mismatch before a later invalid row");
    expect(scan(left, right, {1, 0}, {0, 9}, false, false).fault == key(1, pa::kInvalidRight),
           "an invalid row is no SRID mismatch");
    const auto unary = scan(left, right, {0, 3}, {3, 0}, false, true);
    expect(unary.fault == pa::kNoFault && unary.valid_overlap == std::vector<uint8_t>({0, 0}),
           "areas only needs no common SRID and publishes no overlap");
    // The cache layout refuses a selection whose keys overflow.
    const pa::Pairs huge{left.view, right.view, nullptr, nullptr, pa::kPositionLimit + 1, false,
                         4326, 4326};
    uint64_t bytes = 0;
    expect(pa::cache_bytes(huge, &bytes) != 0, "cache layout overflow");
    expect(pa::ready() == 0, "kernels load");
}

}  // namespace

int main() {
    try {
        faults_follow_a_serial_scan();
        std::cout << "region pair area fault contracts passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
