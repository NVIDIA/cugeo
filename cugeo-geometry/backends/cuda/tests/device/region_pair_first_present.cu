// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: cugeo_geometry_cuda_cpp_region_pair_first_present (src/device/region_pair_cursor.h)
// against a sequential scan of the state bytes: found[0] is the first
// index-local row of the left domain [first, first + count) that is not NULL
// (EMPTY included), found[1] the first such row of the right index,
// UINT64_MAX where there is none. Sides of no rows (left, right and both),
// domains at an offset, NULL-only and EMPTY-only sides, and sides of many
// thousands of rows whose first present row is late. Every output is
// poisoned before the call, so each must be written.
// Does not own: the errors the Region pair cursor raises from these rows
// (tests/sdk/region_pair_cursor_two_input.cpp, region_pair_cursor_dwithin.cpp).
//
//   cugeo_geometry_cuda_region_pair_first_present

#include "src/device/region_pair_cursor.h"
#include "cugeo/geometry/cuda/api.h"
#include "cugeo_geometry_cuda_test_support/sdk.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using cugeo::geometry::cuda::test_support::Device;

void check(cudaError_t status, const std::string& what) {
    if (status != cudaSuccess)
        throw std::runtime_error(what + ": " + cudaGetErrorString(status));
}

// The oracle: the first row of states[first, first + count) that is not
// NULL, as an index into `states`.
uint64_t first_present(const std::vector<uint8_t>& states, uint64_t first, uint64_t count) {
    for (uint64_t row = first; row < first + count; ++row)
        if (states[row] != CUGEO_GEOMETRY_CUDA_NULL) return row;
    return UINT64_MAX;
}

// `states` uploaded on `stream`, which the search then runs on.
Device upload(const std::vector<uint8_t>& host, cudaStream_t stream) {
    Device device(host.size());
    if (!host.empty())
        check(cudaMemcpyAsync(device.pointer, host.data(), host.size(), cudaMemcpyHostToDevice,
                              stream),
              "state upload");
    return device;
}

cugeo_geometry_cuda_prepared_view view_of(const Device& device, uint64_t rows) {
    cugeo_geometry_cuda_prepared_view view{};
    view.regions.states = static_cast<const uint8_t*>(device.pointer);
    view.regions.rows = rows;
    return view;
}

int failures = 0;

void run(const std::string& name, const std::vector<uint8_t>& left, uint64_t first,
         uint64_t count, const std::vector<uint8_t>& right, cudaStream_t stream) {
    const auto left_device = upload(left, stream), right_device = upload(right, stream);
    const auto left_view = view_of(left_device, left.size());
    const auto right_view = view_of(right_device, right.size());
    size_t bytes = 0;
    const auto queried = cugeo_geometry_cuda_cpp_region_pair_first_present(
        &left_view, first, count, &right_view, nullptr, nullptr, &bytes, nullptr, stream);
    check(cudaError_t(queried), name + ": scratch query");
    const Device scratch(bytes), result(2 * sizeof(uint64_t));
    auto* const found = static_cast<uint64_t*>(result.pointer);
    check(cudaMemsetAsync(found, 0x5a, 2 * sizeof(uint64_t), stream), name + ": poison");
    cugeo_geometry_cuda_region_pair_work work{};
    const auto status = cugeo_geometry_cuda_cpp_region_pair_first_present(
        &left_view, first, count, &right_view, found, scratch.pointer, &bytes, &work, stream);
    uint64_t got[2]{};
    const auto copied =
        cudaMemcpyAsync(got, found, sizeof(got), cudaMemcpyDeviceToHost, stream);
    const auto synchronized = cudaStreamSynchronize(stream);
    check(cudaError_t(status), name + ": search");
    check(copied, name + ": result download");
    check(synchronized, name + ": synchronize");
    const uint64_t want[2]{first_present(left, first, count),
                           first_present(right, 0, right.size())};
    for (int side = 0; side < 2; ++side)
        if (got[side] != want[side]) {
            std::fprintf(stderr, "FAIL %s: %s side found %llu, expected %llu\n", name.c_str(),
                         side ? "right" : "left", (unsigned long long)got[side],
                         (unsigned long long)want[side]);
            ++failures;
        }
    // region_pair_cursor.h: `work` counts the CUB calls the runtime accepted,
    // one per side that has rows.
    const uint64_t searched = uint64_t(count != 0) + uint64_t(!right.empty());
    if (work.primitive_calls != searched || work.launches != 0) {
        std::fprintf(stderr, "FAIL %s: work %llu CUB calls and %llu launches, expected %llu and 0\n",
                     name.c_str(), (unsigned long long)work.primitive_calls,
                     (unsigned long long)work.launches, (unsigned long long)searched);
        ++failures;
    }
}

std::vector<uint8_t> states(uint64_t rows, uint8_t state) {
    return std::vector<uint8_t>(rows, state);
}

// `rows` NULL rows with `state` at each of `at`.
std::vector<uint8_t> with(uint64_t rows, std::initializer_list<uint64_t> at,
                          uint8_t state = CUGEO_GEOMETRY_CUDA_NONEMPTY) {
    auto out = states(rows, CUGEO_GEOMETRY_CUDA_NULL);
    for (const auto row : at) out[row] = state;
    return out;
}

}  // namespace

int main() {
    try {
        cudaStream_t stream = nullptr;
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
        const auto some = with(6, {2, 4});
        const std::vector<uint8_t> none;
        // Sides of no rows: an empty left domain over rows, no left rows at
        // all, an empty right index, and both.
        run("empty left domain", some, 3, 0, some, stream);
        run("no left rows", none, 0, 0, some, stream);
        run("no right rows", some, 0, 6, none, stream);
        run("no rows on either side", none, 0, 0, none, stream);
        run("empty left domain and no right rows", some, 6, 0, none, stream);
        // A domain at an offset reports the index-local row.
        run("offset domain", some, 3, 3, some, stream);
        run("offset domain past the present rows", some, 5, 1, some, stream);
        run("NULL-only sides", states(5, CUGEO_GEOMETRY_CUDA_NULL), 1, 4, states(7, CUGEO_GEOMETRY_CUDA_NULL), stream);
        run("EMPTY rows are present", with(5, {3}, CUGEO_GEOMETRY_CUDA_EMPTY), 1, 4,
            with(4, {0}, CUGEO_GEOMETRY_CUDA_EMPTY), stream);
        // Sides spanning many search tiles, the first present row late.
        const uint64_t rows = 300000;
        run("late rows", with(rows, {rows - 2, rows - 1}), 17, rows - 17,
            with(rows - 5, {rows - 7}), stream);
        std::mt19937_64 rng(2162);
        for (int trial = 0; trial < 8; ++trial) {
            const uint64_t left_rows = 1 + rng() % 200000, right_rows = 1 + rng() % 200000;
            auto left = states(left_rows, CUGEO_GEOMETRY_CUDA_NULL), right = states(right_rows, CUGEO_GEOMETRY_CUDA_NULL);
            for (int k = 0; k < 3; ++k) {
                left[rng() % left_rows] = uint8_t(1 + rng() % 2);
                right[rng() % right_rows] = uint8_t(1 + rng() % 2);
            }
            const uint64_t first = rng() % left_rows;
            run("seed 2162 trial " + std::to_string(trial), left, first,
                rng() % (left_rows - first + 1), right, stream);
        }
        check(cudaStreamDestroy(stream), "stream destroy");
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL %s\n", error.what());
        return 1;
    }
    if (failures) return 1;
    std::printf("region-pair first-present tests passed\n");
    return 0;
}
