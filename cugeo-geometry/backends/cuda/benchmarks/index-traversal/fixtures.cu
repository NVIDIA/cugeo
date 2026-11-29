// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "fixtures.cuh"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <random>
#include <utility>
#include <vector>

namespace traversal_benchmark {

// ------------------------------------------------------------------ indexes

std::unique_ptr<StrTree> build_str(const std::vector<CandidateBox>& boxes,
                                   double* build_ms) {
    auto tree = std::make_unique<StrTree>();
    const auto context = primitive_context();
    tree->bounds = Device<CandidateBox>(boxes.size());
    tree->bounds.upload(boxes);
    PackedStrBuildRequirements requirements{};
    REQUIRE(packed_str_build_requirements(context, boxes.size(),
                                          &requirements) ==
            CandidateStatus::Success);
    tree->retained = Device<std::uint8_t>(requirements.retained_bytes);
    tree->scratch = Device<std::uint8_t>(requirements.scratch_bytes);
    CandidateBuildTelemetry telemetry{};
    CUDA(cudaDeviceSynchronize());
    const auto start = Clock::now();
    REQUIRE(build_packed_str(
                context, {tree->bounds.data, nullptr, boxes.size(),
                          boxes.size()},
                {1, 2, 3, 4}, 5, {retain_nothing, release_nothing, nullptr},
                {tree->retained.data, tree->retained.count},
                {tree->scratch.data, tree->scratch.count}, &tree->storage,
                &telemetry) == CandidateStatus::Success);
    *build_ms = 1e3 * seconds_since(start);
    return tree;
}

namespace {

bool qt_retain(void*) noexcept { return true; }
void qt_release(void*) noexcept {}
bool qt_validate(void* state, const qt::Payload* payload, std::uint64_t,
                 void*) noexcept {
    return payload == &static_cast<QtOwner*>(state)->payload;
}

}  // namespace

std::unique_ptr<QtTree> build_quadtree(const std::vector<double>& xy,
                                       qt::Bounds root, qt::Config config,
                                       double* build_ms) {
    auto tree = std::make_unique<QtTree>();
    const std::uint64_t n = xy.size() / 2;
    const auto context = primitive_context();
    Device<double> coordinates(xy.size());
    coordinates.upload(xy);
    qt::BuildInput input{coordinates.data, nullptr, n, 2, root, config,
                         nullptr};
    qt::BuildRequirements requirements{};
    REQUIRE(qt::build_requirements(context, input, &requirements) ==
            CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK);
    Device<std::uint64_t> codes[2]{Device<std::uint64_t>(n),
                                   Device<std::uint64_t>(n)};
    Device<std::uint64_t> rows[2]{Device<std::uint64_t>(n),
                                  Device<std::uint64_t>(n)};
    Device<std::uint8_t> scratch(requirements.scratch_bytes);
    Device<std::uint32_t> error(1);
    Device<std::uint64_t> active(1);
    qt::BuildStorage storage{{codes[0].data, codes[1].data},
                             {rows[0].data, rows[1].data},
                             requirements.item_bytes,
                             scratch.data,
                             scratch.count,
                             error.data,
                             active.data};
    qt::BuildResult result{};
    CUDA(cudaDeviceSynchronize());
    const auto start = Clock::now();
    REQUIRE(qt::build_async(context, input, storage, &result) ==
            CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK);
    CUDA(cudaDeviceSynchronize());
    *build_ms = 1e3 * seconds_since(start);
    REQUIRE(error.download(1)[0] == 0);
    tree->active_rows = active.download(1)[0];
    tree->owner.original_rows = n;
    tree->owner.payload = result.payload;
    tree->owner.codes = std::move(codes[result.selected_buffer]);
    tree->owner.rows = std::move(rows[result.selected_buffer]);
    tree->owner.payload.retained_bytes = 2 * requirements.item_bytes;
    tree->owner.payload.build_peak_bytes =
        4 * requirements.item_bytes + requirements.scratch_bytes;
    tree->owner.payload.owner = {&tree->owner, qt_retain, qt_release,
                                 qt_validate};
    return tree;
}

// Untimed index preparation.
double build_directory(QtTree& tree, const Device<double>& xy) {
    const auto context = primitive_context();
    qt::DirectoryRequirements requirements{};
    REQUIRE(qt::directory_requirements(tree.owner.payload, tree.active_rows,
                                       0, &requirements) ==
            CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK);
    tree.directory_storage = Device<std::uint8_t>(requirements.bytes);
    Device<std::uint32_t> error(1);
    qt::Directory directory{};
    CUDA(cudaDeviceSynchronize());
    const auto start = Clock::now();
    REQUIRE(qt::build_directory_async(
                context, tree.owner.payload, tree.active_rows, xy.data, 2,
                requirements, tree.directory_storage.data,
                tree.directory_storage.count, error.data,
                &directory) == CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK);
    CUDA(cudaDeviceSynchronize());
    REQUIRE(error.download(1)[0] == qt::directory_error_none);
    tree.directory_level = requirements.level;
    tree.directory_owner.original_rows = tree.owner.original_rows;
    tree.directory_owner.payload = tree.owner.payload;
    tree.directory_owner.payload.directory = directory;
    tree.directory_owner.payload.owner = {&tree.directory_owner, qt_retain,
                                          qt_release, qt_validate};
    return 1e3 * seconds_since(start);
}

// ------------------------------------------------------------------- data

namespace {

std::mt19937_64 rng(0x1dbe1ULL);
double uniform(double lo, double hi) {
    return std::uniform_real_distribution<double>(lo, hi)(rng);
}

}  // namespace

// Zone-like regions over a square domain, sized as if `sized_as` regions
// tiled it (~1-4 cover each point); defaults to n.
std::vector<CandidateBox> regions(std::uint64_t n, double extent,
                                  std::uint64_t sized_as) {
    const double side =
        2 * extent / std::sqrt(double(sized_as ? sized_as : n));
    std::vector<CandidateBox> boxes;
    boxes.reserve(n);
    for (std::uint64_t i = 0; i < n; ++i) {
        const double w = side * uniform(0.5, 2.0);
        const double h = side * uniform(0.5, 2.0);
        const double x = uniform(-extent, extent - w);
        const double y = uniform(-extent, extent - h);
        boxes.push_back({x, y, x + w, y + h});
    }
    return boxes;
}

std::vector<CandidateBox> points(std::uint64_t n, double extent) {
    std::vector<CandidateBox> boxes;
    boxes.reserve(n);
    for (std::uint64_t i = 0; i < n; ++i) {
        const double x = uniform(-extent, extent);
        const double y = uniform(-extent, extent);
        boxes.push_back({x, y, x, y});
    }
    return boxes;
}

std::vector<double> uniform_xy(std::uint64_t n, double extent) {
    std::vector<double> xy;
    xy.reserve(2 * n);
    for (std::uint64_t i = 0; i < 2 * n; ++i)
        xy.push_back(uniform(-extent, extent));
    return xy;
}

}  // namespace traversal_benchmark
