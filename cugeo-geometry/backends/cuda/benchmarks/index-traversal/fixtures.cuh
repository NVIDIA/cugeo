// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Synthetic data and untimed index builds of the index traversal
// benchmark. Builds report their device build time in milliseconds
// through `build_ms`. Data come from one fixed-seed generator, so the
// fixtures of a run depend only on the order of the calls.

#include "benchmark_support.cuh"

#include "index/candidate_index.h"
#include "index/packed_str.h"
#include "index/quadtree.cuh"
#include "index/quadtree.h"

#include <cstdint>
#include <memory>
#include <vector>

namespace traversal_benchmark {

struct StrTree {
    Device<CandidateBox> bounds;
    Device<std::uint8_t> retained;
    Device<std::uint8_t> scratch;
    PackedStrIndexStorage storage;
    const PackedStrPayload& payload() const {
        return *static_cast<const PackedStrPayload*>(
            storage.view.strategy_payload);
    }
};

std::unique_ptr<StrTree> build_str(const std::vector<CandidateBox>& boxes,
                                   double* build_ms);

struct QtOwner {
    qt::Payload payload{};
    Device<std::uint64_t> codes;
    Device<std::uint64_t> rows;
    std::uint64_t original_rows = 0;
};

struct QtTree {
    QtOwner owner;
    std::uint64_t active_rows = 0;
    // Same sorted arrays plus a point directory (build_directory).
    QtOwner directory_owner;
    Device<std::uint8_t> directory_storage;
    std::uint32_t directory_level = 0;
    CandidateIndexView view() const {
        return qt::make_candidate_view(&owner.payload, {9, 8, 7, 6}, 3,
                                       owner.original_rows, active_rows);
    }
    CandidateIndexView directory_view() const {
        return qt::make_candidate_view(&directory_owner.payload,
                                       {9, 8, 7, 6}, 3, owner.original_rows,
                                       active_rows);
    }
    qt::DeviceView device_view() const {
        return {owner.payload.root,       owner.payload.max_depth, 0,
                owner.payload.leaf_capacity, active_rows,
                owner.payload.codes,      owner.payload.rows};
    }
};

std::unique_ptr<QtTree> build_quadtree(const std::vector<double>& xy,
                                       qt::Bounds root, qt::Config config,
                                       double* build_ms);
double build_directory(QtTree& tree, const Device<double>& xy);

std::vector<CandidateBox> regions(std::uint64_t n, double extent,
                                  std::uint64_t sized_as = 0);
std::vector<CandidateBox> points(std::uint64_t n, double extent);
std::vector<double> uniform_xy(std::uint64_t n, double extent);

}  // namespace traversal_benchmark
