// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Host contracts for the persistent-lane pair cursor admission policy
// (src/providers/point_region_continuation.hpp). The wide lane state is
// optional: only an allocation-stage capacity failure falls back to the
// configured tile, and every other failure propagates unchanged.
#include "providers/point_region_continuation.hpp"

#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

struct Failure {
    int status;
};
constexpr int kCapacity = 3;
constexpr int kDevice = 7;

void expect(bool v, const char* why) {
    if (!v) throw std::runtime_error(why);
}

void wide_admitted() {
    std::vector<uint64_t> attempts;
    const auto lanes = cugeo_geometry_cuda::cuda_cpp::admit_pair_lanes<Failure>(
        90880, 4096, kCapacity, [&](uint64_t rows) { attempts.push_back(rows); });
    expect(lanes == 90880 && attempts == std::vector<uint64_t>{90880},
           "admissible wide state is used without a baseline allocation");
}

void wide_capacity_failure_falls_back() {
    std::vector<uint64_t> attempts;
    const auto lanes = cugeo_geometry_cuda::cuda_cpp::admit_pair_lanes<Failure>(
        90880, 4096, kCapacity, [&](uint64_t rows) {
            attempts.push_back(rows);
            if (rows == 90880) throw Failure{kCapacity};
        });
    expect(lanes == 4096 && attempts == std::vector<uint64_t>{90880, 4096},
           "wide capacity failure falls back to exactly the configured tile");
}

void wide_other_failure_propagates() {
    std::vector<uint64_t> attempts;
    bool thrown = false;
    try {
        cugeo_geometry_cuda::cuda_cpp::admit_pair_lanes<Failure>(
            90880, 4096, kCapacity, [&](uint64_t rows) {
                attempts.push_back(rows);
                throw Failure{kDevice};
            });
    } catch (const Failure& failure) {
        thrown = failure.status == kDevice;
    }
    expect(thrown && attempts == std::vector<uint64_t>{90880},
           "non-capacity wide failure propagates without a fallback");
}

void baseline_failure_propagates() {
    bool thrown = false;
    try {
        cugeo_geometry_cuda::cuda_cpp::admit_pair_lanes<Failure>(
            90880, 4096, kCapacity,
            [&](uint64_t) { throw Failure{kCapacity}; });
    } catch (const Failure& failure) {
        thrown = failure.status == kCapacity;
    }
    expect(thrown, "capacity failure of the mandatory tile propagates");
}

void narrow_uses_baseline_only() {
    std::vector<uint64_t> attempts;
    const auto lanes = cugeo_geometry_cuda::cuda_cpp::admit_pair_lanes<Failure>(
        33, 33, kCapacity, [&](uint64_t rows) { attempts.push_back(rows); });
    expect(lanes == 33 && attempts == std::vector<uint64_t>{33},
           "no wide attempt when the policy does not widen");
}

}  // namespace

int main() {
    try {
        wide_admitted();
        wide_capacity_failure_falls_back();
        wide_other_failure_propagates();
        baseline_failure_propagates();
        narrow_uses_baseline_only();
    } catch (const std::exception& error) {
        std::cerr << "pair_lane_policy: " << error.what() << "\n";
        return 1;
    }
    std::cout << "pair_lane_policy: ok\n";
    return 0;
}
