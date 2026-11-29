// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "src/device/point_region_knn_bound.h"
#include "cugeo/geometry/cuda/api.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <utility>
#include <cstdio>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

[[noreturn]] void fail(const std::string& message) {
    throw std::runtime_error(message);
}

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        fail(std::string(operation) + ": " + cudaGetErrorString(status));
}

void expect(bool condition, const char* message) {
    if (!condition) fail(message);
}

uint64_t bits(double value) {
    uint64_t out = 0;
    std::memcpy(&out, &value, sizeof(out));
    return out;
}

double fold(const std::vector<double>& values, bool sort,
            uint32_t aggregate = CUGEO_GEOMETRY_CUDA_KNN_BOUND_AVG) {
    double* input = nullptr;
    double* output = nullptr;
    check(cudaMalloc(&input, values.size() * sizeof(double)),
          "allocate fold input");
    check(cudaMalloc(&output, sizeof(double)), "allocate fold output");
    check(cudaMemcpy(input, values.data(), values.size() * sizeof(double),
                     cudaMemcpyHostToDevice),
          "upload fold input");
    // A pageable legacy-stream copy may return before its DMA lands, and a
    // nonblocking stream does not wait for it: complete the upload first.
    check(cudaDeviceSynchronize(), "complete fold input upload");
    cudaStream_t stream = nullptr;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
          "create fold stream");
    const auto status = cugeo_geometry_cuda_cpp_point_region_knn_bound_fold_for_test(
        input, values.size(), aggregate, sort ? 1 : 0, output, stream);
    expect(status == cudaSuccess, "submit certificate fold");
    double result = 0.0;
    check(cudaMemcpyAsync(&result, output, sizeof(result),
                          cudaMemcpyDeviceToHost, stream),
          "download fold output");
    check(cudaStreamSynchronize(stream), "synchronize fold stream");
    check(cudaStreamDestroy(stream), "destroy fold stream");
    check(cudaFree(output), "free fold output");
    check(cudaFree(input), "free fold input");
    return result;
}

double postgres_avg(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    volatile double sum = 0.0;
    for (double value : values) sum = sum + value;
    volatile double count = static_cast<double>(values.size());
    return sum / count;
}

void register_tile_admission() {
    for (uint64_t k : {1ull, 32ull, 33ull, 8192ull})
        for (uint32_t direction : {CUGEO_GEOMETRY_CUDA_KNN_BOUND_LOWER, CUGEO_GEOMETRY_CUDA_KNN_BOUND_UPPER})
            for (int refine : {0, 1}) for (int subtree : {0, 1}) {
                uint32_t tile = 0;
                expect(cugeo_geometry_cuda_cpp_point_region_knn_bound_walk_ready(
                           k, direction, refine, subtree, &tile) == 0,
                       "bounded register traversal must remain available");
                expect(tile == 8 || tile == 16 || tile == 32, "admitted register tile width");
                if (k <= 8) expect(tile == 8, "small k uses narrow tile");
                std::cout << "register tile k=" << k << " direction=" << direction
                          << " refine=" << refine << " subtree=" << subtree
                          << " width=" << tile << '\n';
            }
    uint32_t tile = 99;
    expect(cugeo_geometry_cuda_cpp_point_region_knn_bound_walk_ready(0, CUGEO_GEOMETRY_CUDA_KNN_BOUND_UPPER,
               0, 0, &tile) == int(cudaErrorInvalidValue) && tile == 0,
           "failed register admission must clear its output");
    tile = 99;
    expect(cugeo_geometry_cuda_cpp_point_region_knn_bound_walk_ready(32, UINT32_MAX,
               0, 0, &tile) == int(cudaErrorInvalidValue) && tile == 0,
           "invalid direction must not publish a register recipe");
}
void exact_adversarial_cases() {
    const std::vector<double> rounding = {
        0x1.93987320dd6a0p-50, 0x1.19d9c9dadc94ap-100,
        0x1.1415a951b4172p-15, 0x1.5a3037b5b0507p-15,
        0x1.4b76b4097d9b8p-15,
    };
    const auto unsorted = fold(rounding, false);
    const auto sorted = fold(rounding, true);
    expect(bits(unsorted) == bits(0x1.7d7ea206d4fc1p-16),
           "unsorted directed-up witness regression changed");
    expect(bits(sorted) == bits(0x1.7d7ea206d4fc2p-16),
           "witness sort did not repair one-ulp certificate underbound");
    expect(sorted >= postgres_avg(rounding),
           "sorted witness certificate did not dominate PostgreSQL AVG");

    const double minimum = std::numeric_limits<double>::denorm_min();
    const auto subnormal = fold({0.0, minimum}, true);
    expect(bits(postgres_avg({0.0, minimum})) == 0 &&
               bits(subnormal) == bits(minimum),
           "gradual-underflow directed-up certificate contract changed");
    expect(bits(fold({-0.0, +0.0}, true)) == 0,
           "zero certificate is not canonical +0");

    expect(std::isinf(fold({0.0, std::numeric_limits<double>::infinity()},
                           true)) &&
               std::isinf(fold({0.0,
                                std::numeric_limits<double>::quiet_NaN()},
                               true)) &&
               std::isinf(fold({0.0, -minimum}, true)),
           "nonfinite/negative witness did not fail closed");
    expect(std::isinf(fold({DBL_MAX, DBL_MAX}, true)),
           "Sx overflow did not fail closed");
    expect(std::isinf(fold({0.0, 0.0, 1.0e154}, true)),
           "PostgreSQL Sxx-overflow hazard did not fail closed");
}

void randomized_order_statistic_differential() {
    std::mt19937_64 random(0x51f1cafeULL);
    std::uniform_int_distribution<int> exponent_distribution(-500, 400);
    std::uniform_real_distribution<double> mantissa_distribution(1.0, 2.0);
    for (int k = 1; k <= 32; ++k) {
        for (int sample = 0; sample < 8; ++sample) {
            const int trial = (k - 1) * 8 + sample;
            const auto eligible_count = k + int(random() % 33);
            std::vector<double> eligible(eligible_count);
            for (int i = 0; i < eligible_count; ++i) {
                double value = std::ldexp(mantissa_distribution(random),
                                          exponent_distribution(random));
                if (!(trial % 17) && i < 2)
                    value = std::numeric_limits<double>::denorm_min() *
                            double(i + 1);
                if (!(trial % 19) && i == 2) value = 0.0;
                if (!(trial % 13) && i) value = eligible[i - 1];
                eligible[i] = value;
            }

            auto exact = eligible;
            std::sort(exact.begin(), exact.end());
            exact.resize(k);

            std::vector<uint64_t> indices(eligible_count);
            for (uint64_t i = 0; i < indices.size(); ++i)
                indices[i] = i;
            std::shuffle(indices.begin(), indices.end(), random);
            std::vector<double> witnesses(k);
            for (int i = 0; i < k; ++i) {
                const double value = eligible[indices[i]];
                const int ulps = int(random() % 5);
                double witness = value;
                for (int step = 0; step < ulps; ++step)
                    witness = std::nextafter(
                        witness, std::numeric_limits<double>::infinity());
                witnesses[i] = witness;
            }
            std::shuffle(witnesses.begin(), witnesses.end(), random);
            const auto certificate = fold(witnesses, true);
            const auto average = postgres_avg(exact);
            expect(
                std::isinf(certificate) || certificate >= average,
                "randomized sorted witness certificate underbounded exact AVG");
            volatile double sum = 0.0;
            for (double value : exact) sum = sum + value;
            const auto sum_bound =
                fold(witnesses, true, CUGEO_GEOMETRY_CUDA_KNN_BOUND_SUM);
            const auto min_bound =
                fold(witnesses, true, CUGEO_GEOMETRY_CUDA_KNN_BOUND_MIN);
            const auto max_bound =
                fold(witnesses, true, CUGEO_GEOMETRY_CUDA_KNN_BOUND_MAX);
            expect(std::isinf(sum_bound) || sum_bound >= sum,
                   "randomized sorted witness certificate underbounded SUM");
            expect(min_bound >= exact.front() &&
                       bits(min_bound) ==
                           bits(*std::min_element(witnesses.begin(),
                                                  witnesses.end())),
                   "randomized witness MIN certificate mismatch");
            expect(max_bound >= exact.back() &&
                       bits(max_bound) ==
                           bits(*std::max_element(witnesses.begin(),
                                                  witnesses.end())),
                   "randomized witness MAX certificate mismatch");
        }
    }
}

struct HostBox {
    float xmin, ymin, xmax, ymax;
};

// Brute-force oracle for the fused cell-seed selection: per grid cell, the
// k targets with the smallest (bbox lower distance to the cell centre,
// target) among admitted nonempty finite boxes; +INFINITY for the rest, and
// UINT64_MAX when fewer than k targets exist.
std::vector<uint64_t> host_seeds(const std::vector<HostBox>& boxes,
                                 const std::vector<uint8_t>& states,
                                 const HostBox& extent, uint64_t k) {
    const uint64_t side = CUGEO_GEOMETRY_CUDA_POINT_REGION_KNN_BOUND_GRID_SIDE;
    std::vector<uint64_t> seeds(CUGEO_GEOMETRY_CUDA_POINT_REGION_KNN_BOUND_GRID_CELLS * k,
                                UINT64_MAX);
    const double width = double(extent.xmax) - double(extent.xmin);
    const double height = double(extent.ymax) - double(extent.ymin);
    for (uint64_t cell = 0; cell < side * side; ++cell) {
        const double cx = double(extent.xmin) +
            width * (double(cell % side) + 0.5) / double(side);
        const double cy = double(extent.ymin) +
            height * (double(cell / side) + 0.5) / double(side);
        std::vector<std::pair<double, uint64_t>> scored;
        for (uint64_t target = 0; target < boxes.size(); ++target) {
            const auto& box = boxes[target];
            double score = std::numeric_limits<double>::infinity();
            if (states[target] == CUGEO_GEOMETRY_CUDA_NONEMPTY && std::isfinite(box.xmin) &&
                std::isfinite(box.ymin) && std::isfinite(box.xmax) &&
                std::isfinite(box.ymax) && box.xmin <= box.xmax &&
                box.ymin <= box.ymax) {
                const double dx = std::fmax(
                    0.0, std::fmax(double(box.xmin) - cx,
                                   cx - double(box.xmax)));
                const double dy = std::fmax(
                    0.0, std::fmax(double(box.ymin) - cy,
                                   cy - double(box.ymax)));
                score = std::hypot(dx, dy);
            }
            scored.push_back({score, target});
        }
        std::sort(scored.begin(), scored.end());
        for (uint64_t rank = 0; rank < k && rank < scored.size(); ++rank)
            seeds[cell * k + rank] = scored[rank].second;
    }
    return seeds;
}

std::vector<uint64_t> device_seeds(const std::vector<HostBox>& boxes,
                                   const std::vector<uint8_t>& states,
                                   const HostBox& extent, uint64_t k) {
    void* bounds = nullptr;
    uint8_t* device_states = nullptr;
    uint64_t* seeds = nullptr;
    const auto seed_count = CUGEO_GEOMETRY_CUDA_POINT_REGION_KNN_BOUND_GRID_CELLS * k;
    check(cudaMalloc(&bounds, std::max<size_t>(1, boxes.size()) *
                                  sizeof(HostBox)),
          "allocate seed boxes");
    check(cudaMalloc(&device_states, std::max<size_t>(1, states.size())),
          "allocate seed states");
    check(cudaMalloc(&seeds, seed_count * sizeof(uint64_t)),
          "allocate seeds");
    if (!boxes.empty()) {
        check(cudaMemcpy(bounds, boxes.data(), boxes.size() * sizeof(HostBox),
                         cudaMemcpyHostToDevice),
              "upload seed boxes");
        check(cudaMemcpy(device_states, states.data(), states.size(),
                         cudaMemcpyHostToDevice),
              "upload seed states");
    }
    // As above: complete legacy-stream uploads before the nonblocking stream.
    check(cudaDeviceSynchronize(), "complete seed uploads");
    cudaStream_t stream = nullptr;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
          "create seed stream");
    expect(cugeo_geometry_cuda_cpp_point_region_knn_bound_seeds_for_test(
               bounds, device_states, boxes.size(), &extent.xmin, k, seeds,
               stream) == cudaSuccess,
           "submit cell seed selection");
    std::vector<uint64_t> result(seed_count);
    check(cudaMemcpyAsync(result.data(), seeds, seed_count * sizeof(uint64_t),
                          cudaMemcpyDeviceToHost, stream),
          "download seeds");
    check(cudaStreamSynchronize(stream), "synchronize seed stream");
    check(cudaStreamDestroy(stream), "destroy seed stream");
    check(cudaFree(seeds), "free seeds");
    check(cudaFree(device_states), "free seed states");
    check(cudaFree(bounds), "free seed boxes");
    return result;
}

void cell_seed_selection_matches_brute_force() {
    std::mt19937_64 random(0x5eedce11ULL);
    std::uniform_real_distribution<float> coordinate(0.0f, 100.0f);
    std::uniform_real_distribution<float> size(0.0f, 2.0f);
    // More targets than 256 threads x 32 register slots, with exact duplicate
    // boxes (tie-breaking by target), inactive rows and nonfinite boxes.
    std::vector<HostBox> boxes;
    std::vector<uint8_t> states;
    for (int target = 0; target < 9000; ++target) {
        HostBox box{};
        if (target >= 16 && target % 3 == 0) {
            box = boxes[random() % boxes.size()];
        } else {
            box.xmin = coordinate(random);
            box.ymin = coordinate(random);
            box.xmax = box.xmin + size(random);
            box.ymax = box.ymin + size(random);
        }
        if (target % 97 == 5)
            box.xmin = std::numeric_limits<float>::quiet_NaN();
        boxes.push_back(box);
        states.push_back(target % 89 == 7 ? CUGEO_GEOMETRY_CUDA_EMPTY : CUGEO_GEOMETRY_CUDA_NONEMPTY);
    }
    const HostBox extent{0.0f, 0.0f, 102.0f, 102.0f};
    for (uint64_t k : {1ull, 5ull, 8ull, 9ull, 16ull, 17ull, 32ull})
        expect(device_seeds(boxes, states, extent, k) ==
                   host_seeds(boxes, states, extent, k),
               "cell seeds differ from the brute-force (score, target) order");

    // Fewer targets than k keep out-of-range seeds; all-inactive targets tie
    // at +INFINITY and resolve by target.
    const std::vector<HostBox> few(boxes.begin(), boxes.begin() + 3);
    const std::vector<uint8_t> few_states(3, CUGEO_GEOMETRY_CUDA_NONEMPTY);
    expect(device_seeds(few, few_states, extent, 5) ==
               host_seeds(few, few_states, extent, 5),
           "short target list seeds mismatch");
    const std::vector<uint8_t> inactive(boxes.size(), CUGEO_GEOMETRY_CUDA_EMPTY);
    expect(device_seeds(boxes, inactive, extent, 9) ==
               host_seeds(boxes, inactive, extent, 9),
           "all-inactive seeds mismatch");
}


// The tree-walk fold of k ranked (lower distance, witness) pairs in the given
// order: {certificate, unscaled sum}.
std::array<double, 2> walk_fold(const std::vector<double>& distances,
                                const std::vector<double>& witnesses,
                                uint32_t aggregate, uint32_t direction) {
    const auto k = distances.size();
    double* device = nullptr;
    check(cudaMalloc(&device, (2 * k + 2) * sizeof(double)),
          "allocate walk fold");
    check(cudaMemcpy(device, distances.data(), k * sizeof(double),
                     cudaMemcpyHostToDevice),
          "upload walk distances");
    check(cudaMemcpy(device + k, witnesses.data(), k * sizeof(double),
                     cudaMemcpyHostToDevice),
          "upload walk witnesses");
    check(cudaDeviceSynchronize(), "complete walk fold upload");
    expect(cugeo_geometry_cuda_cpp_point_region_knn_bound_walk_fold_for_test(
               device, device + k, k, aggregate, direction, device + 2 * k,
               cudaStreamPerThread) == cudaSuccess,
           "submit walk fold");
    std::array<double, 2> result{};
    check(cudaMemcpy(result.data(), device + 2 * k, sizeof(result),
                     cudaMemcpyDeviceToHost),
          "download walk fold");
    check(cudaFree(device), "free walk fold");
    return result;
}

double rn_sum(const std::vector<double>& values) {
    volatile double sum = 0.0;
    for (double value : values) sum = sum + value;
    return sum;
}

// The PostgreSQL SUM of the same values over every consumption order.
std::pair<double, double> rn_sum_range(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    double low = INFINITY, high = -INFINITY;
    do {
        const double sum = rn_sum(values);
        low = std::min(low, sum);
        high = std::max(high, sum);
    } while (std::next_permutation(values.begin(), values.end()));
    return {low, high};
}

// UPPER from the tree walk is order-free: it must dominate the RN sum of
// its witnesses in every order. Without the (1 + (k-1)2^-52) margin the RU
// sum of these three witnesses in walk order is one ulp below the largest.
// LOWER is order-free too: five 3*2^-55 terms then 1 sum to 1 + 2^-52 even
// when rounded down, while adding them after 1 rounds each away.
void walk_folds_are_order_free() {
    const std::vector<double> upper = {0x1.bbed68451f4bbp-1,
                                       0x1.2d0fb9427aa26p-2,
                                       0x1.abff95967bdb8p-1};
    const auto upper_range = rn_sum_range(upper);
    expect(walk_fold(upper, upper, CUGEO_GEOMETRY_CUDA_KNN_BOUND_SUM,
                     CUGEO_GEOMETRY_CUDA_KNN_BOUND_UPPER)[0] >= upper_range.second,
           "walk UPPER SUM is below an RN sum of its witnesses");
    expect(walk_fold(upper, upper, CUGEO_GEOMETRY_CUDA_KNN_BOUND_AVG,
                     CUGEO_GEOMETRY_CUDA_KNN_BOUND_UPPER)[0] >= upper_range.second / 3.0,
           "walk UPPER AVG is below an RN average of its witnesses");

    const std::vector<double> lower = {0x1.8p-54, 0x1.8p-54, 0x1.8p-54,
                                       0x1.8p-54, 0x1.8p-54, 1.0};
    std::vector<double> descending(lower.rbegin(), lower.rend());
    const double smallest = std::min(rn_sum(lower), rn_sum(descending));
    expect(smallest == 1.0, "LOWER order regression fixture changed");
    expect(walk_fold(lower, lower, CUGEO_GEOMETRY_CUDA_KNN_BOUND_SUM,
                     CUGEO_GEOMETRY_CUDA_KNN_BOUND_LOWER)[0] <= smallest,
           "walk LOWER SUM exceeds an RN sum of its keys");
    expect(walk_fold(lower, lower, CUGEO_GEOMETRY_CUDA_KNN_BOUND_AVG,
                     CUGEO_GEOMETRY_CUDA_KNN_BOUND_LOWER)[0] <= smallest / 6.0,
           "walk LOWER AVG exceeds an RN average of its keys");

    // The unscaled LOWER sum rounds down at every step, so it never exceeds
    // the exact sum. Terms in [1, 2) with k <= 64 sum exactly in the 64-bit
    // long double significand.
    std::mt19937_64 random(0x10e5eedULL);
    std::uniform_real_distribution<double> unit(1.0, 2.0);
    for (int trial = 0; trial < 64; ++trial) {
        std::vector<double> keys(1 + trial % 64);
        long double exact = 0.0L;
        for (auto& key : keys) {
            key = unit(random);
            exact += key;
        }
        const auto folded = walk_fold(keys, keys, CUGEO_GEOMETRY_CUDA_KNN_BOUND_SUM,
                                      CUGEO_GEOMETRY_CUDA_KNN_BOUND_LOWER);
        expect((long double)folded[1] <= exact,
               "walk LOWER sum rounded above the exact sum");
        expect(folded[0] <= std::min(rn_sum(keys),
                                     rn_sum({keys.rbegin(), keys.rend()})),
               "walk LOWER SUM exceeds an RN sum of its keys");
    }
}

struct Probe {
    float node_lower;
    double leaf_key;
    double witness;
};

std::vector<Probe> probe(const std::vector<HostBox>& boxes,
                         const std::vector<double>& points,
                         const std::vector<uint8_t>& policies) {
    const auto count = boxes.size();
    HostBox* device_boxes = nullptr;
    double* device_points = nullptr;
    uint8_t* device_policies = nullptr;
    float* node_lower = nullptr;
    double* doubles = nullptr;
    check(cudaMalloc(&device_boxes, count * sizeof(HostBox)), "probe boxes");
    check(cudaMalloc(&device_points, 2 * count * sizeof(double)),
          "probe points");
    check(cudaMalloc(&device_policies, count), "probe policies");
    check(cudaMalloc(&node_lower, count * sizeof(float)), "probe node");
    check(cudaMalloc(&doubles, 2 * count * sizeof(double)), "probe keys");
    check(cudaMemcpy(device_boxes, boxes.data(), count * sizeof(HostBox),
                     cudaMemcpyHostToDevice),
          "upload probe boxes");
    check(cudaMemcpy(device_points, points.data(),
                     2 * count * sizeof(double), cudaMemcpyHostToDevice),
          "upload probe points");
    check(cudaMemcpy(device_policies, policies.data(), count,
                     cudaMemcpyHostToDevice),
          "upload probe policies");
    check(cudaDeviceSynchronize(), "complete probe upload");
    expect(cugeo_geometry_cuda_cpp_point_region_knn_bound_walk_probe_for_test(
               device_boxes, device_points, device_policies, count,
               node_lower, doubles, doubles + count,
               cudaStreamPerThread) == cudaSuccess,
           "submit walk probe");
    std::vector<float> lower(count);
    std::vector<double> keys(2 * count);
    check(cudaMemcpy(lower.data(), node_lower, count * sizeof(float),
                     cudaMemcpyDeviceToHost),
          "download probe node bounds");
    check(cudaMemcpy(keys.data(), doubles, 2 * count * sizeof(double),
                     cudaMemcpyDeviceToHost),
          "download probe keys");
    for (void* pointer : {static_cast<void*>(device_boxes),
                          static_cast<void*>(device_points),
                          static_cast<void*>(device_policies),
                          static_cast<void*>(node_lower),
                          static_cast<void*>(doubles)})
        check(cudaFree(pointer), "free probe buffer");
    std::vector<Probe> output(count);
    for (size_t row = 0; row < count; ++row)
        output[row] = {lower[row], keys[row], keys[count + row]};
    return output;
}

// A leaf is its own smallest node, so the float node bound must never
// exceed the FP64 leaf key of the same box. A query far from the origin
// along y with a small x gap makes the general policy's guard, not the
// gap's rounding, decide the key: 2^-10 - 2^-16 at magnitude 2^30.
void node_bound_never_exceeds_leaf_key() {
    constexpr uint8_t general = 2;  // proximity_index::finite_bounds
    constexpr uint8_t lattice = 3;  // plus proximity_index::fixed_lattice
    std::vector<HostBox> boxes{{0x1p-10f, 0x1p30f - 256.0f, 1.0f, 0x1p30f}};
    std::vector<double> points{0.0, 0x1p30 - 128.0};
    std::vector<uint8_t> policies{general};
    std::mt19937_64 random(0xb0de5eedULL);
    std::uniform_int_distribution<int> exponent(-30, 60);
    std::uniform_real_distribution<double> unit(-1.0, 1.0);
    // Every fourth probe lies on the 1/32 lattice inside 2^19, so the lattice
    // branch of the leaf key is taken.
    const auto on_lattice = [](double value) {
        return std::round(value * 32.0) / 32.0;
    };
    for (int trial = 0; trial < 20000; ++trial) {
        const bool snapped = trial % 4 == 0;
        const double scale = std::ldexp(
            1.0, snapped ? int(random() % 12) : exponent(random));
        const double offset =
            snapped ? 0.0 : std::ldexp(unit(random), exponent(random));
        auto coordinate = [&](double value) {
            return snapped ? on_lattice(value) : value;
        };
        const float xmin = float(coordinate(offset + scale * unit(random)));
        const float ymin = float(coordinate(scale * unit(random)));
        boxes.push_back(
            {xmin, ymin,
             xmin + float(coordinate(scale * std::fabs(unit(random)))),
             ymin + float(coordinate(scale * std::fabs(unit(random))))});
        points.push_back(coordinate(offset + 2.0 * scale * unit(random)));
        points.push_back(coordinate(2.0 * scale * unit(random)));
        policies.push_back(snapped ? lattice : general);
    }
    const auto probes = probe(boxes, points, policies);
    expect(probes[0].leaf_key == 0x1p-10 - 0x1p-16,
           "far-translation leaf key fixture changed");
    for (size_t row = 0; row < probes.size(); ++row) {
        char message[160];
        std::snprintf(message, sizeof(message),
                      "float node bound %a exceeds leaf key %a (probe %zu)",
                      double(probes[row].node_lower), probes[row].leaf_key,
                      row);
        expect(double(probes[row].node_lower) <= probes[row].leaf_key,
               message);
    }
}

}  // namespace

int main() {
    try {
        register_tile_admission();
        exact_adversarial_cases();
        randomized_order_statistic_differential();
        cell_seed_selection_matches_brute_force();
        walk_folds_are_order_free();
        node_bound_never_exceeds_leaf_key();
        std::cout << "KNN-average numeric certificate contracts pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
