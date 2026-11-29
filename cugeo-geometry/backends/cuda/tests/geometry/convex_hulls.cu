// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// segments::convex_hulls against a frozen sequential model, Andrew's
// monotone chain over each whole segment and the clockwise walk from its
// lowest vertex, run one thread per segment. Every segment's counts and
// ring positions must be identical, for the device's chunk and for chunks
// small enough that every segment merges over many levels. The segments
// hold repeats, signed zeros, collinear and convex-position runs, extreme
// and subnormal magnitudes, empty segments and gaps between segments.
// `wrong-oracle` perturbs one expected position and must fail.

#include "buffer_fixture.hpp"
#include "src/device/segments/convex_hulls.h"
#include "src/geometry/region_region.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

using buffer_fixture::checked;
using buffer_fixture::DeviceArray;
using buffer_fixture::expect;

namespace frozen {

struct Points {
    const double* x;
    const double* y;
};

__device__ bool same(const Points& p, uint64_t a, uint64_t b) {
    return p.x[a] == p.x[b] && p.y[a] == p.y[b];
}

__device__ int orientation(const Points& p, uint64_t a, uint64_t b, uint64_t c) {
    return cugeo_geometry_cuda::geometry::region_region::orient_finite(p.x[a], p.y[a], p.x[b], p.y[b], p.x[c],
                                                         p.y[c]);
}

__device__ void reverse(uint64_t* values, uint64_t first, uint64_t last) {
    while (first + 1 < last) {
        const auto value = values[first];
        values[first++] = values[--last];
        values[last] = value;
    }
}

// One thread per segment: the chain counterclockwise from the first
// position, then the walk clockwise from the lowest vertex, closed.
__global__ void sequential(Points p, const uint64_t* begins, const uint64_t* ends,
                           uint64_t segments, uint64_t* hull, uint64_t* counts) {
    for (uint64_t s = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; s < segments;
         s += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t begin = begins[s], end = ends[s];
        auto* h = hull + 2 * begin + s;
        uint64_t count = 0, kept = 0, last = begin;
        for (uint64_t position = begin; position < end; ++position) {
            if (position > begin && same(p, position - 1, position)) continue;
            ++kept;
            last = position;
            while (count >= 2 && orientation(p, h[count - 2], h[count - 1], position) <= 0)
                --count;
            h[count++] = position;
        }
        const uint64_t floor = count + 1;
        for (uint64_t position = last; position > begin;) {
            --position;
            if (position > begin && same(p, position - 1, position)) continue;
            while (count >= floor && orientation(p, h[count - 2], h[count - 1], position) <= 0)
                --count;
            h[count++] = position;
        }
        count = count > 1 ? count - 1 : count;
        if (count >= 2) {
            uint64_t anchor = 0;
            for (uint64_t i = 1; i < count; ++i) {
                const double y = p.y[h[i]], anchor_y = p.y[h[anchor]];
                if (y < anchor_y || (y == anchor_y && p.x[h[i]] < p.x[h[anchor]])) anchor = i;
            }
            reverse(h, 0, count);
            const uint64_t shift = count - 1 - anchor;
            reverse(h, 0, shift);
            reverse(h, shift, count);
            reverse(h, 0, count);
            h[count] = h[0];
        }
        counts[2 * s] = end > begin ? count : 0;
        counts[2 * s + 1] = kept;
    }
}

}  // namespace frozen

struct Input {
    std::vector<double> x, y;
    std::vector<uint64_t> begins, ends;
};

// Appends a segment of `points`, sorted by X, then Y (-0 equals +0), then
// input order, and `gap` unused positions after it.
void add(Input& in, std::vector<std::array<double, 2>> points, uint64_t gap = 0) {
    std::stable_sort(points.begin(), points.end(), [](const auto& a, const auto& b) {
        return a[0] != b[0] ? a[0] < b[0] : a[1] < b[1];
    });
    in.begins.push_back(in.x.size());
    for (const auto& p : points) {
        in.x.push_back(p[0]);
        in.y.push_back(p[1]);
    }
    in.ends.push_back(in.x.size());
    for (uint64_t i = 0; i < gap; ++i) {
        in.x.push_back(NAN);
        in.y.push_back(NAN);
    }
}

Input inputs() {
    Input in;
    std::mt19937_64 random(2395);
    const auto uniform = [&](int low, int high) {
        return double(std::uniform_int_distribution<int>(low, high)(random));
    };
    add(in, {});
    add(in, {{1, 1}});
    add(in, {{1, 1}, {1, 1}, {-0.0, 0.0}}, 3);
    add(in, {{2, 0}, {0, 0}});
    add(in, {{0, 0}, {0.0, -0.0}, {-0.0, 0.0}, {-0.0, -0.0}});
    add(in, {{0, 0}, {1, 1}, {2, 2}, {3, 3}, {1, 1}});
    add(in, {{0, 4}, {0, 1}, {0, 3}, {0, 1}, {0, 0}});
    add(in, {{0, 0}, {4, 0}, {0, 4}, {1, 1}});
    add(in, {{0, 0}, {4, 0}, {4, 4}, {0, 4}, {2, 0}, {4, 2}, {2, 4}, {0, 2}, {2, 2}});
    add(in, {});
    for (const int size : {5, 31, 32, 33, 64, 65, 100, 257, 1000, 4097}) {
        std::vector<std::array<double, 2>> grid, line, vertical, parabola, circle, disc;
        for (int i = 0; i < size; ++i) {
            grid.push_back({uniform(-6, 6), uniform(-6, 6)});
            const double t = uniform(-1000, 1000);
            line.push_back({3 * t, -2 * t});
            vertical.push_back({7, t});
            parabola.push_back({double(i), double(i) * double(i)});
            const double angle = 2 * M_PI * i / size;
            circle.push_back({std::round(1e6 * std::cos(angle)), std::round(1e6 * std::sin(angle))});
            const double r = std::sqrt(uniform(0, 1 << 20)) * 1024, a = uniform(0, 1 << 20);
            disc.push_back({std::round(r * std::cos(a)), std::round(r * std::sin(a))});
        }
        for (auto* set : {&grid, &line, &vertical, &parabola, &circle, &disc})
            add(in, *set, size % 3);
        // Signed zeros and repeats along a chain, every point repeated.
        std::vector<std::array<double, 2>> repeated;
        for (const auto& p : parabola) {
            repeated.push_back(p);
            repeated.push_back({p[0] == 0 ? -0.0 : p[0], p[1]});
        }
        add(in, repeated);
        // The disc at extreme magnitudes, where orientation leaves the
        // floating filter.
        for (const int scale : {1000, -1074, -1060}) {
            std::vector<std::array<double, 2>> scaled;
            for (const auto& p : disc) scaled.push_back({std::ldexp(p[0], scale - 30), std::ldexp(p[1], scale - 30)});
            add(in, scaled);
        }
    }
    return in;
}

void run(const Input& in, uint64_t chunk, bool wrong_oracle) {
    cudaStream_t stream{};
    checked(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create stream");
    {
        const uint64_t segments = in.begins.size(), items = in.x.size();
        uint64_t longest = 0;
        for (uint64_t s = 0; s < segments; ++s)
            longest = std::max(longest, in.ends[s] - in.begins[s]);
        DeviceArray<double> x(in.x, stream), y(in.y, stream);
        DeviceArray<uint64_t> begins(in.begins, stream), ends(in.ends, stream);
        DeviceArray<uint64_t> hull(2 * items + segments), counts(2 * segments);
        // Slots no hull fills are read back with the rest.
        checked(cudaMemsetAsync(hull.data, 0xff, hull.count * sizeof(uint64_t), stream), "hull");
        frozen::sequential<<<64, 128, 0, stream>>>({x.data, y.data}, begins.data, ends.data,
                                                   segments, hull.data, counts.data);
        checked(cudaGetLastError(), "reference launch");

        uint64_t bytes = 0;
        checked(cudaError_t(cugeo_geometry_cuda::segments::convex_hulls_scratch(items, segments, chunk, &bytes)),
                "scratch size");
        DeviceArray<uint8_t> scratch(bytes);
        DeviceArray<uint64_t> ring(items + segments);
        checked(cudaMemsetAsync(ring.data, 0xff, ring.count * sizeof(uint64_t), stream), "ring");
        DeviceArray<cugeo_geometry_cuda::segments::HullCounts> actual(segments);
        uint64_t launches = 0, calls = 0;
        checked(cudaError_t(cugeo_geometry_cuda::segments::convex_hulls(
                    x.data, y.data, begins.data, ends.data, segments, items, longest, chunk,
                    ring.data, actual.data, scratch.data, bytes, stream, &launches, &calls)),
                "convex hulls");
        checked(cudaStreamSynchronize(stream), "completion");
        const auto expected_hull = hull.host();
        const auto expected_counts = counts.host();
        const auto rings = ring.host();
        const auto hulls = actual.host();
        uint64_t compared = 0;
        for (uint64_t s = 0; s < segments; ++s) {
            const auto label = "segment " + std::to_string(s) + " (chunk " +
                               std::to_string(chunk) + ")";
            const uint64_t vertices = expected_counts[2 * s];
            expect(hulls[s].vertices == vertices, label + ": vertex count");
            expect(hulls[s].distinct == expected_counts[2 * s + 1], label + ": distinct count");
            const uint64_t slots = vertices >= 3 ? vertices + 1 : vertices;
            for (uint64_t k = 0; k < slots; ++k) {
                uint64_t want = expected_hull[2 * in.begins[s] + s + k];
                if (wrong_oracle && compared == 0) ++want;
                expect(rings[in.begins[s] + s + k] == want,
                       label + ": ring slot " + std::to_string(k));
                ++compared;
            }
        }
        expect(compared > items / 4, "the comparison covers the hulls");
    }
    checked(cudaStreamDestroy(stream), "destroy stream");
}

}  // namespace

int main(int argc, char** argv) {
    try {
        expect(argc == 1 || (argc == 2 && std::strcmp(argv[1], "wrong-oracle") == 0),
               "usage: [wrong-oracle]");
        const auto in = inputs();
        uint64_t device_chunk = 0;
        checked(cudaError_t(cugeo_geometry_cuda::segments::hull_chunk(&device_chunk)), "hull chunk");
        for (const uint64_t chunk : {device_chunk, uint64_t(1), uint64_t(2), uint64_t(3),
                                     uint64_t(5), uint64_t(64)})
            run(in, chunk, argc == 2);
        std::puts("convex hulls: ok");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
