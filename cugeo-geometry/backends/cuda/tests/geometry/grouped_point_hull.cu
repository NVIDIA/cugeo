// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "buffer_fixture.hpp"
#include "exact_area.hpp"
#include "cugeo/geometry/cuda/api.h"
#include "src/device/grouped_point_hull.h"
#include "src/device/segments/convex_hulls.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <vector>

namespace {

using buffer_fixture::DeviceArray;
using buffer_fixture::checked;
using buffer_fixture::expect;

struct Inputs {
    std::vector<double> coordinates;
    std::vector<uint8_t> states, dimensions;
    std::vector<uint64_t> rows, offsets{0};
    std::vector<int> regimes;
};

Inputs inputs() {
    Inputs out;
    const std::array<int, 10> regimes{0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    const std::array<std::array<double, 2>, 5> triangle{
        {{0, 0}, {4, 0}, {0, 4}, {1, 1}, {0, 0}}};
    const std::array<std::array<double, 2>, 4> square{
        {{0, 0}, {32, 0}, {32, 32}, {0, 32}}};
    for (const int regime : regimes) {
        const uint64_t first = out.states.size();
        const uint64_t count = regime == 8 ? 5 : regime == 9 ? 1000 : 4097 + uint64_t(regime);
        for (uint64_t i = 0; i < count; ++i) {
            double x = double(int(i % 97) - 48);
            double y = double(int((i * 7919) % 101) - 50);
            uint8_t state = CUGEO_GEOMETRY_CUDA_NONEMPTY;
            if (regime == 0 && i % 23 == 0) state = CUGEO_GEOMETRY_CUDA_NULL;
            else if (regime == 0 && i % 29 == 0) state = CUGEO_GEOMETRY_CUDA_EMPTY;
            if (regime == 1) {
                x = i % 2 ? 0.0 : -0.0;
                y = double(int(i % 53) - 26);
            } else if (regime == 2) {
                y = 3.0 * x;
            } else if (regime == 3) {
                state = CUGEO_GEOMETRY_CUDA_NULL;
            } else if (regime == 4) {
                state = CUGEO_GEOMETRY_CUDA_EMPTY;
            } else if (regime == 5 || regime == 6) {
                const int scale = regime == 5 ? 970 : -1020;
                x = std::ldexp(x, scale);
                y = std::ldexp(y, scale);
            } else if (regime == 7) {
                x = double(i);
                y = x * x;
            } else if (regime == 8) {
                x = triangle[i][0];
                y = triangle[i][1];
            } else if (regime == 9) {
                x = i < square.size() ? square[i][0] : double(1 + i % 31);
                y = i < square.size() ? square[i][1] : double(1 + (i * 7) % 31);
            }
            out.coordinates.insert(out.coordinates.end(), {x, y, 0.0, 0.0});
            out.states.push_back(state);
            out.dimensions.push_back(0);
            out.rows.push_back(regime < 8 && i % 19 == 1 ? first + i - 1 : first + i);
        }
        std::reverse(out.rows.begin() + out.offsets.back(), out.rows.end());
        out.offsets.push_back(out.rows.size());
        out.regimes.push_back(regime);
        if (regime == 2) {
            out.offsets.push_back(out.rows.size());
            out.regimes.push_back(-1);
        }
    }
    return out;
}

struct XY {
    double x, y;
};

// The sign of the orientation of (a, b, c), exactly: its determinant as a
// sum of products of the inputs.
int orientation(const XY& a, const XY& b, const XY& c) {
    exact_area::ExactSum d;
    d.add_product(a.x, b.y);
    d.add_product(-a.y, b.x);
    d.add_product(b.x, c.y);
    d.add_product(-b.y, c.x);
    d.add_product(c.x, a.y);
    d.add_product(-c.y, a.x);
    bool negative;
    const auto magnitude = d.magnitude(&negative);
    const bool zero = std::all_of(magnitude.limb.begin(), magnitude.limb.end(),
                                  [](uint64_t limb) { return limb == 0; });
    return zero ? 0 : negative ? -1 : 1;
}

// A group's hull as the test's model: its presence (a non-NULL member), its
// strict hull vertices counterclockwise (monotone chain with the exact
// orientation over the distinct NONEMPTY points sorted by x, y and row, each
// point represented by its least row) and the rows those vertices select;
// a group of EMPTY members only selects its first member.
struct Hull {
    bool valid = false;
    std::vector<XY> ring;
    std::vector<uint64_t> rows;
};

Hull hull_of(const Inputs& in, uint64_t group) {
    Hull out;
    std::vector<uint64_t> members;
    for (uint64_t m = in.offsets[group]; m < in.offsets[group + 1]; ++m) {
        const uint64_t row = in.rows[m];
        if (in.states[row] != CUGEO_GEOMETRY_CUDA_NULL) out.valid = true;
        if (in.states[row] == CUGEO_GEOMETRY_CUDA_NONEMPTY) members.push_back(row);
    }
    const auto at = [&](uint64_t row) {
        return XY{in.coordinates[4 * row], in.coordinates[4 * row + 1]};
    };
    if (members.empty()) {
        if (out.valid) out.rows.push_back(in.rows[in.offsets[group]]);
        return out;
    }
    std::sort(members.begin(), members.end(), [&](uint64_t a, uint64_t b) {
        const XY p = at(a), q = at(b);
        if (p.x != q.x) return p.x < q.x;
        if (p.y != q.y) return p.y < q.y;
        return a < b;
    });
    std::vector<uint64_t> distinct;
    for (const uint64_t row : members)
        if (distinct.empty() || at(distinct.back()).x != at(row).x ||
            at(distinct.back()).y != at(row).y)
            distinct.push_back(row);
    std::vector<uint64_t> chain;
    if (distinct.size() < 3) {
        chain = distinct;
    } else {
        for (int pass = 0; pass < 2; ++pass) {
            const size_t floor = chain.size();
            for (size_t i = 0; i < distinct.size(); ++i) {
                const uint64_t row = distinct[pass ? distinct.size() - 1 - i : i];
                while (chain.size() >= floor + 2 &&
                       orientation(at(chain[chain.size() - 2]), at(chain.back()), at(row)) <= 0)
                    chain.pop_back();
                chain.push_back(row);
            }
            chain.pop_back();
        }
    }
    out.rows = chain;
    for (const uint64_t row : chain) out.ring.push_back(at(row));
    return out;
}

void run(const Inputs& in, bool wrong_oracle) {
    cudaStream_t stream{};
    checked(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create hull stream");
    {
        const uint64_t groups = in.offsets.size() - 1, members = in.rows.size();
        DeviceArray<double> coordinates(in.coordinates, stream);
        DeviceArray<uint8_t> states(in.states, stream), dimensions(in.dimensions, stream);
        DeviceArray<uint64_t> rows(in.rows, stream), offsets(in.offsets, stream);
        cugeo_geometry_cuda_rt_points points{};
        points.rows = in.states.size();
        points.coordinates = coordinates.data;
        points.states = states.data;
        points.dimensions = dimensions.data;
        std::vector<Hull> hulls;
        std::vector<uint8_t> validity(groups);
        std::vector<uint32_t> selection(in.states.size(), 0);
        for (uint64_t group = 0; group < groups; ++group) {
            hulls.push_back(hull_of(in, group));
            validity[group] = hulls.back().valid;
            for (const uint64_t row : hulls.back().rows) selection[row] = 1;
        }
        std::vector<double> exact(groups);
        std::vector<long double> bounds(groups);
        for (uint64_t group = 0; group < groups; ++group) {
            auto ring = hulls[group].ring;
            if (ring.size() >= 3) ring.push_back(ring.front());
            const std::vector<std::vector<std::vector<XY>>> polygon{std::vector<std::vector<XY>>{ring}};
            exact[group] = exact_area::of(polygon);
            bounds[group] = ring.size() >= 3 ? exact_area::bound(polygon) : 0.0L;
        }
        if (wrong_oracle)
            for (uint64_t group = 0; group < groups; ++group)
                if (exact[group] > 0 && std::isfinite(exact[group])) {
                    exact[group] *= 1 + 0x1p-20;
                    break;
                }
        const auto within = [&](const std::vector<double>& areas) {
            for (uint64_t group = 0; group < groups; ++group) {
                const double area = areas[group];
                if (std::signbit(area)) return false;
                if (std::isinf(exact[group])) {
                    if (area != exact[group]) return false;
                } else if (!(std::fabs((long double)area - exact[group]) <= bounds[group])) {
                    return false;
                }
            }
            return true;
        };
        uint64_t longest = 0;
        for (uint64_t group = 0; group < groups; ++group)
            longest = std::max(longest, in.offsets[group + 1] - in.offsets[group]);
        uint64_t device_chunk = 0;
        checked(cudaError_t(cugeo_geometry_cuda::segments::hull_chunk(&device_chunk)), "hull chunk");
        DeviceArray<double> actual_areas(groups);
        DeviceArray<uint8_t> actual_validity(groups);
        DeviceArray<uint32_t> actual_selected(in.states.size());
        DeviceArray<cugeo_geometry_cuda_grouped_point_hull_control> control(1);
        std::vector<double> areas;
        // The device's chunk, chunks small enough for many merge levels, and
        // the one-thread-per-group path (chunk zero).
        const std::array<uint64_t, 8> chunks{device_chunk, 1, 2, 3, 7, 33, 127, 0};
        for (const uint64_t chunk : chunks) {
            cugeo_geometry_cuda_grouped_point_hull_workspace_layout layout{};
            checked(cudaError_t(cugeo_geometry_cuda_cpp_grouped_point_hull_workspace_layout(
                        members, groups, offsets.data, longest, chunk, &layout)),
                    "hull layout");
            expect((layout.chunk != 0) == (chunk != 0),
                   "large memberships reach the parallel hull with a chunk, else the generic one");
            DeviceArray<uint8_t> workspace(layout.bytes);
            cugeo_geometry_cuda_grouped_point_hull_telemetry telemetry{};
            checked(cudaError_t(cugeo_geometry_cuda_cpp_grouped_point_hull_preflight(
                &points, rows.data, members, offsets.data, groups, control.data, &telemetry, stream)),
                "hull preflight");
            checked(cudaError_t(cugeo_geometry_cuda_cpp_grouped_point_hull_execute(
                &points, rows.data, members, offsets.data, groups, actual_areas.data,
                actual_validity.data, workspace.data, layout.bytes, &layout, control.data,
                &telemetry, stream)), "hull area execute");
            checked(cudaError_t(cugeo_geometry_cuda_cpp_grouped_point_hull_select_execute(
                &points, rows.data, members, offsets.data, groups, actual_selected.data,
                workspace.data, layout.bytes, &layout, control.data, &telemetry, stream)),
                "hull selection execute");
            checked(cudaStreamSynchronize(stream), "hull completion");
            const auto actual = actual_areas.host();
            if (areas.empty()) {
                areas = actual;
                expect(within(areas), "hull areas keep within B of the exact hull's area");
            }
            expect(std::memcmp(actual.data(), areas.data(), groups * sizeof(double)) == 0,
                   "every hull strategy gives the same area bits");
            expect(actual_validity.host() == validity, "hull validity matches the model's");
            expect(actual_selected.host() == selection, "hull selected rows match the model's");
        }
        for (uint64_t group = 0; group < groups; ++group) {
            const int regime = in.regimes[group];
            if (regime == -1 || regime == 1 || regime == 2 || regime == 3 || regime == 4) {
                expect(areas[group] == 0.0 && !std::signbit(areas[group]),
                       "empty and collinear analytical hull areas are positive zero");
                expect(validity[group] == uint8_t(regime != -1 && regime != 3),
                       "analytical group presence ignores NULL and retains EMPTY");
            }
            if (regime == 4)
                expect(selection[in.rows[in.offsets[group]]] == 1,
                       "EMPTY-only selection preserves the first original member");
            if (regime == 7) {
                std::vector<uint64_t> vertices(in.rows.begin() + in.offsets[group],
                                               in.rows.begin() + in.offsets[group + 1]);
                std::sort(vertices.begin(), vertices.end());
                vertices.erase(std::unique(vertices.begin(), vertices.end()), vertices.end());
                uint64_t twice = 0;
                for (size_t i = 1; i < vertices.size(); ++i) {
                    const auto a = uint64_t(in.coordinates[4 * vertices[i - 1]]);
                    const auto b = uint64_t(in.coordinates[4 * vertices[i]]);
                    twice += a * b * (b - a);
                }
                expect(areas[group] == double(twice) / 2.0,
                       "integer parabola hull matches its exact shoelace area");
                for (const uint64_t row : vertices)
                    expect(selection[row] == 1, "every distinct parabola point is an extreme vertex");
            }
            if (regime == 8 || regime == 9) {
                const auto begin = in.rows.begin() + in.offsets[group];
                const auto end = in.rows.begin() + in.offsets[group + 1];
                const uint64_t first = *std::min_element(begin, end);
                const uint64_t corners = regime == 8 ? 3 : 4;
                expect(validity[group] == 1 && areas[group] == (regime == 8 ? 8.0 : 1024.0),
                       "small groups retain their analytical nonzero hull areas");
                for (auto row = begin; row != end; ++row)
                    expect(selection[*row] == uint32_t(*row - first < corners),
                           "small groups select only their unique corner rows");
            }
        }
    }
    checked(cudaStreamDestroy(stream), "destroy hull stream");
}

}  // namespace

int main(int argc, char** argv) {
    try {
        expect(argc == 1 || (argc == 2 && std::strcmp(argv[1], "wrong-oracle") == 0),
               "hull test argument");
        run(inputs(), argc == 2);
        std::puts("grouped hull: ok");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
