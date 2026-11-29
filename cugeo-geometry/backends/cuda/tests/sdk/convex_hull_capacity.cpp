// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// CONVEX_HULL's capacity retry (contracts/geometry-functions.md), through
// the public derivation on a context whose device allocator refuses every
// request of at least a chosen size. Uncapped, and capped just below the
// uncapped call's largest request, the call answers every row as the host
// model (convex_hull_oracle.hpp) does, coordinate for coordinate; the capped
// call is refused at least one request and its largest request stays below
// the cap. Capped below the capped call's own largest request, it returns
// CUGEO_GEOMETRY_CUDA_CAPACITY with no geometry and the context's bytes as before, and a
// later uncapped call answers again.

#include "host_allocator.hpp"
#include "cugeo_geometry_cuda_test_support/sdk.hpp"
#include "tests/sdk/convex_hull_oracle.hpp"
#include "tests/sdk/overlay_fixture.hpp"

#include <cmath>
#include <cstdio>
#include <random>

using namespace overlay_fixture;

namespace {

// Star-shaped rings of integer vertices whose radius wanders, most vertices
// interior, each beside a three-point LineString (two distinct points,
// collinear points or a triangle), then an EMPTY and a NULL row. points[row] holds each nonempty row's candidates.
HostColumn column(std::vector<convex_hull_oracle::Points>& points) {
    HostColumn out;
    std::mt19937_64 random(2395);
    std::uniform_real_distribution<double> noise(-1, 1);
    for (int row = 0; row < 8; ++row) {
        Ring ring;
        const int n = 65536;
        for (int i = 0; i < n; ++i) {
            const double t = 2 * M_PI * i / n, r = 1e6 * (1 + 0.2 * std::sin(7 * t) + 0.05 * noise(random));
            ring.push_back({std::round(row * 4e6 + r * std::cos(t)), std::round(r * std::sin(t))});
        }
        ring.push_back(ring.front());
        Geometry g;
        g.family = 3;
        g.parts.push_back({ring});
        out.add(g);
        Geometry small;
        small.family = 2;
        small.parts.push_back({{{0, 0}, {double(row), double(row % 3)}, {2, 2}}});
        out.add(small);
        for (const auto* member : {&g, &small}) {
            points.emplace_back();
            for (const auto& p : member->parts[0][0]) points.back().push_back({p.x, p.y});
        }
    }
    Geometry empty;
    empty.family = 3;
    out.add(empty);
    out.add_null();
    return out;
}

// Every row of `actual` against the host model: a nonempty row's hull as a
// Point, a LineString or a closed Polygon ring, the EMPTY row EMPTY and the
// NULL row NULL.
void expect_oracle(const Rows& actual, const std::vector<convex_hull_oracle::Points>& points,
                   const std::string& label) {
    expect(actual.states.size() == points.size() + 2, label + ": row count");
    for (uint64_t r = 0; r < points.size(); ++r) {
        const auto& p = points[r];
        const auto vertices = convex_hull_oracle::hull(p);
        const uint8_t family = vertices.size() == 1 ? 1 : vertices.size() == 2 ? 2 : 3;
        const auto name = label + ": row " + std::to_string(r);
        expect(actual.states[r] == CUGEO_GEOMETRY_CUDA_NONEMPTY && actual.families[r] == family,
               name + " state and family");
        const auto members = actual.polygons(r);
        expect(members.size() == 1 && members[0].size() == 1, name + " is one ring");
        const Ring& ring = members[0][0];
        const uint64_t closed = family == 3 ? vertices.size() + 1 : vertices.size();
        expect(ring.size() == closed, name + " vertex count");
        for (uint64_t k = 0; k < closed; ++k) {
            const auto& want = p[vertices[k % vertices.size()]];
            expect(ring[k].x == want[0] && ring[k].y == want[1],
                   name + " vertex " + std::to_string(k));
        }
    }
    expect(actual.states[points.size()] == CUGEO_GEOMETRY_CUDA_EMPTY &&
               actual.states[points.size() + 1] == CUGEO_GEOMETRY_CUDA_NULL,
           label + ": EMPTY and NULL rows");
}

}  // namespace

int main() {
    try {
        cugeo::geometry::cuda::test::HostAllocator host;
        const auto callbacks = host.callbacks();
        {
            Fixture f(UINT64_C(1) << 30, UINT64_C(64) << 20, &callbacks);
            std::vector<convex_hull_oracle::Points> points;
            Handle in = f.upload(column(points));
            auto derive = descriptor<cugeo_geometry_cuda_cuda_geometry_derive_desc>();
            derive.operation = CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_CONVEX_HULL;
            derive.identity = identity(300);
            derive.cuda_context = f.native;
            derive.device_ordinal = f.ordinal;
            derive.producer_stream = reinterpret_cast<CUstream>(f.stream);
            checked(cudaStreamSynchronize(f.stream), "upload");
            const auto call = [&](Handle& out) {
                host.largest = 0;
                return cugeo_geometry_cuda_geometry_derive_device(f.context, in.value, &derive, &out.value,
                                                    nullptr, &f.diagnostic);
            };

            Handle uncapped;
            check(call(uncapped), f.diagnostic);
            const uint64_t uncapped_largest = host.largest.load();
            expect_oracle(f.rows(uncapped.value), points, "uncapped");

            const uint64_t cap = uncapped_largest - 255;
            host.refuse_from = cap;
            const uint64_t refusals = host.refusals.load();
            Handle capped;
            check(call(capped), f.diagnostic);
            const uint64_t capped_largest = host.largest.load();
            expect(host.refusals.load() > refusals, "the capped call is refused a request");
            expect(capped_largest < cap, "the capped call allocates below the cap");
            expect_oracle(f.rows(capped.value), points, "capped");

            host.refuse_from = capped_largest - 255;
            checked(cudaDeviceSynchronize(), "settle");
            const auto before = cugeo::geometry::cuda::test_support::memory(f.context);
            Handle refused;
            expect(call(refused) == CUGEO_GEOMETRY_CUDA_CAPACITY && !refused.value,
                   "a cap below the capped call's workspace refuses with CUGEO_GEOMETRY_CUDA_CAPACITY");
            checked(cudaDeviceSynchronize(), "settle");
            expect(cugeo::geometry::cuda::test_support::memory(f.context).owned_device_bytes ==
                       before.owned_device_bytes,
                   "the refused call leaves the context's bytes as before");

            host.refuse_from = UINT64_MAX;
            Handle retried;
            check(call(retried), f.diagnostic);
            expect_oracle(f.rows(retried.value), points, "retried");
        }
        std::puts("convex hull capacity: ok");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
