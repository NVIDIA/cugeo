// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Fewer lanes than Points: oracle test for the scalar-region Point kernels.
//
// The Point kernels are warp-uniform grid-stride loops whose grid is capped
// (65535 blocks in production). This drives the internal launch with far
// fewer lanes than Points (1 and 3 blocks, i.e. 256 and 768 lanes, against
// ~60K Points) and with the production grid, and compares every per-Point
// value and validity, and the TRUE count, with an independent one-thread-per-
// Point oracle kernel that runs the unchanged sequential state machines:
// proximity::step (the DWithin pairs classifier) and geometry::step (the
// topology location). Light (per-thread) and heavy (warp-cooperative) rows,
// holes, a MultiPolygon, a concave comb, NULL/EMPTY Points and region rows,
// and DWithin radii 0 / small / large / NaN / +inf are covered. Every region
// vertex is also a Point; on the sloped edges of the circle rows the
// orientation filter leaves those undecided, so both schedules defer Points
// scattered among decided ones to the resolve launch.
#include "src/device/scalar_region_point_count.h"
#include "src/geometry/point_region.cuh"
#include "src/geometry/predicate.cuh"
#include "src/geometry/proximity.cuh"
#include "cugeo/geometry/cuda/api.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using Ring = std::vector<std::pair<double, double>>;

void expect(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}
void checked(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

template <class T>
struct Managed {
    T* data = nullptr;
    size_t size = 0;
    explicit Managed(size_t count) : size(count) {
        checked(cudaMallocManaged(&data, (count ? count : 1) * sizeof(T)), "cudaMallocManaged");
    }
    explicit Managed(const std::vector<T>& values) : Managed(values.size()) {
        for (size_t i = 0; i < values.size(); ++i) data[i] = values[i];
    }
    Managed(const Managed&) = delete;
    Managed& operator=(const Managed&) = delete;
    ~Managed() { cudaFree(data); }
};

struct Regions {
    std::vector<double> coordinates;
    std::vector<uint8_t> states, families, dimensions;
    std::vector<uint64_t> row_parts{0}, part_rings{0}, ring_coordinates{0};
    void row(std::vector<std::vector<Ring>> const& parts, uint8_t family,
             uint8_t state = CUGEO_GEOMETRY_CUDA_NONEMPTY) {
        for (auto const& part : parts) {
            for (auto const& ring : part) {
                for (auto [x, y] : ring) coordinates.insert(coordinates.end(), {x, y, 0, 0});
                ring_coordinates.push_back(coordinates.size() / 4);
            }
            part_rings.push_back(ring_coordinates.size() - 1);
        }
        row_parts.push_back(part_rings.size() - 1);
        states.push_back(state);
        families.push_back(family);
        dimensions.push_back(CUGEO_GEOMETRY_CUDA_XY);
    }
};

Ring square(double x0, double y0, double x1, double y1, bool clockwise = false) {
    return clockwise ? Ring{{x0, y0}, {x0, y1}, {x1, y1}, {x1, y0}, {x0, y0}}
                     : Ring{{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}, {x0, y0}};
}
Ring densify(Ring const& ring, int pieces) {
    Ring out;
    for (size_t i = 0; i + 1 < ring.size(); ++i)
        for (int k = 0; k < pieces; ++k) {
            double const t = double(k) / pieces;
            out.push_back({ring[i].first + t * (ring[i + 1].first - ring[i].first),
                           ring[i].second + t * (ring[i + 1].second - ring[i].second)});
        }
    out.push_back(ring.back());
    return out;
}
Ring circle(double cx, double cy, double radius, int vertices) {
    Ring out;
    for (int i = 0; i < vertices; ++i) {
        double const a = 2 * 3.141592653589793 * i / vertices;
        out.push_back({cx + radius * std::cos(a), cy + radius * std::sin(a)});
    }
    out.push_back(out.front());
    return out;
}

// One thread per Point: the sequential authorities, run to completion.
__global__ void oracle(cugeo_geometry_cuda_rt_points p, cugeo_geometry_cuda::geometry::ZonesView z, uint64_t row,
                       uint64_t first, uint64_t n, uint32_t operation, uint32_t order,
                       double radius, bool radius_valid, uint8_t* values, uint8_t* validity) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t point = first + i;
        const bool same_crs = p.identity.srid == z.identity.srid;
        values[i] = 0;
        const double px = p.coordinates[4 * point], py = p.coordinates[4 * point + 1];
        if (operation == CUGEO_GEOMETRY_CUDA_DWITHIN) {
            const auto g = cugeo_geometry_cuda::proximity::guard(p.states[point], z.states[row], radius_valid,
                                                   radius, same_crs);
            validity[i] = g != cugeo_geometry_cuda::proximity::Null;
            if (g != cugeo_geometry_cuda::proximity::Evaluate) continue;
            cugeo_geometry_cuda::proximity::RegionState s{};
            s.zone = row;
            s.part = z.row_parts[row];
            int value;
            do value = cugeo_geometry_cuda::proximity::step(s, z, px, py, radius);
            while (value == -1);
            values[i] = value == 1;
        } else {
            const auto g = cugeo_geometry_cuda::geometry::guard(operation, p.states[point], z.states[row], same_crs);
            validity[i] = g != cugeo_geometry_cuda::geometry::NullValue;
            if (g != cugeo_geometry_cuda::geometry::Evaluate) continue;
            cugeo_geometry_cuda::geometry::State s{};
            s.zone = row;
            s.done = 0;
            cugeo_geometry_cuda::geometry::begin_part<false>(s, z.row_parts[row]);
            int location;
            do location = cugeo_geometry_cuda::geometry::step<false>(s, z, px, py, cugeo_geometry_cuda::geometry::NoSkip{});
            while (location < 0);
            values[i] = cugeo_geometry_cuda::geometry::predicate(location, operation, order, z.families[row]);
        }
    }
}

}  // namespace

// argv[1] optionally lowers the random Point count (sanitizer runs); the
// fixture still has far more Points than the 256/768-lane grids.
int main(int argc, char** argv) try {
    const int random_points = argc > 1 ? std::atoi(argv[1]) : 60000;
    expect(random_points >= 2000, "the lanes test needs at least 2000 random Points");
    Regions r;
    r.row({{square(0, 0, 10, 10), square(3, 3, 6, 6, true)}}, 3);          // 0 light, hole
    r.row({{circle(50, 50, 20, 400), square(45, 45, 55, 55, true)}}, 3);   // 1 heavy, hole
    r.row({{densify(square(100, 100, 110, 110), 12),                     // 2 heavy MultiPolygon
            densify(square(103, 103, 107, 107, true), 12)},
           {densify(square(104, 104, 106, 106), 12)}},
          6);
    {
        Ring comb{{200, 200}};                                            // 3 heavy concave
        for (int tooth = 0; tooth < 40; ++tooth) {
            double const x = 200 + tooth;
            comb.insert(comb.end(), {{x + 0.5, 200}, {x + 0.5, 230}, {x + 1.0, 230}, {x + 1.0, 200.5}});
        }
        comb.insert(comb.end(), {{240, 199}, {200, 199}, {200, 200}});
        r.row({{comb}}, 3);
    }
    r.row({}, 3, CUGEO_GEOMETRY_CUDA_NULL);                                             // 4 NULL
    r.row({}, 3, CUGEO_GEOMETRY_CUDA_EMPTY);                                            // 5 EMPTY
    r.row({{circle(150, 20, 15, 40)}}, 3);                                // 6 light, sloped
    const uint64_t region_rows = r.states.size();

    std::vector<double> pc;
    std::vector<uint8_t> ps, pd;
    auto add = [&](double x, double y, uint8_t state = CUGEO_GEOMETRY_CUDA_NONEMPTY) {
        pc.insert(pc.end(), {x, y, 0, 0});
        ps.push_back(state);
        pd.push_back(CUGEO_GEOMETRY_CUDA_XY);
    };
    for (size_t v = 0; v < r.coordinates.size(); v += 4) add(r.coordinates[v], r.coordinates[v + 1]);
    std::mt19937_64 random(20260926);
    std::uniform_real_distribution<double> uniform(-10, 250);
    for (int i = 0; i < random_points; ++i) add(uniform(random), uniform(random));
    for (int i = 0; i < 101; ++i) add(1, 1, CUGEO_GEOMETRY_CUDA_NULL);
    for (int i = 0; i < 59; ++i) add(std::nan(""), std::nan(""), CUGEO_GEOMETRY_CUDA_EMPTY);
    const uint64_t points = ps.size();

    Managed<double> rc(r.coordinates), dpc(pc);
    Managed<uint64_t> rp(r.row_parts), pr(r.part_rings), rco(r.ring_coordinates);
    Managed<uint8_t> rs(r.states), rf(r.families), rd(r.dimensions), dps(ps), dpd(pd);
    cugeo_geometry_cuda::geometry::ZonesView z;
    z.coordinates = rc.data;
    z.row_parts = rp.data;
    z.part_rings = pr.data;
    z.ring_coordinates = rco.data;
    z.states = rs.data;
    z.families = rf.data;
    z.dimensions = rd.data;
    z.rows = region_rows;
    z.parts = r.part_rings.size() - 1;
    z.rings = r.ring_coordinates.size() - 1;
    z.vertices = r.coordinates.size() / 4;
    z.identity = {11, 29, 11, 29, CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID, 3857};
    cugeo_geometry_cuda_rt_points p{dpc.data, dps.data, dpd.data, points, {12, 30, 12, 30, CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID, 3857}};

    checked(cudaError_t(cugeo_geometry_cuda_cpp_scalar_region_point_count_ready(CUGEO_GEOMETRY_CUDA_INTERSECTS)), "ready topology");
    checked(cudaError_t(cugeo_geometry_cuda_cpp_scalar_region_point_count_ready(CUGEO_GEOMETRY_CUDA_DWITHIN)), "ready dwithin");
    Managed<uint8_t> scratch(cugeo_geometry_cuda_cpp_scalar_region_point_count_scratch_bytes(CUGEO_GEOMETRY_CUDA_INTERSECTS, points));
    Managed<cugeo_geometry_cuda_scalar_region_point_count_control> control(1);
    Managed<uint8_t> expected_values(points), expected_validity(points), values(points), validity(points);

    struct Case { uint32_t operation, order; double radius; bool valid; };
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<Case> cases{{CUGEO_GEOMETRY_CUDA_INTERSECTS, CUGEO_GEOMETRY_CUDA_POINT_REGION, 0, false},
                            {CUGEO_GEOMETRY_CUDA_COVERS, CUGEO_GEOMETRY_CUDA_REGION_POINT, 0, false},
                            {CUGEO_GEOMETRY_CUDA_WITHIN, CUGEO_GEOMETRY_CUDA_POINT_REGION, 0, false}};
    for (double radius : {0.0, -0.0, 1e-9, 0.3, 2.5, 40.0, nan, inf})
        for (uint32_t order : {CUGEO_GEOMETRY_CUDA_POINT_REGION, CUGEO_GEOMETRY_CUDA_REGION_POINT})
            cases.push_back({CUGEO_GEOMETRY_CUDA_DWITHIN, order, radius, true});
    cases.push_back({CUGEO_GEOMETRY_CUDA_DWITHIN, CUGEO_GEOMETRY_CUDA_POINT_REGION, 1.0, false});

    uint64_t runs = 0, nonzero = 0;
    uint32_t deferred_rows = 0;
    for (uint64_t row = 0; row < region_rows; ++row)
        for (auto const& c : cases)
            for (auto [first, count] : std::vector<std::pair<uint64_t, uint64_t>>{
                     {0, points}, {1234, points - 1500}}) {
                oracle<<<64, 128>>>(p, z, row, first, count, c.operation, c.order, c.radius, c.valid,
                                    expected_values.data, expected_validity.data);
                checked(cudaDeviceSynchronize(), "oracle");
                uint64_t expected_count = 0;
                for (uint64_t i = 0; i < count; ++i)
                    expected_count += expected_validity.data[i] && expected_values.data[i];
                for (uint32_t blocks : {1u, 3u, 0u}) {
                    const auto label = "row " + std::to_string(row) + " op " +
                                       std::to_string(c.operation) + " order " +
                                       std::to_string(c.order) + " radius " +
                                       std::to_string(c.radius) + " valid " +
                                       std::to_string(c.valid) + " first " + std::to_string(first) +
                                       " blocks " + std::to_string(blocks);
                    checked(cudaError_t(cugeo_geometry_cuda_cpp_scalar_region_point_count_launch(
                                &p, &z, row, first, count, c.operation, c.order, c.radius,
                                c.valid ? 1u : 0u, blocks, 1, scratch.data, control.data, values.data,
                                validity.data, nullptr)),
                            "launch");
                    checked(cudaDeviceSynchronize(), "scalar-region kernel");
                    expect(control.data->crs_error_row == UINT64_MAX &&
                               control.data->malformed_row == UINT64_MAX &&
                               control.data->negative_radius == 0,
                           "unexpected error flags: " + label);
                    expect(control.data->matches == expected_count,
                           "count mismatch " + label + ": " + std::to_string(control.data->matches) +
                               " vs oracle " + std::to_string(expected_count));
                    for (uint64_t i = 0; i < count; ++i) {
                        const bool ev = expected_validity.data[i] != 0;
                        const bool av = validity.data[i] != 0;
                        if (ev != av || (ev && (expected_values.data[i] != 0) != (values.data[i] != 0)))
                            throw std::runtime_error("mask mismatch " + label + " at point " +
                                                     std::to_string(first + i));
                    }
                    if (nonzero==0 && expected_count) {
                        checked(cudaError_t(cugeo_geometry_cuda_cpp_scalar_region_point_count_launch(
                                    &p, &z, row, first, count, c.operation, c.order, c.radius,
                                    c.valid ? 1u : 0u, blocks, 0, scratch.data, control.data,
                                    values.data, validity.data, nullptr)), "accumulate window");
                        checked(cudaDeviceSynchronize(), "accumulated scalar-region kernel");
                        expect(control.data->matches==2*expected_count,
                               "successive windows retain the reference count on device");
                    }
                    if (c.operation != CUGEO_GEOMETRY_CUDA_DWITHIN && control.data->undecided)
                        deferred_rows |= 1u << row;
                    ++runs;
                    nonzero += expected_count != 0;
                }
            }
    expect(nonzero >= 100, "lanes matrix must exercise TRUE results: " + std::to_string(nonzero));
    expect((deferred_rows & 0b1000010) == 0b1000010,
           "the light and heavy circle rows must defer Points: " + std::to_string(deferred_rows));
    std::cout << "scalar-region lanes<points: " << runs << " runs over " << points
              << " points (256/768 lanes and the production grid), " << nonzero << " nonzero\n";
    return 0;
} catch (std::exception const& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
